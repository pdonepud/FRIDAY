"""Tests for the suite-wide network guard (``tests/network_guard.py``)."""

from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

import pytest

import agent.claude
import agent.stt
import agent.tools.canvas
import agent.tools.commute
import agent.tools.stocks
import agent.tts
from agent.tools import ToolRegistry
from tests import network_guard

_REPO_ROOT = Path(__file__).resolve().parents[1]


async def _use_anthropic():
    agent.claude._get_client()


async def _use_deepgram():
    agent.stt._get_client()


async def _use_elevenlabs():
    async def _text():
        yield "Hello."

    async for _ in agent.tts.synthesize(_text()):
        pass


def _canvas_registry():
    url = "https://canvas.ucsc.edu/feeds/calendars/user_FAKE.ics"
    env = {agent.tools.canvas.FEED_URL_ENV: url}
    return ToolRegistry(agent.tools.canvas.canvas_tools(env), env)


async def _use_canvas():
    [tool] = _canvas_registry()._by_name.values()
    await tool.run({})


def _commute_registry():
    env = {
        "GEOAPIFY_API_KEY": "0123456789abcdefFAKE",
        "FRIDAY_HOME_LOCATION": "10.1,-20.1",
        "FRIDAY_WORK_LOCATION": "10.2,-20.2",
    }
    return ToolRegistry(agent.tools.commute.commute_tools(env), env)


async def _use_geoapify():
    [tool] = _commute_registry()._by_name.values()
    await tool.run({"destination": "work"})


async def _use_yahoo():
    """Through the tool's own session, which yfinance is given."""
    from curl_cffi.requests import Session

    session = agent.tools.stocks._bounded_session(Session)
    session.budget = agent.tools.stocks._Budget(1)
    session.get("https://query1.finance.yahoo.com/")


@pytest.mark.parametrize(
    ("use", "provider"),
    [
        (_use_anthropic, "Anthropic"),
        (_use_deepgram, "Deepgram"),
        (_use_elevenlabs, "ElevenLabs"),
        (_use_canvas, "Canvas"),
        (_use_yahoo, "Yahoo"),
        (_use_geoapify, "Geoapify"),
    ],
)
async def test_unmocked_provider_raises_and_is_recorded(
    monkeypatch, network_attempts, use, provider
):
    monkeypatch.setenv("ELEVENLABS_API_KEY", "test-key")
    with pytest.raises(network_guard.UnmockedNetworkError, match=provider):
        await use()
    assert network_attempts == [provider]
    network_attempts.clear()  # deliberate attempt; don't fail at teardown


async def test_attempt_swallowed_by_agent_code_is_still_recorded(network_attempts):
    """The classifier catches ``Exception`` and returns None, so the
    record is the only trace; the fixture's teardown fails on it."""
    assert await agent.claude.classify_turn_for_memory("I like tea") is None
    assert network_attempts == ["Anthropic"]
    network_attempts.clear()


async def test_canvas_attempt_swallowed_by_dispatch_is_still_recorded(network_attempts):
    """``dispatch`` turns the guard's error into a tool result."""
    result = await _canvas_registry().dispatch("canvas_due_soon", {})
    assert result.is_error
    assert network_attempts == ["Canvas"]
    network_attempts.clear()


async def test_geoapify_attempt_swallowed_by_dispatch_is_still_recorded(network_attempts):
    result = await _commute_registry().dispatch("commute_departure", {"destination": "work"})
    assert result.is_error
    assert network_attempts == ["Geoapify"]
    network_attempts.clear()


def test_env_file_cannot_supply_real_commute_settings(tmp_path):
    from dotenv import load_dotenv

    commute = agent.tools.commute
    names = [commute.KEY_ENV, *commute._PLACE_ENV.values()]
    names += [commute.VAN_ENV, commute.MODE_ENV, commute.FACTOR_ENV]
    (tmp_path / ".env").write_text("".join(f"{name}=real\n" for name in names))
    load_dotenv(tmp_path / ".env")
    assert [os.environ[name] for name in names] == [""] * 7


def test_env_file_cannot_supply_the_real_feed_url(tmp_path):
    from dotenv import load_dotenv

    (tmp_path / ".env").write_text("CANVAS_CALENDAR_FEED_URL=https://real.example/x")
    load_dotenv(tmp_path / ".env")
    assert os.environ["CANVAS_CALENDAR_FEED_URL"] == ""


@pytest.mark.allow_network
def test_allow_network_marker_leaves_the_real_client_in_place(monkeypatch):
    """Constructs a client only; nothing is sent."""
    import anthropic

    monkeypatch.setenv("ANTHROPIC_API_KEY", "test-key")
    assert isinstance(agent.claude._get_client(), anthropic.AsyncAnthropic)


# The next two tests are a pair and rely on file order: the first leaves
# a client in the cache, the second must not be handed it.


@pytest.mark.allow_network
def test_isolation_part_1_opted_in_test_caches_a_deepgram_client(monkeypatch):
    stub = object()
    monkeypatch.setattr(agent.stt, "AsyncDeepgramClient", lambda: stub)
    assert agent.stt._get_client() is stub
    assert agent.stt._client is stub


def test_isolation_part_2_cached_client_does_not_bypass_the_guard(network_attempts):
    with pytest.raises(network_guard.UnmockedNetworkError, match="Deepgram"):
        agent.stt._get_client()
    assert network_attempts == ["Deepgram"]
    network_attempts.clear()


def test_child_process_dies_on_unmocked_client():
    """The exit gets past ``except Exception``, which text_loop has."""
    script = f"""
import sys
sys.path.insert(0, {str(_REPO_ROOT)!r})
from tests.network_guard import install_in_child
install_in_child()
import agent.claude
try:
    agent.claude._get_client()
except Exception:
    pass
print("survived")
"""
    result = subprocess.run(
        [sys.executable, "-I", "-c", script], capture_output=True, text=True, timeout=60
    )
    assert result.returncode == network_guard.CHILD_EXIT_CODE
    assert "unmocked Anthropic client" in result.stderr
    assert "survived" not in result.stdout


def test_child_without_the_guard_inherits_a_dead_anthropic_url():
    """Second layer: a child script that forgets ``install_in_child``."""
    script = "import anthropic; print(anthropic.AsyncAnthropic(api_key='test-key').base_url)"
    result = subprocess.run(
        [sys.executable, "-I", "-c", script], capture_output=True, text=True, timeout=60
    )
    assert result.stdout.strip().rstrip("/") == network_guard.DEAD_URL


# Runs pytest with ``import sounddevice`` failing, as on a machine where
# PortAudio cannot load.
_NO_PORTAUDIO = """
import sys
sys.path.insert(0, {root!r})

class PortAudioError(Exception):
    pass

class _Broken:
    def find_spec(self, name, path=None, target=None):
        if name == "sounddevice":
            print("sounddevice import blocked")
            raise {error}("PortAudio cannot load")

sys.meta_path.insert(0, _Broken())
import pytest
sys.exit(pytest.main(["-q", "-s", "-p", "no:cacheprovider", *{args!r}]))
"""


@pytest.mark.parametrize("error", ["OSError", "PortAudioError"])
def test_non_audio_tests_run_when_portaudio_cannot_load(error):
    script = _NO_PORTAUDIO.format(
        root=str(_REPO_ROOT),
        error=error,
        args=["tests/test_context.py", "-k", "empty_buffer_works"],
    )
    result = subprocess.run(
        [sys.executable, "-I", "-c", script],
        cwd=_REPO_ROOT,
        capture_output=True,
        text=True,
        timeout=60,
    )
    assert "sounddevice import blocked" in result.stdout, "the simulation did not take effect"
    assert result.returncode == 0, result.stdout + result.stderr
    assert "1 passed" in result.stdout
