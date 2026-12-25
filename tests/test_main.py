"""Tests for the ``python -m agent`` entry point (#137)."""

from __future__ import annotations

import json
import os
import subprocess
import sys
import textwrap
from pathlib import Path

import pytest

from tests.network_guard import DEAD_URL

_REPO_ROOT = Path(__file__).resolve().parents[1]

# Turn 1 completes. SIGINT stops turn 2 mid-reply. A second SIGINT
# arrives once the loop is idle again. No sleeps: each step waits on the
# per-turn PTT drain, the last thing a turn does before the idle wait.
_CHILD = textwrap.dedent(
    """
    import asyncio
    import runpy
    import signal
    import sys
    from pathlib import Path

    repo_root, data_dir = sys.argv[1], Path(sys.argv[2])
    sys.path.insert(0, repo_root)

    # A missed mock must kill this child, not reach the network.
    from tests.network_guard import install_in_child

    install_in_child()

    import agent.audio
    import agent.context
    import agent.loop
    import agent.memory
    import agent.paths
    import agent.ptt
    import agent.session
    import agent.stt
    import agent.tts

    # Each module holds its own binding of get_data_dir.
    for module in (agent.paths, agent.memory, agent.session):
        module.get_data_dir = lambda: data_dir

    async def _noop(*_args, **_kwargs):
        return None

    async def _drain(chunks, *_args, **_kwargs):
        async for _ in chunks:
            pass

    async def _no_chunks(*_args, **_kwargs):
        return
        yield

    async def _never(*_args, **_kwargs):
        await asyncio.Event().wait()

    def _sigint():
        asyncio.get_running_loop().call_soon(signal.raise_signal, signal.SIGINT)

    turn_ended = asyncio.Event()
    real_drain = agent.loop._drain_ptt_queue

    def _drain_ptt_queue(*args, **kwargs):
        result = real_drain(*args, **kwargs)
        turn_ended.set()
        return result

    async def _events():
        for _ in range(2):
            yield agent.ptt.PTTEvent.PRESSED
            yield agent.ptt.PTTEvent.RELEASED
            await turn_ended.wait()
            turn_ended.clear()
        _sigint()
        await _never()

    transcripts = iter(["first question", "second question"])

    async def _transcribe(_chunks, _release):
        return next(transcripts)

    replies = 0

    async def _sentences(*_args, **_kwargs):
        global replies
        replies += 1
        if replies == 2:
            _sigint()
            await _never()
        yield "First answer."

    async def _synthesize(text_chunks):
        async for _ in text_chunks:
            yield b"ab"

    real_aclose = agent.loop.ToolRegistry.aclose

    async def _aclose(self):
        await real_aclose(self)
        print("<registry closed>")

    agent.memory.classify_turn_for_memory = _noop
    agent.loop.warm_encoder = _noop
    # Skip tiktoken: a cold cache would download the vocab.
    agent.context._encoder_available = False
    agent.loop._drain_ptt_queue = _drain_ptt_queue
    agent.loop.stream_sentences = _sentences
    agent.loop.ToolRegistry.aclose = _aclose
    agent.audio.probe_input_device = lambda *a, **kw: None
    agent.audio.probe_output_device = lambda *a, **kw: None
    agent.audio.capture = _no_chunks
    agent.audio.playback = _drain
    agent.ptt.events = _events
    agent.stt.transcribe = _transcribe
    agent.stt.detect_barge_in = _never
    agent.tts.synthesize = _synthesize

    sys.argv = ["agent"]
    runpy.run_module("agent", run_name="__main__")
    """
)


def test_second_ctrl_c_exits_130_without_traceback(tmp_path):
    """The real ``__main__`` exits cleanly, with all shutdown work done.

    The child raises SIGINT on itself. That runs Python's real handler on
    Windows and Linux alike, whereas ``CTRL_C_EVENT`` goes to the whole
    console group and could interrupt pytest.
    """
    env = {
        **os.environ,
        "ANTHROPIC_BASE_URL": DEAD_URL,
        "ANTHROPIC_API_KEY": "test-key",
        "DEEPGRAM_API_KEY": "test-key",
        "ELEVENLABS_API_KEY": "test-key",
    }
    # subprocess.run kills the child if the timeout expires. Nearly all of
    # the child's time is SDK imports, which are slow on a cold machine.
    result = subprocess.run(
        [sys.executable, "-I", "-c", _CHILD, str(_REPO_ROOT), str(tmp_path)],
        capture_output=True,
        encoding="utf-8",
        env=env,
        timeout=60,
        check=False,
    )
    detail = f"stdout={result.stdout!r} stderr={result.stderr!r}"

    assert "Traceback" not in result.stderr, detail
    assert "KeyboardInterrupt" not in result.stderr, detail
    assert result.returncode == 130, detail

    markers = ("[stopped]", "[goodbye]", "<registry closed>")
    assert [line for line in result.stdout.splitlines() if line in markers] == list(markers), detail

    # Turn 1 was saved; the stopped turn 2 was dropped.
    session = json.loads((tmp_path / "session.json").read_text(encoding="utf-8"))
    assert [t["content"] for t in session["turns"]] == ["first question", "First answer."]


@pytest.mark.parametrize("code", [0, 1, 2])
def test_main_returns_run_exit_code(monkeypatch, code):
    """Without an interrupt, ``run()``'s exit code passes through."""
    import agent.__main__ as agent_main

    async def _run():
        return code

    monkeypatch.setattr(agent_main, "run", _run)
    assert agent_main.main() == code
