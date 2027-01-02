"""Shared pytest fixtures for the FRIDAY test suite."""

# ---------------------------------------------------------------------------
# Pin pynput's keyboard AND mouse backends to the dummy no-op implementation
# BEFORE any test module imports pynput. Headless CI runners (Ubuntu without
# DISPLAY) can't init the xorg backend, and pynput/__init__.py:42-43 does an
# unconditional `from . import keyboard` + `from . import mouse`, so BOTH env
# vars must be set or the mouse submodule still explodes at collection time.
# `setdefault` so a real backend on a developer machine wins.
# See CodeRabbit finding on PR #59.
# ---------------------------------------------------------------------------
import os
import sys

os.environ.setdefault("PYNPUT_BACKEND_KEYBOARD", "dummy")
os.environ.setdefault("PYNPUT_BACKEND_MOUSE", "dummy")

from unittest.mock import AsyncMock, MagicMock  # noqa: E402

import pytest  # noqa: E402


def pytest_configure(config):
    config.addinivalue_line(
        "markers",
        "allow_network: let this test build real provider clients (see tests/network_guard.py)",
    )


def _point_data_dir_at(patch, base):
    """Make ``get_data_dir()`` resolve under ``base`` on this platform.

    It reads the environment on every call, so this covers every module
    that imported it, and subprocesses inherit it.
    """
    patch.setenv("APPDATA", str(base))
    patch.setenv("XDG_DATA_HOME", str(base))
    if sys.platform == "darwin":  # no variable of its own there
        patch.setenv("HOME", str(base))


@pytest.fixture(scope="session", autouse=True)
def data_dir_sentinel(tmp_path_factory):
    """Outside a test's own data dir, resolving one raises (#149).

    ``run()`` saves the session on exit, so a test that reached the real
    data dir would overwrite the user's conversation. The base is a
    regular file, so ``get_data_dir()`` raises ``NotADirectoryError``.
    Applies to module- and session-scoped fixtures, which are set up
    before ``_isolated_data_dir``.
    """
    sentinel = tmp_path_factory.mktemp("no-data-dir") / "sentinel"
    sentinel.write_text("tests must not use the real data dir", encoding="utf-8")
    with pytest.MonkeyPatch.context() as patch:
        _point_data_dir_at(patch, sentinel)
        yield sentinel


@pytest.fixture(autouse=True)
def _isolated_data_dir(monkeypatch, tmp_path):
    """Give every test its own data dir under ``tmp_path`` (#149)."""
    _point_data_dir_at(monkeypatch, tmp_path / "data-home")


@pytest.fixture(autouse=True)
def network_attempts(request, monkeypatch):
    """Block real provider clients; fail the test if one was attempted.

    Raising at the call is not enough on its own: the loops and the
    memory classifier catch ``Exception``, so a missed mock could be
    swallowed and the test still pass. Attempts are therefore recorded
    and re-checked at teardown.

    Yields the list of attempts so the guard's own tests can inspect
    and clear it. Opt out with ``@pytest.mark.allow_network``.
    """
    from tests import network_guard

    # The feed URL is a secret. Empty rather than unset: load_dotenv never
    # replaces a variable that exists, so a developer's .env can't fill it.
    monkeypatch.setenv("CANVAS_CALENDAR_FEED_URL", "")
    # Likewise, or every ``run()`` test would load yfinance.
    monkeypatch.setenv("FRIDAY_STOCKS_ENABLED", "")
    # Off, or a developer's .env would start the heartbeat in ``run()`` tests.
    monkeypatch.setenv("FRIDAY_HEARTBEAT_ENABLED", "")
    # The key is a secret and the locations are real addresses.
    for name in (
        "GEOAPIFY_API_KEY",
        "FRIDAY_HOME_LOCATION",
        "FRIDAY_WORK_LOCATION",
        "FRIDAY_CAMPUS_LOCATION",
        "FRIDAY_CAMPUS_VAN",
        "FRIDAY_COMMUTE_MODE",
        "FRIDAY_EBIKE_SPEED_FACTOR",
    ):
        monkeypatch.setenv(name, "")

    # A cached client skips the constructor the guard replaces. Reset
    # before the opt-out check: monkeypatch then also undoes whatever an
    # allow_network test caches. (Anthropic: _reset_claude_client_cache.)
    for module, _attr, _provider in network_guard.voice_seams():
        monkeypatch.setattr(module, "_client", None)

    attempts: list[str] = []
    if request.node.get_closest_marker("allow_network"):
        yield attempts
        return

    def _block(provider):
        attempts.append(provider)
        raise network_guard.UnmockedNetworkError(provider)

    for target, attr, provider in network_guard.targets():
        monkeypatch.setattr(target, attr, network_guard.blocker(provider, _block))
    # Inherited by subprocesses, so a child that forgets
    # ``install_in_child`` still cannot reach Anthropic.
    monkeypatch.setenv("ANTHROPIC_BASE_URL", network_guard.DEAD_URL)
    yield attempts
    if attempts:
        pytest.fail(f"test tried to use a real provider client: {attempts}")


@pytest.fixture(autouse=True)
def _default_get_final_message_on_mk_stream_ctx(monkeypatch):
    """Install a default ``get_final_message`` on every ``_mk_stream_ctx`` output.

    Added in #121. ``agent.claude.stream_turn`` awaits
    ``stream.get_final_message()`` after draining ``stream.text_stream``
    to read the final message's ``stop_reason`` and (on tool rounds)
    its ``content`` list. The pre-#121 test helper in
    ``tests/test_claude.py`` built the inner stream mock with only
    ``.text_stream`` set, so a bare await on ``get_final_message``
    would fail on every existing streaming test.

    Rather than touching any ``def test_*`` function body in
    ``tests/test_claude.py`` (the parity proof for the seam PR is
    exactly that every existing body stays byte-identical), this
    fixture wraps ``test_claude._mk_stream_ctx`` with a transparent
    augmentor: after the real helper builds the ``AsyncMessageStreamManager``
    mock, we install an ``AsyncMock`` ``get_final_message`` on its inner
    stream that returns a stub with ``stop_reason="end_turn"`` and
    empty ``content``. New tests that need a different stop reason or
    non-empty content overwrite ``inner.get_final_message`` with their
    own ``AsyncMock``; the wrapper checks before installing so manual
    overrides win.

    Autouse so no test file needs to opt in.
    """
    try:
        import tests.test_claude as _test_claude_module
    except ImportError:
        return

    original_mk = _test_claude_module._mk_stream_ctx

    def _wrapped_mk_stream_ctx(text_source):
        ctx = original_mk(text_source)
        inner = ctx.__aenter__.return_value
        if not isinstance(getattr(inner, "get_final_message", None), AsyncMock):
            stub = MagicMock(name="ParsedMessage (default end_turn)")
            stub.content = []
            stub.stop_reason = "end_turn"
            inner.get_final_message = AsyncMock(return_value=stub)
        return ctx

    monkeypatch.setattr(_test_claude_module, "_mk_stream_ctx", _wrapped_mk_stream_ctx)


@pytest.fixture(autouse=True)
def _reset_claude_client_cache(monkeypatch):
    """Reset ``agent.claude._client`` before every test.

    ``AsyncAnthropic``'s underlying ``httpx2.AsyncClient`` binds to the
    asyncio event loop it's first used in. pytest-asyncio auto-mode
    (see ``pyproject.toml:29``) runs each ``async def test_*`` under a
    fresh ``asyncio.run()``; a cached instance from a prior test would
    be a landmine for cross-test flakiness.

    Autouse for defense-in-depth: every test starts with ``_client =
    None`` regardless of whether it touches ``agent.claude`` directly.
    """
    monkeypatch.setattr("agent.claude._client", None)


@pytest.fixture
def mock_claude_client(monkeypatch):
    """Patch ``agent.claude._get_client`` to return an ``AsyncAnthropic`` mock.

    Use as ``mock_claude_client`` in a test signature to interact with
    the mocked ``AsyncAnthropic`` client. Configure its
    ``.messages.stream(...)`` return value to drive
    ``agent.claude.stream_tokens`` under test.

    The returned mock is a top-level ``MagicMock``; the async surface
    is only at ``client.messages.stream(...)`` return value, which
    tests wire per-test as an async context manager whose
    ``__aenter__`` yields an object with an async-iterator
    ``text_stream``. This mirrors the fake-context-manager pattern in
    ``tests/test_tts.py``.
    """
    mock = MagicMock(name="AsyncAnthropic()")
    monkeypatch.setattr("agent.claude._get_client", lambda: mock)
    return mock
