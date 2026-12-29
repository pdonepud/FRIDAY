"""Tests for the conversation loop entry point (``agent.loop``).

Covers both branches dispatched from ``run()``:

* ``text_loop()`` — the Tier-2-preserved keyboard REPL (``--text`` flag).
* ``voice_loop()`` — the Tier-3 default push-to-talk pipeline composing
  ``agent.ptt`` → ``agent.audio`` → ``agent.stt`` → ``agent.claude`` →
  ``agent.tts`` → ``agent.audio.playback``.

The voice tests mock each seam at its module boundary (e.g.
``agent.ptt.events``, ``agent.stt.transcribe``, ``agent.claude.stream_sentences``,
``agent.tts.synthesize``, ``agent.audio.capture``, ``agent.audio.playback``)
so the tests stay unit-level: no real microphone, Deepgram socket, or
ElevenLabs stream is touched. The fatal / recoverable error triage
table in the plan §3 is encoded as individual tests below, grouped by
which seam raises.
"""

from __future__ import annotations

import asyncio
import contextlib
import signal
import sys
import threading
from unittest.mock import MagicMock

import pytest

from agent import audio, ptt, stt, tts
from agent.buffer import ConversationBuffer, Turn
from agent.claude import APIConnectionError, AuthenticationError, RateLimitError
from agent.events import TextDelta, ToolFinished, ToolStarted, TurnEnd
from agent.tools import ToolRegistry, ToolResult, ToolSpec

# --- #101 wiring neutralization --------------------------------------
#
# Every test in this module invokes agent.loop.run(), which (post-#101)
# calls _init_session_state() → load_session + register_shutdown_save
# against the REAL disk, and fires process_turn_for_memory() after each
# user turn (would hit the real memory.db + spawn a classifier task
# against the real Anthropic API). Autouse fixture replaces both with
# harmless stubs so tests stay unit-level and don't pollute the user's
# data directory / burn API tokens / leave behind atexit handlers.


@pytest.fixture(autouse=True)
def _neutralize_loop_wirings_101(monkeypatch):
    """Stub out #101's session + writer wirings so unit tests stay
    hermetic.

    - ``load_session`` → return a fresh empty buffer.
    - ``register_shutdown_save`` → no-op (no atexit side effect).
    - ``process_turn_for_memory`` → no-op that returns
      ``(None, done_task)`` so loop code that unpacks the tuple works
      unchanged.
    - Clear ``agent.memory._pending_tasks`` before each test so the
      drain in the outer finally sees an empty set (fast path).
    """
    monkeypatch.setattr(
        "agent.loop.load_session",
        lambda path: ConversationBuffer(),
    )
    monkeypatch.setattr(
        "agent.loop.register_shutdown_save",
        lambda buffer, path: None,
    )

    async def _noop_process_turn(db_path, user_turn, prior_assistant=None, *, task_registry=None):
        # Return an already-done Task so unpacking (id, task) works
        # whether or not the caller awaits the task.
        async def _done() -> None:
            pass

        task = asyncio.create_task(_done())
        await task
        return (None, task)

    monkeypatch.setattr("agent.loop.process_turn_for_memory", _noop_process_turn)

    async def _noop_init_memory_db() -> None:
        return None

    monkeypatch.setattr("agent.loop._init_memory_db", _noop_init_memory_db)

    async def _noop_warm_encoder(timeout: float = 15.0) -> None:
        return None

    monkeypatch.setattr("agent.loop.warm_encoder", _noop_warm_encoder)

    # #79: stub build_messages too so loop tests don't trigger real
    # context assembly (which calls search_memories against the user's
    # data dir). Return a minimal passthrough: (base_system,
    # buffer.as_messages() with leading non-user stripped — mirroring
    # the pre-#79 shape so the captured_messages assertions in the
    # existing voice tests still see the expected content).
    async def _passthrough_build_messages(current_turn, buffer, base_system, *, tool_schemas=()):
        msgs = buffer.as_messages()
        while msgs and msgs[0]["role"] != "user":
            msgs.pop(0)
        return (base_system, msgs)

    monkeypatch.setattr("agent.loop.build_messages", _passthrough_build_messages)

    # Empty the pending-tasks set so the drain fast-path returns
    # immediately. This isn't strictly needed when
    # ``_noop_process_turn`` already awaits its task — ``_pending_tasks``
    # stays untouched under that stub — but keep the clear as
    # defence-in-depth against tests that monkeypatch ``process_turn``
    # back to the real one.
    import agent.memory

    agent.memory._pending_tasks.clear()


@pytest.fixture(autouse=True)
def _token_fakes_drive_stream_turn(monkeypatch):
    """Let the pre-#122 stream fakes drive ``stream_turn``.

    #122 moved both loops to ``stream_turn``. This adapter turns each
    chunk from a test's ``agent.loop.stream_tokens`` (text) or
    ``agent.loop.stream_sentences`` (voice) fake into a ``TextDelta``, so
    the older tests keep their fakes and assertions, which is the
    empty-registry parity proof. ``agent.loop`` no longer has either
    name; they exist only as this adapter's hooks. New tests patch
    ``agent.loop.stream_turn`` directly (voice: ``_VoiceRig``).
    """
    import agent.loop as _loop

    def _unpatched(_messages, _system):
        raise AssertionError("test reached Claude without patching a stream fake")

    monkeypatch.setattr(_loop, "stream_tokens", _unpatched, raising=False)
    monkeypatch.setattr(_loop, "stream_sentences", _unpatched, raising=False)

    def _voice_fake():
        return _loop.stream_sentences is not _unpatched

    async def _as_events(chunks):
        async with contextlib.aclosing(chunks):
            async for chunk in chunks:
                yield TextDelta(chunk)
        yield TurnEnd("end_turn")

    def _adapter(messages, system, registry=None):
        # Calls the fake right away, as the loops used to.
        fake = _loop.stream_sentences if _voice_fake() else _loop.stream_tokens
        return _as_events(fake(messages, system))

    monkeypatch.setattr(_loop, "stream_turn", _adapter)

    # A stream_sentences fake already yields sentences. Splitting them
    # again would hold each one back until the next arrives.
    real_split = _loop._buffer_sentences

    async def _split_unless_faked(tokens):
        async for chunk in tokens if _voice_fake() else real_split(tokens):
            yield chunk

    monkeypatch.setattr(_loop, "_buffer_sentences", _split_unless_faked)


# --- Fake async-iterator helpers ----------------------------------------
#
# A single-shape helper that drives any ``async for`` target under test:
# the ``script`` is a list of ``("yield", value)`` or ``("raise", exc)``
# tuples; ``_scripted_async_gen`` plays them back in order and then
# exhausts (``StopAsyncIteration``).


async def _scripted_async_gen(script):
    """Yield / raise / wait per the script tuples, then exhaust.

    Supports a third action, ``("wait", asyncio.Event)``, so #108's
    per-turn drain-every-turn semantics can be tested deterministically:
    the generator pauses at the barrier until the test sets the event,
    letting turn N's PTT events only land in the queue after turn N-1
    has fully quiesced.
    """
    for action, payload in script:
        if action == "yield":
            yield payload
        elif action == "raise":
            raise payload
        elif action == "wait":
            await payload.wait()
        else:  # pragma: no cover — guard against test typos
            raise AssertionError(f"bad scripted action: {action!r}")


async def _collect(aiter) -> list:
    """Drain an async iterator into a list; handy for consuming test fakes."""
    out = []
    async for item in aiter:
        out.append(item)
    return out


class _TrackedAsyncGen:
    """Async-generator wrapper that counts ``aclose()`` invocations.

    Used by the #71 regression tests to verify ``voice_loop``'s inner
    finally calls ``aclose()`` on ``synth_iter`` and ``sentence_iter``
    on both the barge-in and clean-end paths.  Explicit delegation on
    ``asend`` / ``athrow`` matches the project style — a ``__getattr__``
    fallthrough would cover the full protocol in one line but any
    production caller invoking those methods on the wrapper would
    then hit ``AttributeError`` only on a typo, not on a missing
    passthrough.
    """

    def __init__(self, inner, close_tracker: list[bool]) -> None:
        self._inner = inner
        self._tracker = close_tracker

    def __aiter__(self):
        return self

    async def __anext__(self):
        return await self._inner.__anext__()

    async def aclose(self):
        self._tracker.append(True)
        await self._inner.aclose()

    async def asend(self, value):
        return await self._inner.asend(value)

    async def athrow(self, exc_type, exc=None, tb=None):
        return await self._inner.athrow(exc_type, exc, tb)


def _signal_after_drain_n(monkeypatch, n: int) -> asyncio.Event:
    """Return an ``asyncio.Event`` set exactly after the N-th
    ``_drain_ptt_queue`` call.

    #108 added an unconditional per-turn PTT queue drain that runs in
    the per-turn finally; its effect on tests that pre-populate the
    ptt_script with multiple turns' events is to consume turn N+1's
    queued events as "stale." Tests that need turn N+1's events to
    SURVIVE must pace them by waiting on this event before yielding
    them from the ptt_script. N=1 waits past turn 1's drain, N=2 past
    turn 2's, and so on.
    """
    import agent.loop as _loop

    event = asyncio.Event()
    call_count = {"n": 0}
    original = _loop._drain_ptt_queue

    def _wrapper(q, held):
        result = original(q, held)
        call_count["n"] += 1
        if call_count["n"] == n:
            event.set()
        return result

    monkeypatch.setattr(_loop, "_drain_ptt_queue", _wrapper)
    return event


async def _run_voice_until_done(timeout: float = 5.0) -> int:
    """Run ``agent.loop.run()`` with a fail-fast finisher (#108 CR R1).

    ``asyncio.wait_for(run(), ...)`` is unsafe for these tests:
    ``voice_loop``'s Phase-5 CancelledError handler calls
    ``current_task().uncancel()`` and treats one cancellation as a
    per-turn ``[stopped]`` interrupt, so a ``wait_for`` timeout can be
    swallowed and the loop keep running. ``asyncio.wait`` does NOT
    cancel the task on timeout — if the loop is wedged, this helper
    cancels it, bounded-awaits the teardown, then ``pytest.fail``s
    with a clear message so a hang surfaces as a FAILED test instead
    of a CI-wide stall.
    """
    from agent.loop import run

    task = asyncio.create_task(run())
    done, _pending = await asyncio.wait({task}, timeout=timeout)
    if task not in done:
        task.cancel()
        _teardown_done, _teardown_pending = await asyncio.wait({task}, timeout=0.5)
        pytest.fail(f"voice_loop did not finish within {timeout}s — hang")
    return task.result()


def _set_voice_argv(monkeypatch):
    """Pin ``sys.argv`` so argparse picks the voice branch."""
    monkeypatch.setattr("sys.argv", ["python -m agent"])


def _set_text_argv(monkeypatch):
    """Pin ``sys.argv`` so argparse picks the ``--text`` branch."""
    monkeypatch.setattr("sys.argv", ["python -m agent", "--text"])


def _set_all_keys(monkeypatch):
    """Set all three provider API keys so the voice startup check passes."""
    monkeypatch.setenv("ANTHROPIC_API_KEY", "test-anthropic")
    monkeypatch.setenv("DEEPGRAM_API_KEY", "test-deepgram")
    monkeypatch.setenv("ELEVENLABS_API_KEY", "test-elevenlabs")


# --- T1: import without side effects -----------------------------------


def test_loop_and_main_import_without_side_effects():
    """Importing ``agent.loop`` and ``agent.__main__`` does not launch the REPL."""
    import agent.__main__ as agent_main
    import agent.loop

    assert callable(agent.loop.run)
    assert callable(agent.loop.text_loop)
    assert callable(agent.loop.voice_loop)
    assert agent_main.run is agent.loop.run


# --- T2 / T3: _voice_missing_keys_message helper -----------------------


def test_voice_missing_keys_message_single_var():
    from agent.loop import _voice_missing_keys_message

    msg = _voice_missing_keys_message(["ANTHROPIC_API_KEY"])
    assert "ANTHROPIC_API_KEY isn't set; see .env.example." in msg
    # Single footer at the end, exactly once.
    assert msg.count("Copy .env.example to .env and add your keys.") == 1


def test_voice_missing_keys_message_multiple_vars():
    from agent.loop import _voice_missing_keys_message

    msg = _voice_missing_keys_message(
        ["ANTHROPIC_API_KEY", "DEEPGRAM_API_KEY", "ELEVENLABS_API_KEY"]
    )
    for var in ("ANTHROPIC_API_KEY", "DEEPGRAM_API_KEY", "ELEVENLABS_API_KEY"):
        assert f"{var} isn't set; see .env.example." in msg
    assert msg.count("Copy .env.example to .env and add your keys.") == 1


# --- T4 / T5: text-mode startup + clean exit ---------------------------


async def test_text_mode_exits_one_when_api_key_missing(monkeypatch, capsys):
    """``--text`` branch: missing ``ANTHROPIC_API_KEY`` → exit 1 + wording pinned."""
    _set_text_argv(monkeypatch)
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    monkeypatch.setattr("agent.loop.load_dotenv", lambda: None)

    from agent.loop import run

    assert await run() == 1
    captured = capsys.readouterr()
    assert "ANTHROPIC_API_KEY" in captured.out
    assert "see .env.example" in captured.out


async def test_text_mode_exits_zero_on_ctrl_c_at_prompt(monkeypatch, capsys):
    """``--text`` branch: Ctrl+C at the ``input()`` prompt → exit 0."""
    _set_text_argv(monkeypatch)
    monkeypatch.setenv("ANTHROPIC_API_KEY", "test-dummy")
    monkeypatch.setattr("agent.loop.load_dotenv", lambda: None)
    monkeypatch.setattr("builtins.input", MagicMock(side_effect=KeyboardInterrupt))

    from agent.loop import run

    assert await run() == 0
    out = capsys.readouterr().out
    assert "FRIDAY — text mode. Type to talk. Ctrl+C to exit." in out.splitlines()
    assert "goodbye" in out


# --- T6 / T7: voice-mode startup key gate ------------------------------


async def test_voice_mode_exits_one_when_single_key_missing(monkeypatch, capsys):
    """Voice branch: any missing key → exit 1 + the missing var is called out."""
    _set_voice_argv(monkeypatch)
    monkeypatch.setattr("agent.loop.load_dotenv", lambda: None)
    monkeypatch.setenv("ANTHROPIC_API_KEY", "test-anthropic")
    monkeypatch.delenv("DEEPGRAM_API_KEY", raising=False)
    monkeypatch.setenv("ELEVENLABS_API_KEY", "test-elevenlabs")

    from agent.loop import run

    assert await run() == 1
    captured = capsys.readouterr()
    assert "DEEPGRAM_API_KEY isn't set; see .env.example." in captured.out
    assert "Copy .env.example to .env and add your keys." in captured.out


async def test_voice_mode_exits_one_when_all_keys_missing(monkeypatch, capsys):
    """Voice branch: all keys missing → exit 1 + all three listed + one footer."""
    _set_voice_argv(monkeypatch)
    monkeypatch.setattr("agent.loop.load_dotenv", lambda: None)
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    monkeypatch.delenv("DEEPGRAM_API_KEY", raising=False)
    monkeypatch.delenv("ELEVENLABS_API_KEY", raising=False)

    from agent.loop import run

    assert await run() == 1
    out = capsys.readouterr().out
    for var in ("ANTHROPIC_API_KEY", "DEEPGRAM_API_KEY", "ELEVENLABS_API_KEY"):
        assert f"{var} isn't set; see .env.example." in out
    assert out.count("Copy .env.example to .env and add your keys.") == 1


# --- Voice-loop helpers for mocking the pipeline seams -----------------


def _install_voice_pipeline_mocks(
    monkeypatch,
    *,
    ptt_script,
    stt_result=None,
    stt_results=None,
    sentences=("ok.",),
    synth_result=(b"a",),
    barge_in=None,
):
    """Install default fakes for ``agent.ptt.events``, ``agent.audio.capture``,
    ``agent.stt.transcribe``, ``agent.claude.stream_sentences``,
    ``agent.tts.synthesize``, ``agent.audio.playback``, and (#55 D5)
    no-op the startup audio probes so headless CI doesn't hit real
    PortAudio.

    Exactly one of ``stt_result`` (single value or exception, replayed on
    every turn) or ``stt_results`` (list indexed by call count, letting a
    test inject a different outcome per turn) must be set. The list form
    is what the F2 regression and F3 recoverable-multi-turn tests use to
    observe behavior across more than one turn.

    Returns the list of ``messages`` captured by the ``stream_sentences``
    stub so individual tests can assert on message-history state.
    """
    if (stt_result is None) == (stt_results is None):
        raise AssertionError("exactly one of stt_result / stt_results must be set")

    monkeypatch.setattr("agent.ptt.events", lambda: _scripted_async_gen(ptt_script))
    monkeypatch.setattr("agent.audio.capture", lambda *a, **kw: _scripted_async_gen([]))
    # #55 D5: default to probes-pass so the voice branch is reached.
    # Individual tests that exercise the fallback-to-text path
    # override these afterwards.
    monkeypatch.setattr("agent.audio.probe_input_device", lambda *a, **kw: None)
    monkeypatch.setattr("agent.audio.probe_output_device", lambda *a, **kw: None)

    stt_call_count = {"n": 0}

    async def _fake_transcribe(_chunks, _release):
        if stt_results is not None:
            idx = stt_call_count["n"]
            stt_call_count["n"] += 1
            result = stt_results[idx]
        else:
            result = stt_result
        if isinstance(result, BaseException):
            raise result
        return result

    monkeypatch.setattr("agent.stt.transcribe", _fake_transcribe)

    captured_messages: list = []

    def _fake_stream_sentences(messages, _system):
        captured_messages.append([dict(m) for m in messages])
        if isinstance(sentences, BaseException):

            async def _raiser():
                raise sentences
                yield  # pragma: no cover — keeps this an async generator

            return _raiser()
        return _scripted_async_gen([("yield", s) for s in sentences])

    monkeypatch.setattr("agent.loop.stream_sentences", _fake_stream_sentences)

    def _fake_synthesize(text_chunks):
        if isinstance(synth_result, BaseException):

            async def _raiser():
                # Drain the upstream so the collector sees the text.
                async for _ in text_chunks:
                    pass
                raise synth_result
                yield  # pragma: no cover

            return _raiser()

        async def _passthrough():
            async for _ in text_chunks:
                pass
            for b in synth_result:
                yield b

        return _passthrough()

    monkeypatch.setattr("agent.tts.synthesize", _fake_synthesize)

    async def _fake_playback(chunks, *_a, **_kw):
        async for _ in chunks:
            pass

    monkeypatch.setattr("agent.audio.playback", _fake_playback)

    # #72 commit 4: stub detect_barge_in so tests don't attempt a real
    # Flux connection. Default behaviour: wait on the shared event
    # forever (caller cancels on teardown — matches production shape).
    # Tests can override via ``barge_in`` which runs on top of the
    # default (e.g. firing the event after a short delay).
    async def _fake_detect_barge_in(mic_chunks, barge_in_event, **_kw):
        # Drain the mic iter so audio.capture()'s generator sees the
        # same lifecycle as production. Running concurrently with the
        # waiting-on-event task is what the real detect_barge_in does.
        async def _drain() -> None:
            async for _ in mic_chunks:
                pass

        drain_task = asyncio.create_task(_drain(), name="fake-detect-mic-drain")
        if barge_in is not None:
            await barge_in(barge_in_event)
        try:
            await asyncio.Event().wait()  # block until cancelled
        finally:
            if not drain_task.done():
                drain_task.cancel()
            with contextlib.suppress(asyncio.CancelledError, Exception):
                await drain_task

    monkeypatch.setattr("agent.stt.detect_barge_in", _fake_detect_barge_in)

    return captured_messages


# --- T8: SIGINT / CancelledError at Phase 1 idle wait ------------------


async def test_voice_mode_cancelled_at_idle_exits_zero(monkeypatch, capsys):
    """CancelledError during Phase 1 idle wait → exit 0 + goodbye.

    On Python 3.11+, ``asyncio.run()`` delivers SIGINT by cancelling the
    main task, so the Phase 1 ``await ptt_queue.get()`` sees
    ``asyncio.CancelledError``, not ``KeyboardInterrupt``. The handler
    catches both together, so this one test (which injects CancelledError
    directly at the queue-get call site, mirroring the production
    propagation path) covers both signals.

    We stub the pump to a no-op and swap in a queue whose first ``get()``
    raises CancelledError, so the error arrives at the Phase 1 await
    rather than inside the pump (where it would be treated as a fatal
    source exhaustion and return 2 instead of 0).
    """
    _set_voice_argv(monkeypatch)
    _set_all_keys(monkeypatch)
    monkeypatch.setattr("agent.loop.load_dotenv", lambda: None)
    _install_voice_pipeline_mocks(
        monkeypatch,
        ptt_script=[],  # pump exhausts cleanly without emitting
        stt_result="never-reached",
    )

    class _CancellingQueue(asyncio.Queue):
        async def get(self):  # type: ignore[override]
            raise asyncio.CancelledError

    monkeypatch.setattr("agent.loop.asyncio.Queue", _CancellingQueue)

    from agent.loop import run

    assert await run() == 0
    out = capsys.readouterr().out
    assert "voice mode" in out  # banner
    assert "goodbye" in out


# --- T9 / T10: PTT death at idle --------------------------------------


async def test_voice_mode_ptt_exhausts_at_idle_exits_two(monkeypatch, capsys):
    """PTT iterator ends with no PRESSED → exit 2 + ``[ptt]`` message."""
    _set_voice_argv(monkeypatch)
    _set_all_keys(monkeypatch)
    monkeypatch.setattr("agent.loop.load_dotenv", lambda: None)
    _install_voice_pipeline_mocks(
        monkeypatch,
        ptt_script=[],  # exhausts immediately
        stt_result="never-reached",
    )

    from agent.loop import run

    assert await run() == 2
    assert "[ptt]" in capsys.readouterr().out


async def test_voice_mode_ptt_raises_at_idle_exits_two(monkeypatch, capsys):
    """PTT iterator raises before any PRESSED → exit 2 + ``[ptt]`` message."""
    _set_voice_argv(monkeypatch)
    _set_all_keys(monkeypatch)
    monkeypatch.setattr("agent.loop.load_dotenv", lambda: None)
    _install_voice_pipeline_mocks(
        monkeypatch,
        ptt_script=[("raise", RuntimeError("hid went away"))],
        stt_result="never-reached",
    )

    from agent.loop import run

    assert await run() == 2
    out = capsys.readouterr().out
    assert "[ptt]" in out
    assert "RuntimeError" in out
    assert "hid went away" in out


# --- T11: happy-path single turn ---------------------------------------


async def test_voice_mode_single_happy_turn_then_exhaust(monkeypatch, capsys):
    """PRESSED → transcript "hi" → sentences → playback → PTT exhausts → exit 2.

    The exit code is 2 because PTT death is terminal (A2), but the turn
    before that must complete cleanly: both user+assistant entries land
    in the message history that ``stream_sentences`` sees.
    """
    _set_voice_argv(monkeypatch)
    _set_all_keys(monkeypatch)
    monkeypatch.setattr("agent.loop.load_dotenv", lambda: None)
    captured_messages = _install_voice_pipeline_mocks(
        monkeypatch,
        ptt_script=[
            ("yield", ptt.PTTEvent.PRESSED),
            ("yield", ptt.PTTEvent.RELEASED),
        ],
        stt_result="hi",
        sentences=("Hello.", " How can I help?"),
    )

    from agent.loop import run

    assert await run() == 2
    # One stream_sentences call captured; messages at that moment should
    # be just the user turn ("hi") — assistant turn is appended AFTER
    # playback completes.
    assert len(captured_messages) == 1
    assert captured_messages[0] == [{"role": "user", "content": "hi"}]


# --- T12: empty transcript short-circuit -------------------------------


async def test_voice_mode_empty_transcript_skips_claude(monkeypatch, capsys):
    """Empty transcript → ``[no speech]`` + no Claude call, no messages."""
    _set_voice_argv(monkeypatch)
    _set_all_keys(monkeypatch)
    monkeypatch.setattr("agent.loop.load_dotenv", lambda: None)
    captured_messages = _install_voice_pipeline_mocks(
        monkeypatch,
        ptt_script=[
            ("yield", ptt.PTTEvent.PRESSED),
            ("yield", ptt.PTTEvent.RELEASED),
        ],
        stt_result="",  # FORCE_END_TURN_NO_ACTIVE_TURN signal
    )

    from agent.loop import run

    assert await run() == 2  # PTT exhausts after the no-speech turn
    assert "[no speech]" in capsys.readouterr().out
    # stream_sentences never invoked.
    assert captured_messages == []


# --- T13 / T14 / T15: STT error triage ---------------------------------


@pytest.mark.parametrize(
    "exc_factory",
    [
        pytest.param(lambda: stt.STTAuthError("401 bad key"), id="STTAuthError"),
        pytest.param(
            lambda: stt.STTForceEndTurnUnsupported("no msg type"),
            id="STTForceEndTurnUnsupported",
        ),
    ],
)
async def test_voice_mode_stt_fatal_auth_exits_two(monkeypatch, capsys, exc_factory):
    """STT auth-class errors are terminal → exit 2 + ``[auth]`` message."""
    _set_voice_argv(monkeypatch)
    _set_all_keys(monkeypatch)
    monkeypatch.setattr("agent.loop.load_dotenv", lambda: None)
    captured_messages = _install_voice_pipeline_mocks(
        monkeypatch,
        ptt_script=[
            ("yield", ptt.PTTEvent.PRESSED),
            ("yield", ptt.PTTEvent.RELEASED),
        ],
        stt_result=exc_factory(),
    )

    from agent.loop import run

    assert await run() == 2
    out = capsys.readouterr().out
    assert "[auth]" in out
    # The scripted PTT stream ends with exit 2 as well; it wasn't that.
    assert "[ptt]" not in out
    # Claude never reached, no messages captured.
    assert captured_messages == []


@pytest.mark.parametrize(
    "exc_factory,expected_tag",
    [
        pytest.param(lambda: stt.STTTimeout("eot timeout"), "[stt timeout]", id="STTTimeout"),
        pytest.param(lambda: stt.STTFatal("socket died"), "[stt]", id="STTFatal"),
        pytest.param(lambda: stt.STTError("misc"), "[stt]", id="STTError"),
    ],
)
async def test_voice_mode_stt_recoverable_continues(monkeypatch, capsys, exc_factory, expected_tag):
    """STT recoverable errors print the tag and keep going (PTT then exhausts → 2)."""
    _set_voice_argv(monkeypatch)
    _set_all_keys(monkeypatch)
    monkeypatch.setattr("agent.loop.load_dotenv", lambda: None)
    captured_messages = _install_voice_pipeline_mocks(
        monkeypatch,
        ptt_script=[
            ("yield", ptt.PTTEvent.PRESSED),
            ("yield", ptt.PTTEvent.RELEASED),
        ],
        stt_result=exc_factory(),
    )

    from agent.loop import run

    assert await run() == 2  # idle wait sees exhaustion after the recoverable error
    assert expected_tag in capsys.readouterr().out
    assert captured_messages == []


# --- T16+: Phase 5 error triage (Claude + TTS + generic) ---------------
#
# Split per CodeRabbit F3 into two tests so the pop-vs-no-pop behavioral
# distinction between fatal and recoverable rows is actually observed:
#
# * Fatal rows (single turn, exit 2 immediately): assert captured_messages
#   length == 1 and content shows the (unpopped) user turn.
# * Recoverable rows (two turns): assert captured_messages length == 2 and
#   turn 2's view shows ONLY the second user message — proving turn 1's
#   message was popped from history after the recoverable error.


@pytest.mark.parametrize(
    "source,exc_factory,expected_tag",
    [
        pytest.param(
            "claude",
            lambda: AuthenticationError("401", response=MagicMock(), body=None),
            "[auth]",
            id="claude-auth-fatal",
        ),
        pytest.param(
            "tts",
            lambda: tts.TTSAuthError("401 elevenlabs"),
            "[auth]",
            id="tts-auth-fatal",
        ),
    ],
)
async def test_voice_mode_phase5_fatal_exits_two_without_pop(
    monkeypatch, capsys, source, exc_factory, expected_tag
):
    """Fatal Phase-5 rows exit 2 immediately and do NOT pop the user turn (A1)."""
    _set_voice_argv(monkeypatch)
    _set_all_keys(monkeypatch)
    monkeypatch.setattr("agent.loop.load_dotenv", lambda: None)

    exc = exc_factory()
    sentences_arg = exc if source == "claude" else ("Reply.",)
    synth_arg = exc if source == "tts" else (b"\x00",)

    captured_messages = _install_voice_pipeline_mocks(
        monkeypatch,
        ptt_script=[
            ("yield", ptt.PTTEvent.PRESSED),
            ("yield", ptt.PTTEvent.RELEASED),
        ],
        stt_result="hi",
        sentences=sentences_arg,
        synth_result=synth_arg,
    )

    from agent.loop import run

    assert await run() == 2
    out = capsys.readouterr().out
    assert expected_tag in out
    # Exactly one stream_sentences call; the user turn stayed on history
    # (fatal rows do not pop) and PTT death never got a chance to add
    # a second iteration — exit 2 is immediate from the fatal branch,
    # not from Phase 1's "PTT ended" detector.
    assert len(captured_messages) == 1
    assert captured_messages[0] == [{"role": "user", "content": "hi"}]


@pytest.mark.parametrize(
    "source,exc_factory,expected_tag",
    [
        pytest.param(
            "claude",
            lambda: RateLimitError("429", response=MagicMock(), body=None),
            "[rate]",
            id="claude-rate-recoverable",
        ),
        pytest.param(
            "claude",
            lambda: APIConnectionError(request=MagicMock()),
            "[net]",
            id="claude-net-recoverable",
        ),
        pytest.param(
            "tts",
            lambda: tts.TTSError("socket dropped"),
            "[tts]",
            id="tts-generic-recoverable",
        ),
        pytest.param(
            "tts",
            lambda: RuntimeError("surprise"),
            "[err]",
            id="unknown-exception-safety-net",
        ),
    ],
)
async def test_voice_mode_phase5_recoverable_pops_and_continues(
    monkeypatch, capsys, source, exc_factory, expected_tag
):
    """Recoverable Phase-5 rows pop the user turn and keep going.

    Two-turn script: turn 1 fails with the parametrized error (user turn
    expected to be popped); turn 2 completes cleanly. The behavioral
    assertion is that turn 2's ``stream_sentences`` view contains ONLY
    turn 2's user message — a leaked turn-1 entry would prove the pop
    didn't happen.
    """
    _set_voice_argv(monkeypatch)
    _set_all_keys(monkeypatch)
    monkeypatch.setattr("agent.loop.load_dotenv", lambda: None)

    # Turn 1 injects the error via the chosen seam; turn 2 streams a clean
    # reply. We pin ``sentences`` and ``synth_result`` to the *first*
    # turn's shape; the fakes are stateless w.r.t. call count so turn 2
    # re-uses the same stub behavior — for a recoverable row that means
    # Claude's turn 2 either yields the pinned sentence (TTS-side error)
    # or re-raises (Claude-side error). The latter would prevent us from
    # observing turn 2, so for Claude-side errors we flip ``sentences`` to
    # a plain string on second call via a small per-call wrapper.
    exc = exc_factory()
    sentences_calls = {"n": 0}
    synth_calls = {"n": 0}
    pinned_sentence = ("Reply.",)

    def _flaky_stream_sentences(messages, _system):
        captured_messages.append([dict(m) for m in messages])
        n = sentences_calls["n"]
        sentences_calls["n"] += 1
        if source == "claude" and n == 0:

            async def _raiser():
                raise exc
                yield  # pragma: no cover

            return _raiser()
        return _scripted_async_gen([("yield", s) for s in pinned_sentence])

    def _flaky_synthesize(text_chunks):
        n = synth_calls["n"]
        synth_calls["n"] += 1
        if source == "tts" and n == 0:

            async def _raiser():
                async for _ in text_chunks:
                    pass
                raise exc
                yield  # pragma: no cover

            return _raiser()

        async def _passthrough():
            async for _ in text_chunks:
                pass
            yield b"\x00"

        return _passthrough()

    # #108 pacing: turn 2 events must land AFTER turn 1's per-turn
    # drain runs, else the C1 drain consumes them as stale.
    turn1_drain_done = _signal_after_drain_n(monkeypatch, 1)
    captured_messages = _install_voice_pipeline_mocks(
        monkeypatch,
        ptt_script=[
            ("yield", ptt.PTTEvent.PRESSED),
            ("yield", ptt.PTTEvent.RELEASED),
            ("wait", turn1_drain_done),
            ("yield", ptt.PTTEvent.PRESSED),
            ("yield", ptt.PTTEvent.RELEASED),
        ],
        stt_results=["hi", "second"],
    )
    # Override the two seams the triage test cares about with per-call
    # fakes closed over the captured_messages list the installer returned.
    monkeypatch.setattr("agent.loop.stream_sentences", _flaky_stream_sentences)
    monkeypatch.setattr("agent.tts.synthesize", _flaky_synthesize)

    from agent.loop import run

    assert await run() == 2  # PTT exhausts after turn 2
    out = capsys.readouterr().out
    assert expected_tag in out
    # Two Claude calls: turn 1 saw [{user:hi}] (pre-pop), turn 2 saw
    # [{user:second}] — turn-1's "hi" was popped before turn 2.
    assert len(captured_messages) == 2
    assert captured_messages[0] == [{"role": "user", "content": "hi"}]
    assert captured_messages[1] == [{"role": "user", "content": "second"}]


# --- F2 regression: shared PTT source survives mid-turn watcher cancel --


async def test_voice_mode_recovers_from_stt_error_before_release(monkeypatch, capsys):
    """Recoverable STT error mid-turn must not brick the next turn.

    Pre-F2, cancelling the per-turn ``_watch_release`` task while it was
    suspended inside the shared ``ptt.events()`` generator ran the
    generator's ``finally`` (stopping the pynput Listener). The next
    Phase 1 iteration then saw ``StopAsyncIteration`` immediately and
    returned 2 — the first recoverable STT hiccup silently bricked voice
    mode. The pump pattern (``_ptt_pump`` → ``asyncio.Queue`` → consumers)
    isolates the generator so cancellation only cancels the consumer's
    ``queue.get()``, keeping the source alive for turn 2.

    Script: turn 1 PRESSED → STTError (recoverable) → turn 2 PRESSED →
    RELEASED → stt returns "second". Assertion: turn 2 reaches
    ``stream_sentences`` with ``[{role:user, content:second}]``, proving
    the pump survived turn 1's mid-turn watcher cancellation.
    """
    _set_voice_argv(monkeypatch)
    _set_all_keys(monkeypatch)
    monkeypatch.setattr("agent.loop.load_dotenv", lambda: None)
    # #108 pacing: turn 2 events must land AFTER turn 1's per-turn
    # drain runs. Turn 1 errors out before Phase 5 (STT fails), so the
    # drain still fires in the per-turn finally.
    turn1_drain_done = _signal_after_drain_n(monkeypatch, 1)
    captured_messages = _install_voice_pipeline_mocks(
        monkeypatch,
        ptt_script=[
            ("yield", ptt.PTTEvent.PRESSED),
            ("wait", turn1_drain_done),
            ("yield", ptt.PTTEvent.PRESSED),
            ("yield", ptt.PTTEvent.RELEASED),
        ],
        stt_results=[stt.STTError("boom"), "second"],
    )

    from agent.loop import run

    assert await run() == 2  # PTT exhausts after turn 2
    out = capsys.readouterr().out
    assert "[stt]" in out  # turn 1's recoverable error surfaced
    # Turn 2 made it to Claude — turn-1's STT error did not close the
    # shared PTT source. If F2 regresses, captured_messages is empty
    # (Phase 1 after the error sees ``None`` from the dead pump and
    # returns 2 before turn 2 can run).
    assert len(captured_messages) == 1
    assert captured_messages[0] == [{"role": "user", "content": "second"}]


# --- Bundle 7+ (#55): new error paths -----------------------------------


async def test_voice_mode_phase5_cancellederror_uncancels_and_continues(monkeypatch, capsys):
    """#55 D3: mid-stream Ctrl+C → task.uncancel() → [stopped] + continue.

    Two-turn script. Turn 1 injects asyncio.CancelledError into
    audio.playback; voice_loop should catch, uncancel (count 0 →
    swallow), print [stopped], pop the pending user turn, and keep
    going. Turn 2 completes cleanly. stream_sentences sees the second
    turn's user message only — proving pop happened before continue.
    """
    _set_voice_argv(monkeypatch)
    _set_all_keys(monkeypatch)
    monkeypatch.setattr("agent.loop.load_dotenv", lambda: None)

    play_calls = {"n": 0}

    async def _flaky_playback(chunks, *_a, **_kw):
        async for _ in chunks:
            pass
        n = play_calls["n"]
        play_calls["n"] += 1
        if n == 0:
            raise asyncio.CancelledError
        return

    # #108 pacing: pace turn 2 events behind turn 1's per-turn drain.
    turn1_drain_done = _signal_after_drain_n(monkeypatch, 1)
    captured_messages = _install_voice_pipeline_mocks(
        monkeypatch,
        ptt_script=[
            ("yield", ptt.PTTEvent.PRESSED),
            ("yield", ptt.PTTEvent.RELEASED),
            ("wait", turn1_drain_done),
            ("yield", ptt.PTTEvent.PRESSED),
            ("yield", ptt.PTTEvent.RELEASED),
        ],
        stt_results=["hi", "second"],
    )
    monkeypatch.setattr("agent.audio.playback", _flaky_playback)

    from agent.loop import run

    assert await run() == 2  # PTT exhausts after turn 2
    out = capsys.readouterr().out
    assert "[stopped]" in out
    assert len(captured_messages) == 2
    assert captured_messages[0] == [{"role": "user", "content": "hi"}]
    assert captured_messages[1] == [{"role": "user", "content": "second"}]


async def test_voice_mode_phase5_cancellederror_external_reraises(monkeypatch, capsys):
    """#55 D3 / #72 commit 4: external cancellation of the voice_loop
    task (uncancel() > 0) must re-raise.

    Mechanism change in #72 commit 4: pre-restructure, Phase 5 ran
    ``audio.playback`` as an inline await, so ``task.cancel()`` inside
    the playback body cancelled the voice_loop task itself. Post-
    restructure, playback runs under its own ``asyncio.Task`` as a
    sibling to the barge-in detector, so inner ``task.cancel()`` only
    cancels the playback task — exactly the "per-turn interrupt" path
    the production code handles via uncancel() returning 0.

    This test now cancels the OUTER task directly, which is the real
    "external cancellation" scenario (TaskGroup child cancel, direct
    task.cancel from a supervisor). The double-cancel on the outer
    task pushes uncancel() to return 1, re-raising from Phase 5.
    """
    _set_voice_argv(monkeypatch)
    _set_all_keys(monkeypatch)
    monkeypatch.setattr("agent.loop.load_dotenv", lambda: None)

    outer_ref: list[asyncio.Task | None] = [None]

    async def _playback_cancels_outer(chunks, *_a, **_kw):
        async for _ in chunks:
            pass
        outer = outer_ref[0]
        assert outer is not None, "outer task ref not populated"
        outer.cancel()
        outer.cancel()
        # Yield once so the double-cancel takes effect on the outer
        # task's next await (which is the asyncio.wait inside
        # voice_loop's Phase 5).
        await asyncio.sleep(0)
        raise asyncio.CancelledError

    _install_voice_pipeline_mocks(
        monkeypatch,
        ptt_script=[
            ("yield", ptt.PTTEvent.PRESSED),
            ("yield", ptt.PTTEvent.RELEASED),
        ],
        stt_result="hi",
    )
    monkeypatch.setattr("agent.audio.playback", _playback_cancels_outer)

    from agent.loop import run

    outer = asyncio.create_task(run())
    outer_ref[0] = outer
    with pytest.raises(asyncio.CancelledError):
        await outer
    out = capsys.readouterr().out
    assert "[stopped]" not in out


async def test_voice_mode_phase5_network_error_recovers(monkeypatch, capsys):
    """#55 D4: NetworkError mid-Phase-5 → [net] + pop + continue."""
    _set_voice_argv(monkeypatch)
    _set_all_keys(monkeypatch)
    monkeypatch.setattr("agent.loop.load_dotenv", lambda: None)

    from agent.claude import NetworkError

    captured_messages = _install_voice_pipeline_mocks(
        monkeypatch,
        ptt_script=[
            ("yield", ptt.PTTEvent.PRESSED),
            ("yield", ptt.PTTEvent.RELEASED),
        ],
        stt_result="hi",
        sentences=NetworkError("peer closed mid-SSE"),
    )

    from agent.loop import run

    assert await run() == 2
    out = capsys.readouterr().out
    assert "[net] Lost connection mid-response" in out
    assert captured_messages == [[{"role": "user", "content": "hi"}]]


async def test_voice_mode_phase5_playback_error_prints_text_reply(monkeypatch, capsys):
    """#55 D1 + R5: playback dies mid-stream → [audio] + text reply + keep assistant turn."""
    _set_voice_argv(monkeypatch)
    _set_all_keys(monkeypatch)
    monkeypatch.setattr("agent.loop.load_dotenv", lambda: None)

    async def _playback_dies(chunks, *_a, **_kw):
        async for _ in chunks:
            pass
        raise audio.AudioPlaybackError("output stream stalled (10 consecutive underflows)")

    # #108 pacing: pace turn 2 events behind turn 1's per-turn drain.
    turn1_drain_done = _signal_after_drain_n(monkeypatch, 1)
    _install_voice_pipeline_mocks(
        monkeypatch,
        ptt_script=[
            ("yield", ptt.PTTEvent.PRESSED),
            ("yield", ptt.PTTEvent.RELEASED),
            ("wait", turn1_drain_done),
            ("yield", ptt.PTTEvent.PRESSED),
            ("yield", ptt.PTTEvent.RELEASED),
        ],
        stt_results=["hi", "next turn"],
        sentences=("Hello.", " How can I help?"),
    )
    monkeypatch.setattr("agent.audio.playback", _playback_dies)

    captured_messages: list = []

    def _recording_stream_sentences(messages, _system):
        captured_messages.append([dict(m) for m in messages])
        return _scripted_async_gen([("yield", "Hello."), ("yield", " How can I help?")])

    monkeypatch.setattr("agent.loop.stream_sentences", _recording_stream_sentences)

    from agent.loop import run

    assert await run() == 2
    out = capsys.readouterr().out
    assert "[audio]" in out
    assert "friday > Hello. How can I help?" in out
    assert len(captured_messages) == 2
    assert captured_messages[1] == [
        {"role": "user", "content": "hi"},
        {"role": "assistant", "content": "Hello. How can I help?"},
        {"role": "user", "content": "next turn"},
    ]


async def test_voice_mode_phase5_playback_error_empty_collect(monkeypatch, capsys):
    """#55 R6: playback dies BEFORE any sentence emitted → pop user, no 'friday >' line."""
    _set_voice_argv(monkeypatch)
    _set_all_keys(monkeypatch)
    monkeypatch.setattr("agent.loop.load_dotenv", lambda: None)

    async def _playback_dies_before_any_chunk(chunks, *_a, **_kw):
        raise audio.AudioPlaybackError("device unplugged before first frame")

    # #108 pacing: pace turn 2 events behind turn 1's per-turn drain.
    turn1_drain_done = _signal_after_drain_n(monkeypatch, 1)
    captured_messages = _install_voice_pipeline_mocks(
        monkeypatch,
        ptt_script=[
            ("yield", ptt.PTTEvent.PRESSED),
            ("yield", ptt.PTTEvent.RELEASED),
            ("wait", turn1_drain_done),
            ("yield", ptt.PTTEvent.PRESSED),
            ("yield", ptt.PTTEvent.RELEASED),
        ],
        stt_results=["hi", "retry"],
    )
    monkeypatch.setattr("agent.audio.playback", _playback_dies_before_any_chunk)

    from agent.loop import run

    assert await run() == 2
    out = capsys.readouterr().out
    assert "[audio]" in out
    assert "friday >" not in out
    assert len(captured_messages) == 2
    assert captured_messages[1] == [{"role": "user", "content": "retry"}]


async def test_voice_mode_phase5_tts_error_apologizes_textually(monkeypatch, capsys):
    """#55 D2: TTSError → [tts] + [friday] text apology + pop + continue."""
    _set_voice_argv(monkeypatch)
    _set_all_keys(monkeypatch)
    monkeypatch.setattr("agent.loop.load_dotenv", lambda: None)

    _install_voice_pipeline_mocks(
        monkeypatch,
        ptt_script=[
            ("yield", ptt.PTTEvent.PRESSED),
            ("yield", ptt.PTTEvent.RELEASED),
        ],
        stt_result="hi",
        synth_result=tts.TTSError("websocket dropped"),
    )

    from agent.loop import run

    assert await run() == 2
    out = capsys.readouterr().out
    assert "[tts]" in out
    assert "Sorry, I lost my voice. Try again." in out


async def test_voice_mode_anthropic_auth_names_env_var(monkeypatch, capsys):
    """#55 D6: mid-session AuthenticationError message names the env var."""
    _set_voice_argv(monkeypatch)
    _set_all_keys(monkeypatch)
    monkeypatch.setattr("agent.loop.load_dotenv", lambda: None)

    _install_voice_pipeline_mocks(
        monkeypatch,
        ptt_script=[
            ("yield", ptt.PTTEvent.PRESSED),
            ("yield", ptt.PTTEvent.RELEASED),
        ],
        stt_result="hi",
        sentences=AuthenticationError("401", response=MagicMock(), body=None),
    )

    from agent.loop import run

    assert await run() == 2
    out = capsys.readouterr().out
    assert "ANTHROPIC_API_KEY" in out
    assert "[auth]" in out


async def test_text_mode_cancellederror_mid_stream_exits_zero(monkeypatch, capsys):
    """#55 D3: text_loop mid-stream CancelledError → [goodbye] + exit 0."""
    _set_text_argv(monkeypatch)
    monkeypatch.setenv("ANTHROPIC_API_KEY", "test-key")
    monkeypatch.setattr("agent.loop.load_dotenv", lambda: None)
    monkeypatch.setattr("builtins.input", MagicMock(return_value="hi"))

    async def _raising_stream(_messages, _system):
        yield "Hello "
        raise asyncio.CancelledError

    monkeypatch.setattr("agent.loop.stream_tokens", _raising_stream)

    from agent.loop import run

    assert await run() == 0
    out = capsys.readouterr().out
    assert "goodbye" in out


async def test_text_mode_keyboardinterrupt_mid_stream_exits_zero(monkeypatch, capsys):
    """#55 D3 (R4 defensive): text_loop mid-stream KeyboardInterrupt → exit 0."""
    _set_text_argv(monkeypatch)
    monkeypatch.setenv("ANTHROPIC_API_KEY", "test-key")
    monkeypatch.setattr("agent.loop.load_dotenv", lambda: None)
    monkeypatch.setattr("builtins.input", MagicMock(return_value="hi"))

    async def _raising_stream(_messages, _system):
        yield "Hello "
        raise KeyboardInterrupt

    monkeypatch.setattr("agent.loop.stream_tokens", _raising_stream)

    from agent.loop import run

    assert await run() == 0
    out = capsys.readouterr().out
    assert "goodbye" in out


async def test_run_falls_back_to_text_on_mic_unavailable(monkeypatch, capsys):
    """#55 D5: AudioDeviceUnavailable from input probe → text_loop dispatched."""
    _set_voice_argv(monkeypatch)
    _set_all_keys(monkeypatch)
    monkeypatch.setattr("agent.loop.load_dotenv", lambda: None)

    def _bad_input_probe(*_a, **_kw):
        raise audio.AudioDeviceUnavailable("no usable input device: no default")

    monkeypatch.setattr("agent.audio.probe_input_device", _bad_input_probe)
    monkeypatch.setattr("agent.audio.probe_output_device", lambda *a, **kw: None)
    monkeypatch.setattr("builtins.input", MagicMock(side_effect=KeyboardInterrupt))

    from agent.loop import run

    assert await run() == 0
    out = capsys.readouterr().out
    assert "[audio]" in out
    assert "falling back to text mode" in out


async def test_run_falls_back_to_text_on_speaker_unavailable(monkeypatch, capsys):
    """#55 D5: AudioDeviceUnavailable from output probe → text_loop dispatched."""
    _set_voice_argv(monkeypatch)
    _set_all_keys(monkeypatch)
    monkeypatch.setattr("agent.loop.load_dotenv", lambda: None)

    def _bad_output_probe(*_a, **_kw):
        raise audio.AudioDeviceUnavailable("no usable output device: no default")

    monkeypatch.setattr("agent.audio.probe_input_device", lambda *a, **kw: None)
    monkeypatch.setattr("agent.audio.probe_output_device", _bad_output_probe)
    monkeypatch.setattr("builtins.input", MagicMock(side_effect=KeyboardInterrupt))

    from agent.loop import run

    assert await run() == 0
    out = capsys.readouterr().out
    assert "[audio]" in out
    assert "falling back to text mode" in out


# ---------------------------------------------------------------------------
# #72 commit 3: state machine refactor — observer stubs + recovery helper
# ---------------------------------------------------------------------------

from agent.events import BargeInEvent  # noqa: E402
from agent.loop import (  # noqa: E402
    _recover_to_listening_from_phase5,
    _TranscriptStore,
    _TurnMetrics,
)
from agent.turn_state import TurnState, TurnStateMachine  # noqa: E402


def _walk_sm(sm: TurnStateMachine, *steps: TurnState) -> None:
    """Walk the machine through the given states, each as a legal
    transition with trigger='force'. Setup helper for observer tests."""
    for s in steps:
        assert sm.transition(s, trigger="loop"), (
            f"walk failed at {s.name}; current={sm.current().name}"
        )


# --- _TranscriptStore ------------------------------------------------------


def test_transcript_store_initial_state_is_blank():
    store = _TranscriptStore()
    assert store.last_outcome is None
    assert store.last_elapsed_text is None


def test_transcript_store_marks_spoken_on_clean_speaking_to_listening():
    """SPEAKING -> LISTENING is the clean-turn-end edge and must mark
    the assistant turn as ``spoken``."""
    sm = TurnStateMachine()
    store = _TranscriptStore()
    sm.on_change(store.observe)
    _walk_sm(sm, TurnState.LISTENING, TurnState.THINKING, TurnState.SPEAKING)
    assert store.last_outcome is None  # still unset — no SPEAKING-origin edge yet

    sm.transition(TurnState.LISTENING, trigger="loop")
    assert store.last_outcome == "spoken"


def test_transcript_store_marks_interrupted_on_barge_in():
    """SPEAKING -> BARGE_IN is the barge-in edge (commit 4 fires it)
    and must mark the assistant turn as ``interrupted``. Carry 1 from
    the commit-2 review: this must be encoded in commit 3, not left
    as a stub."""
    sm = TurnStateMachine()
    store = _TranscriptStore()
    sm.on_change(store.observe)
    _walk_sm(sm, TurnState.LISTENING, TurnState.THINKING, TurnState.SPEAKING)

    sm.transition(TurnState.BARGE_IN, trigger="flux")
    assert store.last_outcome == "interrupted"


def test_transcript_store_ignores_non_speaking_origin_transitions():
    sm = TurnStateMachine()
    store = _TranscriptStore()
    sm.on_change(store.observe)
    _walk_sm(sm, TurnState.LISTENING, TurnState.THINKING)
    assert store.last_outcome is None
    sm.transition(TurnState.LISTENING, trigger="loop")  # THINKING -> LISTENING
    assert store.last_outcome is None


# --- _TurnMetrics ----------------------------------------------------------


def test_turn_metrics_counts_each_transition_exactly_once():
    sm = TurnStateMachine()
    metrics = _TurnMetrics()
    sm.on_change(metrics.observe)
    _walk_sm(
        sm,
        TurnState.LISTENING,
        TurnState.THINKING,
        TurnState.SPEAKING,
        TurnState.LISTENING,
    )
    assert metrics.transitions_seen == 4
    assert metrics.by_edge[(TurnState.IDLE, TurnState.LISTENING)] == 1
    assert metrics.by_edge[(TurnState.LISTENING, TurnState.THINKING)] == 1
    assert metrics.by_edge[(TurnState.THINKING, TurnState.SPEAKING)] == 1
    assert metrics.by_edge[(TurnState.SPEAKING, TurnState.LISTENING)] == 1


def test_turn_metrics_illegal_transition_does_not_increment():
    sm = TurnStateMachine()
    metrics = _TurnMetrics()
    sm.on_change(metrics.observe)
    _walk_sm(sm, TurnState.LISTENING)
    assert metrics.transitions_seen == 1
    # SPEAKING from LISTENING is illegal — observer should not fire.
    accepted = sm.transition(TurnState.SPEAKING, trigger="loop")
    assert accepted is False
    assert metrics.transitions_seen == 1


# --- _recover_to_listening_from_phase5 -------------------------------------


def test_recover_to_listening_from_thinking():
    sm = TurnStateMachine()
    _walk_sm(sm, TurnState.LISTENING, TurnState.THINKING)
    _recover_to_listening_from_phase5(sm, trigger="manual")
    assert sm.current() == TurnState.LISTENING


def test_recover_to_listening_from_speaking():
    sm = TurnStateMachine()
    _walk_sm(sm, TurnState.LISTENING, TurnState.THINKING, TurnState.SPEAKING)
    _recover_to_listening_from_phase5(sm, trigger="manual")
    assert sm.current() == TurnState.LISTENING


def test_recover_from_listening_is_noop():
    """Caller shouldn't need to track whether Phase 5 was entered —
    recovery helper is safe to call from any state and only acts on
    THINKING / SPEAKING."""
    sm = TurnStateMachine()
    _walk_sm(sm, TurnState.LISTENING)
    _recover_to_listening_from_phase5(sm, trigger="manual")
    assert sm.current() == TurnState.LISTENING  # unchanged


def test_recover_from_idle_is_noop():
    sm = TurnStateMachine()
    _recover_to_listening_from_phase5(sm, trigger="manual")
    assert sm.current() == TurnState.IDLE  # unchanged — no illegal attempt


def test_recover_to_listening_from_barge_in():
    """CR #86 F4: mid-aclose or mid-cancel after SPEAKING -> BARGE_IN
    fired must still recover to LISTENING. Pre-F4 the helper only
    handled THINKING / SPEAKING, so cancellation during
    ``barge_in_mic.aclose()`` would leave the machine stuck in
    BARGE_IN and the next PRESSED would attempt an illegal
    BARGE_IN -> THINKING."""
    sm = TurnStateMachine()
    _walk_sm(sm, TurnState.LISTENING, TurnState.THINKING, TurnState.SPEAKING, TurnState.BARGE_IN)
    _recover_to_listening_from_phase5(sm, trigger="manual")
    assert sm.current() == TurnState.LISTENING


# ---------------------------------------------------------------------------
# Lift agent/loop.py coverage over the 90% bar — small text_loop paths that
# existed pre-#72 but were uncovered.
# ---------------------------------------------------------------------------


async def test_text_mode_empty_input_skips_claude(monkeypatch, capsys):
    """Empty input (just Enter) hits the ``if not user: continue`` short
    circuit and never calls stream_tokens; next input then exits."""
    _set_text_argv(monkeypatch)
    monkeypatch.setenv("ANTHROPIC_API_KEY", "test-key")
    monkeypatch.setattr("agent.loop.load_dotenv", lambda: None)
    inputs = iter(["   ", "", KeyboardInterrupt])

    def _fake_input(_prompt: str = "") -> str:
        v = next(inputs)
        if isinstance(v, type) and issubclass(v, BaseException):
            raise v
        return v

    monkeypatch.setattr("builtins.input", _fake_input)
    stream_called = []

    async def _stream_tokens(_messages, _system):
        stream_called.append(1)
        yield "unreached"

    monkeypatch.setattr("agent.loop.stream_tokens", _stream_tokens)

    from agent.loop import run

    assert await run() == 0
    assert not stream_called, "stream_tokens must not be called on empty input"


async def test_text_mode_rate_limit_pops_and_continues(monkeypatch, capsys):
    """RateLimitError mid-stream prints [rate] and the next input exits."""
    from anthropic import RateLimitError as _RL

    _set_text_argv(monkeypatch)
    monkeypatch.setenv("ANTHROPIC_API_KEY", "test-key")
    monkeypatch.setattr("agent.loop.load_dotenv", lambda: None)
    inputs = iter(["hello", KeyboardInterrupt])

    def _fake_input(_prompt: str = "") -> str:
        v = next(inputs)
        if isinstance(v, type) and issubclass(v, BaseException):
            raise v
        return v

    monkeypatch.setattr("builtins.input", _fake_input)

    async def _raising_stream(_messages, _system):
        if False:  # pragma: no cover
            yield ""
        raise _RL("rate", response=MagicMock(status_code=429), body=None)

    monkeypatch.setattr("agent.loop.stream_tokens", _raising_stream)

    from agent.loop import run

    assert await run() == 0
    out = capsys.readouterr().out
    assert "[rate]" in out


async def test_text_mode_network_error_pops_and_continues(monkeypatch, capsys):
    """NetworkError (seam-wrapped mid-stream drop) prints [net] and the
    next input exits."""
    from agent.claude import NetworkError as _NE

    _set_text_argv(monkeypatch)
    monkeypatch.setenv("ANTHROPIC_API_KEY", "test-key")
    monkeypatch.setattr("agent.loop.load_dotenv", lambda: None)
    inputs = iter(["hello", KeyboardInterrupt])

    def _fake_input(_prompt: str = "") -> str:
        v = next(inputs)
        if isinstance(v, type) and issubclass(v, BaseException):
            raise v
        return v

    monkeypatch.setattr("builtins.input", _fake_input)

    async def _raising_stream(_messages, _system):
        if False:  # pragma: no cover
            yield ""
        raise _NE("transport closed")

    monkeypatch.setattr("agent.loop.stream_tokens", _raising_stream)

    from agent.loop import run

    assert await run() == 0
    out = capsys.readouterr().out
    assert "[net]" in out


async def test_text_mode_authentication_error_exits_two(monkeypatch, capsys):
    """Mid-stream AuthenticationError exits 2 and names the env var."""
    from anthropic import AuthenticationError as _AE

    _set_text_argv(monkeypatch)
    monkeypatch.setenv("ANTHROPIC_API_KEY", "test-key")
    monkeypatch.setattr("agent.loop.load_dotenv", lambda: None)
    monkeypatch.setattr("builtins.input", MagicMock(return_value="hello"))

    async def _raising_stream(_messages, _system):
        if False:  # pragma: no cover
            yield ""
        raise _AE("auth", response=MagicMock(status_code=401), body=None)

    monkeypatch.setattr("agent.loop.stream_tokens", _raising_stream)

    from agent.loop import run

    assert await run() == 2
    out = capsys.readouterr().out
    assert "[auth]" in out
    assert "ANTHROPIC_API_KEY" in out


async def test_text_mode_generic_exception_pops_and_continues(monkeypatch, capsys):
    """A random Exception mid-stream hits the BLE001 safety net."""
    _set_text_argv(monkeypatch)
    monkeypatch.setenv("ANTHROPIC_API_KEY", "test-key")
    monkeypatch.setattr("agent.loop.load_dotenv", lambda: None)
    inputs = iter(["hello", KeyboardInterrupt])

    def _fake_input(_prompt: str = "") -> str:
        v = next(inputs)
        if isinstance(v, type) and issubclass(v, BaseException):
            raise v
        return v

    monkeypatch.setattr("builtins.input", _fake_input)

    async def _raising_stream(_messages, _system):
        if False:  # pragma: no cover
            yield ""
        raise RuntimeError("something odd")

    monkeypatch.setattr("agent.loop.stream_tokens", _raising_stream)

    from agent.loop import run

    assert await run() == 0
    out = capsys.readouterr().out
    assert "[err]" in out
    assert "RuntimeError" in out


# ---------------------------------------------------------------------------
# #72 commit 4: SPEAKING -> BARGE_IN -> LISTENING on confirmed barge-in
# ---------------------------------------------------------------------------


async def test_voice_mode_barge_in_fires_speaking_to_barge_in(monkeypatch, capsys):
    """A confirmed barge-in (shared asyncio.Event set during SPEAKING)
    fires SPEAKING -> BARGE_IN with a BargeInEvent payload, then
    BARGE_IN -> LISTENING after the (stubbed) TTS cancel completes."""
    _set_voice_argv(monkeypatch)
    _set_all_keys(monkeypatch)
    monkeypatch.setattr("agent.loop.load_dotenv", lambda: None)

    seen: list[tuple[TurnState, TurnState, str, object]] = []

    class _TappedMachine(TurnStateMachine):
        def __init__(self) -> None:
            super().__init__()
            self.on_change(lambda f, t, trig, p: seen.append((f, t, trig, p)))

    monkeypatch.setattr("agent.loop.TurnStateMachine", _TappedMachine)

    async def _fire_barge_in(event: asyncio.Event) -> None:
        # Give playback a tick to start, then fire the shared event.
        await asyncio.sleep(0.001)
        event.set()

    # Pre-roll the ptt script so the loop progresses past Phase 1 and
    # into Phase 5 before we fire the barge-in signal. After the
    # barge-in-driven continue, exhaust the ptt stream so run()
    # returns 2.
    _install_voice_pipeline_mocks(
        monkeypatch,
        ptt_script=[
            ("yield", ptt.PTTEvent.PRESSED),
            ("yield", ptt.PTTEvent.RELEASED),
        ],
        stt_result="hi",
        sentences=("Hello.",),
        barge_in=_fire_barge_in,
    )

    # Make playback long enough that the barge-in event fires BEFORE
    # playback completes naturally — otherwise the race could resolve
    # as a clean turn end.
    async def _slow_playback(chunks, *_a, **_kw):
        async for _ in chunks:
            pass
        await asyncio.sleep(0.1)

    monkeypatch.setattr("agent.audio.playback", _slow_playback)

    from agent.loop import run

    assert await run() == 2  # ptt exhausts after the barged-in turn
    out = capsys.readouterr().out
    assert "[barged in]" in out

    # The sequence must contain SPEAKING -> BARGE_IN with trigger="flux"
    # and then BARGE_IN -> LISTENING with trigger="loop".
    edges = [(f, t, trig) for (f, t, trig, _p) in seen]
    assert (TurnState.SPEAKING, TurnState.BARGE_IN, "flux") in edges
    assert (TurnState.BARGE_IN, TurnState.LISTENING, "loop") in edges

    # Payload on SPEAKING -> BARGE_IN must be a BargeInEvent with
    # source="flux", confidence None, and a monotonic timestamp.
    (bargein_payload,) = [
        p for (f, t, _trig, p) in seen if f == TurnState.SPEAKING and t == TurnState.BARGE_IN
    ]
    assert isinstance(bargein_payload, BargeInEvent)
    assert bargein_payload.source == "flux"
    assert bargein_payload.confidence is None
    assert isinstance(bargein_payload.at, float)


async def test_voice_mode_barge_in_discards_user_turn(monkeypatch, capsys):
    """BARGE_IN pops the pending user turn from messages — the user
    interrupted, so the half-spoken reply doesn't commit to history
    for Claude's next turn. Matches the SIGINT-stopped pattern.

    #108 pacing: turn 2's PRESSED/RELEASED must land in ``ptt_queue``
    AFTER turn 1's per-turn drain runs, otherwise the C1 drain would
    consume them as "stale." ``_signal_after_drain_n(1)`` fires once
    the first drain completes; the ptt_script waits on that barrier
    before yielding turn 2's events.
    """
    _set_voice_argv(monkeypatch)
    _set_all_keys(monkeypatch)
    monkeypatch.setattr("agent.loop.load_dotenv", lambda: None)

    turn1_drain_done = _signal_after_drain_n(monkeypatch, 1)
    captured_messages_ref = {"val": None}

    async def _fire_barge_in(event: asyncio.Event) -> None:
        await asyncio.sleep(0.001)
        event.set()

    captured_messages_ref["val"] = _install_voice_pipeline_mocks(
        monkeypatch,
        ptt_script=[
            ("yield", ptt.PTTEvent.PRESSED),
            ("yield", ptt.PTTEvent.RELEASED),
            ("wait", turn1_drain_done),
            ("yield", ptt.PTTEvent.PRESSED),
            ("yield", ptt.PTTEvent.RELEASED),
        ],
        stt_results=["first turn", "second turn"],
        sentences=("ok.",),
        barge_in=_fire_barge_in,
    )

    async def _slow_playback(chunks, *_a, **_kw):
        async for _ in chunks:
            pass
        await asyncio.sleep(0.1)

    monkeypatch.setattr("agent.audio.playback", _slow_playback)

    from agent.loop import run

    assert await run() == 2
    out = capsys.readouterr().out
    assert "[barged in]" in out

    # First turn: user said "first turn", barged in, pop.
    # Second turn: user said "second turn", claude's _fake_stream_sentences
    # captures messages snapshot. The second turn's captured messages
    # must NOT contain "first turn" as a prior user turn (barge-in
    # discarded it).
    captured = captured_messages_ref["val"]
    assert len(captured) == 2
    assert captured[0] == [{"role": "user", "content": "first turn"}]
    assert captured[1] == [{"role": "user", "content": "second turn"}]


async def test_voice_mode_barge_in_marks_transcript_store_interrupted(monkeypatch, capsys):
    """_TranscriptStore.last_outcome must flip to 'interrupted' on the
    SPEAKING -> BARGE_IN edge; last_elapsed_text records what the
    user heard before the cut."""
    _set_voice_argv(monkeypatch)
    _set_all_keys(monkeypatch)
    monkeypatch.setattr("agent.loop.load_dotenv", lambda: None)

    captured_store: dict[str, _TranscriptStore] = {}

    original_store_cls = _TranscriptStore

    class _CapturingStore(original_store_cls):
        def __init__(self) -> None:
            super().__init__()
            captured_store["val"] = self

    monkeypatch.setattr("agent.loop._TranscriptStore", _CapturingStore)

    async def _fire_barge_in(event: asyncio.Event) -> None:
        await asyncio.sleep(0.001)
        event.set()

    _install_voice_pipeline_mocks(
        monkeypatch,
        ptt_script=[
            ("yield", ptt.PTTEvent.PRESSED),
            ("yield", ptt.PTTEvent.RELEASED),
        ],
        stt_result="hi",
        sentences=("Hello there.",),
        barge_in=_fire_barge_in,
    )

    async def _slow_playback(chunks, *_a, **_kw):
        async for _ in chunks:
            pass
        await asyncio.sleep(0.1)

    monkeypatch.setattr("agent.audio.playback", _slow_playback)

    from agent.loop import run

    assert await run() == 2
    store = captured_store["val"]
    assert store.last_outcome == "interrupted"
    assert store.last_elapsed_text == "Hello there."


# ---------------------------------------------------------------------------
# #87: defer THINKING -> SPEAKING until first audio chunk
# ---------------------------------------------------------------------------


async def test_voice_mode_empty_synth_stream_takes_thinking_to_listening_directly(
    monkeypatch, capsys
):
    """#87: when tts.synthesize yields zero chunks (LLM produced
    nothing speakable), Phase 5 must transition THINKING ->
    LISTENING directly without entering SPEAKING, without spawning
    the barge-in detector, and the pending user turn is popped
    with a [no reply] breadcrumb.

    Role-alternation parity: the next turn's captured messages
    must NOT contain the discarded user turn (same shape as
    test_voice_mode_barge_in_discards_user_turn).
    """
    _set_voice_argv(monkeypatch)
    _set_all_keys(monkeypatch)
    monkeypatch.setattr("agent.loop.load_dotenv", lambda: None)

    seen: list[tuple[TurnState, TurnState, str, object]] = []

    class _TappedMachine(TurnStateMachine):
        def __init__(self) -> None:
            super().__init__()
            self.on_change(lambda f, t, trig, p: seen.append((f, t, trig, p)))

    monkeypatch.setattr("agent.loop.TurnStateMachine", _TappedMachine)

    # #108 pacing: pace turn 2 events behind turn 1's per-turn drain.
    turn1_drain_done = _signal_after_drain_n(monkeypatch, 1)
    captured = _install_voice_pipeline_mocks(
        monkeypatch,
        ptt_script=[
            ("yield", ptt.PTTEvent.PRESSED),
            ("yield", ptt.PTTEvent.RELEASED),
            ("wait", turn1_drain_done),
            ("yield", ptt.PTTEvent.PRESSED),
            ("yield", ptt.PTTEvent.RELEASED),
        ],
        stt_results=["first turn", "second turn"],
        sentences=("ok.",),
        synth_result=(),  # empty tuple drives the zero-chunk path
    )

    from agent.loop import run

    assert await run() == 2  # ptt exhausts after the second turn
    out = capsys.readouterr().out
    assert "[no reply]" in out

    edges = [(f, t, trig) for (f, t, trig, _p) in seen]
    assert (TurnState.LISTENING, TurnState.THINKING, "loop") in edges
    assert (TurnState.THINKING, TurnState.LISTENING, "loop") in edges
    assert not any(f == TurnState.THINKING and t == TurnState.SPEAKING for (f, t, _trig) in edges)
    assert not any(f == TurnState.SPEAKING for (f, t, _trig) in edges)

    # Role-alternation: each turn's stream_sentences snapshot sees
    # only its own user message. The prior empty-stream turn's
    # discarded user is popped and never leaks into the next turn.
    assert len(captured) == 2
    assert captured[0] == [{"role": "user", "content": "first turn"}]
    assert captured[1] == [{"role": "user", "content": "second turn"}]


async def test_voice_mode_detect_barge_in_not_spawned_on_empty_stream(monkeypatch):
    """#87: on the empty-stream path, ``stt.detect_barge_in`` is
    never invoked — Phase 5 takes THINKING -> LISTENING directly
    before reaching the SPEAKING-entry barge-in detector spawn."""
    _set_voice_argv(monkeypatch)
    _set_all_keys(monkeypatch)
    monkeypatch.setattr("agent.loop.load_dotenv", lambda: None)

    machine_ref: list[TurnStateMachine] = []

    class _CapturingMachine(TurnStateMachine):
        def __init__(self) -> None:
            super().__init__()
            machine_ref.append(self)

    monkeypatch.setattr("agent.loop.TurnStateMachine", _CapturingMachine)

    records: list[tuple[bool, TurnState]] = []

    async def _recording_detect(mic_chunks, _barge_in_event, **_kw):
        # Record (invoked, state-at-invocation) BEFORE draining.
        state = machine_ref[0].current() if machine_ref else None
        records.append((True, state))

        # Mirror _fake_detect_barge_in production shape so the mic
        # generator sees the same lifecycle under cleanup.
        async def _drain() -> None:
            async for _ in mic_chunks:
                pass

        drain_task = asyncio.create_task(_drain(), name="rec-detect-mic-drain")
        try:
            await asyncio.Event().wait()  # block until cancelled
        finally:
            if not drain_task.done():
                drain_task.cancel()
            with contextlib.suppress(asyncio.CancelledError, Exception):
                await drain_task

    _install_voice_pipeline_mocks(
        monkeypatch,
        ptt_script=[
            ("yield", ptt.PTTEvent.PRESSED),
            ("yield", ptt.PTTEvent.RELEASED),
        ],
        stt_result="hi",
        sentences=("ok.",),
        synth_result=(),
    )
    # Override after _install_voice_pipeline_mocks (which installs
    # its own _fake_detect_barge_in last).
    monkeypatch.setattr("agent.stt.detect_barge_in", _recording_detect)

    from agent.loop import run

    assert await run() == 2
    assert records == []


async def test_voice_mode_detect_barge_in_spawned_after_speaking_on_happy_path(monkeypatch):
    """#87: on the happy path (non-empty synth), ``stt.detect_barge_in``
    is invoked exactly once, AFTER the THINKING -> SPEAKING
    transition has fired on the state machine."""
    _set_voice_argv(monkeypatch)
    _set_all_keys(monkeypatch)
    monkeypatch.setattr("agent.loop.load_dotenv", lambda: None)

    machine_ref: list[TurnStateMachine] = []

    class _CapturingMachine(TurnStateMachine):
        def __init__(self) -> None:
            super().__init__()
            machine_ref.append(self)

    monkeypatch.setattr("agent.loop.TurnStateMachine", _CapturingMachine)

    records: list[tuple[bool, TurnState]] = []

    async def _recording_detect(mic_chunks, _barge_in_event, **_kw):
        state = machine_ref[0].current() if machine_ref else None
        records.append((True, state))

        async def _drain() -> None:
            async for _ in mic_chunks:
                pass

        drain_task = asyncio.create_task(_drain(), name="rec-detect-mic-drain")
        try:
            await asyncio.Event().wait()
        finally:
            if not drain_task.done():
                drain_task.cancel()
            with contextlib.suppress(asyncio.CancelledError, Exception):
                await drain_task

    _install_voice_pipeline_mocks(
        monkeypatch,
        ptt_script=[
            ("yield", ptt.PTTEvent.PRESSED),
            ("yield", ptt.PTTEvent.RELEASED),
        ],
        stt_result="hi",
        sentences=("ok.",),
        synth_result=(b"a",),
    )
    monkeypatch.setattr("agent.stt.detect_barge_in", _recording_detect)

    from agent.loop import run

    assert await run() == 2
    assert len(records) == 1
    (_invoked, state_at_invocation) = records[0]
    assert state_at_invocation == TurnState.SPEAKING


async def test_voice_mode_pre_roll_cancellation_cleans_up_playback_task(monkeypatch):
    """CR #92 F2: an external CancelledError during the pre-race
    (before first chunk) must cancel + await ``playback_task`` so it
    does not leak across turns. Without the inner-finally pre-roll
    cleanup, the orphaned task keeps consuming its synthesis stream
    and can play audio during a later turn.

    Deterministic: the mock playback sets ``playback_started`` once
    it enters, so the test cancels main_task only after we know the
    pre-race is live.
    """
    _set_voice_argv(monkeypatch)
    _set_all_keys(monkeypatch)
    monkeypatch.setattr("agent.loop.load_dotenv", lambda: None)

    playback_started = asyncio.Event()
    playback_tasks: list[asyncio.Task] = []

    async def _hangs_in_pre_roll(_chunks, *_a, **_kw):
        # Register this task + signal pre-roll has begun, then block
        # forever. first_chunk_event stays unset because we never
        # consume a chunk from _chunks.
        playback_tasks.append(asyncio.current_task())
        playback_started.set()
        await asyncio.Event().wait()  # cancelled by voice_loop's cleanup

    _install_voice_pipeline_mocks(
        monkeypatch,
        ptt_script=[
            ("yield", ptt.PTTEvent.PRESSED),
            ("yield", ptt.PTTEvent.RELEASED),
        ],
        stt_result="hi",
        sentences=("ok.",),
        synth_result=(b"a",),  # synth has data, but _hangs_in_pre_roll never reads it
    )
    monkeypatch.setattr("agent.audio.playback", _hangs_in_pre_roll)

    from agent.loop import run

    main_task = asyncio.create_task(run())
    await playback_started.wait()  # pre-race is live
    main_task.cancel()
    with contextlib.suppress(asyncio.CancelledError):
        await main_task

    # Exactly one playback task was spawned; the pre-roll cleanup
    # must have driven it to a terminal state (cancelled). Without
    # the F2 fix, it would still be pending.
    assert len(playback_tasks) == 1
    assert playback_tasks[0].done()


# ---------------------------------------------------------------------------
# #71: explicit aclose chain on upstream iterators (barge-in + clean-end)
# ---------------------------------------------------------------------------


async def test_voice_mode_barge_in_at_stream_start_closes_upstream_iters(monkeypatch, capsys):
    """#71: barge-in fires on the first chunk — both ``synth_iter``
    and ``sentence_iter`` must be ``aclose``'d by voice_loop's inner
    finally, closing the ElevenLabs WebSocket and the Anthropic
    httpx stream deterministically instead of waiting for GC."""
    _set_voice_argv(monkeypatch)
    _set_all_keys(monkeypatch)
    monkeypatch.setattr("agent.loop.load_dotenv", lambda: None)

    synth_closes: list[bool] = []
    sentence_closes: list[bool] = []

    async def _fire_barge_in(event: asyncio.Event) -> None:
        # Give playback a tick to start, then fire the shared event.
        await asyncio.sleep(0.001)
        event.set()

    _install_voice_pipeline_mocks(
        monkeypatch,
        ptt_script=[
            ("yield", ptt.PTTEvent.PRESSED),
            ("yield", ptt.PTTEvent.RELEASED),
        ],
        stt_result="hi",
        sentences=("Hello.",),
        synth_result=(b"a",),
        barge_in=_fire_barge_in,
    )

    # Wrap the fakes installed by _install_voice_pipeline_mocks so we
    # observe aclose() on the exact iterators voice_loop instantiates:
    # sentence_iter from stream_sentences, synth_iter from tts.synthesize.
    import agent.loop

    installed_stream = agent.loop.stream_sentences
    installed_synth = tts.synthesize

    def _tracking_stream(*a, **kw):
        return _TrackedAsyncGen(installed_stream(*a, **kw), sentence_closes)

    def _tracking_synth(*a, **kw):
        return _TrackedAsyncGen(installed_synth(*a, **kw), synth_closes)

    monkeypatch.setattr("agent.loop.stream_sentences", _tracking_stream)
    monkeypatch.setattr("agent.tts.synthesize", _tracking_synth)

    # Make playback long enough that the barge-in event fires BEFORE
    # natural completion.
    async def _slow_playback(chunks, *_a, **_kw):
        async for _ in chunks:
            pass
        await asyncio.sleep(0.1)

    monkeypatch.setattr("agent.audio.playback", _slow_playback)

    from agent.loop import run

    assert await run() == 2  # ptt exhausts after the barged-in turn
    out = capsys.readouterr().out
    assert "[barged in]" in out
    assert len(synth_closes) == 1, "synth_iter.aclose() must be called on barge-in"
    assert len(sentence_closes) == 1, "sentence_iter.aclose() must be called on barge-in"


async def test_voice_mode_barge_in_mid_sentence_closes_upstream_iters(monkeypatch, capsys):
    """#71: barge-in fires mid-stream after several chunks have
    played — upstream iterators must still ``aclose`` cleanly."""
    _set_voice_argv(monkeypatch)
    _set_all_keys(monkeypatch)
    monkeypatch.setattr("agent.loop.load_dotenv", lambda: None)

    synth_closes: list[bool] = []
    sentence_closes: list[bool] = []

    async def _fire_barge_in(event: asyncio.Event) -> None:
        # Longer delay — let a few chunks flow through playback before
        # the barge-in fires, so the aclose chain exercises the real
        # mid-stream cleanup path (not just the first-chunk race).
        await asyncio.sleep(0.005)
        event.set()

    _install_voice_pipeline_mocks(
        monkeypatch,
        ptt_script=[
            ("yield", ptt.PTTEvent.PRESSED),
            ("yield", ptt.PTTEvent.RELEASED),
        ],
        stt_result="hi",
        sentences=("Hello there friend.",),
        synth_result=(b"a", b"b", b"c", b"d", b"e"),
        barge_in=_fire_barge_in,
    )

    import agent.loop

    installed_stream = agent.loop.stream_sentences
    installed_synth = tts.synthesize

    def _tracking_stream(*a, **kw):
        return _TrackedAsyncGen(installed_stream(*a, **kw), sentence_closes)

    def _tracking_synth(*a, **kw):
        return _TrackedAsyncGen(installed_synth(*a, **kw), synth_closes)

    monkeypatch.setattr("agent.loop.stream_sentences", _tracking_stream)
    monkeypatch.setattr("agent.tts.synthesize", _tracking_synth)

    async def _slow_playback(chunks, *_a, **_kw):
        async for _ in chunks:
            pass
        await asyncio.sleep(0.1)

    monkeypatch.setattr("agent.audio.playback", _slow_playback)

    from agent.loop import run

    assert await run() == 2
    out = capsys.readouterr().out
    assert "[barged in]" in out
    assert len(synth_closes) == 1, "synth_iter.aclose() must be called on mid-stream barge-in"
    assert len(sentence_closes) == 1, "sentence_iter.aclose() must be called on mid-stream barge-in"


async def test_voice_mode_barge_in_at_stream_end_races_cleanly(monkeypatch, capsys):
    """#71: barge-in event fires right as playback is naturally
    completing — both race outcomes (clean-end wins vs. barge-in
    wins) must tear down cleanly without errors or state
    corruption.  The aclose chain is unconditional in the inner
    finally, so BOTH outcomes result in ``synth_iter`` and
    ``sentence_iter`` aclose being called exactly once (either by
    the barge-in path or by the clean-end path's shared finally)."""
    _set_voice_argv(monkeypatch)
    _set_all_keys(monkeypatch)
    monkeypatch.setattr("agent.loop.load_dotenv", lambda: None)

    synth_closes: list[bool] = []
    sentence_closes: list[bool] = []

    async def _fire_barge_in(event: asyncio.Event) -> None:
        # No delay — race the natural end of playback.
        event.set()

    _install_voice_pipeline_mocks(
        monkeypatch,
        ptt_script=[
            ("yield", ptt.PTTEvent.PRESSED),
            ("yield", ptt.PTTEvent.RELEASED),
        ],
        stt_result="hi",
        sentences=("ok.",),
        synth_result=(b"a",),
        barge_in=_fire_barge_in,
    )

    import agent.loop

    installed_stream = agent.loop.stream_sentences
    installed_synth = tts.synthesize

    def _tracking_stream(*a, **kw):
        return _TrackedAsyncGen(installed_stream(*a, **kw), sentence_closes)

    def _tracking_synth(*a, **kw):
        return _TrackedAsyncGen(installed_synth(*a, **kw), synth_closes)

    monkeypatch.setattr("agent.loop.stream_sentences", _tracking_stream)
    monkeypatch.setattr("agent.tts.synthesize", _tracking_synth)

    # Default _fake_playback (installed by _install_voice_pipeline_mocks)
    # exhausts chunks and returns immediately — natural end usually
    # wins the race, but either outcome is legal here.

    from agent.loop import run

    assert await run() == 2
    out = capsys.readouterr().out
    assert len(synth_closes) == 1, (
        f"synth_iter.aclose() must fire exactly once; got {len(synth_closes)}"
    )
    assert len(sentence_closes) == 1, (
        f"sentence_iter.aclose() must fire exactly once; got {len(sentence_closes)}"
    )
    # No traceback / error prints — both race outcomes tear down cleanly.
    for marker in ("Traceback", "RuntimeError", "AssertionError", "[err]"):
        assert marker not in out, f"unexpected error marker {marker!r} in output: {out!r}"


# =================================================================
# #101 — loop wiring tests
# =================================================================


def _make_input_script(monkeypatch, replies):
    """Scripted ``input()`` replacement.

    ``replies`` is a list of either strings (returned on the next
    ``input()`` call) or exception instances (raised). Tests drive
    text_loop iterations by feeding replies in order.
    """
    it = iter(replies)

    def fake_input(_prompt):
        v = next(it)
        if isinstance(v, BaseException):
            raise v
        return v

    monkeypatch.setattr("builtins.input", fake_input)


def _install_text_stream_tokens(monkeypatch, *, tokens=("hi",), side_effect=None):
    """Replace ``agent.loop.stream_tokens`` with a scripted async
    generator; capture the ``messages`` arg of every call."""
    captured: list[list[dict]] = []

    def fake_stream_tokens(messages, _system):
        captured.append([dict(m) for m in messages])
        if side_effect is not None:

            async def _raiser():
                raise side_effect
                yield  # pragma: no cover — keeps this an async generator

            return _raiser()

        async def _gen():
            for t in tokens:
                yield t

        return _gen()

    monkeypatch.setattr("agent.loop.stream_tokens", fake_stream_tokens)
    return captured


# -----------------------------------------------------------------
# _init_session_state
# -----------------------------------------------------------------


# -----------------------------------------------------------------
# _prior_assistant_text — role-drift defence (#101 CR F1)
# -----------------------------------------------------------------


def test_prior_assistant_text_returns_none_on_consecutive_user_turns():
    """CR fix: when a prior session persisted a trailing user Turn
    (auth failure or Ctrl+C before pop), loading + appending a new
    user Turn produces [user, user]. `_prior_assistant_text` must
    NOT return the earlier user's content as prior_assistant — it
    must return None so the classifier gets no context rather than
    wrong context."""
    from agent.buffer import ConversationBuffer, Turn
    from agent.loop import _prior_assistant_text

    buffer = ConversationBuffer()
    buffer.append(Turn(role="user", content="trailing from prior session"))
    buffer.append(Turn(role="user", content="fresh user turn"))

    assert _prior_assistant_text(buffer) is None


def test_prior_assistant_text_returns_content_on_normal_alternation():
    """Positive control: normal within-session role alternation
    returns the assistant turn's content as expected."""
    from agent.buffer import ConversationBuffer, Turn
    from agent.loop import _prior_assistant_text

    buffer = ConversationBuffer()
    buffer.append(Turn(role="user", content="hi"))
    buffer.append(Turn(role="assistant", content="hello"))
    buffer.append(Turn(role="user", content="follow up"))

    assert _prior_assistant_text(buffer) == "hello"


def test_prior_assistant_text_returns_none_on_short_buffer():
    """Fewer than 2 Turns returns None (unchanged behavior)."""
    from agent.buffer import ConversationBuffer, Turn
    from agent.loop import _prior_assistant_text

    empty = ConversationBuffer()
    assert _prior_assistant_text(empty) is None

    single = ConversationBuffer()
    single.append(Turn(role="user", content="only"))
    assert _prior_assistant_text(single) is None


# -----------------------------------------------------------------
# _try_process_turn_for_memory — writer-safety at call site (#101 CR R2 F1)
# -----------------------------------------------------------------


async def test_text_loop_continues_when_memory_call_raises(monkeypatch):
    """CR R2 F1 fix: `process_turn_for_memory` raising (simulating a
    `default_memory_db_path` OSError or any other mid-call failure)
    must log + swallow and let text_loop still reply. Memory-path
    failures must not break the conversation per ADR-0006 §Writer."""

    async def raising_ptm(*args, **kwargs):
        raise OSError("simulated data-dir failure")

    monkeypatch.setattr("agent.loop.process_turn_for_memory", raising_ptm)

    buffer = ConversationBuffer()
    _make_input_script(monkeypatch, ["hello", EOFError()])
    captured = _install_text_stream_tokens(monkeypatch, tokens=("hi",))

    from agent.loop import text_loop

    # Should NOT raise — loop proceeds to reply.
    rc = await text_loop(buffer, ToolRegistry([]))
    assert rc == 0

    # The reply was actually streamed.
    assert len(captured) == 1
    # And the assistant Turn landed on the buffer.
    assistant_turns = [t for t in buffer if t.role == "assistant"]
    assert len(assistant_turns) == 1
    assert assistant_turns[0].content == "hi"


def test_init_session_state_loads_and_registers(monkeypatch):
    """`_init_session_state` wires `load_session` + `register_shutdown_save`
    exactly once, returns the loaded buffer."""
    from agent.buffer import ConversationBuffer

    sentinel_buffer = ConversationBuffer()
    load_mock = MagicMock(return_value=sentinel_buffer)
    register_mock = MagicMock()
    monkeypatch.setattr("agent.loop.load_session", load_mock)
    monkeypatch.setattr("agent.loop.register_shutdown_save", register_mock)

    import agent.loop

    result = agent.loop._init_session_state()

    assert result is sentinel_buffer
    assert load_mock.call_count == 1
    assert register_mock.call_count == 1
    # register_shutdown_save receives (buffer, path); path is whatever
    # default_session_path returned.
    args, _kw = register_mock.call_args
    assert args[0] is sentinel_buffer


# -----------------------------------------------------------------
# text_loop — buffer adoption
# -----------------------------------------------------------------


async def test_text_loop_appends_user_turn_to_buffer(monkeypatch):
    """A typed user turn lands on the buffer as a `role="user"` Turn."""
    buffer = ConversationBuffer()
    _make_input_script(monkeypatch, ["hello", EOFError()])
    _install_text_stream_tokens(monkeypatch, tokens=("reply",))

    from agent.loop import text_loop

    rc = await text_loop(buffer, ToolRegistry([]))
    assert rc == 0

    turns = list(buffer)
    user_turns = [t for t in turns if t.role == "user"]
    assert any(t.content == "hello" for t in user_turns)


async def test_text_loop_appends_assistant_turn_to_buffer(monkeypatch):
    """After a clean stream, the assistant's joined chunks land on the
    buffer as a `role="assistant"` Turn."""
    buffer = ConversationBuffer()
    _make_input_script(monkeypatch, ["hello", EOFError()])
    _install_text_stream_tokens(monkeypatch, tokens=("hi ", "there"))

    from agent.loop import text_loop

    await text_loop(buffer, ToolRegistry([]))

    turns = list(buffer)
    assistant_turns = [t for t in turns if t.role == "assistant"]
    assert len(assistant_turns) == 1
    assert assistant_turns[0].content == "hi there"


async def test_text_loop_passes_as_messages_to_claude(monkeypatch):
    """`stream_tokens` receives `buffer.as_messages()` output — the
    user turn is present at the exact shape Anthropic's SDK expects."""
    buffer = ConversationBuffer()
    _make_input_script(monkeypatch, ["ping", EOFError()])
    captured = _install_text_stream_tokens(monkeypatch, tokens=("pong",))

    from agent.loop import text_loop

    await text_loop(buffer, ToolRegistry([]))

    assert len(captured) == 1
    assert captured[0] == [{"role": "user", "content": "ping"}]


async def test_text_loop_mid_stream_failure_pops_last_user_turn(monkeypatch):
    """On a NetworkError mid-stream, the just-appended user Turn is
    popped so the buffer isn't desynced on the next attempt."""
    from agent.claude import NetworkError

    buffer = ConversationBuffer()
    _make_input_script(monkeypatch, ["first", EOFError()])
    _install_text_stream_tokens(monkeypatch, side_effect=NetworkError("boom"))

    from agent.loop import text_loop

    await text_loop(buffer, ToolRegistry([]))

    # The failed turn got popped → buffer is empty.
    turns = list(buffer)
    assert len(turns) == 0, f"expected 0 turns, got {[(t.role, t.content) for t in turns]}"


# -----------------------------------------------------------------
# voice_loop — buffer adoption
# -----------------------------------------------------------------


async def test_voice_loop_appends_user_turn_to_buffer(monkeypatch):
    """Phase 4 user-Turn append via the voice path: STT transcript
    lands on the buffer as a `role="user"` Turn."""
    buffer = ConversationBuffer()
    _install_voice_pipeline_mocks(
        monkeypatch,
        ptt_script=[
            ("yield", ptt.PTTEvent.PRESSED),
            ("yield", ptt.PTTEvent.RELEASED),
        ],
        stt_result="hi from voice",
    )

    from agent.loop import voice_loop

    # voice_loop exits code 2 when the PTT event stream exhausts
    # after the scripted events — that's the expected test-driven
    # termination for the voice_loop smoke tests here.
    await voice_loop(buffer, ToolRegistry([]))

    user_turns = [t for t in buffer if t.role == "user"]
    assert any(t.content == "hi from voice" for t in user_turns)


async def test_voice_loop_mid_stream_failure_pops_last_user_turn(monkeypatch):
    """On a NetworkError during Phase 5, the Phase-4-appended user
    Turn is popped — role-alternation parity for the next turn."""
    from agent.claude import NetworkError

    buffer = ConversationBuffer()
    _install_voice_pipeline_mocks(
        monkeypatch,
        ptt_script=[
            ("yield", ptt.PTTEvent.PRESSED),
            ("yield", ptt.PTTEvent.RELEASED),
        ],
        stt_result="user turn one",
        sentences=NetworkError("mid-stream drop"),
    )

    from agent.loop import voice_loop

    await voice_loop(buffer, ToolRegistry([]))

    # The failed user Turn got popped; buffer empty.
    assert list(buffer) == []


# -----------------------------------------------------------------
# Writer wiring (#78 via #101)
# -----------------------------------------------------------------


async def test_text_loop_fires_process_turn_for_memory_on_user_turn(monkeypatch):
    """After each user append, text_loop awaits `process_turn_for_memory`
    with `(db_path, user_text, prior_assistant=<previous assistant or None>,
    task_registry=_pending_tasks)`."""
    import agent.memory

    calls = []

    async def capture_ptm(db_path, user_turn, prior_assistant=None, *, task_registry=None):
        calls.append(
            {
                "db_path": db_path,
                "user_turn": user_turn,
                "prior_assistant": prior_assistant,
                "task_registry": task_registry,
            }
        )

        async def _done():
            pass

        task = asyncio.create_task(_done())
        await task
        return (None, task)

    monkeypatch.setattr("agent.loop.process_turn_for_memory", capture_ptm)

    buffer = ConversationBuffer()
    _make_input_script(monkeypatch, ["hello world", EOFError()])
    _install_text_stream_tokens(monkeypatch, tokens=("hi",))

    from agent.loop import text_loop

    await text_loop(buffer, ToolRegistry([]))

    assert len(calls) == 1
    assert calls[0]["user_turn"] == "hello world"
    assert calls[0]["prior_assistant"] is None  # first turn
    assert calls[0]["task_registry"] is agent.memory._pending_tasks


async def test_voice_loop_fires_process_turn_for_memory_with_prior_assistant(
    monkeypatch,
):
    """When the buffer already contains (user, assistant) Turns,
    voice_loop passes the assistant's content as `prior_assistant`
    for the next user turn's classifier call."""
    from agent.buffer import Turn

    buffer = ConversationBuffer()
    buffer.append(Turn(role="user", content="earlier"))
    buffer.append(Turn(role="assistant", content="earlier reply"))

    calls = []

    async def capture_ptm(db_path, user_turn, prior_assistant=None, *, task_registry=None):
        calls.append({"user_turn": user_turn, "prior_assistant": prior_assistant})

        async def _done():
            pass

        task = asyncio.create_task(_done())
        await task
        return (None, task)

    monkeypatch.setattr("agent.loop.process_turn_for_memory", capture_ptm)

    _install_voice_pipeline_mocks(
        monkeypatch,
        ptt_script=[
            ("yield", ptt.PTTEvent.PRESSED),
            ("yield", ptt.PTTEvent.RELEASED),
        ],
        stt_result="follow up",
    )

    from agent.loop import voice_loop

    await voice_loop(buffer, ToolRegistry([]))

    assert len(calls) >= 1
    first = calls[0]
    assert first["user_turn"] == "follow up"
    assert first["prior_assistant"] == "earlier reply"


# -----------------------------------------------------------------
# Classifier-task drain on exit
# -----------------------------------------------------------------


async def test_loop_drains_pending_classifier_tasks_on_exit(monkeypatch):
    """A classifier-ish task left in `_pending_tasks` at loop-exit
    time gets awaited to completion within the drain budget."""
    import agent.memory

    completed = asyncio.Event()

    async def fake_classifier_task():
        await asyncio.sleep(0.01)
        completed.set()

    async def spawning_ptm(db_path, user_turn, prior_assistant=None, *, task_registry=None):
        # Spawn a task INTO the registry so the drain can see it.
        task = asyncio.create_task(fake_classifier_task())
        agent.memory._pending_tasks.add(task)
        task.add_done_callback(agent.memory._pending_tasks.discard)
        return (None, task)

    monkeypatch.setattr("agent.loop.process_turn_for_memory", spawning_ptm)

    buffer = ConversationBuffer()
    _make_input_script(monkeypatch, ["ping", EOFError()])
    _install_text_stream_tokens(monkeypatch, tokens=("pong",))

    from agent.loop import text_loop

    await text_loop(buffer, ToolRegistry([]))

    # The drain in the outer finally should have awaited the task.
    assert completed.is_set()


async def test_loop_cancels_stragglers_on_drain_timeout(monkeypatch, caplog):
    """When `asyncio.wait_for` times out, the drain explicitly cancels
    stragglers and logs a WARNING."""
    import logging

    import agent.memory

    caplog.set_level(logging.WARNING, logger="agent.loop")

    # Patch wait_for to raise TimeoutError regardless of what's awaited.
    async def always_timeout(*_a, **_kw):
        raise TimeoutError

    monkeypatch.setattr("agent.loop.asyncio.wait_for", always_timeout)

    # Spawn a task that'd otherwise block forever.
    blocking = asyncio.create_task(asyncio.Event().wait())

    try:
        agent.memory._pending_tasks.add(blocking)
        blocking.add_done_callback(agent.memory._pending_tasks.discard)

        buffer = ConversationBuffer()
        _make_input_script(monkeypatch, ["ping", EOFError()])
        _install_text_stream_tokens(monkeypatch, tokens=("pong",))

        from agent.loop import text_loop

        await text_loop(buffer, ToolRegistry([]))

        # Let the just-cancel()ed task reach its final state; cancel()
        # only schedules — the task is still "cancelling" until it
        # yields to the event loop.
        with contextlib.suppress(asyncio.CancelledError):
            await blocking

        assert blocking.cancelled() or blocking.done()
        assert any("cancel after" in rec.message for rec in caplog.records)
    finally:
        if not blocking.done():
            blocking.cancel()
            with contextlib.suppress(asyncio.CancelledError, Exception):
                await blocking


# -----------------------------------------------------------------
# run() wiring
# -----------------------------------------------------------------


async def test_run_calls_init_session_state_once_on_audio_probe_failure(monkeypatch):
    """When voice probes fail, `run()` falls back to text_loop AND
    only calls `_init_session_state` once (no double-load)."""
    monkeypatch.setattr("sys.argv", ["agent"])
    monkeypatch.setenv("ANTHROPIC_API_KEY", "x")
    monkeypatch.setenv("DEEPGRAM_API_KEY", "x")
    monkeypatch.setenv("ELEVENLABS_API_KEY", "x")

    def failing_probe():
        raise audio.AudioDeviceUnavailable("no mic")

    monkeypatch.setattr("agent.audio.probe_input_device", failing_probe)
    monkeypatch.setattr("agent.audio.probe_output_device", lambda: None)

    init_calls = []
    sentinel_buffer = ConversationBuffer()

    def fake_init():
        init_calls.append(True)
        return sentinel_buffer

    monkeypatch.setattr("agent.loop._init_session_state", fake_init)

    captured_buffer = {}

    async def fake_text_loop(buffer, registry):
        captured_buffer["b"] = buffer
        return 0

    monkeypatch.setattr("agent.loop.text_loop", fake_text_loop)

    from agent.loop import run

    rc = await run()
    assert rc == 0
    assert len(init_calls) == 1
    assert captured_buffer["b"] is sentinel_buffer


# -----------------------------------------------------------------
# Subprocess integration test
# -----------------------------------------------------------------


def test_text_loop_session_and_writer_persist_across_restart(tmp_path):
    """End-to-end: typed "remember that X" + clean exit persists both
    session.json (ConversationBuffer snapshot) AND memory.db row with
    `source="explicit_cue"`. On restart, session.json is loaded and
    carries the Turn.

    The classifier is mocked inside the subprocess so no real Anthropic
    call fires. The explicit-cue path is deterministic and is the real
    AC-1 / AC-2 proof.
    """
    import json
    import subprocess
    import sys
    import textwrap
    from pathlib import Path as _Path

    repo_root = _Path(__file__).resolve().parents[1]
    data_dir = tmp_path / "friday-data"
    data_dir.mkdir()

    # Subprocess A: runs text_loop via run() with scripted stdin
    # ("remember that X", EOF). Writes session.json + memory.db to
    # tmp data dir.
    script_a = textwrap.dedent(
        f"""
        import asyncio
        import io
        import sys
        sys.path.insert(0, {str(repo_root)!r})

        # A missed mock must kill this child, not reach the network.
        from tests.network_guard import install_in_child
        install_in_child()

        # Pin get_data_dir to the tmp dir so the loop persists into
        # tmp_path, not the real user data dir. ``agent.memory`` and
        # ``agent.session`` import ``get_data_dir`` at module load,
        # so patching ``agent.paths`` alone is not enough — we must
        # override each module's own binding.
        from pathlib import Path
        _tmp = lambda: Path({str(data_dir)!r})
        import agent.paths
        agent.paths.get_data_dir = _tmp
        import agent.memory
        agent.memory.get_data_dir = _tmp
        import agent.session
        agent.session.get_data_dir = _tmp

        # Neutralize the classifier so no real Anthropic call fires.
        import agent.claude
        async def _noop_classifier(user_turn, prior_assistant=None):
            return None
        agent.claude.classify_turn_for_memory = _noop_classifier
        import agent.memory
        agent.memory.classify_turn_for_memory = _noop_classifier

        # Required key check: text branch only needs ANTHROPIC_API_KEY.
        import os
        os.environ["ANTHROPIC_API_KEY"] = "test-key"

        # Script stdin — one explicit-cue line, then EOF to exit.
        sys.stdin = io.StringIO(
            "please remember that FRIDAY uses SQLite for memory\\n"
        )

        # Mock the Anthropic streaming call so run() doesn't fire a
        # real HTTP request after we append the user turn.
        import agent.loop
        from agent.events import TextDelta, TurnEnd
        async def _fake_turn(messages, system, registry=None):
            yield TextDelta("noted")
            yield TurnEnd("end_turn")
        agent.loop.stream_turn = _fake_turn

        sys.argv = ["agent", "--text"]
        rc = asyncio.run(agent.loop.run())
        sys.exit(rc)
        """
    ).strip()

    result = subprocess.run(
        [sys.executable, "-I", "-c", script_a],
        capture_output=True,
        text=True,
        timeout=60,
    )
    assert result.returncode == 0, (
        f"subprocess A failed: stdout={result.stdout!r} stderr={result.stderr!r}"
    )

    # Verify session.json captured the user Turn.
    session_path = data_dir / "session.json"
    assert session_path.exists(), f"session.json not written to {data_dir}"
    payload = json.loads(session_path.read_text(encoding="utf-8"))
    user_turns = [t for t in payload.get("turns", []) if t.get("role") == "user"]
    assert any("FRIDAY uses SQLite for memory" in t.get("content", "") for t in user_turns), (
        f"session.json did not carry the user Turn: {payload}"
    )

    # The reply came from the scripted fake, not from anywhere else.
    assert [t["content"] for t in payload["turns"] if t["role"] == "assistant"] == ["noted"]

    # Verify memory.db captured the explicit-cue row.
    import sqlite3 as _sqlite3

    mem_path = data_dir / "memory.db"
    assert mem_path.exists(), f"memory.db not created at {mem_path}"
    conn = _sqlite3.connect(mem_path)
    try:
        rows = list(conn.execute("SELECT kind, content, metadata FROM memories ORDER BY id"))
    finally:
        conn.close()

    explicit_rows = [r for r in rows if '"source": "explicit_cue"' in (r[2] or "")]
    assert len(explicit_rows) >= 1, f"no explicit_cue row in memory.db; rows={rows}"
    assert "FRIDAY uses SQLite for memory" in explicit_rows[0][1]

    # Subprocess B: reload session.json via load_session; assert the
    # Turn comes back from disk.
    script_b = textwrap.dedent(
        f"""
        import sys
        sys.path.insert(0, {str(repo_root)!r})
        from pathlib import Path
        _tmp = lambda: Path({str(data_dir)!r})
        import agent.paths
        agent.paths.get_data_dir = _tmp
        import agent.session
        agent.session.get_data_dir = _tmp
        from agent.session import load_session, default_session_path
        buf = load_session(default_session_path())
        texts = [t.content for t in buf]
        print("|".join(texts))
        sys.exit(0 if any("FRIDAY uses SQLite" in t for t in texts) else 1)
        """
    ).strip()

    result_b = subprocess.run(
        [sys.executable, "-I", "-c", script_b],
        capture_output=True,
        text=True,
        timeout=30,
    )
    assert result_b.returncode == 0, (
        f"subprocess B failed to find persisted Turn: "
        f"stdout={result_b.stdout!r} stderr={result_b.stderr!r}"
    )


# =================================================================
# #108 — PTT-press barge-in (hold-to-talk), stale-PTT drain, --debug
# =================================================================


def _coordinated_ptt_gen(script):
    """Build an async generator that yields PTT events per a script
    supporting ``asyncio.Event`` coordination.

    Delegates to :func:`_scripted_async_gen`, which already supports
    the ``("yield", event)`` / ``("raise", exc)`` / ``("wait", event)``
    vocabulary. Kept as its own symbol so the #108 call sites read
    intent-first ("coordinated PTT generator").
    """
    return _scripted_async_gen(script)


def _install_108_voice_mocks(
    monkeypatch,
    *,
    ptt_script,
    stt_results,
    sentences=("ok.",),
    synth_result=(b"a",),
    on_detect_entered=None,
):
    """Voice-mode fakes tailored for the #108 tests.

    Returns ``captured_messages`` (same shape as
    ``_install_voice_pipeline_mocks``). Differences from the stock
    helper:

    * PTT generator supports the ``("wait", Event())`` action.
    * ``_fake_detect_barge_in`` fires ``on_detect_entered`` (an
      ``asyncio.Event`` or a callable) at SPEAKING entry so the test
      can time a PRESSED to land after SPEAKING.
    * Never fires a Flux-side barge-in on its own — only PTT-press
      force barge-ins exercise the path under test.
    """
    monkeypatch.setattr("agent.ptt.events", lambda: _coordinated_ptt_gen(ptt_script))
    monkeypatch.setattr("agent.audio.capture", lambda *a, **kw: _scripted_async_gen([]))
    monkeypatch.setattr("agent.audio.probe_input_device", lambda *a, **kw: None)
    monkeypatch.setattr("agent.audio.probe_output_device", lambda *a, **kw: None)

    stt_call_count = {"n": 0}

    async def _fake_transcribe(_chunks, _release):
        idx = stt_call_count["n"]
        stt_call_count["n"] += 1
        result = stt_results[idx]
        if isinstance(result, BaseException):
            raise result
        return result

    monkeypatch.setattr("agent.stt.transcribe", _fake_transcribe)

    captured_messages: list = []

    def _fake_stream_sentences(messages, _system):
        captured_messages.append([dict(m) for m in messages])
        return _scripted_async_gen([("yield", s) for s in sentences])

    monkeypatch.setattr("agent.loop.stream_sentences", _fake_stream_sentences)

    def _fake_synthesize(text_chunks):
        async def _passthrough():
            async for _ in text_chunks:
                pass
            for b in synth_result:
                yield b

        return _passthrough()

    monkeypatch.setattr("agent.tts.synthesize", _fake_synthesize)

    async def _fake_detect_barge_in(mic_chunks, barge_in_event, **_kw):
        async def _drain() -> None:
            async for _ in mic_chunks:
                pass

        drain_task = asyncio.create_task(_drain(), name="fake-detect-mic-drain")
        if on_detect_entered is not None:
            if callable(on_detect_entered):
                on_detect_entered()
            else:
                on_detect_entered.set()
        try:
            await asyncio.Event().wait()  # block until cancelled
        finally:
            if not drain_task.done():
                drain_task.cancel()
            with contextlib.suppress(asyncio.CancelledError, Exception):
                await drain_task

    monkeypatch.setattr("agent.stt.detect_barge_in", _fake_detect_barge_in)

    return captured_messages


async def test_voice_mode_ptt_press_during_speaking_fires_force_barge_in(monkeypatch, capsys):
    """#108 C2 test 1: a PRESSED during SPEAKING while still holding
    fires force barge-in, and the next turn captures WITHOUT a new
    PRESSED (hold-to-talk resume_capture). Deterministic coordination:
    turn 2's RELEASED only yields once turn 2's transcribe starts,
    proving Phase 1 was skipped.

    CR R1 F3: only turn 1's playback blocks (SPEAKING held open for
    the barge-in). Turn 2's playback completes normally so Phase 6
    runs for real — asserting [stopped] is absent proves turn 2 was
    not aborted by the fail-fast timeout.
    """
    _set_voice_argv(monkeypatch)
    _set_all_keys(monkeypatch)
    monkeypatch.setattr("agent.loop.load_dotenv", lambda: None)

    speaking_entered = asyncio.Event()
    turn2_transcribe_started = asyncio.Event()

    seen: list[tuple[TurnState, TurnState, str, object]] = []

    class _TappedMachine(TurnStateMachine):
        def __init__(self) -> None:
            super().__init__()
            self.on_change(lambda f, t, trig, p: seen.append((f, t, trig, p)))

    monkeypatch.setattr("agent.loop.TurnStateMachine", _TappedMachine)

    # Wire _fake_detect_barge_in so it signals SPEAKING entry, then the
    # ptt_script yields the triggering PRESSED. Turn 2's RELEASED
    # waits until turn 2's transcribe starts — only possible if Phase 1
    # was skipped via resume_capture.
    _install_108_voice_mocks(
        monkeypatch,
        ptt_script=[
            ("yield", ptt.PTTEvent.PRESSED),
            ("yield", ptt.PTTEvent.RELEASED),
            ("wait", speaking_entered),
            ("yield", ptt.PTTEvent.PRESSED),
            ("wait", turn2_transcribe_started),
            ("yield", ptt.PTTEvent.RELEASED),
        ],
        stt_results=["turn 1", "turn 2"],
        on_detect_entered=speaking_entered,
    )

    playback_calls = {"n": 0}

    async def _twophase_playback(chunks, *_a, **_kw):
        playback_calls["n"] += 1
        async for _ in chunks:
            pass
        if playback_calls["n"] == 1:
            await asyncio.Event().wait()  # hold turn 1 SPEAKING open

    monkeypatch.setattr("agent.audio.playback", _twophase_playback)

    # Wrap stt.transcribe (post-installer, so the _fake_transcribe is
    # what we wrap) to signal when the SECOND call starts — proving
    # resume_capture took the next turn straight into Phase 2 without
    # a fresh Phase-1 PRESSED wait.
    import agent.stt as _stt

    inner_transcribe = _stt.transcribe
    stt_calls = {"n": 0}

    async def _wrapping_transcribe(chunks, release):
        stt_calls["n"] += 1
        if stt_calls["n"] == 2:
            turn2_transcribe_started.set()
        return await inner_transcribe(chunks, release)

    monkeypatch.setattr("agent.stt.transcribe", _wrapping_transcribe)

    exit_code = await _run_voice_until_done(timeout=5.0)
    # Turn 2's playback completes normally, Phase 6 appends, next
    # Phase 1 sees the exhausted pump sentinel → clean exit 2.
    assert exit_code == 2
    out = capsys.readouterr().out
    assert "[barged in]" in out
    assert "[no speech]" not in out
    # F3: [stopped] would only appear if the fail-fast cancelled a
    # stuck second playback. Its absence proves turn 2 completed.
    assert "[stopped]" not in out

    edges = [(f, t, trig) for (f, t, trig, _p) in seen]
    assert (TurnState.SPEAKING, TurnState.BARGE_IN, "force") in edges

    (bargein_payload,) = [
        p for (f, t, _trig, p) in seen if f == TurnState.SPEAKING and t == TurnState.BARGE_IN
    ]
    assert isinstance(bargein_payload, BargeInEvent)
    assert bargein_payload.source == "force"
    assert stt_calls["n"] == 2
    assert playback_calls["n"] == 2, "turn 2 playback must run (hold-to-talk)"
    assert stt_calls["n"] == 2, (
        "turn 2 must transcribe without a fresh Phase-1 PRESSED (hold-to-talk)"
    )


async def test_voice_mode_ptt_tap_during_speaking_requires_fresh_pressed(monkeypatch, capsys):
    """#108 C2 test 2: a tap (PRESSED immediately followed by RELEASED)
    during SPEAKING fires force barge-in; the drain ends with held=False
    so the next turn's Phase 1 waits for a fresh PRESSED."""
    _set_voice_argv(monkeypatch)
    _set_all_keys(monkeypatch)
    monkeypatch.setattr("agent.loop.load_dotenv", lambda: None)

    speaking_entered = asyncio.Event()

    seen: list[tuple[TurnState, TurnState, str, object]] = []

    class _TappedMachine(TurnStateMachine):
        def __init__(self) -> None:
            super().__init__()
            self.on_change(lambda f, t, trig, p: seen.append((f, t, trig, p)))

    monkeypatch.setattr("agent.loop.TurnStateMachine", _TappedMachine)

    _install_108_voice_mocks(
        monkeypatch,
        ptt_script=[
            ("yield", ptt.PTTEvent.PRESSED),
            ("yield", ptt.PTTEvent.RELEASED),
            ("wait", speaking_entered),
            # tap during SPEAKING: press then release both land
            ("yield", ptt.PTTEvent.PRESSED),
            ("yield", ptt.PTTEvent.RELEASED),
        ],
        stt_results=["turn 1"],
        on_detect_entered=speaking_entered,
    )

    async def _slow_playback(chunks, *_a, **_kw):
        async for _ in chunks:
            pass
        await asyncio.Event().wait()

    monkeypatch.setattr("agent.audio.playback", _slow_playback)

    exit_code = await _run_voice_until_done(timeout=5.0)
    assert exit_code == 2
    out = capsys.readouterr().out
    assert "[barged in]" in out
    assert "[no speech]" not in out

    edges = [(f, t, trig) for (f, t, trig, _p) in seen]
    assert (TurnState.SPEAKING, TurnState.BARGE_IN, "force") in edges
    # After the tap, held=False, resume_capture False, so stt only ran once.


async def test_voice_mode_several_pairs_during_speaking_no_cascade(monkeypatch, capsys):
    """#108 C1 test 3a: several PRESSED/RELEASED pairs enqueued during
    SPEAKING end with the key released. No ``[no speech]`` cascade; one
    ``[barged in]``; Phase 1 waits normally for the next turn."""
    _set_voice_argv(monkeypatch)
    _set_all_keys(monkeypatch)
    monkeypatch.setattr("agent.loop.load_dotenv", lambda: None)

    speaking_entered = asyncio.Event()

    _install_108_voice_mocks(
        monkeypatch,
        ptt_script=[
            ("yield", ptt.PTTEvent.PRESSED),
            ("yield", ptt.PTTEvent.RELEASED),
            ("wait", speaking_entered),
            ("yield", ptt.PTTEvent.PRESSED),
            ("yield", ptt.PTTEvent.RELEASED),
            ("yield", ptt.PTTEvent.PRESSED),
            ("yield", ptt.PTTEvent.RELEASED),
            ("yield", ptt.PTTEvent.PRESSED),
            ("yield", ptt.PTTEvent.RELEASED),
        ],
        stt_results=["turn 1"],
        on_detect_entered=speaking_entered,
    )

    async def _slow_playback(chunks, *_a, **_kw):
        async for _ in chunks:
            pass
        await asyncio.Event().wait()

    monkeypatch.setattr("agent.audio.playback", _slow_playback)

    exit_code = await _run_voice_until_done(timeout=5.0)
    assert exit_code == 2
    out = capsys.readouterr().out
    assert out.count("[barged in]") == 1
    assert "[no speech]" not in out


async def test_voice_mode_several_pairs_during_speaking_held_resumes(monkeypatch, capsys):
    """#108 C2 test 3b: several PRESSED/RELEASED pairs during SPEAKING
    ending in a held PRESSED → hold-to-talk resumes capture.

    CR R1 F3: only turn 1's playback blocks. Turn 2's playback
    completes normally so Phase 6 runs; ``[stopped]`` must be absent
    (would signal a fail-fast cancel of a stuck second playback).
    """
    _set_voice_argv(monkeypatch)
    _set_all_keys(monkeypatch)
    monkeypatch.setattr("agent.loop.load_dotenv", lambda: None)

    speaking_entered = asyncio.Event()
    turn2_ready_to_release = asyncio.Event()

    _install_108_voice_mocks(
        monkeypatch,
        ptt_script=[
            ("yield", ptt.PTTEvent.PRESSED),
            ("yield", ptt.PTTEvent.RELEASED),
            ("wait", speaking_entered),
            ("yield", ptt.PTTEvent.PRESSED),
            ("yield", ptt.PTTEvent.RELEASED),
            ("yield", ptt.PTTEvent.PRESSED),  # triggering force press
            ("wait", turn2_ready_to_release),
            ("yield", ptt.PTTEvent.RELEASED),  # turn 2's eventual release
        ],
        stt_results=["turn 1", "turn 2"],
        on_detect_entered=speaking_entered,
    )

    playback_calls = {"n": 0}

    async def _twophase_playback(chunks, *_a, **_kw):
        playback_calls["n"] += 1
        async for _ in chunks:
            pass
        if playback_calls["n"] == 1:
            await asyncio.Event().wait()

    monkeypatch.setattr("agent.audio.playback", _twophase_playback)

    # Signal turn2_ready_to_release the moment the second transcribe starts.
    import agent.stt as _stt

    original_transcribe = _stt.transcribe
    stt_calls = {"n": 0}

    async def _wrapping_transcribe(chunks, release):
        stt_calls["n"] += 1
        if stt_calls["n"] == 2:
            turn2_ready_to_release.set()
        return await original_transcribe(chunks, release)

    monkeypatch.setattr("agent.stt.transcribe", _wrapping_transcribe)

    exit_code = await _run_voice_until_done(timeout=5.0)
    assert exit_code == 2
    out = capsys.readouterr().out
    assert out.count("[barged in]") == 1
    assert "[no speech]" not in out
    assert "[stopped]" not in out
    assert stt_calls["n"] == 2, "second turn must transcribe without a fresh Phase-1 PRESSED"
    assert playback_calls["n"] == 2, "turn 2 playback must run to completion"


async def test_voice_mode_press_during_thinking_cancels_before_speaking(monkeypatch, capsys):
    """#113 (test 1 — deliberate contract change over #108): a PRESSED
    during the pre-audio THINKING window now cancels the in-flight
    LLM + TTS pre-roll IMMEDIATELY as a THINKING-origin force
    barge-in. SPEAKING is never entered; no audio is ever produced.

    This REPLACES the prior #108-era test
    ``test_voice_mode_presses_during_thinking_fold_into_force_barge_in``,
    which asserted the opposite ("press sits in queue until SPEAKING
    entry, folds into force barge-in once Lily starts speaking"). #113
    changes that semantics; the old behaviour was called out in
    ADR-0005 Decision 6 as a v1 limit and is now resolved — see the
    ADR amendment dated 2026-12-22. The PR body for #113 enumerates
    this as a deliberate contract change.

    Assertions:

    * ``(THINKING, BARGE_IN, "force")`` fires.
    * ``(SPEAKING, _)`` is absent — Lily never starts speaking.
    * ``audio.playback`` observes no non-empty audio chunk.
    * No ``[no speech]`` cascade on the subsequent turn.
    """
    _set_voice_argv(monkeypatch)
    _set_all_keys(monkeypatch)
    monkeypatch.setattr("agent.loop.load_dotenv", lambda: None)

    thinking_entered = asyncio.Event()

    seen: list[tuple[TurnState, TurnState, str, object]] = []

    class _TappedMachine(TurnStateMachine):
        def __init__(self) -> None:
            super().__init__()
            self.on_change(lambda f, t, trig, p: seen.append((f, t, trig, p)))

    monkeypatch.setattr("agent.loop.TurnStateMachine", _TappedMachine)

    _install_108_voice_mocks(
        monkeypatch,
        ptt_script=[
            ("yield", ptt.PTTEvent.PRESSED),
            ("yield", ptt.PTTEvent.RELEASED),
            # Wait until stream_sentences has started (THINKING entry),
            # then press+release. With #113 the press watcher is alive
            # from THINKING entry, so the press fires immediately —
            # before the first chunk can land.
            ("wait", thinking_entered),
            ("yield", ptt.PTTEvent.PRESSED),
            ("yield", ptt.PTTEvent.RELEASED),
        ],
        stt_results=["turn 1"],
    )

    # Deterministic shape: block stream_sentences so no chunk can ever
    # reach ``_mark_first_chunk``. Firing ``thinking_entered`` at call
    # time lets the ptt_script yield the THINKING-era press; the
    # async-generator body then awaits a never-set event so the race
    # resolves purely via ``barge_in_waiter_pre`` (press-watcher →
    # barge_in_event) vs. ``playback_task``'s empty-stream path.
    blocker = asyncio.Event()

    async def _blocking_sentence_gen():
        await blocker.wait()
        yield "unreachable"

    def _blocking_stream_sentences(_messages, _system):
        thinking_entered.set()
        return _blocking_sentence_gen()

    monkeypatch.setattr("agent.loop.stream_sentences", _blocking_stream_sentences)

    # Count non-empty chunks observed by playback so we can assert
    # "no audio ever played".
    audible_chunks = {"n": 0}

    async def _playback_counts_audible(chunks, *_a, **_kw):
        async for chunk in chunks:
            if chunk:
                audible_chunks["n"] += 1

    monkeypatch.setattr("agent.audio.playback", _playback_counts_audible)

    exit_code = await _run_voice_until_done(timeout=5.0)
    # After the THINKING-origin cancel, the per-turn drain pops the
    # trailing RELEASED (held=False → resume_capture=False). Phase 1
    # sees the pump sentinel next → return 2.
    assert exit_code == 2
    out = capsys.readouterr().out
    assert "[no speech]" not in out, "THINKING-era presses must not cascade as [no speech]"
    assert out.count("[barged in]") == 1

    edges = [(f, t, trig) for (f, t, trig, _p) in seen]
    assert (TurnState.THINKING, TurnState.BARGE_IN, "force") in edges, (
        f"THINKING-era press must fire THINKING -> BARGE_IN with force; saw edges {edges!r}"
    )
    assert not any(f == TurnState.SPEAKING or t == TurnState.SPEAKING for (f, t, _trig) in edges), (
        f"SPEAKING must never be entered when the press lands before first chunk; "
        f"saw edges {edges!r}"
    )
    assert audible_chunks["n"] == 0, (
        f"no audio must play on a THINKING-origin cancel; observed {audible_chunks['n']} chunks"
    )

    # The BargeInEvent payload carries source="force".
    (bargein_payload,) = [
        p for (f, t, _trig, p) in seen if f == TurnState.THINKING and t == TurnState.BARGE_IN
    ]
    assert isinstance(bargein_payload, BargeInEvent)
    assert bargein_payload.source == "force"


async def test_voice_mode_thinking_press_closes_sentence_iter(monkeypatch, capsys):
    """#113: on a THINKING-origin cancel, the inner finally awaits
    ``sentence_iter.aclose()`` so the stream_turn caller contract is
    honored and the LLM stream tears down synchronously (not via GC).
    """
    _set_voice_argv(monkeypatch)
    _set_all_keys(monkeypatch)
    monkeypatch.setattr("agent.loop.load_dotenv", lambda: None)

    thinking_entered = asyncio.Event()
    aclose_counts: list[bool] = []

    _install_108_voice_mocks(
        monkeypatch,
        ptt_script=[
            ("yield", ptt.PTTEvent.PRESSED),
            ("yield", ptt.PTTEvent.RELEASED),
            ("wait", thinking_entered),
            ("yield", ptt.PTTEvent.PRESSED),
            ("yield", ptt.PTTEvent.RELEASED),
        ],
        stt_results=["turn 1"],
    )

    import agent.loop as _loop

    original_stream = _loop.stream_sentences

    def _tracked_stream(messages, system):
        thinking_entered.set()
        inner = original_stream(messages, system)
        return _TrackedAsyncGen(inner, aclose_counts)

    monkeypatch.setattr("agent.loop.stream_sentences", _tracked_stream)

    async def _slow_playback(chunks, *_a, **_kw):
        async for _ in chunks:
            pass
        await asyncio.Event().wait()

    monkeypatch.setattr("agent.audio.playback", _slow_playback)

    exit_code = await _run_voice_until_done(timeout=5.0)
    assert exit_code == 2
    _ = capsys.readouterr()
    assert aclose_counts == [True], (
        "sentence_iter.aclose() must be awaited exactly once on a "
        f"THINKING-origin cancel; tracker={aclose_counts!r}"
    )


async def test_voice_mode_thinking_press_hold_resumes_capture(monkeypatch, capsys):
    """#113 (test 2): a THINKING-era PRESSED that stays held fires the
    THINKING-origin cancel AND rolls into hold-to-talk — the next turn
    skips Phase 1 and records immediately. Deterministic: turn 2's
    RELEASED only lands once turn 2's transcribe starts, proving Phase 1
    was skipped.
    """
    _set_voice_argv(monkeypatch)
    _set_all_keys(monkeypatch)
    monkeypatch.setattr("agent.loop.load_dotenv", lambda: None)

    thinking_entered = asyncio.Event()
    turn2_transcribe_started = asyncio.Event()

    seen: list[tuple[TurnState, TurnState, str, object]] = []

    class _TappedMachine(TurnStateMachine):
        def __init__(self) -> None:
            super().__init__()
            self.on_change(lambda f, t, trig, p: seen.append((f, t, trig, p)))

    monkeypatch.setattr("agent.loop.TurnStateMachine", _TappedMachine)

    _install_108_voice_mocks(
        monkeypatch,
        ptt_script=[
            ("yield", ptt.PTTEvent.PRESSED),
            ("yield", ptt.PTTEvent.RELEASED),
            ("wait", thinking_entered),
            ("yield", ptt.PTTEvent.PRESSED),  # held — triggers THINKING cancel
            ("wait", turn2_transcribe_started),
            ("yield", ptt.PTTEvent.RELEASED),  # user's eventual release of hold
        ],
        stt_results=["turn 1", "turn 2"],
    )

    import agent.loop as _loop

    original_stream = _loop.stream_sentences

    stream_calls = {"n": 0}

    def _instrumented_stream(messages, system):
        stream_calls["n"] += 1
        # Only fire thinking_entered on turn 1 so turn 2's stream can
        # complete cleanly.
        if stream_calls["n"] == 1:
            thinking_entered.set()
        return original_stream(messages, system)

    monkeypatch.setattr("agent.loop.stream_sentences", _instrumented_stream)

    playback_calls = {"n": 0}

    async def _twophase_playback(chunks, *_a, **_kw):
        playback_calls["n"] += 1
        async for _ in chunks:
            pass
        if playback_calls["n"] == 1:
            await asyncio.Event().wait()  # keep turn 1's pre-roll open

    monkeypatch.setattr("agent.audio.playback", _twophase_playback)

    import agent.stt as _stt

    inner_transcribe = _stt.transcribe
    stt_calls = {"n": 0}

    async def _wrapping_transcribe(chunks, release):
        stt_calls["n"] += 1
        if stt_calls["n"] == 2:
            turn2_transcribe_started.set()
        return await inner_transcribe(chunks, release)

    monkeypatch.setattr("agent.stt.transcribe", _wrapping_transcribe)

    exit_code = await _run_voice_until_done(timeout=5.0)
    assert exit_code == 2
    out = capsys.readouterr().out
    assert "[barged in]" in out
    assert "[no speech]" not in out
    assert "[stopped]" not in out

    edges = [(f, t, trig) for (f, t, trig, _p) in seen]
    assert (TurnState.THINKING, TurnState.BARGE_IN, "force") in edges, (
        f"THINKING-origin force barge-in must fire; saw edges {edges!r}"
    )
    assert stt_calls["n"] == 2, (
        "turn 2 must transcribe without a fresh Phase-1 PRESSED (hold-to-talk from THINKING)"
    )
    assert playback_calls["n"] == 2, "turn 2 playback must run after the hold-to-talk resume"


async def test_voice_mode_thinking_press_tap_returns_to_listening(monkeypatch, capsys):
    """#113 (test 3): a tap (PRESSED immediately followed by RELEASED)
    during THINKING fires the THINKING-origin cancel; the drain ends
    with held=False so the next Phase 1 waits for a fresh PRESSED.
    No ``[no speech]`` cascade.
    """
    _set_voice_argv(monkeypatch)
    _set_all_keys(monkeypatch)
    monkeypatch.setattr("agent.loop.load_dotenv", lambda: None)

    thinking_entered = asyncio.Event()

    seen: list[tuple[TurnState, TurnState, str, object]] = []

    class _TappedMachine(TurnStateMachine):
        def __init__(self) -> None:
            super().__init__()
            self.on_change(lambda f, t, trig, p: seen.append((f, t, trig, p)))

    monkeypatch.setattr("agent.loop.TurnStateMachine", _TappedMachine)

    _install_108_voice_mocks(
        monkeypatch,
        ptt_script=[
            ("yield", ptt.PTTEvent.PRESSED),
            ("yield", ptt.PTTEvent.RELEASED),
            ("wait", thinking_entered),
            ("yield", ptt.PTTEvent.PRESSED),
            ("yield", ptt.PTTEvent.RELEASED),
        ],
        stt_results=["turn 1"],
    )

    import agent.loop as _loop

    original_stream = _loop.stream_sentences

    def _instrumented_stream(messages, system):
        thinking_entered.set()
        return original_stream(messages, system)

    monkeypatch.setattr("agent.loop.stream_sentences", _instrumented_stream)

    async def _slow_playback(chunks, *_a, **_kw):
        async for _ in chunks:
            pass
        await asyncio.Event().wait()

    monkeypatch.setattr("agent.audio.playback", _slow_playback)

    exit_code = await _run_voice_until_done(timeout=5.0)
    # After the tap-triggered THINKING cancel, drain pops the trailing
    # RELEASED (held=False → resume_capture=False). Phase 1 next sees
    # the pump sentinel → return 2.
    assert exit_code == 2
    out = capsys.readouterr().out
    assert out.count("[barged in]") == 1
    assert "[no speech]" not in out
    assert "[stopped]" not in out

    edges = [(f, t, trig) for (f, t, trig, _p) in seen]
    assert (TurnState.THINKING, TurnState.BARGE_IN, "force") in edges
    # BARGE_IN -> LISTENING fires after the inner finally; the machine
    # then returns to LISTENING and waits.
    assert (TurnState.BARGE_IN, TurnState.LISTENING, "loop") in edges


async def test_voice_mode_thinking_press_same_tick_as_first_chunk(monkeypatch, capsys):
    """#113 (test 4, same-tick tie half): when the press-watcher's
    ``set()`` and the first-chunk landing hit the SAME scheduling
    slice, ``asyncio.wait`` returns with both ``barge_in_waiter_pre``
    and ``first_chunk_waiter`` in ``pre_done``. ``voice_loop``'s
    explicit order of checks puts barge-in first, so the
    THINKING-origin cancel wins; SPEAKING is never entered.

    The companion deterministic test below
    (``test_voice_mode_thinking_press_boundary_after_wait_returns``)
    forces the OTHER reachable interleaving: ``pre_done`` contains
    only ``first_chunk_waiter`` and ``barge_in_event`` has been set
    after the wait snapshot but before ``voice_loop`` inspects it.
    The ``is_set()`` check in ``loop.py`` catches that case; without
    it the SPEAKING-entry clear in ``turn_state.py:211`` would wipe
    the press silently.
    """
    _set_voice_argv(monkeypatch)
    _set_all_keys(monkeypatch)
    monkeypatch.setattr("agent.loop.load_dotenv", lambda: None)

    seen: list[tuple[TurnState, TurnState, str, object]] = []

    class _TappedMachine(TurnStateMachine):
        def __init__(self) -> None:
            super().__init__()
            self.on_change(lambda f, t, trig, p: seen.append((f, t, trig, p)))

    monkeypatch.setattr("agent.loop.TurnStateMachine", _TappedMachine)

    _install_108_voice_mocks(
        monkeypatch,
        ptt_script=[
            ("yield", ptt.PTTEvent.PRESSED),
            ("yield", ptt.PTTEvent.RELEASED),
            # Pre-queue a press+release pair BEFORE stream_sentences
            # starts, so the press watcher's dequeue and the first-chunk
            # arrival race in the same scheduling sweep. No ``wait``
            # barrier here — maximum opportunity for a same-tick tie.
            ("yield", ptt.PTTEvent.PRESSED),
            ("yield", ptt.PTTEvent.RELEASED),
        ],
        stt_results=["turn 1"],
    )

    # Count audible chunks so the test can assert the first-chunk
    # gate (post-review fix 2): on a THINKING-origin cancel, no PCM
    # ever reaches playback.
    audible_chunks = {"n": 0}

    async def _counting_playback(chunks, *_a, **_kw):
        async for chunk in chunks:
            if chunk:
                audible_chunks["n"] += 1
        await asyncio.Event().wait()

    monkeypatch.setattr("agent.audio.playback", _counting_playback)

    exit_code = await _run_voice_until_done(timeout=5.0)
    assert exit_code == 2
    out = capsys.readouterr().out
    # Exactly one barge-in, no cascade.
    assert out.count("[barged in]") == 1
    assert "[no speech]" not in out

    edges = [(f, t, trig) for (f, t, trig, _p) in seen]
    barge_in_edges = [(f, t, trig) for (f, t, trig) in edges if t == TurnState.BARGE_IN]
    assert len(barge_in_edges) == 1, (
        f"expected exactly one BARGE_IN transition; saw {barge_in_edges!r}"
    )
    # The tie resolves to THINKING-origin per voice_loop's check order.
    assert barge_in_edges[0] == (TurnState.THINKING, TurnState.BARGE_IN, "force")
    assert not any(t == TurnState.SPEAKING for (_f, t, _trig) in edges), (
        f"SPEAKING must never be entered on a THINKING-origin cancel; edges={edges!r}"
    )
    # Zero-audio guarantee — the first-chunk gate keeps PCM out of
    # playback until the SPEAKING decision runs.
    assert audible_chunks["n"] == 0, (
        f"no audio must play on a THINKING-origin cancel; observed {audible_chunks['n']} chunks"
    )


async def test_voice_mode_thinking_press_boundary_after_wait_returns(monkeypatch, capsys):
    """#113 (test 4, boundary half — reachable): the press watcher's
    ``barge_in_event.set()`` can run between ``asyncio.wait`` snapshot-
    ing ``pre_done`` and ``voice_loop`` resuming on the line below,
    because ``asyncio.wait``'s own internal awaits are scheduling
    points the watcher can land on. ``voice_loop`` guards this with a
    synchronous ``is_set()`` check immediately before
    ``machine.transition(TurnState.SPEAKING, ...)``.

    This test forces the branch deterministically: a thin shim around
    ``asyncio.wait`` detects the pre-roll call (by the task name
    ``"voice-loop-barge-in-waiter-pre"``), awaits the real wait, and
    if only ``first_chunk_waiter`` is in the ``done`` set, fires
    ``machine.barge_in_event.set()`` (writing ``"force"`` into the
    source slot first, so ``voice_loop``'s payload construction mirrors
    a natural press) before returning — exactly the interleaving the
    ``is_set()`` branch is written to catch.

    Assertions: exactly one BARGE_IN edge, ``(THINKING, BARGE_IN,
    "force")``, SPEAKING never entered, ``[barged in]`` exactly once.
    """
    _set_voice_argv(monkeypatch)
    _set_all_keys(monkeypatch)
    monkeypatch.setattr("agent.loop.load_dotenv", lambda: None)

    seen: list[tuple[TurnState, TurnState, str, object]] = []
    machine_slot: list[TurnStateMachine] = []

    class _TappedMachine(TurnStateMachine):
        def __init__(self) -> None:
            super().__init__()
            self.on_change(lambda f, t, trig, p: seen.append((f, t, trig, p)))
            machine_slot.append(self)

    monkeypatch.setattr("agent.loop.TurnStateMachine", _TappedMachine)

    # Capture ``barge_in_source`` via the press-watcher spawn so the
    # shim can write "force" into the real one-slot list the voice_loop
    # is using — matching what the natural press watcher would do.
    source_slot: list[list[str]] = []

    import agent.loop as _loop

    original_watch = _loop._watch_press_mid_turn

    async def _recording_watch(queue, event, source):
        source_slot.append(source)
        await original_watch(queue, event, source)

    monkeypatch.setattr("agent.loop._watch_press_mid_turn", _recording_watch)

    original_wait = asyncio.wait

    async def _boundary_wait(futures, *args, **kwargs):
        names = {getattr(f, "get_name", lambda: "")() for f in futures}
        done, pending = await original_wait(futures, *args, **kwargs)
        if "voice-loop-barge-in-waiter-pre" in names:
            # Pre-roll call. If only first_chunk is done, fire the
            # press event AFTER the wait snapshot but BEFORE voice_loop
            # resumes — exactly the boundary race.
            first_chunk = next(
                (
                    f
                    for f in futures
                    if getattr(f, "get_name", lambda: "")() == "voice-loop-first-chunk-waiter"
                ),
                None,
            )
            pre_waiter = next(
                (
                    f
                    for f in futures
                    if getattr(f, "get_name", lambda: "")() == "voice-loop-barge-in-waiter-pre"
                ),
                None,
            )
            if first_chunk in done and pre_waiter not in done and machine_slot:
                if source_slot:
                    source_slot[0][0] = "force"
                machine_slot[0].barge_in_event.set()
        return (done, pending)

    monkeypatch.setattr("asyncio.wait", _boundary_wait)

    _install_108_voice_mocks(
        monkeypatch,
        ptt_script=[
            ("yield", ptt.PTTEvent.PRESSED),
            ("yield", ptt.PTTEvent.RELEASED),
        ],
        stt_results=["turn 1"],
        sentences=("ok.",),
        synth_result=(b"a",),
    )

    # Count audible chunks so we can still prove no audio played
    # (the SPEAKING transition would be the gate for playback feeding
    # audio to the user; taking the cancel path keeps audible_chunks
    # at zero because playback_task is cancelled before the chain
    # pulls a chunk).
    audible_chunks = {"n": 0}

    async def _playback_counts(chunks, *_a, **_kw):
        async for chunk in chunks:
            if chunk:
                audible_chunks["n"] += 1

    monkeypatch.setattr("agent.audio.playback", _playback_counts)

    exit_code = await _run_voice_until_done(timeout=5.0)
    assert exit_code == 2
    out = capsys.readouterr().out
    assert out.count("[barged in]") == 1
    assert "[no speech]" not in out

    edges = [(f, t, trig) for (f, t, trig, _p) in seen]
    barge_in_edges = [(f, t, trig) for (f, t, trig) in edges if t == TurnState.BARGE_IN]
    assert len(barge_in_edges) == 1, (
        f"expected exactly one BARGE_IN transition from the boundary branch; saw {barge_in_edges!r}"
    )
    assert barge_in_edges[0] == (TurnState.THINKING, TurnState.BARGE_IN, "force")
    assert not any(t == TurnState.SPEAKING for (_f, t, _trig) in edges), (
        f"SPEAKING must never be entered on a THINKING-origin cancel; edges={edges!r}"
    )
    # Post-review fix 2: zero-audio guarantee on the boundary branch.
    # Before the first-chunk gate landed, this assertion failed —
    # ``audio.playback`` would observe the first ``b"a"`` chunk before
    # ``voice_loop`` resumed to run the ``is_set()`` check and take
    # the cancel path. After the gate, ``_mark_first_chunk`` awaits
    # the gate before yielding, and ``playback_task`` is cancelled
    # while blocked on it.
    assert audible_chunks["n"] == 0, (
        f"first-chunk gate must keep PCM out of playback on the boundary branch; "
        f"observed {audible_chunks['n']} chunks"
    )


async def test_voice_mode_thinking_press_empty_stream_takes_cancel(monkeypatch, capsys):
    """#113 (post-review fix A): on the empty-stream path (synth
    produced no chunks so ``playback_task`` completes before any
    first chunk), a press that lands in the same scheduling slice
    must still take the THINKING-origin cancel path — NOT the
    ``[no reply]`` branch that would silently consume the press and
    leave ``_force_barge_in_this_turn`` False.

    Deterministic shape: the synth yields nothing, so
    ``playback_task`` becomes done naturally. A thin shim around
    ``asyncio.wait`` detects the pre-roll call (via the
    ``"voice-loop-barge-in-waiter-pre"`` task name), awaits the real
    wait, and if the done set contains only ``playback_task``, fires
    ``machine.barge_in_event.set()`` (writing ``"force"`` into the
    source slot first) before returning — exactly the interleaving
    that used to fall through to ``[no reply]``.

    Assertions: exactly one BARGE_IN edge ``(THINKING, BARGE_IN,
    "force")``, SPEAKING never entered on turn 1, ``[barged in]``
    printed once, ``[no reply]`` NEVER printed, and hold-to-talk
    resumes — turn 2 records (``stt.transcribe`` called a second
    time) without a fresh Phase-1 PRESSED. A ``_controlled_drain``
    shim pins turn 1's drain to ``(held=True, pump_dead=False)`` so
    the test asserts the ``resume_capture`` branch is reached: the
    shim-fired ``barge_in_event`` only sets ``_force_barge_in_this_turn``
    True, and without the drain shim a one-event PTT script would
    leave ``pump_dead=True`` on the real drain, suppressing the
    resume. Turn 2 uses a non-empty synth so SPEAKING runs cleanly
    and the second iteration exits normally when turn 3's Phase-1
    sees the pump sentinel.
    """
    _set_voice_argv(monkeypatch)
    _set_all_keys(monkeypatch)
    monkeypatch.setattr("agent.loop.load_dotenv", lambda: None)

    seen: list[tuple[TurnState, TurnState, str, object]] = []
    machine_slot: list[TurnStateMachine] = []

    class _TappedMachine(TurnStateMachine):
        def __init__(self) -> None:
            super().__init__()
            self.on_change(lambda f, t, trig, p: seen.append((f, t, trig, p)))
            machine_slot.append(self)

    monkeypatch.setattr("agent.loop.TurnStateMachine", _TappedMachine)

    source_slot: list[list[str]] = []

    import agent.loop as _loop

    original_watch = _loop._watch_press_mid_turn

    async def _recording_watch(queue, event, source):
        source_slot.append(source)
        await original_watch(queue, event, source)

    monkeypatch.setattr("agent.loop._watch_press_mid_turn", _recording_watch)

    original_wait = asyncio.wait
    shim_fired = {"n": 0}

    async def _empty_stream_wait(futures, *args, **kwargs):
        names = {getattr(f, "get_name", lambda: "")() for f in futures}
        done, pending = await original_wait(futures, *args, **kwargs)
        # Only fire once — on turn 1's pre-roll wait. Turn 2 has a
        # non-empty synth so first_chunk_waiter resolves naturally
        # (the condition below would reject that shape anyway).
        if "voice-loop-barge-in-waiter-pre" in names and shim_fired["n"] == 0:

            def _by_name(target):
                for f in futures:
                    if getattr(f, "get_name", lambda: "")() == target:
                        return f
                return None

            playback_task = _by_name("voice-loop-playback")
            first_chunk = _by_name("voice-loop-first-chunk-waiter")
            pre_waiter = _by_name("voice-loop-barge-in-waiter-pre")
            if (
                playback_task in done
                and first_chunk not in done
                and pre_waiter not in done
                and machine_slot
            ):
                if source_slot:
                    source_slot[0][0] = "force"
                machine_slot[0].barge_in_event.set()
                shim_fired["n"] += 1
        return (done, pending)

    monkeypatch.setattr("asyncio.wait", _empty_stream_wait)

    _install_108_voice_mocks(
        monkeypatch,
        ptt_script=[
            ("yield", ptt.PTTEvent.PRESSED),
            ("yield", ptt.PTTEvent.RELEASED),
        ],
        stt_results=["turn 1", "turn 2"],
        sentences=("ok.",),
        # Default (turn 1) synth is empty; the override below
        # produces one audible chunk on turn 2 so SPEAKING runs
        # cleanly and the test exits via turn 3's pump sentinel.
        synth_result=(),
    )

    # Per-turn varying synth: turn 1 stays empty (empty-stream race
    # under test); turn 2 produces one audible chunk so SPEAKING
    # runs cleanly and the loop advances past the resumed capture.
    synth_calls = {"n": 0}

    def _varying_synthesize(text_chunks):
        synth_calls["n"] += 1

        async def _passthrough():
            async for _ in text_chunks:
                pass
            if synth_calls["n"] >= 2:
                yield b"audible"

        return _passthrough()

    monkeypatch.setattr("agent.tts.synthesize", _varying_synthesize)

    # Shim the per-turn drain so turn 1 reports ``(held=True,
    # pump_dead=False)`` deterministically — exactly the state that
    # promotes to ``resume_capture=True``. The shim-fired
    # ``barge_in_event`` alone only sets ``_force_barge_in_this_turn``
    # True; without this drain override the real queue state (one
    # RELEASED + pump sentinel after the exhausted two-event script)
    # would leave ``pump_dead=True`` and suppress the resume, which
    # would hide whether this test exercises the resume path. Turn
    # 2's drain uses the real result so the pump-dead sentinel
    # cleanly ends the run.
    import agent.loop as _loop

    original_drain = _loop._drain_ptt_queue
    drain_calls = {"n": 0}

    def _controlled_drain(ptt_queue, held):
        drain_calls["n"] += 1
        real_result = original_drain(ptt_queue, held)
        if drain_calls["n"] == 1:
            return (True, False)
        return real_result

    monkeypatch.setattr("agent.loop._drain_ptt_queue", _controlled_drain)

    # Count stt.transcribe calls — proves turn 2 records via the
    # resume_capture path (no fresh Phase-1 PRESSED was delivered).
    import agent.stt as _stt

    inner_transcribe = _stt.transcribe
    stt_calls = {"n": 0}

    async def _counting_transcribe(chunks, release):
        stt_calls["n"] += 1
        return await inner_transcribe(chunks, release)

    monkeypatch.setattr("agent.stt.transcribe", _counting_transcribe)

    # Count audible chunks — zero on turn 1's cancel (gate never
    # opens); one on turn 2's normal SPEAKING path.
    audible_chunks = {"n": 0}

    async def _counting_playback(chunks, *_a, **_kw):
        async for chunk in chunks:
            if chunk:
                audible_chunks["n"] += 1

    monkeypatch.setattr("agent.audio.playback", _counting_playback)

    exit_code = await _run_voice_until_done(timeout=5.0)
    assert exit_code == 2
    out = capsys.readouterr().out
    assert out.count("[barged in]") == 1, (
        f"empty-stream press must fire the cancel path, not [no reply]; stdout was:\n{out!r}"
    )
    assert "[no reply]" not in out, (
        f"press on empty-stream must not fall through to [no reply]; stdout was:\n{out!r}"
    )

    edges = [(f, t, trig) for (f, t, trig, _p) in seen]
    barge_in_edges = [(f, t, trig) for (f, t, trig) in edges if t == TurnState.BARGE_IN]
    assert len(barge_in_edges) == 1, (
        f"expected exactly one BARGE_IN transition on the empty-stream path; saw {barge_in_edges!r}"
    )
    assert barge_in_edges[0] == (TurnState.THINKING, TurnState.BARGE_IN, "force")
    # SPEAKING is forbidden on turn 1 (cancel path); turn 2's
    # normal path enters SPEAKING once. So exactly one SPEAKING
    # entry across both turns, and never from THINKING on turn 1
    # (where we transitioned directly to BARGE_IN).
    speaking_entries = [(f, t, trig) for (f, t, trig) in edges if t == TurnState.SPEAKING]
    assert len(speaking_entries) == 1, (
        f"turn 1 cancel must skip SPEAKING; turn 2 enters it once. Saw {speaking_entries!r}"
    )
    # Hold-to-talk: turn 2's transcribe ran via resume_capture with
    # no fresh Phase-1 PRESSED. ``_fake_transcribe`` would IndexError
    # on the two-slot ``stt_results`` list if a third turn tried to
    # transcribe, so this assertion is tight on both ends.
    assert stt_calls["n"] == 2, (
        "turn 2 must transcribe without a fresh Phase-1 PRESSED (hold-to-talk after "
        f"a THINKING-origin cancel on the empty-stream path). Saw {stt_calls['n']} calls."
    )
    # Zero-audio invariant on the cancel path: turn 1 produced no
    # audible chunks (gate never opened). Turn 2's single audible
    # chunk is the expected normal-path emission.
    assert audible_chunks["n"] == 1, (
        "turn 1 cancel yields zero audio; turn 2 normal path yields one. "
        f"Saw {audible_chunks['n']}."
    )
    # Pump sentinel cleanly ends the run on turn 3's Phase 1.
    assert "[ptt] event stream ended at idle wait" in out


async def test_voice_mode_press_consumed_during_cleanup_promotes_force_barge_in(
    monkeypatch, capsys
):
    """#113 (post-review finding 1): a PRESSED consumed by
    ``_watch_press_mid_turn`` DURING the inner finally's cleanup
    awaits must still promote ``_force_barge_in_this_turn`` so
    hold-to-talk resumes on the next turn.

    The hoisted ``pressed`` check runs synchronously after
    ``asyncio.wait`` returns; a press that arrives on the queue
    AFTER that check (but before the inner finally finishes
    draining its await-ing children) used to be consumed by the
    watcher, set ``barge_in_event`` + ``source="force"``, and then
    silently die with the turn — ``no_reply`` had already been
    committed above and ``_force_barge_in_this_turn`` stayed False,
    so ``_drain_ptt_queue`` ran with ``held=False`` and
    ``resume_capture`` never fired.

    The post-finally check added for finding 1 folds the late
    press into the existing ``_force_barge_in_this_turn`` /
    ``_drain_ptt_queue`` / ``resume_capture`` path: no extra
    state transition, no duplicate BARGE_IN edge, no ``[barged in]``
    print — just promotion of the held state.

    Timing lever: an ``asyncio.wait`` shim detects the empty-stream
    pre-roll shape (pre_done == {playback_task}; first_chunk_waiter
    and barge_in_waiter_pre still pending) and schedules a
    ``loop.call_soon`` that sets ``barge_in_event`` + writes
    ``"force"`` into ``barge_in_source``. ``call_soon`` runs at the
    next event-loop tick, which is the first ``await`` in the
    empty-stream branch's cleanup (``await first_chunk_waiter`` or
    any inner-finally await) — AFTER the sync hoisted ``pressed``
    check has already evaluated ``False``. A ``_controlled_drain``
    shim pins turn 1's drain to ``(held=True, pump_dead=False)`` so
    the resume path is reachable deterministically — the shim-fired
    event alone only flips ``_force_barge_in_this_turn``; the drain
    still needs to report "key still held, pump alive" for
    ``resume_capture`` to fire.
    """
    _set_voice_argv(monkeypatch)
    _set_all_keys(monkeypatch)
    monkeypatch.setattr("agent.loop.load_dotenv", lambda: None)

    seen: list[tuple[TurnState, TurnState, str, object]] = []
    machine_slot: list[TurnStateMachine] = []

    class _TappedMachine(TurnStateMachine):
        def __init__(self) -> None:
            super().__init__()
            self.on_change(lambda f, t, trig, p: seen.append((f, t, trig, p)))
            machine_slot.append(self)

    monkeypatch.setattr("agent.loop.TurnStateMachine", _TappedMachine)

    source_slot: list[list[str]] = []

    import agent.loop as _loop

    original_watch = _loop._watch_press_mid_turn

    async def _recording_watch(queue, event, source):
        source_slot.append(source)
        await original_watch(queue, event, source)

    monkeypatch.setattr("agent.loop._watch_press_mid_turn", _recording_watch)

    original_wait = asyncio.wait
    shim_fired = {"n": 0}

    async def _press_during_cleanup_wait(futures, *args, **kwargs):
        names = {getattr(f, "get_name", lambda: "")() for f in futures}
        done, pending = await original_wait(futures, *args, **kwargs)
        # Only inject once, on turn 1's pre-roll.
        if "voice-loop-barge-in-waiter-pre" in names and shim_fired["n"] == 0:

            def _by_name(target):
                for f in futures:
                    if getattr(f, "get_name", lambda: "")() == target:
                        return f
                return None

            playback_task = _by_name("voice-loop-playback")
            first_chunk = _by_name("voice-loop-first-chunk-waiter")
            pre_waiter = _by_name("voice-loop-barge-in-waiter-pre")
            if (
                playback_task in done
                and first_chunk not in done
                and pre_waiter not in done
                and machine_slot
            ):

                def _set_event_and_source() -> None:
                    # Simulates what the real ``_watch_press_mid_turn``
                    # would do if it consumed a PRESSED between the
                    # sync hoisted check and the first inner-finally
                    # await. Runs at the next event-loop tick thanks
                    # to ``call_soon``, which is the next ``await``
                    # in voice_loop — AFTER the hoisted check.
                    if source_slot:
                        source_slot[0][0] = "force"
                    machine_slot[0].barge_in_event.set()

                asyncio.get_running_loop().call_soon(_set_event_and_source)
                shim_fired["n"] += 1
        return (done, pending)

    monkeypatch.setattr("asyncio.wait", _press_during_cleanup_wait)

    _install_108_voice_mocks(
        monkeypatch,
        ptt_script=[
            ("yield", ptt.PTTEvent.PRESSED),
            ("yield", ptt.PTTEvent.RELEASED),
        ],
        stt_results=["turn 1", "turn 2"],
        sentences=("ok.",),
        synth_result=(),  # turn 1 empty-stream
    )

    # Turn 2 non-empty so SPEAKING runs cleanly and the loop
    # advances past the resumed capture to turn 3's pump sentinel.
    synth_calls = {"n": 0}

    def _varying_synthesize(text_chunks):
        synth_calls["n"] += 1

        async def _passthrough():
            async for _ in text_chunks:
                pass
            if synth_calls["n"] >= 2:
                yield b"audible"

        return _passthrough()

    monkeypatch.setattr("agent.tts.synthesize", _varying_synthesize)

    # ``_install_108_voice_mocks`` doesn't mock ``audio.playback``,
    # so the real PortAudio path would hang headless CI. Stub it
    # with a plain async-for drain.
    async def _fake_playback(chunks, *_a, **_kw):
        async for _ in chunks:
            pass

    monkeypatch.setattr("agent.audio.playback", _fake_playback)

    # Shim the per-turn drain so turn 1 reports ``(held=True,
    # pump_dead=False)`` deterministically — the finding 1 fix only
    # flips ``_force_barge_in_this_turn``; ``resume_capture`` also
    # needs the drain to say "held + alive".
    original_drain = _loop._drain_ptt_queue
    drain_calls = {"n": 0}

    def _controlled_drain(ptt_queue, held):
        drain_calls["n"] += 1
        real_result = original_drain(ptt_queue, held)
        if drain_calls["n"] == 1:
            return (True, False)
        return real_result

    monkeypatch.setattr("agent.loop._drain_ptt_queue", _controlled_drain)

    # Count stt.transcribe — proves turn 2 records without a fresh
    # Phase-1 PRESSED. The hold-to-talk resume is the whole point.
    import agent.stt as _stt

    inner_transcribe = _stt.transcribe
    stt_calls = {"n": 0}

    async def _counting_transcribe(chunks, release):
        stt_calls["n"] += 1
        return await inner_transcribe(chunks, release)

    monkeypatch.setattr("agent.stt.transcribe", _counting_transcribe)

    exit_code = await _run_voice_until_done(timeout=5.0)
    assert exit_code == 2
    out = capsys.readouterr().out

    # The empty-stream path still runs: ``[no reply]`` prints once
    # for turn 1 because the press arrived AFTER the no_reply
    # decision had already committed. The post-finally promotion
    # does NOT roll back the empty-stream outcome — it only arms
    # hold-to-talk for the next turn.
    assert out.count("[no reply]") == 1, (
        "turn 1's empty-stream outcome stands; the post-finally fix is additive. "
        f"stdout was:\n{out!r}"
    )
    # No BARGE_IN edge: the finding 1 fix does NOT transition to
    # BARGE_IN. It just promotes ``_force_barge_in_this_turn`` so
    # the per-turn drain sees ``held=True``.
    edges = [(f, t, trig) for (f, t, trig, _p) in seen]
    barge_in_edges = [e for e in edges if e[1] == TurnState.BARGE_IN]
    assert len(barge_in_edges) == 0, (
        f"finding 1 must NOT add a BARGE_IN transition; saw {barge_in_edges!r}"
    )
    # And no duplicate ``[barged in]`` line either.
    assert "[barged in]" not in out, f"finding 1 must NOT print [barged in]; stdout was:\n{out!r}"
    # Hold-to-talk resume fired: turn 2 ran a second ``transcribe``
    # without a fresh Phase-1 PRESSED. ``_fake_transcribe`` would
    # IndexError on a third call so this assertion is tight at both
    # ends.
    assert stt_calls["n"] == 2, (
        "turn 2 must transcribe via resume_capture after the post-finally "
        f"promotion; saw {stt_calls['n']} calls."
    )
    # Pump sentinel cleanly ends the run on turn 3's Phase 1.
    assert "[ptt] event stream ended at idle wait" in out


async def test_voice_mode_thinking_press_preserves_pump_sentinel(monkeypatch, capsys):
    """#113 (test 6): the pump-dead sentinel is preserved through a
    THINKING-origin cancel. When the PTT iterator exhausts mid-turn,
    the per-turn drain requeues ``None`` so Phase 1's next
    ``ptt_queue.get()`` detects pump death and ``voice_loop`` returns
    code 2 cleanly.
    """
    _set_voice_argv(monkeypatch)
    _set_all_keys(monkeypatch)
    monkeypatch.setattr("agent.loop.load_dotenv", lambda: None)

    thinking_entered = asyncio.Event()

    _install_108_voice_mocks(
        monkeypatch,
        ptt_script=[
            ("yield", ptt.PTTEvent.PRESSED),
            ("yield", ptt.PTTEvent.RELEASED),
            ("wait", thinking_entered),
            ("yield", ptt.PTTEvent.PRESSED),
            # No RELEASED — pump exhausts after the triggering PRESSED.
        ],
        stt_results=["turn 1"],
    )

    import agent.loop as _loop

    original_stream = _loop.stream_sentences

    def _instrumented_stream(messages, system):
        thinking_entered.set()
        return original_stream(messages, system)

    monkeypatch.setattr("agent.loop.stream_sentences", _instrumented_stream)

    async def _slow_playback(chunks, *_a, **_kw):
        async for _ in chunks:
            pass
        await asyncio.Event().wait()

    monkeypatch.setattr("agent.audio.playback", _slow_playback)

    exit_code = await _run_voice_until_done(timeout=5.0)
    # Pump exhausts after the triggering PRESSED → Phase 1 sees
    # sentinel → return 2. The hold-to-talk resume MUST NOT happen
    # (resume_capture is gated on ``not pump_dead_after_drain``).
    assert exit_code == 2
    out = capsys.readouterr().out
    # The THINKING-origin barge-in happened, so [barged in] prints
    # once; pump-death triggers the "[ptt] event stream ended at idle
    # wait" line at the NEXT Phase 1.
    assert out.count("[barged in]") == 1
    assert "[ptt] event stream ended at idle wait" in out
    assert "[no speech]" not in out


async def test_voice_mode_thinking_press_pops_user_turn(monkeypatch, capsys):
    """#113 (test 7): on a THINKING-origin cancel the Phase-4 user
    Turn is popped (ADR-0005 Decision 5 v1 drop). No assistant Turn is
    appended (none was created). Buffer state is left clean for the
    next turn's role-alternation.

    Memory writer side-effects on the popped user turn are unchanged
    from the SPEAKING-origin barge-in path and tracked at #91 — out
    of scope for this test.
    """
    _set_voice_argv(monkeypatch)
    _set_all_keys(monkeypatch)
    monkeypatch.setattr("agent.loop.load_dotenv", lambda: None)

    thinking_entered = asyncio.Event()

    _install_108_voice_mocks(
        monkeypatch,
        ptt_script=[
            ("yield", ptt.PTTEvent.PRESSED),
            ("yield", ptt.PTTEvent.RELEASED),
            ("wait", thinking_entered),
            ("yield", ptt.PTTEvent.PRESSED),
            ("yield", ptt.PTTEvent.RELEASED),
        ],
        stt_results=["turn 1"],
    )

    import agent.loop as _loop

    original_stream = _loop.stream_sentences

    def _instrumented_stream(messages, system):
        thinking_entered.set()
        return original_stream(messages, system)

    monkeypatch.setattr("agent.loop.stream_sentences", _instrumented_stream)

    async def _slow_playback(chunks, *_a, **_kw):
        async for _ in chunks:
            pass
        await asyncio.Event().wait()

    monkeypatch.setattr("agent.audio.playback", _slow_playback)

    buffer = ConversationBuffer()
    # The autouse ``_neutralize_loop_wirings_101`` fixture already stubs
    # ``load_session`` + friends; re-point ``load_session`` at a
    # test-owned buffer so we can inspect it after ``run`` returns.
    monkeypatch.setattr(
        "agent.loop.load_session",
        lambda path: buffer,
    )

    exit_code = await _run_voice_until_done(timeout=5.0)
    assert exit_code == 2
    _ = capsys.readouterr()

    turns = list(buffer)
    # Phase 4 appended "turn 1" as user; the THINKING-origin cancel
    # popped it; no assistant turn was ever appended.
    assert turns == [], f"buffer should be empty after a THINKING-origin cancel; got {turns!r}"


async def test_voice_mode_build_messages_error_reaps_press_watcher(monkeypatch, capsys):
    """#113 (post-review finding 1b): a ``NetworkError`` raised from
    ``build_messages`` must not orphan the THINKING-entry press
    watcher. CodeRabbit's finding corrected the earlier verification:
    the inner ``finally`` at ``agent/loop.py:1241`` pairs with the
    NESTED ``try`` at ``agent/loop.py:1045`` (both at col 20) — NOT
    the outer ``try`` at ``agent/loop.py:978``. ``build_messages``
    (L1007) sits inside the outer try but BEFORE the nested try, so
    a raise there skips the inner finally entirely; the outer try
    has no ``finally``, so ``press_watcher_task`` (spawned at L993)
    would leak and keep blocking on ``ptt_queue.get()`` across the
    error-recovery boundary.

    Two reaping sites cover it:

    * The inner finally at L1241 reaps ``press_watcher_task`` via the
      ``not in phase5_tasks`` cancel+await block (L1337-1348) on any
      exception that happens INSIDE the nested L1045 try.
    * The per-turn finally at ``agent/loop.py:1617+`` reaps it
      structurally via the same ``_cancel_child`` + inline-await +
      ``_parent_cancel_landed`` pattern, BEFORE the drain, so a
      Phase-5 exception raised BEFORE the nested try (``build_messages``
      is the real case today) still cleans up.

    Either reap site alone is sufficient; this test fails only when
    BOTH are removed (falsification verified at commit time).

    CR R3 F3: ``done()`` alone is satisfied when the watcher returns
    naturally on the pump sentinel (``_watch_press_mid_turn`` puts it
    back and returns; ``task.cancelled()`` is False). Tightened:

    1. Script keeps the pump blocked past turn 1 with
       ``("wait", end_test)`` so no sentinel can reach the queue
       until the test fires it. The watcher cannot end by sentinel.
    2. A wrapped watcher signals ``watcher_awaiting`` the moment it
       is about to ``await ptt_queue.get()``. ``_flaky_build``
       awaits that signal before raising, so the watcher is proven
       to be blocked on ``ptt_queue.get()`` when ``NetworkError``
       lands — the only path for the task to end is cancellation.
    3. Assertion checks ``watchers_captured[0].cancelled()`` is True
       BEFORE firing ``end_test``, so the sentinel race the earlier
       test depended on can't mask a missing reap.
    """
    _set_voice_argv(monkeypatch)
    _set_all_keys(monkeypatch)
    monkeypatch.setattr("agent.loop.load_dotenv", lambda: None)

    import agent.loop as _loop
    from agent.claude import NetworkError

    build_calls = {"n": 0}
    watcher_awaiting = asyncio.Event()
    end_test = asyncio.Event()

    # Wrap the real ``_watch_press_mid_turn`` so the test sees the
    # moment it is about to block on ``ptt_queue.get()``. One
    # scheduler cycle after this set, the ``await`` is live — enough
    # of a barrier that cancelling the task is the only remaining
    # way for it to end.
    original_watcher = _loop._watch_press_mid_turn

    async def _instrumented_watcher(ptt_queue, barge_in_event, barge_in_source):
        watcher_awaiting.set()
        return await original_watcher(ptt_queue, barge_in_event, barge_in_source)

    monkeypatch.setattr("agent.loop._watch_press_mid_turn", _instrumented_watcher)

    # Capture every press-watcher task the loop spawns so we can
    # inspect ``.cancelled()`` on turn 1's watcher before the pump
    # sentinel ever arrives in the queue.
    watchers_captured: list[asyncio.Task] = []
    original_create_task = asyncio.create_task

    def _capturing_create_task(coro, *args, **kwargs):
        task = original_create_task(coro, *args, **kwargs)
        if kwargs.get("name") == "voice-loop-press-watcher":
            watchers_captured.append(task)
        return task

    monkeypatch.setattr("asyncio.create_task", _capturing_create_task)

    _install_108_voice_mocks(
        monkeypatch,
        ptt_script=[
            ("yield", ptt.PTTEvent.PRESSED),
            ("yield", ptt.PTTEvent.RELEASED),
            # Pump blocks here through the assertion window — no
            # sentinel can race the watcher's cancellation. End the
            # test by firing ``end_test``.
            ("wait", end_test),
        ],
        stt_results=["turn 1"],
    )

    async def _flaky_build(user, buffer, system, *, tool_schemas=()):
        build_calls["n"] += 1
        # Prove the watcher is actually blocked on
        # ``await ptt_queue.get()`` before the exception fires.
        await asyncio.wait_for(watcher_awaiting.wait(), timeout=2.0)
        # Let scheduler run so the watcher reaches the ``await``
        # inside ``original_watcher``'s first ``queue.get()``.
        await asyncio.sleep(0)
        await asyncio.sleep(0)
        raise NetworkError("build_messages crash on turn 1")

    monkeypatch.setattr("agent.loop.build_messages", _flaky_build)

    async def _fake_playback(chunks, *_a, **_kw):
        async for _ in chunks:
            pass

    monkeypatch.setattr("agent.audio.playback", _fake_playback)

    task = asyncio.create_task(_loop.run())
    # Wait for turn 1's watcher to be spawned and reach its first
    # await, then for the NetworkError recovery to complete — i.e.,
    # for the watcher to be reaped by one of the two sites. We can
    # detect "reaped" by awaiting the captured task directly: the
    # per-turn (or inner) finally's ``_cancel_child`` + ``await``
    # transitions it to CANCELLED.
    await asyncio.wait_for(watcher_awaiting.wait(), timeout=2.0)
    assert len(watchers_captured) == 1, (
        f"one press watcher must be spawned (only turn 1 reaches Phase 5); "
        f"got {len(watchers_captured)}"
    )
    watcher = watchers_captured[0]
    # The reap awaits the watcher after cancelling it, so the task
    # transitions to CANCELLED within a few scheduler cycles of
    # ``_flaky_build`` raising.
    try:
        await asyncio.wait_for(asyncio.shield(_wait_task(watcher)), timeout=2.0)
    except TimeoutError:
        pass
    # ASSERTION: watcher must be CANCELLED (not merely done), and
    # it must have reached that state BEFORE any pump sentinel
    # could race it. The pump is still blocked on ``end_test``, so
    # the only exit path for the watcher is via a reap site.
    assert watcher.cancelled(), (
        f"turn 1 watcher must be CANCELLED by a reap site before the "
        f"pump sentinel arrives; done={watcher.done()}, "
        f"cancelled={watcher.cancelled()}. If both reap sites were "
        f"removed, the watcher would still be blocked on ptt_queue.get() "
        f"and this assertion would fail."
    )

    # Let the script terminate so turn 2's Phase 1 sees the pump
    # sentinel and voice_loop returns 2.
    end_test.set()
    done, _pending = await asyncio.wait({task}, timeout=5.0)
    if task not in done:
        task.cancel()
        with contextlib.suppress(Exception):
            await task

    out = capsys.readouterr().out
    assert task in done, f"voice_loop must finish; stdout:\n{out!r}"
    assert task.result() == 2, (
        f"voice_loop must exit 2 (pump sentinel after end_test); "
        f"got {task.result()}, stdout:\n{out!r}"
    )
    assert "[net]" in out, f"turn 1 error must print [net]; stdout was:\n{out!r}"
    assert "[barged in]" not in out, f"no barge-in on the error recovery; stdout was:\n{out!r}"
    assert build_calls["n"] == 1, (
        f"build_messages must be called once (turn 1 raises, turn 2 sees pump sentinel); "
        f"got {build_calls['n']}"
    )


async def _wait_task(task: asyncio.Task) -> None:
    """Await ``task`` without propagating its exception/cancellation.

    Used by the tightened watcher-reap test to block until the
    captured watcher reaches a terminal state so the assertion can
    inspect ``.cancelled()`` directly.
    """
    try:
        await task
    except BaseException:
        pass


async def test_voice_mode_normal_path_first_chunk_opens_gate(monkeypatch, capsys):
    """#113 (post-review fix 2): on the normal SPEAKING path, the
    first-chunk gate opens and playback completes. This is the
    counterpart to the THINKING-origin cancel tests: no press, no
    cancel, first chunk is delivered to ``audio.playback``, playback
    drains the chain, and the turn completes cleanly.

    Observable guarantees: at least one non-empty chunk reaches
    playback, the SPEAKING edge fires, and no BARGE_IN fires.
    """
    _set_voice_argv(monkeypatch)
    _set_all_keys(monkeypatch)
    monkeypatch.setattr("agent.loop.load_dotenv", lambda: None)

    seen: list[tuple[TurnState, TurnState, str, object]] = []

    class _TappedMachine(TurnStateMachine):
        def __init__(self) -> None:
            super().__init__()
            self.on_change(lambda f, t, trig, p: seen.append((f, t, trig, p)))

    monkeypatch.setattr("agent.loop.TurnStateMachine", _TappedMachine)

    _install_108_voice_mocks(
        monkeypatch,
        ptt_script=[
            ("yield", ptt.PTTEvent.PRESSED),
            ("yield", ptt.PTTEvent.RELEASED),
        ],
        stt_results=["hello"],
        sentences=("Hi.",),
        synth_result=(b"ab", b"cd"),
    )

    audible_chunks = {"n": 0}

    async def _counting_playback(chunks, *_a, **_kw):
        async for chunk in chunks:
            if chunk:
                audible_chunks["n"] += 1

    monkeypatch.setattr("agent.audio.playback", _counting_playback)

    exit_code = await _run_voice_until_done(timeout=5.0)
    assert exit_code == 2
    out = capsys.readouterr().out
    assert "[barged in]" not in out, f"no press, no barge-in; stdout was:\n{out!r}"
    assert "[no speech]" not in out

    edges = [(f, t, trig) for (f, t, trig, _p) in seen]
    assert any(t == TurnState.SPEAKING for (_f, t, _trig) in edges), (
        f"SPEAKING must fire on the normal path; edges={edges!r}"
    )
    assert not any(t == TurnState.BARGE_IN for (_f, t, _trig) in edges), (
        f"no BARGE_IN on the normal path; edges={edges!r}"
    )
    # Gate opened on the SPEAKING decision: both chunks reach playback.
    assert audible_chunks["n"] == 2, (
        f"first-chunk gate must release once SPEAKING fires; got {audible_chunks['n']} chunks"
    )


async def test_voice_mode_sigint_stopped_drains_without_resume(monkeypatch, capsys):
    """#108 C1 test 5a: SIGINT-stopped path drains the queue; even
    with a held PRESSED sitting in the queue at error-recovery time,
    ``resume_capture`` stays False. #113's new press watcher (spawned
    at THINKING entry) would route a natural-timing held key onto the
    THINKING-origin barge-in path, so this test injects the held key
    directly into ``ptt_queue`` from a ``_drain_ptt_queue`` shim —
    the drain then observes exactly the "held key in queue on the
    error branch" state the #108 invariant is about."""
    _set_voice_argv(monkeypatch)
    _set_all_keys(monkeypatch)
    monkeypatch.setattr("agent.loop.load_dotenv", lambda: None)

    _install_108_voice_mocks(
        monkeypatch,
        ptt_script=[
            ("yield", ptt.PTTEvent.PRESSED),
            ("yield", ptt.PTTEvent.RELEASED),
        ],
        stt_results=["turn 1"],
    )

    # Shim the per-turn drain to report ``(held=True, pump_dead=False)``
    # deterministically — exactly the state that puts the #108
    # invariant on the hook: without the error-branch's
    # ``_force_barge_in_this_turn=False`` guard this would promote to
    # ``resume_capture=True`` and Phase 1 would skip into a second
    # ``stt.transcribe`` call. The real drain still runs beneath, so
    # any pump sentinel in the queue is preserved for the next
    # Phase 1 to see.
    import agent.loop as _loop

    original_drain = _loop._drain_ptt_queue
    drain_calls = {"n": 0}

    def _controlled_drain(ptt_queue, held):
        drain_calls["n"] += 1
        original_drain(ptt_queue, held)  # keep queue + sentinel coherent
        return (True, False)  # held=True, pump_dead=False

    monkeypatch.setattr("agent.loop._drain_ptt_queue", _controlled_drain)

    async def _raising_stream(_messages, _system):
        raise asyncio.CancelledError
        yield  # pragma: no cover — keeps generator shape

    def _raising_factory(messages, system):
        return _raising_stream(messages, system)

    monkeypatch.setattr("agent.loop.stream_sentences", _raising_factory)

    exit_code = await _run_voice_until_done(timeout=5.0)
    assert exit_code == 2
    out = capsys.readouterr().out
    assert "[stopped]" in out
    assert "[no speech]" not in out
    assert "[barged in]" not in out
    # Drain fired exactly once on the error turn, reported the
    # "held key still in queue" state, and resume_capture was NOT
    # promoted (no second transcribe fired — otherwise
    # ``_fake_transcribe`` would have IndexError'd on the one-slot
    # stt_results list).
    assert drain_calls["n"] == 1, f"drain calls: {drain_calls['n']}"


async def test_voice_mode_network_error_drains_without_resume(monkeypatch, capsys):
    """#108 C1 test 5b: NetworkError path drains + no resume, no
    cascade — with a held PRESSED sitting in the queue at error-
    recovery time. Same injection pattern as
    ``test_voice_mode_sigint_stopped_drains_without_resume``: the
    drain is wrapped to pre-inject a held PRESSED so the invariant
    ("``resume_capture`` stays False on the error branch even when
    the drain observes a held key") is exercised deterministically,
    without competing with the #113 press watcher for the natural-
    timing key."""
    _set_voice_argv(monkeypatch)
    _set_all_keys(monkeypatch)
    monkeypatch.setattr("agent.loop.load_dotenv", lambda: None)

    from agent.claude import NetworkError

    _install_108_voice_mocks(
        monkeypatch,
        ptt_script=[
            ("yield", ptt.PTTEvent.PRESSED),
            ("yield", ptt.PTTEvent.RELEASED),
        ],
        stt_results=["turn 1"],
    )

    import agent.loop as _loop

    original_drain = _loop._drain_ptt_queue
    drain_calls = {"n": 0}

    def _controlled_drain(ptt_queue, held):
        drain_calls["n"] += 1
        original_drain(ptt_queue, held)
        return (True, False)

    monkeypatch.setattr("agent.loop._drain_ptt_queue", _controlled_drain)

    async def _raising_stream(_messages, _system):
        raise NetworkError("mocked drop")
        yield  # pragma: no cover

    def _raising_factory(messages, system):
        return _raising_stream(messages, system)

    monkeypatch.setattr("agent.loop.stream_sentences", _raising_factory)

    exit_code = await _run_voice_until_done(timeout=5.0)
    assert exit_code == 2
    out = capsys.readouterr().out
    assert "[net]" in out
    assert "[no speech]" not in out
    assert "[barged in]" not in out
    assert drain_calls["n"] == 1, f"drain calls: {drain_calls['n']}"


async def test_voice_mode_flux_barge_in_never_resumes(monkeypatch, capsys):
    """#108 C2 test 6: a Flux-side barge-in (``source="flux"``) never
    triggers hold-to-talk resume, even if the key happens to be held
    at the time. Only ``source="force"`` promotes resume_capture."""
    _set_voice_argv(monkeypatch)
    _set_all_keys(monkeypatch)
    monkeypatch.setattr("agent.loop.load_dotenv", lambda: None)

    speaking_entered = asyncio.Event()

    async def _fire_flux_barge_in(event: asyncio.Event) -> None:
        # Fire the shared event immediately once detect_barge_in enters.
        event.set()

    seen: list[tuple[TurnState, TurnState, str, object]] = []

    class _TappedMachine(TurnStateMachine):
        def __init__(self) -> None:
            super().__init__()
            self.on_change(lambda f, t, trig, p: seen.append((f, t, trig, p)))

    monkeypatch.setattr("agent.loop.TurnStateMachine", _TappedMachine)

    # Use the generic voice_pipeline_mocks (supports barge_in callback).
    _install_voice_pipeline_mocks(
        monkeypatch,
        ptt_script=[
            ("yield", ptt.PTTEvent.PRESSED),
            ("yield", ptt.PTTEvent.RELEASED),
        ],
        stt_result="turn 1",
        sentences=("ok.",),
        barge_in=_fire_flux_barge_in,
    )

    async def _slow_playback(chunks, *_a, **_kw):
        async for _ in chunks:
            pass
        await asyncio.sleep(0.1)

    monkeypatch.setattr("agent.audio.playback", _slow_playback)

    _ = speaking_entered  # not needed here

    exit_code = await _run_voice_until_done(timeout=5.0)
    assert exit_code == 2
    out = capsys.readouterr().out
    assert "[barged in]" in out

    # Flux edge fires with trigger/source "flux".
    edges = [(f, t, trig) for (f, t, trig, _p) in seen]
    assert (TurnState.SPEAKING, TurnState.BARGE_IN, "flux") in edges
    (bargein_payload,) = [
        p for (f, t, _trig, p) in seen if f == TurnState.SPEAKING and t == TurnState.BARGE_IN
    ]
    assert isinstance(bargein_payload, BargeInEvent)
    assert bargein_payload.source == "flux"


async def test_watch_press_mid_turn_first_trigger_wins_flux():
    """#108 CR R2 F4 unit (renamed under #113): when ``barge_in_event``
    is already set (Flux won the race) and a PRESSED arrives, the press
    watcher returns WITHOUT touching the source slot. Flux barge-ins
    must not be relabeled ``"force"``."""
    from agent.loop import _watch_press_mid_turn

    q: asyncio.Queue[ptt.PTTEvent | None] = asyncio.Queue()
    barge_in_event = asyncio.Event()
    barge_in_event.set()  # Flux already fired
    barge_in_source: list[str] = ["flux"]

    q.put_nowait(ptt.PTTEvent.PRESSED)
    await asyncio.wait_for(
        _watch_press_mid_turn(q, barge_in_event, barge_in_source),
        timeout=1.0,
    )
    assert barge_in_source[0] == "flux", (
        f"a press after Flux barge-in must not relabel the source; saw {barge_in_source[0]!r}"
    )
    assert barge_in_event.is_set()
    assert q.empty(), "the press is consumed either way (no second pass needed)"


async def test_watch_press_mid_turn_event_unset_writes_force():
    """#108 CR R2 F4 unit (normal path, renamed under #113): when
    ``barge_in_event`` is not yet set, a PRESSED writes ``"force"``
    into the source and sets the event."""
    from agent.loop import _watch_press_mid_turn

    q: asyncio.Queue[ptt.PTTEvent | None] = asyncio.Queue()
    barge_in_event = asyncio.Event()
    barge_in_source: list[str] = ["flux"]

    q.put_nowait(ptt.PTTEvent.PRESSED)
    await asyncio.wait_for(
        _watch_press_mid_turn(q, barge_in_event, barge_in_source),
        timeout=1.0,
    )
    assert barge_in_source[0] == "force"
    assert barge_in_event.is_set()


async def test_voice_mode_press_after_flux_barge_in_stays_flux(monkeypatch, capsys):
    """#108 CR R2 F4 regression: Flux barge-in fires first, THEN a
    PRESSED (key still held) arrives. The watcher must leave the
    source as ``"flux"`` and must NOT resume capture — a press after
    Flux neither relabels the trigger nor promotes hold-to-talk.
    """
    _set_voice_argv(monkeypatch)
    _set_all_keys(monkeypatch)
    monkeypatch.setattr("agent.loop.load_dotenv", lambda: None)

    seen: list[tuple[TurnState, TurnState, str, object]] = []

    class _TappedMachine(TurnStateMachine):
        def __init__(self) -> None:
            super().__init__()
            self.on_change(lambda f, t, trig, p: seen.append((f, t, trig, p)))

    monkeypatch.setattr("agent.loop.TurnStateMachine", _TappedMachine)

    flux_fired = asyncio.Event()

    async def _fire_flux_barge_in(event: asyncio.Event) -> None:
        # Flux wins the race: set the shared event, then unblock the
        # ptt_script so it emits the PRESSED a moment later. The press
        # watcher dequeues that PRESSED, sees ``is_set()`` already, and
        # returns without touching the source slot.
        event.set()
        flux_fired.set()

    _install_voice_pipeline_mocks(
        monkeypatch,
        ptt_script=[
            ("yield", ptt.PTTEvent.PRESSED),
            ("yield", ptt.PTTEvent.RELEASED),
            ("wait", flux_fired),
            # Key still held when the press lands.
            ("yield", ptt.PTTEvent.PRESSED),
        ],
        stt_result="turn 1",
        sentences=("ok.",),
        barge_in=_fire_flux_barge_in,
    )

    async def _slow_playback(chunks, *_a, **_kw):
        async for _ in chunks:
            pass
        await asyncio.Event().wait()  # keep SPEAKING open until cancelled

    monkeypatch.setattr("agent.audio.playback", _slow_playback)

    import agent.stt as _stt

    inner_transcribe = _stt.transcribe
    stt_calls = {"n": 0}

    async def _counting_transcribe(chunks, release):
        stt_calls["n"] += 1
        return await inner_transcribe(chunks, release)

    monkeypatch.setattr("agent.stt.transcribe", _counting_transcribe)

    exit_code = await _run_voice_until_done(timeout=5.0)
    assert exit_code == 2
    out = capsys.readouterr().out
    assert "[barged in]" in out

    # The SPEAKING → BARGE_IN edge fires with trigger/source "flux",
    # not "force" — the late press did not relabel it.
    edges = [(f, t, trig) for (f, t, trig, _p) in seen]
    assert (TurnState.SPEAKING, TurnState.BARGE_IN, "flux") in edges, (
        f"Flux barge-in trigger must survive a late PRESSED; saw {edges!r}"
    )
    assert (TurnState.SPEAKING, TurnState.BARGE_IN, "force") not in edges
    (bargein_payload,) = [
        p for (f, t, _trig, p) in seen if f == TurnState.SPEAKING and t == TurnState.BARGE_IN
    ]
    assert isinstance(bargein_payload, BargeInEvent)
    assert bargein_payload.source == "flux"
    # No resume_capture → only turn 1 ever reached Phase 2.
    assert stt_calls["n"] == 1, (
        "press after Flux barge-in must not resume capture; "
        f"stt.transcribe fired {stt_calls['n']} times"
    )


async def test_voice_mode_drain_preserves_pump_sentinel(monkeypatch, capsys):
    """#108 C1 test 7: when the PTT stream ends while events are still
    queued, ``_drain_ptt_queue`` leaves the pump sentinel in the queue
    so Phase 1 still observes it and ``run()`` returns 2."""
    _set_voice_argv(monkeypatch)
    _set_all_keys(monkeypatch)
    monkeypatch.setattr("agent.loop.load_dotenv", lambda: None)

    # Use scripted gen that exhausts naturally. The per-turn drain
    # would run after the clean Phase 6 of turn 1; but by then the
    # pump has already seen generator exhaust and enqueued None. The
    # drain walks past any stale events, hits None, puts it back,
    # returns. Next iteration Phase 1 dequeues None → return 2.
    _install_108_voice_mocks(
        monkeypatch,
        ptt_script=[
            ("yield", ptt.PTTEvent.PRESSED),
            ("yield", ptt.PTTEvent.RELEASED),
            # extra stale events before exhaustion
            ("yield", ptt.PTTEvent.PRESSED),
            ("yield", ptt.PTTEvent.RELEASED),
        ],
        stt_results=["turn 1"],
    )

    async def _fast_playback(chunks, *_a, **_kw):
        async for _ in chunks:
            pass

    monkeypatch.setattr("agent.audio.playback", _fast_playback)

    exit_code = await _run_voice_until_done(timeout=5.0)
    assert exit_code == 2  # pump sentinel preserved; Phase 1 saw it
    out = capsys.readouterr().out
    # If the drain had swallowed the sentinel, voice_loop would hang
    # instead of returning 2 — the helper would fail fast with a
    # clear hang message. Reaching this assertion already proves the
    # sentinel survived the drain.
    assert "[no speech]" not in out


async def test_voice_mode_legit_press_after_clean_turn_is_not_dropped(monkeypatch, capsys):
    """#108 C1 test 8: a legit press enqueued AFTER the clean Phase-6
    end is not dropped — the next turn consumes it normally. Paced
    behind turn 1's per-turn drain so turn 2's events are fresh."""
    _set_voice_argv(monkeypatch)
    _set_all_keys(monkeypatch)
    monkeypatch.setattr("agent.loop.load_dotenv", lambda: None)

    turn1_drain_done = _signal_after_drain_n(monkeypatch, 1)
    _install_108_voice_mocks(
        monkeypatch,
        ptt_script=[
            ("yield", ptt.PTTEvent.PRESSED),
            ("yield", ptt.PTTEvent.RELEASED),
            ("wait", turn1_drain_done),
            ("yield", ptt.PTTEvent.PRESSED),
            ("yield", ptt.PTTEvent.RELEASED),
        ],
        stt_results=["turn 1", "turn 2"],
    )

    # ``_install_108_voice_mocks`` does not stub ``audio.playback`` (the
    # hold-to-talk tests need per-case control). Install a trivial one
    # that consumes the chunks and returns, so Phase 5 completes without
    # touching real audio.
    async def _fast_playback(chunks, *_a, **_kw):
        async for _ in chunks:
            pass

    monkeypatch.setattr("agent.audio.playback", _fast_playback)

    import agent.stt as _stt

    inner_transcribe = _stt.transcribe
    stt_calls = {"n": 0}

    async def _counting_transcribe(chunks, release):
        stt_calls["n"] += 1
        return await inner_transcribe(chunks, release)

    monkeypatch.setattr("agent.stt.transcribe", _counting_transcribe)

    exit_code = await _run_voice_until_done(timeout=5.0)
    assert exit_code == 2
    out = capsys.readouterr().out
    assert "[barged in]" not in out
    assert "[no speech]" not in out
    assert stt_calls["n"] == 2, "both turns must run — the second turn's press was not dropped"


async def test_debug_flag_sets_agent_logger_to_debug(monkeypatch):
    """#108 C3: ``--debug`` configures the ``agent`` logger at DEBUG.
    Without the flag, the ``agent`` logger stays unconfigured."""
    import logging as _logging

    # Without --debug: agent logger stays at whatever its current
    # effective level is (unset by our code).
    monkeypatch.setattr("sys.argv", ["python -m agent", "--text"])
    monkeypatch.setenv("ANTHROPIC_API_KEY", "test-anthropic")
    monkeypatch.setattr("agent.loop.load_dotenv", lambda: None)
    monkeypatch.setattr("builtins.input", MagicMock(side_effect=KeyboardInterrupt))

    agent_logger = _logging.getLogger("agent")
    # Reset to the default for a clean read.
    agent_logger.setLevel(_logging.NOTSET)

    from agent.loop import run

    await run()
    assert agent_logger.level == _logging.NOTSET, (
        "--debug absent: agent logger must stay unconfigured"
    )

    # With --debug: level becomes DEBUG.
    monkeypatch.setattr(
        "sys.argv",
        ["python -m agent", "--debug", "--text"],
    )
    monkeypatch.setattr("builtins.input", MagicMock(side_effect=KeyboardInterrupt))
    agent_logger.setLevel(_logging.NOTSET)

    await run()
    assert agent_logger.level == _logging.DEBUG, "--debug set: agent logger must be DEBUG"


async def test_debug_flag_works_with_memory_dispatch(monkeypatch, capsys):
    """#108 C3: ``--debug`` composes with the memory subcommand."""
    import logging as _logging

    monkeypatch.setattr("sys.argv", ["python -m agent", "--debug", "memory", "list"])
    monkeypatch.setattr("agent.loop.load_dotenv", lambda: None)

    async def _fake_memory_cli(args):
        return 0

    monkeypatch.setattr("agent.loop.run_memory_cli", _fake_memory_cli)

    agent_logger = _logging.getLogger("agent")
    agent_logger.setLevel(_logging.NOTSET)

    from agent.loop import run

    rc = await run()
    assert rc == 0
    assert agent_logger.level == _logging.DEBUG


async def test_drain_ptt_queue_tracks_held_state_and_preserves_sentinel():
    """#108 C1 unit: ``_drain_ptt_queue`` tracks PRESSED/RELEASED
    transitions, returns ``(held, pump_dead)``, preserves the pump
    ``None`` sentinel, and short-circuits on it (CR R1 F1)."""
    from agent.loop import _drain_ptt_queue

    q: asyncio.Queue[ptt.PTTEvent | None] = asyncio.Queue()
    for ev in (
        ptt.PTTEvent.RELEASED,
        ptt.PTTEvent.PRESSED,
        ptt.PTTEvent.RELEASED,
        ptt.PTTEvent.PRESSED,  # ends held
    ):
        q.put_nowait(ev)

    assert _drain_ptt_queue(q, held=False) == (True, False)
    assert q.empty()

    # Ending RELEASED:
    for ev in (
        ptt.PTTEvent.PRESSED,
        ptt.PTTEvent.RELEASED,
    ):
        q.put_nowait(ev)
    assert _drain_ptt_queue(q, held=True) == (False, False)
    assert q.empty()

    # Sentinel preserved. In production the pump enqueues None LAST
    # (after everything else has drained), so this mirrors that: a
    # PRESSED followed by None, nothing after. The drain consumes
    # PRESSED (held=True), sees None, puts None back and stops with
    # pump_dead=True.
    q.put_nowait(ptt.PTTEvent.PRESSED)
    q.put_nowait(None)
    held, pump_dead = _drain_ptt_queue(q, held=False)
    assert held is True  # held after first PRESSED
    assert pump_dead is True  # sentinel observed — pump is dead
    remaining = []
    while not q.empty():
        remaining.append(q.get_nowait())
    assert remaining == [None], f"only the pump sentinel must survive the drain; got {remaining!r}"


async def test_voice_mode_force_barge_in_with_dead_pump_does_not_resume(monkeypatch, capsys):
    """#108 CR R1 F1: a force barge-in whose per-turn drain finds the
    pump sentinel in the queue MUST NOT set ``resume_capture``.

    Without the fix, ``_drain_ptt_queue`` returned ``held=True`` even
    when it had re-queued the sentinel; ``resume_capture`` would skip
    Phase 1's sentinel check, start a doomed second capture with
    ``ptt_release`` already set (giving an empty transcript and a
    ``[no speech]`` line), and defer the fatal ``return 2`` by one
    turn. This test wires exactly that: a PRESSED during SPEAKING
    fires force barge-in with the key still held, and the PTT
    generator exhausts immediately after — producing the pump
    sentinel in the queue by drain time. ``run()`` must return 2
    with no second ``stt.transcribe`` call and no ``[no speech]``.
    """
    _set_voice_argv(monkeypatch)
    _set_all_keys(monkeypatch)
    monkeypatch.setattr("agent.loop.load_dotenv", lambda: None)

    speaking_entered = asyncio.Event()

    _install_108_voice_mocks(
        monkeypatch,
        ptt_script=[
            ("yield", ptt.PTTEvent.PRESSED),
            ("yield", ptt.PTTEvent.RELEASED),
            ("wait", speaking_entered),
            # Triggering force press, key held, then the generator
            # exhausts — pump enqueues its None sentinel before the
            # per-turn drain runs in voice_loop's finally.
            ("yield", ptt.PTTEvent.PRESSED),
        ],
        stt_results=["turn 1"],
        on_detect_entered=speaking_entered,
    )

    async def _slow_playback(chunks, *_a, **_kw):
        async for _ in chunks:
            pass
        await asyncio.Event().wait()  # hold SPEAKING open

    monkeypatch.setattr("agent.audio.playback", _slow_playback)

    # Count stt.transcribe calls — a second call means resume_capture
    # fired despite the dead pump (the bug).
    import agent.stt as _stt

    inner_transcribe = _stt.transcribe
    stt_calls = {"n": 0}

    async def _counting_transcribe(chunks, release):
        stt_calls["n"] += 1
        return await inner_transcribe(chunks, release)

    monkeypatch.setattr("agent.stt.transcribe", _counting_transcribe)

    exit_code = await _run_voice_until_done(timeout=5.0)
    assert exit_code == 2
    out = capsys.readouterr().out
    assert "[barged in]" in out
    assert "[no speech]" not in out
    assert stt_calls["n"] == 1, (
        "force barge-in with dead pump must not resume capture; "
        f"stt.transcribe fired {stt_calls['n']} times"
    )


async def test_cancel_child_and_parent_cancel_landed_child_only_returns_false():
    """#113 (post-review fix B): the ``_cancel_child`` + inline-await
    + ``_parent_cancel_landed`` trio must report ``False`` when only
    the child task is cancelled — no cancel was aimed at the parent.
    """
    from agent.loop import _cancel_child, _parent_cancel_landed

    async def _inner():
        try:
            await asyncio.sleep(10)
        except asyncio.CancelledError:
            raise

    child = asyncio.create_task(_inner(), name="cancel-reap-child-only")
    # Yield so the child actually starts running on the loop.
    await asyncio.sleep(0)

    before = _cancel_child(child)
    try:
        await child
    except asyncio.CancelledError:
        pass
    result = _parent_cancel_landed(before)

    assert result is False, f"child-only cancel must return False; got {result!r}"
    assert child.done(), "child must be reaped (done=True)"


async def test_cancel_child_and_parent_cancel_landed_parent_cancel_returns_true():
    """#113 (post-review fix B): the ``_cancel_child`` + inline-await
    + ``_parent_cancel_landed`` trio must report ``True`` when a cancel
    is aimed at the PARENT task while the parent is awaiting the child
    between the two calls. Comparing ``cancelling()`` before and after
    the await detects this; the caller ORs the return into
    ``parent_cancelled`` and re-raises ``CancelledError`` after the
    remaining cleanup has run.
    """
    from agent.loop import _cancel_child, _parent_cancel_landed

    saw_result: list[bool] = []
    parent_entered = asyncio.Event()

    async def _inner():
        await asyncio.sleep(10)

    async def _parent():
        child = asyncio.create_task(_inner(), name="cancel-reap-parent-cancel-child")
        await asyncio.sleep(0)
        parent_entered.set()
        try:
            before = _cancel_child(child)
            try:
                await child
            except asyncio.CancelledError:
                pass
            saw_result.append(_parent_cancel_landed(before))
        except asyncio.CancelledError:
            # The inline pattern must NOT re-raise on parent cancel —
            # the ``except asyncio.CancelledError: pass`` catches the
            # child's cancel, and ``_parent_cancel_landed`` returns
            # the flag so the caller can run remaining cleanup first.
            # If we get here, the inline pattern mis-implemented.
            saw_result.append(None)  # type: ignore[arg-type]
            raise

    parent = asyncio.create_task(_parent(), name="cancel-reap-parent")
    await parent_entered.wait()
    # Fire a cancel at the parent while it is inside the inline
    # ``await child`` (which just scheduled the child's cancel and
    # is about to await its termination).
    await asyncio.sleep(0)
    parent.cancel()
    with contextlib.suppress(asyncio.CancelledError):
        await parent

    assert saw_result == [True], (
        f"parent cancel during child reap must return True; tracker={saw_result!r}"
    )


async def test_voice_mode_parent_cancel_in_inner_finally_prints_stopped(monkeypatch, capsys):
    """#113 (post-review fix B integration): the inner finally's
    ``if parent_cancelled: raise asyncio.CancelledError`` path fires
    when a parent cancel lands during one of the inline-await
    cleanup sites. The outer ``except asyncio.CancelledError`` handler
    then prints ``[stopped]`` and the loop continues to Phase 1,
    where the pump sentinel ends the run with exit code 2.

    The ``_cancel_child`` / ``_parent_cancel_landed`` helpers' own
    pre-/post-await comparison is covered by the unit tests above;
    this integration test exercises the voice loop composition —
    the finally runs, sets ``parent_cancelled``, and the surrounding
    error-recovery path handles the re-raised ``CancelledError`` the
    same way a SIGINT at the same point would.

    Patches ``_parent_cancel_landed`` to return True on its first call
    so we can observe the re-raise deterministically without racing
    an external cancel against ``voice_loop``'s await —
    ``uncancel()`` then reports ``remaining == 0`` because no real
    cancel landed, which drives the ``[stopped]`` branch.
    """
    _set_voice_argv(monkeypatch)
    _set_all_keys(monkeypatch)
    monkeypatch.setattr("agent.loop.load_dotenv", lambda: None)

    import agent.loop as _loop

    original_landed = _loop._parent_cancel_landed
    landed_calls = {"n": 0}

    def _simulated_parent_cancel_landed(before):
        landed_calls["n"] += 1
        # Only override the first call so the inner finally's
        # ``if parent_cancelled`` branch fires once; subsequent
        # calls use the real comparison.
        if landed_calls["n"] == 1:
            return True
        return original_landed(before)

    monkeypatch.setattr("agent.loop._parent_cancel_landed", _simulated_parent_cancel_landed)

    # Empty synth so turn 1 takes the empty-stream path, where
    # ``barge_in_waiter_pre`` is still live when the inner finally
    # starts — exactly the helper-call site this test must exercise.
    # The SPEAKING clean-end path cancels ``barge_in_waiter_pre``
    # earlier so ``.done()`` short-circuits the helper call, which
    # is why this test uses an empty stream instead.
    _install_108_voice_mocks(
        monkeypatch,
        ptt_script=[
            ("yield", ptt.PTTEvent.PRESSED),
            ("yield", ptt.PTTEvent.RELEASED),
        ],
        stt_results=["turn 1"],
        synth_result=(),
    )

    # ``_install_108_voice_mocks`` doesn't stub ``audio.playback``,
    # so the real PortAudio path would run on this test. Stub with
    # an async-for drain so headless/CI environments without an
    # output device don't fail here.
    async def _fake_playback(chunks, *_a, **_kw):
        async for _ in chunks:
            pass

    monkeypatch.setattr("agent.audio.playback", _fake_playback)

    exit_code = await _run_voice_until_done(timeout=5.0)
    assert exit_code == 2  # pump sentinel on turn 2's Phase 1
    out = capsys.readouterr().out
    # The re-raised ``CancelledError`` from the inner finally is
    # caught by the Phase-5 ``except CancelledError`` and prints
    # ``[stopped]`` — identical to the SIGINT recovery path.
    assert "[stopped]" in out, (
        f"inner-finally re-raise must surface as [stopped]; stdout was:\n{out!r}"
    )
    # ``[no reply]`` must NOT print: the inner finally's re-raise
    # replaces the empty-stream outcome with the ``[stopped]``
    # recovery path.
    assert "[no reply]" not in out, (
        f"parent-cancel re-raise must preempt [no reply]; stdout was:\n{out!r}"
    )
    # Fix B's "return True" fired on the first helper call —
    # ``barge_in_waiter_pre`` cleanup on the empty-stream path.
    assert landed_calls["n"] >= 1, (
        f"helper must be called at least once during turn 1 cleanup; saw {landed_calls['n']}"
    )


async def test_voice_mode_parent_cancel_in_playback_and_first_chunk_reaps(monkeypatch, capsys):
    """#113 (post-review finding 2): the playback_task reap in the
    inner finally (L1298-1310) now uses ``_cancel_child`` +
    inline-await + ``_parent_cancel_landed``. A parent cancel
    landing on the ``await playback_task`` must set
    ``parent_cancelled`` so the final ``raise CancelledError``
    surfaces as ``[stopped]`` via the Phase-5 handler. The
    co-located first_chunk_waiter reap at L1324-1331 follows the
    same pattern — this test also verifies its ``_cancel_child``
    runs on the same path (same never-yielding synth keeps
    ``first_chunk_event`` clear so ``first_chunk_waiter.done()``
    is False at the reap guard).

    Path: THINKING-origin cancel. A PRESSED during the pre-roll
    wait resolves ``barge_in_waiter_pre`` in ``pre_done``, the
    hoisted press check fires, playback_task is cancelled (but
    not yet done), and the inner-finally reaps run.

    Targeted falsification (CR follow-up): ``_parent_cancel_landed``
    returns True ONLY when the most-recent ``_cancel_child`` was the
    playback_task reap. If the production playback reap's
    ``if _parent_cancel_landed(...)`` line is dropped, no reap sets
    ``parent_cancelled`` — the subsequent helper calls (for
    first_chunk_waiter, barge_in_waiter_pre, press_watcher_task)
    all see a non-playback ``last_cancelled`` and get False back —
    so ``[stopped]`` is not printed and this test fails. Verified
    at commit time by dropping that one line and watching the
    ``[stopped]`` assertion fail. (first_chunk_waiter's reap gets
    an independent targeted test above via the same helper's
    unit-level coverage plus the integration coverage here through
    the ``_cancel_child`` name trace.)

    CR follow-up (ordering bug in 561bdb9): overrides for
    ``stream_sentences``, ``synthesize`` and ``playback`` are
    installed AFTER ``_install_108_voice_mocks`` (which patches
    ``agent.loop.stream_sentences`` + ``agent.tts.synthesize`` with
    its defaults and would otherwise clobber them). The loop imports
    ``stream_sentences`` into its own module namespace, so patching
    ``agent.claude.stream_sentences`` is a no-op — patch
    ``agent.loop.stream_sentences`` instead.
    """
    _set_voice_argv(monkeypatch)
    _set_all_keys(monkeypatch)
    monkeypatch.setattr("agent.loop.load_dotenv", lambda: None)

    # Instrument ``_cancel_child`` to record which task names it was
    # invoked on — so the assertions can identify the targeted reap
    # sites regardless of the final print path. ``_parent_cancel_landed``
    # is patched to return True ONLY when the most-recent
    # ``_cancel_child`` was the playback_task reap: this makes the
    # falsification clean — if the playback reap's
    # ``if _parent_cancel_landed(...)`` line is dropped, no reap sets
    # ``parent_cancelled`` (first_chunk_waiter / barge_in_waiter_pre /
    # press_watcher_task each see a non-playback ``last_cancelled``
    # and get ``False`` back), so ``[stopped]`` is not printed and
    # this test fails.
    import agent.loop as _loop

    original_cancel_child = _loop._cancel_child
    cancelled_names: list[str] = []
    last_cancelled: list[str] = [""]

    def _tracking_cancel_child(task):
        name = task.get_name()
        cancelled_names.append(name)
        last_cancelled[0] = name
        return original_cancel_child(task)

    def _targeted_parent_cancel_landed(_before):
        return last_cancelled[0] == "voice-loop-playback"

    monkeypatch.setattr("agent.loop._cancel_child", _tracking_cancel_child)
    monkeypatch.setattr("agent.loop._parent_cancel_landed", _targeted_parent_cancel_landed)

    # Script: PRESSED (turn 1 Phase 1) + RELEASED (for Phase 2),
    # then the THINKING-press PRESSED during pre-roll, then end.
    press_in_thinking = asyncio.Event()

    async def _stt_with_press(*_a, **_kw):
        # Fire the THINKING-press as soon as the pump finishes
        # pulling turn 1's RELEASED for Phase 2 — i.e., just after
        # STT returns and Phase 5 starts the pre-roll.
        press_in_thinking.set()
        return "turn 1"

    # Install shared 108 helper FIRST (this patches
    # ``agent.loop.stream_sentences`` and ``agent.tts.synthesize``
    # with its defaults — overrides must come AFTER).
    _install_108_voice_mocks(
        monkeypatch,
        ptt_script=[
            ("yield", ptt.PTTEvent.PRESSED),
            ("yield", ptt.PTTEvent.RELEASED),
            ("wait", press_in_thinking),
            ("yield", ptt.PTTEvent.PRESSED),
            ("yield", ptt.PTTEvent.RELEASED),
        ],
        stt_results=[_stt_with_press],  # replaced below
    )
    monkeypatch.setattr("agent.stt.transcribe", _stt_with_press)

    # Stream_sentences that never yields — the synth generator has
    # nothing to drain so playback_task blocks forever on first
    # chunk. Patch at ``agent.loop.stream_sentences`` (the name the
    # loop imported into its own namespace), not ``agent.claude``.
    async def _never_sentenced():
        # Never yield anything.
        if False:
            yield ""
        await asyncio.sleep(0)

    monkeypatch.setattr(
        "agent.loop.stream_sentences",
        lambda *a, **kw: _never_sentenced(),
    )

    # Synth that drains text_chunks (there are none) then sleeps so
    # ``playback_task`` is still pending when the inner finally runs.
    import contextlib as _ctx

    async def _never_synth(text_chunks):
        async for _ in text_chunks:
            pass
        await asyncio.sleep(10)
        with _ctx.suppress(GeneratorExit):
            yield b""

    monkeypatch.setattr("agent.tts.synthesize", _never_synth)

    # Playback that blocks on the never-yielding chunks iterator
    # until cancelled. The cancel from the hoisted-press path lands
    # on this task; the inner-finally reap awaits it and the
    # patched ``_parent_cancel_landed`` reports True.
    async def _real_playback(chunks, *_a, **_kw):
        async for _ in chunks:
            pass

    monkeypatch.setattr("agent.audio.playback", _real_playback)

    exit_code = await _run_voice_until_done(timeout=5.0)
    assert exit_code == 2  # pump sentinel ends the run
    out = capsys.readouterr().out
    # Targeted-reap assertions: the inner finally's reaps at
    # L1303 (playback_task) and L1325 (first_chunk_waiter) MUST
    # both invoke ``_cancel_child`` on this path. If the overrides
    # were clobbered (the pre-fix ordering bug) the helper's
    # one-byte synth would set first_chunk_event, close
    # first_chunk_waiter early, and the reap would short-circuit —
    # these assertions would fail as cleanly as if the production
    # reap sites were removed.
    assert "voice-loop-playback" in cancelled_names, (
        f"playback_task reap at L1303 must fire; _cancel_child saw {cancelled_names!r}"
    )
    assert "voice-loop-first-chunk-waiter" in cancelled_names, (
        f"first_chunk_waiter reap at L1325 must fire; _cancel_child saw {cancelled_names!r}"
    )
    # ``_parent_cancel_landed`` returns True ONLY after
    # ``_cancel_child(playback_task)`` in this test, so the only
    # path to ``parent_cancelled=True`` runs through the playback
    # reap's own ``if _parent_cancel_landed(...)`` line at L1309.
    # Dropping that line in production code removes ``[stopped]``
    # from the output and this assertion fails.
    assert "[stopped]" in out, (
        f"playback reap's parent-cancel tracking must drive [stopped]; stdout was:\n{out!r}"
    )


async def test_voice_mode_parent_cancel_in_first_chunk_reap_sets_flag(monkeypatch, capsys):
    """#113 (post-review finding 2, first_chunk_waiter site): the
    first_chunk_waiter reap in the inner finally (L1324-1331)
    follows the same ``_cancel_child`` + inline-await +
    ``_parent_cancel_landed`` pattern as the playback_task reap.
    This test targets it specifically: ``_parent_cancel_landed``
    returns True ONLY after ``_cancel_child`` was called on
    ``voice-loop-first-chunk-waiter``. If the production
    first_chunk reap's ``if _parent_cancel_landed(...)`` line at
    L1330 is dropped, the subsequent reaps (barge_in_waiter_pre,
    press_watcher_task) see non-matching ``last_cancelled`` values
    and get False — ``parent_cancelled`` stays False — ``[stopped]``
    is not printed and this test fails.

    Shares the overall setup with the playback-site test above —
    THINKING-origin cancel path, never-yielding synth so
    ``first_chunk_event`` is clear at the reap guard.
    """
    _set_voice_argv(monkeypatch)
    _set_all_keys(monkeypatch)
    monkeypatch.setattr("agent.loop.load_dotenv", lambda: None)

    import agent.loop as _loop

    original_cancel_child = _loop._cancel_child
    cancelled_names: list[str] = []
    last_cancelled: list[str] = [""]

    def _tracking_cancel_child(task):
        name = task.get_name()
        cancelled_names.append(name)
        last_cancelled[0] = name
        return original_cancel_child(task)

    def _targeted_parent_cancel_landed(_before):
        return last_cancelled[0] == "voice-loop-first-chunk-waiter"

    monkeypatch.setattr("agent.loop._cancel_child", _tracking_cancel_child)
    monkeypatch.setattr("agent.loop._parent_cancel_landed", _targeted_parent_cancel_landed)

    press_in_thinking = asyncio.Event()

    async def _stt_with_press(*_a, **_kw):
        press_in_thinking.set()
        return "turn 1"

    _install_108_voice_mocks(
        monkeypatch,
        ptt_script=[
            ("yield", ptt.PTTEvent.PRESSED),
            ("yield", ptt.PTTEvent.RELEASED),
            ("wait", press_in_thinking),
            ("yield", ptt.PTTEvent.PRESSED),
            ("yield", ptt.PTTEvent.RELEASED),
        ],
        stt_results=[_stt_with_press],
    )
    monkeypatch.setattr("agent.stt.transcribe", _stt_with_press)

    async def _never_sentenced():
        if False:
            yield ""
        await asyncio.sleep(0)

    monkeypatch.setattr(
        "agent.loop.stream_sentences",
        lambda *a, **kw: _never_sentenced(),
    )

    import contextlib as _ctx

    async def _never_synth(text_chunks):
        async for _ in text_chunks:
            pass
        await asyncio.sleep(10)
        with _ctx.suppress(GeneratorExit):
            yield b""

    monkeypatch.setattr("agent.tts.synthesize", _never_synth)

    async def _real_playback(chunks, *_a, **_kw):
        async for _ in chunks:
            pass

    monkeypatch.setattr("agent.audio.playback", _real_playback)

    exit_code = await _run_voice_until_done(timeout=5.0)
    assert exit_code == 2
    out = capsys.readouterr().out
    assert "voice-loop-first-chunk-waiter" in cancelled_names, (
        f"first_chunk_waiter reap at L1325 must fire; _cancel_child saw {cancelled_names!r}"
    )
    assert "[stopped]" in out, (
        f"first_chunk_waiter reap's parent-cancel tracking must drive [stopped]; "
        f"stdout was:\n{out!r}"
    )


async def test_voice_mode_parent_cancel_in_per_turn_finally_propagates(monkeypatch):
    """#113 (post-review finding 1b, parent-cancel preservation):
    the per-turn finally's new ``press_watcher_task`` reap runs
    ``_parent_cancel_landed`` to detect a cancel aimed at
    ``voice_loop`` that landed on the ``await press_watcher_task``.
    When detected, ``_per_turn_parent_cancelled`` is set and the
    final ``raise asyncio.CancelledError()`` at the end of the
    finally re-raises so the outer teardown finally (L1694) still
    runs — pump + ``ptt_iter`` close cleanly — before the cancel
    surfaces to the caller.

    Patches ``_parent_cancel_landed`` to return True only on its
    LAST call (the per-turn press_watcher reap) so the inner
    finally's own helper calls don't fire the re-raise there. The
    build_messages error path keeps the press watcher alive past
    the inner finally, so the per-turn reap exercises its True
    branch.
    """
    _set_voice_argv(monkeypatch)
    _set_all_keys(monkeypatch)
    monkeypatch.setattr("agent.loop.load_dotenv", lambda: None)

    from agent.claude import NetworkError

    landed_calls = {"n": 0}

    # Counted at setup: the build_messages error path takes the
    # L978 try to the L1511 except (no inner-finally entry), then
    # the per-turn finally calls ``_parent_cancel_landed`` twice: for
    # the release watcher's reap, then for the press watcher's.
    def _simulated(before):
        landed_calls["n"] += 1
        return landed_calls["n"] == 2

    monkeypatch.setattr("agent.loop._parent_cancel_landed", _simulated)

    _install_108_voice_mocks(
        monkeypatch,
        ptt_script=[
            ("yield", ptt.PTTEvent.PRESSED),
            ("yield", ptt.PTTEvent.RELEASED),
        ],
        stt_results=["turn 1"],
    )

    async def _flaky_build(user, buffer, system, *, tool_schemas=()):
        raise NetworkError("crash")

    monkeypatch.setattr("agent.loop.build_messages", _flaky_build)

    async def _fake_playback(chunks, *_a, **_kw):
        async for _ in chunks:
            pass

    monkeypatch.setattr("agent.audio.playback", _fake_playback)

    # The per-turn finally re-raises ``CancelledError``, which
    # propagates out of ``voice_loop`` through the outer teardown
    # finally. ``_run_voice_until_done`` calls
    # ``asyncio.wait({task}, timeout=...)``; the task returns with
    # ``CancelledError`` which ``task.result()`` re-raises to this
    # test.
    from agent.loop import run as _loop_run

    task = asyncio.create_task(_loop_run())
    done, _pending = await asyncio.wait({task}, timeout=5.0)
    assert task in done, "voice_loop must finish within 5s"
    with pytest.raises(asyncio.CancelledError):
        task.result()
    # Exercised the per-turn finally reap's helper.
    assert landed_calls["n"] == 2, (
        f"per-turn finally must call _parent_cancel_landed; saw {landed_calls['n']}"
    )


async def test_voice_mode_fatal_playback_error_surfaces_over_press(monkeypatch, capsys):
    """#113 R3 F1: a fatal playback exception (``TTSAuthError``) that
    finished in the same ``asyncio.wait`` wake-up as a press MUST
    surface to its Phase-5 handler (returning exit 2 with ``[auth]``)
    rather than being masked by the ``if pressed:`` branch printing
    ``[barged in]``.

    Setup: a press_watcher stand-in sets ``barge_in_event`` +
    ``barge_in_source[0] = "force"`` the moment it is spawned, so
    the hoisted press check will see ``pressed = True`` regardless
    of PTT timing. The synth raises ``TTSAuthError`` on its first
    chunk — ``audio.playback`` iterates the chain and that exception
    propagates, completing ``playback_task`` with it. Both tasks
    resolve in the same pre-roll ``asyncio.wait`` wake-up.

    Without the fix: the ``if pressed:`` branch sees ``barge_in_event``
    set, prints ``[barged in]``, swallows the ``TTSAuthError``, and
    the loop continues (eventually exits via some other path). With
    the fix: the fatal-playback guard at the top of the branch raises
    the exception, the ``except tts.TTSAuthError`` handler prints
    ``[auth]`` and returns 2.
    """
    _set_voice_argv(monkeypatch)
    _set_all_keys(monkeypatch)
    monkeypatch.setattr("agent.loop.load_dotenv", lambda: None)

    # Replace the press watcher with one that sets the force signal
    # the moment it runs — simulates a press that was already
    # consumed on this turn before the pre-roll ``asyncio.wait``
    # completes. Keeping the fake watcher alive until cancellation
    # mirrors the real coroutine's lifecycle (reaped in the finally).
    async def _instant_force_watcher(_ptt_queue, barge_in_event, barge_in_source):
        barge_in_source[0] = "force"
        barge_in_event.set()
        try:
            await asyncio.Event().wait()
        except asyncio.CancelledError:
            raise

    monkeypatch.setattr("agent.loop._watch_press_mid_turn", _instant_force_watcher)

    _install_108_voice_mocks(
        monkeypatch,
        ptt_script=[
            ("yield", ptt.PTTEvent.PRESSED),
            ("yield", ptt.PTTEvent.RELEASED),
        ],
        stt_results=["turn 1"],
        sentences=("hello.",),
    )

    # Synth that drains text_chunks then raises TTSAuthError — so
    # ``playback_task`` (which is ``audio.playback(wrapped_synth)``)
    # completes with the exception on its first iteration.
    async def _auth_fail_synth(text_chunks):
        async for _ in text_chunks:
            pass
        raise tts.TTSAuthError("fake auth fail")
        if False:
            yield b""

    monkeypatch.setattr("agent.tts.synthesize", _auth_fail_synth)

    async def _real_playback(chunks, *_a, **_kw):
        async for _ in chunks:
            pass

    monkeypatch.setattr("agent.audio.playback", _real_playback)

    exit_code = await _run_voice_until_done(timeout=5.0)
    out = capsys.readouterr().out
    assert exit_code == 2, f"TTSAuthError must return 2 (fatal); got {exit_code}, stdout:\n{out!r}"
    assert "[auth]" in out, f"TTSAuthError handler must print [auth]; stdout:\n{out!r}"
    assert "[barged in]" not in out, (
        f"press must not mask the fatal playback error; stdout:\n{out!r}"
    )


async def test_voice_mode_cancelled_error_after_force_barge_in_clears_resume(monkeypatch, capsys):
    """#113 R3 F2: a ``CancelledError`` (user stop) landing during
    inner-finally cleanup AFTER a force barge-in set
    ``_force_barge_in_this_turn=True`` must not leave that flag set.
    Otherwise the per-turn drain promotes ``held=True`` to
    ``resume_capture=True`` and the next turn skips Phase 1, calling
    ``transcribe`` even though the user stopped.

    Setup: THINKING-origin force barge-in (press during pre-roll),
    then a patched ``_parent_cancel_landed`` returns True on the
    inner-finally's press_watcher_task reap so ``parent_cancelled``
    is set and the inner finally re-raises ``CancelledError``.
    The outer ``except asyncio.CancelledError`` handler prints
    ``[stopped]``, the per-turn drain runs with the force flag
    reset (WITH FIX), the next iteration's Phase 1 blocks on
    ``ptt_queue.get()``, and the end-of-script sentinel lets
    voice_loop exit with code 2.

    Without the fix: ``_force_barge_in_this_turn`` stays True, the
    drain returns ``(True, False)`` because the script's ``("wait",
    end_test)`` keeps the queue empty, ``resume_capture = True``,
    and the next iteration SKIPS Phase 1 and calls transcribe a
    second time — this test asserts ``transcribe`` was called
    exactly once.
    """
    _set_voice_argv(monkeypatch)
    _set_all_keys(monkeypatch)
    monkeypatch.setattr("agent.loop.load_dotenv", lambda: None)

    import agent.loop as _loop

    # Patch _parent_cancel_landed to return True only during the
    # press_watcher reap in the inner finally — this triggers the
    # inner finally's ``raise asyncio.CancelledError`` after a force
    # barge-in, routing control to the outer ``except
    # CancelledError`` handler (the [stopped] path under test).
    original_cancel_child = _loop._cancel_child
    last_cancelled: list[str] = [""]

    def _tracking_cancel_child(task):
        last_cancelled[0] = task.get_name()
        return original_cancel_child(task)

    def _targeted_parent_cancel_landed(_before):
        return last_cancelled[0] == "voice-loop-press-watcher"

    monkeypatch.setattr("agent.loop._cancel_child", _tracking_cancel_child)
    monkeypatch.setattr("agent.loop._parent_cancel_landed", _targeted_parent_cancel_landed)

    stt_calls = {"n": 0}
    trigger_press = asyncio.Event()
    end_test = asyncio.Event()

    async def _stt_with_press(*_a, **_kw):
        stt_calls["n"] += 1
        if stt_calls["n"] == 1:
            trigger_press.set()
        return "turn 1"

    # ptt_script keeps the pump blocked at the end of turn 1 so no
    # sentinel enters the queue until ``end_test`` fires. Otherwise
    # the per-turn drain would see ``pump_dead=True`` and
    # ``resume_capture`` would be False regardless of the flag — the
    # finding only bites when the drain observes an empty queue +
    # live pump.
    _install_108_voice_mocks(
        monkeypatch,
        ptt_script=[
            ("yield", ptt.PTTEvent.PRESSED),
            ("yield", ptt.PTTEvent.RELEASED),
            ("wait", trigger_press),
            ("yield", ptt.PTTEvent.PRESSED),
            ("wait", end_test),
        ],
        stt_results=[_stt_with_press],
    )
    monkeypatch.setattr("agent.stt.transcribe", _stt_with_press)

    # Never-yielding synth keeps playback_task pending until the
    # THINKING-press force barge-in cancels it — this is the same
    # shape as the Finding-2 playback-reap test.
    async def _never_sentenced():
        if False:
            yield ""
        await asyncio.sleep(0)

    monkeypatch.setattr("agent.loop.stream_sentences", lambda *a, **kw: _never_sentenced())

    async def _never_synth(text_chunks):
        async for _ in text_chunks:
            pass
        await asyncio.sleep(10)
        if False:
            yield b""

    monkeypatch.setattr("agent.tts.synthesize", _never_synth)

    async def _real_playback(chunks, *_a, **_kw):
        async for _ in chunks:
            pass

    monkeypatch.setattr("agent.audio.playback", _real_playback)

    task = asyncio.create_task(_loop.run())
    # Give turn 1 time to complete and turn 2's Phase 1 to settle
    # on its wait. Without the fix, turn 2's resume_capture path
    # would have already called transcribe a second time by now.
    await asyncio.sleep(0.5)
    observed_stt_calls = stt_calls["n"]

    end_test.set()
    done, _pending = await asyncio.wait({task}, timeout=5.0)
    if task not in done:
        task.cancel()
        with contextlib.suppress(Exception):
            await task

    out = capsys.readouterr().out
    assert task in done, f"voice_loop must finish within 5s; stdout:\n{out!r}"
    assert task.result() == 2, (
        f"voice_loop must exit 2 (pump sentinel); got {task.result()}, stdout:\n{out!r}"
    )
    assert "[stopped]" in out, f"[stopped] must print; stdout:\n{out!r}"
    assert observed_stt_calls == 1, (
        f"transcribe must be called ONCE (no resume_capture after [stopped]); "
        f"got {observed_stt_calls}, stdout:\n{out!r}"
    )


# =================================================================
# #122 — registry lifecycle + text_loop on stream_turn
# =================================================================


class _StubTool:
    """Registered but never run: these tests script ``stream_turn``."""

    spec = ToolSpec(
        name="lookup",
        description="look something up",
        input_schema={"type": "object", "properties": {}},
        timeout_s=5.0,
        read_only=True,
    )

    async def run(self, inp):  # pragma: no cover
        return ToolResult(content="unused")


def _script_turns(monkeypatch, *turns):
    """Patch ``agent.loop.stream_turn`` with one scripted event list per call.

    A coroutine function in a script is awaited in place: put one between
    ``ToolStarted`` and ``ToolFinished`` to stand for the running tool.
    Returns the ``(messages, system, registry)`` tuple of every call.
    """
    calls: list[tuple] = []
    scripts = iter(turns)

    async def _fake(messages, system, registry=None):
        calls.append(([dict(m) for m in messages], system, registry))
        for event in next(scripts):
            if callable(event):
                await event()
            else:
                yield event

    monkeypatch.setattr("agent.loop.stream_turn", _fake)
    return calls


def _track_registries(monkeypatch):
    """Record every registry ``run()`` builds and every ``aclose()``."""
    built: list[ToolRegistry] = []
    closed: list[ToolRegistry] = []

    class _Tracked(ToolRegistry):
        def __init__(self, tools):
            super().__init__(tools)
            built.append(self)

        async def aclose(self):
            closed.append(self)
            await super().aclose()

    monkeypatch.setattr("agent.loop.ToolRegistry", _Tracked)
    return built, closed


_TOOL_TURN = (
    TextDelta("Let me check."),
    ToolStarted("lookup"),
    ToolFinished("lookup", False),
    TextDelta("You've got "),
    TextDelta("two due."),
    TurnEnd("end_turn"),
)


async def test_text_loop_joins_tool_rounds_in_output_and_buffer(monkeypatch, capsys, caplog):
    """Both rounds print as one reply and land as one assistant Turn.
    Tool events reach the DEBUG log and never the user."""
    from agent.loop import text_loop

    caplog.set_level("DEBUG", logger="agent.loop")
    _make_input_script(monkeypatch, ["what's due?", EOFError()])
    calls = _script_turns(monkeypatch, _TOOL_TURN)
    registry = ToolRegistry([_StubTool()])
    buffer = ConversationBuffer()

    assert await text_loop(buffer, registry) == 0

    reply = "Let me check. You've got two due."
    assert [(t.role, t.content) for t in buffer] == [
        ("user", "what's due?"),
        ("assistant", reply),
    ]
    out = capsys.readouterr().out
    assert f"friday > {reply}\n" in out
    assert "lookup" not in out
    assert calls[0][2] is registry
    logged = [r.getMessage() for r in caplog.records if r.name == "agent.loop"]
    assert logged == ["tool started: lookup", "tool finished: lookup is_error=False"]


@pytest.mark.parametrize(
    ("before", "after", "expected"),
    [
        (["One."], ["Two."], "One. Two."),
        (["One. "], ["Two."], "One. Two."),
        (["One."], ["\nTwo."], "One.\nTwo."),
        # Silent tool call: nothing to separate from.
        ([], ["Two."], "Two."),
        # An empty delta must not decide the separator for the real text.
        (["One."], ["", "\nTwo."], "One.\nTwo."),
        # Only the round boundary is touched, never deltas within a round.
        (["O", "ne."], ["T", "wo."], "One. Two."),
    ],
)
async def test_text_loop_round_separator(monkeypatch, before, after, expected):
    from agent.loop import text_loop

    _make_input_script(monkeypatch, ["hi", EOFError()])
    _script_turns(
        monkeypatch,
        [
            *map(TextDelta, before),
            ToolStarted("lookup"),
            ToolFinished("lookup", False),
            *map(TextDelta, after),
            TurnEnd("end_turn"),
        ],
    )
    buffer = ConversationBuffer()
    await text_loop(buffer, ToolRegistry([]))
    assert list(buffer)[-1].content == expected


async def test_text_loop_passes_registry_schemas_to_build_messages(monkeypatch):
    from agent.loop import text_loop

    seen = []

    async def _build(current_turn, buffer, base_system, *, tool_schemas=()):
        seen.append(tool_schemas)
        return (base_system, buffer.as_messages())

    monkeypatch.setattr("agent.loop.build_messages", _build)
    _make_input_script(monkeypatch, ["hi", EOFError()])
    _script_turns(monkeypatch, _TOOL_TURN)
    registry = ToolRegistry([_StubTool()])

    await text_loop(ConversationBuffer(), registry)
    assert seen == [registry.spec_for_claude()]
    assert seen[0], "the registry must be non-empty for this to prove anything"


async def test_text_loop_closes_stream_turn_when_consumer_raises(monkeypatch):
    """stream_turn's caller contract: an error on the consumer's side
    closes the generator before the next prompt, not at GC time."""
    from agent.loop import text_loop

    closed = []
    closed_at_second_prompt = []

    class _BadDelta(TextDelta):
        def __getattribute__(self, name):
            if name == "text":
                raise RuntimeError("consumer blew up")
            return super().__getattribute__(name)

    async def _fake(messages, system, registry=None):
        try:
            yield _BadDelta("x")
            yield TurnEnd("end_turn")
        finally:
            closed.append(True)

    monkeypatch.setattr("agent.loop.stream_turn", _fake)
    prompts = iter(["hi"])

    def _input(_prompt):
        try:
            return next(prompts)
        except StopIteration:
            closed_at_second_prompt.extend(closed)
            raise EOFError from None

    monkeypatch.setattr("builtins.input", _input)
    await text_loop(ConversationBuffer(), ToolRegistry([]))
    assert closed_at_second_prompt == [True]


async def test_run_text_empty_registry_request_matches_pre_tier5_shape(
    monkeypatch, mock_claude_client
):
    """run() → text_loop → the real stream_turn: with the registry run()
    builds, the request carries no tool fields at all."""
    from agent import claude
    from agent.loop import run
    from agent.models import MODEL
    from agent.system_prompt import build_system_prompt
    from tests.test_claude import _aiter, _mk_stream_ctx

    _set_text_argv(monkeypatch)
    monkeypatch.setenv("ANTHROPIC_API_KEY", "test-key")
    monkeypatch.setattr("agent.loop.load_dotenv", lambda: None)
    monkeypatch.setattr("agent.loop.stream_turn", claude.stream_turn)
    _make_input_script(monkeypatch, ["hi", EOFError()])
    mock_claude_client.messages.stream.return_value = _mk_stream_ctx(_aiter(["hello"]))

    assert await run() == 0
    mock_claude_client.messages.stream.assert_called_once_with(
        model=MODEL,
        max_tokens=claude._MAX_TOKENS,
        system=build_system_prompt(ToolRegistry([])),
        messages=[{"role": "user", "content": "hi"}],
    )


@pytest.mark.parametrize("path", ["text", "voice", "audio_fallback"])
@pytest.mark.parametrize("outcome", [0, 2, RuntimeError("loop died")])
async def test_run_builds_one_registry_and_closes_it(monkeypatch, path, outcome):
    """All three dispatch paths build one empty registry and close it
    once, whether the loop returns 0, returns 2 or raises."""
    from agent.loop import run

    (_set_text_argv if path == "text" else _set_voice_argv)(monkeypatch)
    _set_all_keys(monkeypatch)
    monkeypatch.setattr("agent.loop.load_dotenv", lambda: None)

    def _probe():
        if path == "audio_fallback":
            raise audio.AudioDeviceUnavailable("no mic")

    monkeypatch.setattr("agent.audio.probe_input_device", _probe)
    monkeypatch.setattr("agent.audio.probe_output_device", lambda: None)
    built, closed = _track_registries(monkeypatch)
    entered = []

    def _loop(name):
        async def _fake(buffer, *args):
            entered.append((name, args, list(closed)))
            if isinstance(outcome, Exception):
                raise outcome
            return outcome

        return _fake

    monkeypatch.setattr("agent.loop.text_loop", _loop("text"))
    monkeypatch.setattr("agent.loop.voice_loop", _loop("voice"))

    if isinstance(outcome, Exception):
        with pytest.raises(RuntimeError, match="loop died"):
            await run()
    else:
        assert await run() == outcome

    assert len(built) == 1
    assert built[0].names() == []
    assert closed == built
    assert entered == [("voice" if path == "voice" else "text", (built[0],), [])]


async def test_run_closes_registry_when_startup_fails(monkeypatch):
    from agent.loop import run

    _set_text_argv(monkeypatch)
    monkeypatch.setenv("ANTHROPIC_API_KEY", "test-key")
    monkeypatch.setattr("agent.loop.load_dotenv", lambda: None)
    built, closed = _track_registries(monkeypatch)

    async def _broken_db():
        raise OSError("disk full")

    monkeypatch.setattr("agent.loop._init_memory_db", _broken_db)
    with pytest.raises(OSError, match="disk full"):
        await run()
    assert len(built) == 1
    assert closed == built


# =================================================================
# #139 — text_loop: empty reply
# =================================================================

_EMPTY_REPLIES = {
    "empty": [TurnEnd("end_turn")],
    "whitespace": [TextDelta(" \n"), TurnEnd("end_turn")],
    "tool_turn": [
        ToolStarted("lookup"),
        ToolFinished("lookup", False),
        ToolStarted("lookup"),
        ToolFinished("lookup", False),
        TurnEnd("end_turn"),
    ],
}


@pytest.mark.parametrize("kind", list(_EMPTY_REPLIES))
async def test_text_loop_empty_reply_drops_the_turn(monkeypatch, capsys, kind):
    """No visible text: say so, store neither turn, and send neither
    with the next request."""
    from agent.loop import text_loop

    _make_input_script(monkeypatch, ["first", "second", EOFError()])
    calls = _script_turns(
        monkeypatch, _EMPTY_REPLIES[kind], [TextDelta("hello"), TurnEnd("end_turn")]
    )
    buffer = ConversationBuffer()

    assert await text_loop(buffer, ToolRegistry([_StubTool()])) == 0

    assert capsys.readouterr().out.count("[no reply]") == 1
    assert calls[1][0] == [{"role": "user", "content": "second"}]
    assert [(t.role, t.content) for t in buffer] == [("user", "second"), ("assistant", "hello")]


async def test_text_loop_empty_reply_still_runs_memory_writer(monkeypatch):
    """ "Remember that X" is saved even when Claude says nothing back."""
    from agent.loop import text_loop

    written = []

    async def _capture(_db_path, user_turn, prior_assistant=None, *, task_registry=None):
        written.append(user_turn)
        return (None, None)

    monkeypatch.setattr("agent.loop.process_turn_for_memory", _capture)
    _make_input_script(monkeypatch, ["remember that I like tea", EOFError()])
    _script_turns(monkeypatch, _EMPTY_REPLIES["empty"])
    buffer = ConversationBuffer()

    await text_loop(buffer, ToolRegistry([]))

    assert written == ["remember that I like tea"]
    assert list(buffer) == []


# =================================================================
# #122 — voice_loop: tool rounds
# =================================================================


class _VoiceRig:
    """``run()`` in voice mode over scripted ``stream_turn`` rounds.

    ``log`` records, in order: state edges (``"SPEAKING>THINKING"``),
    audio (``"play:<text>"``, then ``"drained"``), ``"detect on/off"``,
    ``"watch on/off"``, ``"mic closed"``, ``"tool on/done/off"`` and
    ``"turn end"``. ``on[entry]`` runs once, synchronously, the first time
    that entry is logged, which is how a test acts at an exact point.

    Turn 1 starts with a tap of Right Alt. The PTT stream ends after the
    last scripted turn, so ``run()`` returns 2.
    """

    def __init__(self, monkeypatch, *turns, real_audio=False):
        import agent.loop as _loop
        from agent import claude

        self.log: list[str] = []
        self.on: dict = {}
        self.main: asyncio.Task | None = None
        self.ptt_queue: asyncio.Queue | None = None
        self.barge_in_event: asyncio.Event | None = None
        self.buffer = ConversationBuffer()
        self.listens = 0
        self._closed_streams = 0
        rig = self

        _set_voice_argv(monkeypatch)
        _set_all_keys(monkeypatch)
        monkeypatch.setattr("agent.loop.load_dotenv", lambda: None)
        monkeypatch.setattr("agent.loop.load_session", lambda path: rig.buffer)

        all_done = asyncio.Event()
        real_synthesize, real_playback = tts.synthesize, audio.playback
        # Decision 52: everything below overrides these mocks.
        _install_108_voice_mocks(
            monkeypatch,
            ptt_script=[
                ("yield", ptt.PTTEvent.PRESSED),
                ("yield", ptt.PTTEvent.RELEASED),
                ("wait", all_done),
            ],
            stt_results=[],
        )
        monkeypatch.setattr("agent.loop._buffer_sentences", claude._buffer_sentences)
        self.calls = _script_turns(monkeypatch, *turns)

        async def _transcribe(_chunks, _release):
            rig.main = asyncio.current_task()
            rig.listens += 1
            return f"question {rig.listens}"

        monkeypatch.setattr("agent.stt.transcribe", _transcribe)

        class _TappedMachine(TurnStateMachine):
            def __init__(self):
                super().__init__()
                rig.barge_in_event = self.barge_in_event
                self.on_change(lambda f, t, _trig, _p: rig.note(f"{f.name}>{t.name}"))

        monkeypatch.setattr("agent.loop.TurnStateMachine", _TappedMachine)

        async def _synthesize(text_chunks):
            async for text in text_chunks:
                yield text.encode()

        async def _playback(chunks, *_a, **_kw):
            async for chunk in chunks:
                rig.note(f"play:{chunk.decode()}")
            await asyncio.sleep(0)
            rig.note("drained")

        monkeypatch.setattr("agent.tts.synthesize", real_synthesize if real_audio else _synthesize)
        monkeypatch.setattr("agent.audio.playback", real_playback if real_audio else _playback)

        async def _detect(_mic, _event, **_kw):
            rig.note("detect on")
            try:
                await asyncio.Event().wait()
            finally:
                rig.note("detect off")
                await asyncio.sleep(0)

        monkeypatch.setattr("agent.stt.detect_barge_in", _detect)

        class _Mic:
            async def aclose(self):
                rig.note("mic closed")
                # Swallow a cancel, as the drain in tts.synthesize does.
                with contextlib.suppress(asyncio.CancelledError):
                    await asyncio.sleep(0)

        monkeypatch.setattr("agent.audio.capture", lambda *a, **kw: _Mic())

        real_watch = _loop._watch_press_mid_turn

        async def _watch(queue, event, source):
            rig.ptt_queue = queue
            rig.note("watch on")
            try:
                await real_watch(queue, event, source)
            finally:
                rig.note("watch off")

        monkeypatch.setattr("agent.loop._watch_press_mid_turn", _watch)

        real_drain = _loop._drain_ptt_queue

        def _drain(queue, held):
            result = real_drain(queue, held)
            rig.note("turn end")
            if rig.log.count("turn end") == len(turns):
                all_done.set()
            return result

        monkeypatch.setattr("agent.loop._drain_ptt_queue", _drain)

    def note(self, entry: str) -> None:
        self.log.append(entry)
        hook = self.on.pop(entry, None)
        if hook is not None:
            hook()

    def key(self, *events) -> None:
        """Queue PTT events exactly where the pump would put them."""
        for event in events:
            self.ptt_queue.put_nowait(event)

    async def tool(self) -> None:
        """A tool that runs for a few loop steps."""
        self.note("tool on")
        try:
            for _ in range(5):
                await asyncio.sleep(0)
            self.note("tool done")
        finally:
            self.note("tool off")

    def edges(self) -> list[str]:
        return [e for e in self.log if ">" in e]

    def played(self) -> list[str]:
        return [e.removeprefix("play:") for e in self.log if e.startswith("play:")]

    def turns(self) -> list[tuple[str, str]]:
        return [(t.role, t.content) for t in self.buffer]


_PRESS, _RELEASE = ptt.PTTEvent.PRESSED, ptt.PTTEvent.RELEASED


def _round(before, tool, after):
    """One tool call with the given text on either side of it."""
    return [
        *map(TextDelta, before),
        ToolStarted("lookup"),
        tool,
        ToolFinished("lookup", False),
        *map(TextDelta, after),
        TurnEnd("end_turn"),
    ]


def _tool_turn_rig(monkeypatch, *more_turns, before=("Let me check.",), after=("Two are due.",)):
    """A rig whose first turn speaks, runs a tool and speaks again."""
    script: list = []
    rig = _VoiceRig(monkeypatch, script, *more_turns)
    script.extend(_round(before, rig.tool, after))
    return rig


_PLAIN_TURN = (TextDelta("Fine."), TurnEnd("end_turn"))
_CANCELLED_IN_THINKING = ["SPEAKING>THINKING", "THINKING>BARGE_IN", "BARGE_IN>LISTENING"]


async def test_voice_tool_turn_edges_order_and_buffer(monkeypatch, capsys):
    """The whole path of a two-round turn. The tool starts only after the
    acknowledgement has drained and SPEAKING is over; each round gets its
    own detector, live until its audio ends; one watcher spans the turn."""
    rig = _tool_turn_rig(monkeypatch)
    assert await _run_voice_until_done() == 2

    assert rig.log == [
        "IDLE>LISTENING",
        "LISTENING>THINKING",
        "watch on",
        "THINKING>SPEAKING",
        "play:Let me check.",
        "detect on",
        "drained",
        "detect off",
        "mic closed",
        "SPEAKING>THINKING",
        "tool on",
        "tool done",
        "tool off",
        "THINKING>SPEAKING",
        "play:Two are due.",
        "detect on",
        "drained",
        "SPEAKING>LISTENING",
        "detect off",
        "mic closed",
        "watch off",
        "turn end",
    ]
    assert rig.turns() == [("user", "question 1"), ("assistant", "Let me check. Two are due.")]
    out = capsys.readouterr().out
    for marker in ("[no reply]", "[barged in]", "[stopped]", "[err]"):
        assert marker not in out


@pytest.mark.parametrize(
    ("before", "after", "stored"),
    [
        (["One."], ["Two."], "One. Two."),
        (["One. "], ["Two."], "One. Two."),
        (["One."], ["\nTwo."], "One.\nTwo."),
    ],
)
async def test_voice_round_separator_is_stored_not_spoken(monkeypatch, before, after, stored):
    rig = _tool_turn_rig(monkeypatch, before=before, after=after)
    await _run_voice_until_done()
    assert rig.turns()[-1] == ("assistant", stored)
    assert rig.played() == [*before, *after]


@pytest.mark.parametrize("before", [(), (" ",)], ids=["no_text", "whitespace"])
async def test_voice_silent_tool_round_stays_thinking(monkeypatch, before):
    """No text before the tool: nothing to play, no edge to take."""
    rig = _tool_turn_rig(monkeypatch, before=before)
    await _run_voice_until_done()
    assert rig.edges() == [
        "IDLE>LISTENING",
        "LISTENING>THINKING",
        "THINKING>SPEAKING",
        "SPEAKING>LISTENING",
    ]
    assert rig.log.index("tool off") < rig.log.index("THINKING>SPEAKING")
    assert rig.turns()[-1] == ("assistant", "".join(before) + "Two are due.")


async def test_voice_three_tool_rounds_share_one_watcher(monkeypatch):
    """The round cap's worth of tools, each after a spoken line."""
    script: list = []
    rig = _VoiceRig(monkeypatch, script)
    for n in range(3):
        script += _round([f"Step {n}."], rig.tool, [])[:-1]
    script += [TextDelta("Done."), TurnEnd("end_turn")]
    await _run_voice_until_done()

    assert rig.edges()[2:] == ["THINKING>SPEAKING", "SPEAKING>THINKING"] * 3 + [
        "THINKING>SPEAKING",
        "SPEAKING>LISTENING",
    ]
    assert rig.log.count("watch on") == rig.log.count("watch off") == 1
    assert rig.log.index("watch off") > rig.log.index("SPEAKING>LISTENING")
    assert rig.turns()[-1] == ("assistant", "Step 0. Step 1. Step 2. Done.")


async def test_voice_silent_last_round_keeps_the_spoken_reply(monkeypatch, capsys):
    rig = _tool_turn_rig(monkeypatch, after=())
    await _run_voice_until_done()
    assert rig.edges()[-2:] == ["SPEAKING>THINKING", "THINKING>LISTENING"]
    assert rig.turns()[-1] == ("assistant", "Let me check.")
    assert "[no reply]" not in capsys.readouterr().out


async def test_voice_nothing_audible_all_turn_is_no_reply(monkeypatch, capsys):
    """Text in both rounds, but TTS made no audio from either: the user
    heard nothing, so neither turn is stored."""
    rig = _tool_turn_rig(monkeypatch)

    async def _mute(text_chunks):
        async for _ in text_chunks:
            yield b""

    monkeypatch.setattr("agent.tts.synthesize", _mute)
    await _run_voice_until_done()
    assert "tool done" in rig.log
    assert rig.edges()[1:] == ["LISTENING>THINKING", "THINKING>LISTENING"]
    assert rig.turns() == []
    assert capsys.readouterr().out.count("[no reply]") == 1


# --- barge-in at each point of a tool turn ------------------------------


@pytest.mark.parametrize("point", ["play:Let me check.", "drained", "detect off"])
async def test_voice_press_before_the_boundary_never_starts_the_tool(monkeypatch, capsys, point):
    """Mid-speech, at the end of playback, and during the teardown that
    follows it: the watcher sets the event before the boundary reads it."""
    rig = _tool_turn_rig(monkeypatch)
    rig.on[point] = lambda: rig.key(_PRESS, _RELEASE)
    await _run_voice_until_done()
    assert "tool on" not in rig.log
    assert rig.edges()[-2:] == ["SPEAKING>BARGE_IN", "BARGE_IN>LISTENING"]
    assert rig.turns() == []
    assert capsys.readouterr().out.count("[barged in]") == 1


async def test_voice_barge_in_by_voice_during_teardown(monkeypatch, capsys):
    """The detector confirms just as it is torn down. She was talked
    over, so the tool must not run. A voice barge-in never resumes."""
    rig = _tool_turn_rig(monkeypatch)
    rig.on["detect off"] = lambda: rig.barge_in_event.set()
    await _run_voice_until_done()
    assert "tool on" not in rig.log
    assert rig.edges()[-2:] == ["SPEAKING>BARGE_IN", "BARGE_IN>LISTENING"]
    assert rig.listens == 1
    assert "[barged in]" in capsys.readouterr().out


@pytest.mark.parametrize("held", [True, False], ids=["hold", "tap"])
async def test_voice_press_queued_at_the_boundary(monkeypatch, capsys, held):
    """The press is in the PTT queue when the boundary check runs, and the
    live watcher has not picked it up. The boundary leaves the queue to
    the watcher, so the press still cancels the turn before any audio and
    its RELEASED, if any, still decides hold-to-talk."""
    import agent.loop as _loop

    rig = _tool_turn_rig(monkeypatch, *([_PLAIN_TURN] if held else []))
    real_after = _loop._after_segment
    seen = []

    def _press_then_check(*args):
        if not seen:
            rig.key(_PRESS, *([] if held else [_RELEASE]))
            seen.append(("watch off" in rig.log, rig.barge_in_event.is_set()))
            result = real_after(*args)
            seen.append((result, rig.ptt_queue.qsize()))
            return result
        return real_after(*args)

    monkeypatch.setattr("agent.loop._after_segment", _press_then_check)
    await _run_voice_until_done()

    # Watcher alive, press unseen; the check went on and took nothing.
    assert seen == [(False, False), (None, 1 if held else 2)]
    assert rig.edges()[3:6] == _CANCELLED_IN_THINKING
    assert "tool on" not in rig.log
    assert "Two are due." not in rig.played()
    assert capsys.readouterr().out.count("[barged in]") == 1
    # Hold: turn 2 records with no new press. Tap: it does not.
    assert rig.listens == (2 if held else 1)


@pytest.mark.parametrize("how", ["press", "ctrl_c"])
async def test_voice_interrupt_after_the_boundary_never_dispatches(
    monkeypatch, capsys, mock_claude_client, how
):
    """CodeRabbit on #144: the boundary check passes, then the interrupt
    lands before the next segment resumes ``stream_turn``. The tool's
    request can't be undone, so ``dispatch`` must never be called."""
    import agent.loop as _loop
    from agent import claude
    from tests.test_claude import _dispatch_ok, _registry_with

    held = how == "press"
    # Claude is scripted for two calls. With no dispatch, the second one
    # answers turn 2, which exists only if the held key resumes.
    rig = _VoiceRig(monkeypatch, *[_PLAIN_TURN] * (2 if held else 1))
    _script_tool_call(mock_claude_client)
    monkeypatch.setattr("agent.loop.stream_turn", claude.stream_turn)
    registry = _registry_with("lookup", _dispatch_ok)
    monkeypatch.setattr("agent.loop.ToolRegistry", lambda _tools: registry)
    dispatched = []
    real_dispatch = registry.dispatch

    async def _count(name, inp):
        dispatched.append(name)
        return await real_dispatch(name, inp)

    monkeypatch.setattr(registry, "dispatch", _count)

    real_after = _loop._after_segment
    boundary = []

    def _interrupt_once_passed(*args):
        result = real_after(*args)
        if not boundary:
            boundary.append(result)
            if held:
                # What the watcher does with a PRESSED.
                args[5][0] = "force"
                rig.barge_in_event.set()
            else:
                rig.main.cancel()
        return result

    monkeypatch.setattr("agent.loop._after_segment", _interrupt_once_passed)
    await _run_voice_until_done()

    assert boundary == [None], "the interrupt must land after the check passed"
    assert dispatched == []
    out = capsys.readouterr().out
    assert out.count("[barged in]" if held else "[stopped]") == 1
    if held:
        assert rig.edges()[3:6] == _CANCELLED_IN_THINKING
        assert rig.listens == 2
        assert rig.turns() == [("user", "question 2"), ("assistant", "Two are due.")]
    else:
        assert rig.listens == 1
        assert rig.played() == ["Let me check."]
        assert rig.turns() == []


@pytest.mark.parametrize("how", ["barge_in", "ctrl_c"])
async def test_voice_interrupt_in_a_silent_round_never_dispatches(monkeypatch, capsys, how):
    """The same gap without a boundary: Claude calls a tool straight away
    and the interrupt lands just before ``ToolStarted`` is read."""
    script: list = []
    rig = _VoiceRig(monkeypatch, script)

    async def _interrupt():
        if how == "ctrl_c":
            rig.main.cancel()
        else:
            rig.barge_in_event.set()

    script.extend([_interrupt, *_round([], rig.tool, ["Two are due."])])
    await _run_voice_until_done()
    assert "tool on" not in rig.log
    assert rig.played() == []
    assert rig.turns() == []
    assert ("[stopped]" if how == "ctrl_c" else "[barged in]") in capsys.readouterr().out


@pytest.mark.parametrize("how", ["press", "ctrl_c"])
async def test_voice_interrupt_as_the_tool_returns_sends_no_second_request(
    monkeypatch, capsys, mock_claude_client, how
):
    """CodeRabbit on #144, second review: the interrupt lands in the
    tool's last step, before the supervising task can cancel anything.
    The request carrying the tool's result must not go out."""
    from agent import claude
    from tests.test_claude import _registry_with

    rig = _VoiceRig(monkeypatch, _PLAIN_TURN)
    returned = []

    async def _run(_inp):
        if how == "press":
            rig.key(_PRESS, _RELEASE)
            await asyncio.sleep(0)  # the watcher reads the press
            assert rig.barge_in_event.is_set()
        else:
            rig.main.cancel()
        returned.append(True)
        return ToolResult(content="ok")

    _script_tool_call(mock_claude_client)
    monkeypatch.setattr("agent.loop.stream_turn", claude.stream_turn)
    registry = _registry_with("lookup", _run)
    monkeypatch.setattr("agent.loop.ToolRegistry", lambda _tools: registry)
    await _run_voice_until_done()

    assert returned == [True], "the tool must finish, not be cancelled"
    assert mock_claude_client.messages.stream.call_count == 1
    assert ("[barged in]" if how == "press" else "[stopped]") in capsys.readouterr().out
    assert rig.played() == ["Let me check."]
    assert rig.turns() == []


@pytest.mark.parametrize("held", [True, False], ids=["hold", "tap"])
async def test_voice_press_while_tool_runs_cancels_it(monkeypatch, capsys, held):
    rig = _tool_turn_rig(monkeypatch, *([_PLAIN_TURN] if held else []))
    rig.on["tool on"] = lambda: rig.key(_PRESS, *([] if held else [_RELEASE]))
    await _run_voice_until_done()
    assert "tool off" in rig.log
    assert "tool done" not in rig.log
    assert rig.edges()[3:6] == _CANCELLED_IN_THINKING
    assert "Two are due." not in rig.played()
    assert "[barged in]" in capsys.readouterr().out
    assert rig.listens == (2 if held else 1)
    assert rig.turns() == ([("user", "question 2"), ("assistant", "Fine.")] if held else [])


async def test_voice_press_in_second_round_pre_roll_plays_nothing(monkeypatch, capsys):
    """Tool done and round 2's audio ready, but not yet released."""
    rig = _tool_turn_rig(monkeypatch)

    async def _press_before_audio(text_chunks):
        async for text in text_chunks:
            if text == "Two are due.":
                rig.key(_PRESS, _RELEASE)
            yield text.encode()

    monkeypatch.setattr("agent.tts.synthesize", _press_before_audio)
    await _run_voice_until_done()
    assert "tool done" in rig.log
    assert rig.edges()[3:6] == _CANCELLED_IN_THINKING
    assert rig.played() == ["Let me check."]
    assert "[barged in]" in capsys.readouterr().out


# --- Ctrl+C at each point of a tool turn --------------------------------


@pytest.mark.parametrize("point", ["play:Let me check.", "tool on", "play:Two are due."])
async def test_voice_ctrl_c_in_a_tool_turn(monkeypatch, capsys, point):
    rig = _tool_turn_rig(monkeypatch)
    rig.on[point] = lambda: rig.main.cancel()
    await _run_voice_until_done()
    out = capsys.readouterr().out
    assert out.count("[stopped]") == 1
    assert rig.log.count("tool on") == rig.log.count("tool off")
    if point != "play:Two are due.":
        assert "tool done" not in rig.log
        assert "Two are due." not in rig.played()
    assert rig.edges()[-1].endswith(">LISTENING")
    assert rig.turns() == []


async def test_voice_ctrl_c_swallowed_by_cleanup_stops_at_the_boundary(monkeypatch, capsys):
    """Some cleanup eats the CancelledError. Only ``cancelling()`` still
    shows it, and the tool must not run."""
    rig = _tool_turn_rig(monkeypatch)
    rig.on["mic closed"] = lambda: rig.main.cancel()
    await _run_voice_until_done()
    assert "[stopped]" in capsys.readouterr().out
    assert "tool on" not in rig.log
    assert rig.edges()[-1] == "SPEAKING>LISTENING"
    assert rig.turns() == []


async def test_voice_ctrl_c_during_phase5_drain_is_not_swallowed(monkeypatch, capsys):
    """CodeRabbit on #141: a Ctrl+C that lands while the drain awaits the
    detector used to vanish."""
    rig = _VoiceRig(monkeypatch, _PLAIN_TURN)
    rig.on["detect off"] = lambda: rig.main.cancel()
    await _run_voice_until_done()
    assert "[stopped]" in capsys.readouterr().out
    assert "mic closed" in rig.log, "the rest of the cleanup must still run"
    assert rig.turns() == []


async def test_voice_ctrl_c_after_an_empty_stream_is_not_swallowed(monkeypatch, capsys):
    """The empty-stream path had the same swallow on its first await."""
    rig = _VoiceRig(monkeypatch, [TurnEnd("end_turn")])
    real_wait = asyncio.wait

    async def _cancel_after_pre_roll(tasks, **kw):
        names = {t.get_name() for t in tasks}
        result = await real_wait(tasks, **kw)
        if "voice-loop-barge-in-waiter-pre" in names:
            asyncio.get_running_loop().call_soon(rig.main.cancel)
        return result

    monkeypatch.setattr("asyncio.wait", _cancel_after_pre_roll)
    await _run_voice_until_done()
    out = capsys.readouterr().out
    assert "[stopped]" in out
    assert "[no reply]" not in out


@pytest.mark.parametrize(
    "task_name", ["voice-loop-barge-in-waiter-pre", "voice-loop-press-watcher"]
)
async def test_voice_ctrl_c_while_reaping_is_not_swallowed(monkeypatch, capsys, task_name):
    """A Ctrl+C that lands on the await of a task being reaped."""
    import agent.loop as _loop

    rig = _VoiceRig(monkeypatch, [TurnEnd("end_turn")])
    real_cancel = _loop._cancel_child

    def _ctrl_c_during_reap(task):
        if task.get_name() == task_name:
            asyncio.get_running_loop().call_soon(rig.main.cancel)
        return real_cancel(task)

    monkeypatch.setattr("agent.loop._cancel_child", _ctrl_c_during_reap)
    await _run_voice_until_done()
    out = capsys.readouterr().out
    assert "[stopped]" in out
    assert "[no reply]" not in out


# --- wiring, errors, slow and misbehaving tools --------------------------


@pytest.mark.parametrize("ending", ["clean", "press", "ctrl_c", "tts_error"])
async def test_voice_closes_stream_turn_before_the_turn_ends(monkeypatch, capsys, ending):
    """The Claude stream closes once on every exit, and an error from
    closing it does not replace the turn's outcome."""
    rig = _VoiceRig(monkeypatch, _PLAIN_TURN)

    async def _events():
        yield TextDelta("Fine. ")
        yield TextDelta("More.")
        if ending != "clean":
            await asyncio.Event().wait()

    class _Stream:
        def __init__(self, *_args):
            self._gen = _events()

        def __aiter__(self):
            return self

        async def __anext__(self):
            return await self._gen.__anext__()

        async def aclose(self):
            rig.note("stream closed")
            raise RuntimeError("close failed")

    monkeypatch.setattr("agent.loop.stream_turn", _Stream)
    if ending == "press":
        rig.on["THINKING>SPEAKING"] = lambda: rig.key(_PRESS, _RELEASE)
    elif ending == "ctrl_c":
        rig.on["THINKING>SPEAKING"] = lambda: rig.main.cancel()
    elif ending == "tts_error":

        async def _broken(text_chunks):
            async for _ in text_chunks:
                raise tts.TTSError("socket died")
            yield b""

        monkeypatch.setattr("agent.tts.synthesize", _broken)

    await _run_voice_until_done()
    assert rig.log.count("stream closed") == 1
    assert rig.log.index("stream closed") < rig.log.index("turn end")
    marker = {"press": "[barged in]", "ctrl_c": "[stopped]", "tts_error": "[tts]"}.get(ending, "")
    out = capsys.readouterr().out
    assert marker in out
    assert "[err]" not in out


@pytest.mark.parametrize("how", ["hold", "tap", "ctrl_c"])
async def test_voice_interrupt_while_the_stream_closes(monkeypatch, capsys, how):
    """CodeRabbit on #144, third review: the interrupt lands while the
    Claude stream's ``aclose`` is suspended, after a clean reply. The
    press watcher is still alive, so a held key records the next turn."""
    import agent.loop as _loop

    rig = _VoiceRig(monkeypatch, *[_PLAIN_TURN] * (2 if how == "hold" else 1))
    scripted = _loop.stream_turn

    class _SlowClose:
        def __init__(self, *args):
            self._gen = scripted(*args)

        def __aiter__(self):
            return self

        def __anext__(self):
            return self._gen.__anext__()

        async def aclose(self):
            await self._gen.aclose()
            if "stream closing" in rig.log:
                return
            rig.note("stream closing")
            if how == "ctrl_c":
                rig.main.cancel()
            else:
                rig.key(_PRESS, *([_RELEASE] if how == "tap" else []))
            for _ in range(5):
                await asyncio.sleep(0)
            rig.note("stream closed")

    monkeypatch.setattr("agent.loop.stream_turn", _SlowClose)
    await _run_voice_until_done()

    out = capsys.readouterr().out
    assert rig.log.index("drained") < rig.log.index("stream closing")
    if how == "ctrl_c":
        assert "stream closed" not in rig.log, "the close must have been interrupted"
        assert out.count("[stopped]") == 1
        assert rig.turns() == []
        assert rig.log.count("watch off") == 1
        assert rig.listens == 1
    else:
        # The reply had finished, so it is kept and nothing is barged in.
        assert "[barged in]" not in out
        assert rig.turns()[:2] == [("user", "question 1"), ("assistant", "Fine.")]
        assert rig.listens == (2 if how == "hold" else 1)
        # The watcher returns by itself once it has read the press.
        assert rig.log.index("stream closing") < rig.log.index("watch off")


async def test_voice_registry_reaches_build_messages_and_stream_turn(monkeypatch):
    """Tool schemas count toward the context budget, and Claude is asked
    with the registry ``run()`` built."""
    registry = ToolRegistry([_StubTool()])
    rig = _VoiceRig(monkeypatch, _PLAIN_TURN)
    monkeypatch.setattr("agent.loop.ToolRegistry", lambda _tools: registry)
    seen = []

    async def _build(_turn, buffer, base_system, *, tool_schemas=()):
        seen.append(tool_schemas)
        return (base_system, buffer.as_messages())

    monkeypatch.setattr("agent.loop.build_messages", _build)
    await _run_voice_until_done()
    assert seen == [registry.spec_for_claude()]
    assert seen[0], "the registry must be non-empty for this to prove anything"
    assert rig.calls[0][2] is registry


async def test_voice_press_during_build_messages_still_cancels(monkeypatch, capsys):
    """The watcher is spawned before context assembly, as before #122."""
    rig = _VoiceRig(monkeypatch, _PLAIN_TURN)

    async def _build(_turn, buffer, base_system, *, tool_schemas=()):
        await asyncio.sleep(0)
        assert "watch on" in rig.log
        rig.key(_PRESS, _RELEASE)
        await asyncio.sleep(0)
        assert rig.barge_in_event.is_set()
        return (base_system, buffer.as_messages())

    monkeypatch.setattr("agent.loop.build_messages", _build)
    await _run_voice_until_done()
    assert "[barged in]" in capsys.readouterr().out
    assert rig.played() == []
    assert rig.calls == [], "Claude must not be asked for a turn already cancelled"


async def test_voice_tool_outlasting_every_timeout_completes(monkeypatch, capsys):
    """A tool runs inside the next segment's playback task, with the
    output stream already open. With the real TTS and playback modules and
    every timer cut to 0.3 s or less, a tool of over a second trips none.

    The playback watchdog polls every 0.5 s, so it looks at least twice."""
    from tests.test_audio import _FakeOutputStream
    from tests.test_tts import _audio_frame, _FakeConnectCM, _FakeWebSocket, _final_frame

    script: list = []
    rig = _VoiceRig(monkeypatch, script, real_audio=True)
    timers = {
        "agent.tts.PROVIDER_INACTIVITY_TIMEOUT_S": 0.3,
        "agent.tts.INACTIVITY_TIMEOUT_S": 0.3,
        "agent.audio._CALLBACK_SILENCE_S": 0.3,
        "agent.stt.PTT_RELEASE_GRACE_MS": 300,
        "agent.stt.BARGEIN_CONFIRM_MS": 150,
        "agent.stt.RECEIVE_TIMEOUT_S": 0.3,
    }
    for name, value in timers.items():
        monkeypatch.setattr(name, value)

    sockets_at_tool = []
    sockets = []

    def _connect(url, *, additional_headers, **_kw):
        ws = _FakeWebSocket(post_end_of_input=[_audio_frame(b"\x01\x00" * 64), _final_frame()])
        sockets.append(ws)
        return _FakeConnectCM(ws, url, additional_headers)

    monkeypatch.setattr("agent.tts.ws_connect", _connect)
    monkeypatch.setattr("agent.audio.sd.RawOutputStream", _FakeOutputStream)

    async def _slow_tool():
        rig.note("tool on")
        sockets_at_tool.append((len(sockets), sockets[0].closed))
        await asyncio.sleep(1.2)
        rig.note("tool done")

    script.extend(_round(["Let me check."], _slow_tool, ["Two are due."]))
    assert await _run_voice_until_done(timeout=20.0) == 2

    assert "tool done" in rig.log
    assert rig.turns()[-1] == ("assistant", "Let me check. Two are due.")
    # Round 1's socket is closed and round 2's is not open yet.
    assert sockets_at_tool == [(1, True)]
    assert len(sockets) == 2
    out = capsys.readouterr().out
    for marker in ("[tts]", "[audio]", "[err]", "[stopped]", "[no reply]"):
        assert marker not in out


def _cancel_swallowing_registry(running: asyncio.Event) -> ToolRegistry:
    """A tool whose cleanup turns a cancel into an ordinary exception."""
    from tests.test_claude import _registry_with

    async def _run(_inp):
        running.set()
        try:
            await asyncio.Event().wait()
        except asyncio.CancelledError:
            raise RuntimeError("cleanup failed") from None

    return _registry_with("lookup", _run)


def _script_tool_call(mock_client) -> None:
    """Round 1 calls ``lookup``. Round 2 would answer."""
    from anthropic.types import ToolUseBlock

    from tests.test_claude import _script_rounds

    call = ToolUseBlock(id="toolu_1", name="lookup", input={}, type="tool_use")
    _script_rounds(
        mock_client,
        [(["Let me check."], "tool_use", [call]), (["Two are due."], "end_turn", [])],
    )


async def test_voice_press_beats_a_tool_that_swallows_the_cancel(
    monkeypatch, capsys, mock_claude_client
):
    """Without the guard in ``stream_turn`` round 2 starts, blocks on the
    playback gate, and the turn hangs."""
    from agent import claude

    running = asyncio.Event()
    registry = _cancel_swallowing_registry(running)
    _script_tool_call(mock_claude_client)
    rig = _VoiceRig(monkeypatch, _PLAIN_TURN)
    monkeypatch.setattr("agent.loop.stream_turn", claude.stream_turn)
    monkeypatch.setattr("agent.loop.ToolRegistry", lambda _tools: registry)

    async def _press_once_running():
        await running.wait()
        rig.key(_PRESS, _RELEASE)

    presser = asyncio.create_task(_press_once_running())
    await _run_voice_until_done()
    await presser
    assert mock_claude_client.messages.stream.call_count == 1
    assert "[barged in]" in capsys.readouterr().out
    assert rig.played() == ["Let me check."]


async def test_text_ctrl_c_beats_a_tool_that_swallows_the_cancel(
    monkeypatch, capsys, mock_claude_client
):
    from agent import claude
    from agent.loop import text_loop

    running = asyncio.Event()
    registry = _cancel_swallowing_registry(running)
    _script_tool_call(mock_claude_client)
    monkeypatch.setattr("agent.loop.stream_turn", claude.stream_turn)
    _make_input_script(monkeypatch, ["what's due?", EOFError()])

    task = asyncio.create_task(text_loop(ConversationBuffer(), registry))
    await running.wait()
    task.cancel()
    done, _ = await asyncio.wait({task}, timeout=5.0)
    assert done, "text_loop hung"
    assert task.result() == 0
    assert mock_claude_client.messages.stream.call_count == 1
    out = capsys.readouterr().out
    assert "[goodbye]" in out
    assert "Two are due." not in out


# =================================================================
# #143 — Ctrl+C: stopping a turn vs. ending the session
# =================================================================


def _cancel_like_the_runner(test_task: asyncio.Task) -> None:
    """Cancel every task at once, as ``asyncio.Runner.close()`` does."""
    for task in asyncio.all_tasks():
        if task is not test_task:
            task.cancel()


def _track_ptt_queue(monkeypatch, rig) -> None:
    """Give the rig the queue even if a turn stops before Phase 5.

    It normally learns it from the press watcher, which starts there."""
    import agent.loop as _loop

    real_release = _loop._watch_release

    async def _watch_release(queue, released):
        rig.ptt_queue = queue
        await real_release(queue, released)

    monkeypatch.setattr("agent.loop._watch_release", _watch_release)


def _interrupt_first_turn(monkeypatch, stage, act, *, absorbed_result=None, turns=2):
    """A rig on which ``act(rig)`` runs once while turn 1 is in ``stage``,
    which then waits forever. The other turns are plain ones.

    With ``absorbed_result``, the stage swallows the cancel and returns
    that instead, or raises it if it is an exception."""
    rig = _VoiceRig(monkeypatch, *[_PLAIN_TURN] * turns)
    rig.on["turn end"] = lambda: rig.key(_PRESS, _RELEASE)
    calls = 0

    def _wrap(target, real):
        async def _wrapped(*args, **kwargs):
            nonlocal calls
            calls += 1
            if calls == 1:
                rig.main = rig.main or asyncio.current_task()
                act(rig)
                try:
                    await asyncio.Event().wait()
                except asyncio.CancelledError:
                    if absorbed_result is None:
                        raise
                    if isinstance(absorbed_result, Exception):
                        raise absorbed_result from None
                    return absorbed_result
            return await real(*args, **kwargs)

        monkeypatch.setattr(target, _wrapped)

    import agent.loop as _loop

    _track_ptt_queue(monkeypatch, rig)

    if stage == "recording":
        _wrap("agent.stt.transcribe", stt.transcribe)
    elif stage == "memory write":
        _wrap("agent.loop.process_turn_for_memory", _loop.process_turn_for_memory)
    else:
        _wrap("agent.audio.playback", audio.playback)
    return rig


_STAGES = pytest.mark.parametrize("stage", ["recording", "memory write", "reply"])


@_STAGES
async def test_first_ctrl_c_stops_the_turn_and_the_next_one_works(monkeypatch, capsys, stage):
    import agent.loop as _loop

    rig = _interrupt_first_turn(monkeypatch, stage, lambda rig: rig.main.cancel())
    # An older exchange: a stop must not pop a turn it did not add.
    rig.buffer.append(Turn(role="user", content="before"))
    rig.buffer.append(Turn(role="assistant", content="Yes."))
    seen_cancelling: list[int] = []
    real_drain = _loop._drain_ptt_queue

    def _drain(queue, held):
        seen_cancelling.append(asyncio.current_task().cancelling())
        return real_drain(queue, held)

    monkeypatch.setattr("agent.loop._drain_ptt_queue", _drain)

    assert await _run_voice_until_done() == 2  # the PTT script ran out
    out = capsys.readouterr().out
    assert out.count("[stopped]") == 1
    assert "[goodbye]" not in out
    turns = rig.turns()
    assert turns[:2] == [("user", "before"), ("assistant", "Yes.")]
    assert [role for role, _ in turns[2:]] == ["user", "assistant"]
    assert turns[-1] == ("assistant", "Fine.")
    # The stop took its cancel back, so the next one starts from zero.
    assert seen_cancelling == [0, 0]


@_STAGES
async def test_shutdown_during_a_turn_says_goodbye_once(monkeypatch, capsys, stage):
    test_task = asyncio.current_task()
    rig = _interrupt_first_turn(monkeypatch, stage, lambda _rig: _cancel_like_the_runner(test_task))
    rig.on.clear()  # no next turn to press for
    rig.buffer.append(Turn(role="user", content="before"))
    rig.buffer.append(Turn(role="assistant", content="Yes."))

    assert await _run_voice_until_done() == 0
    out = capsys.readouterr().out
    assert out.count("[goodbye]") == 1
    assert "[stopped]" not in out
    assert "[ptt]" not in out
    assert rig.turns() == [("user", "before"), ("assistant", "Yes.")]


@pytest.mark.parametrize("shutdown", [False, True], ids=["stop", "shutdown"])
@pytest.mark.parametrize(
    "result",
    [
        "remember that I like tea",
        "",
        stt.STTTimeout(partial="remember"),
        stt.STTError("socket closed"),
        stt.STTFatal("fatal"),
        stt.STTAuthError("bad key"),
        stt.STTForceEndTurnUnsupported("unsupported"),
    ],
    ids=lambda r: type(r).__name__ if isinstance(r, Exception) else r[:8] or "empty",
)
async def test_ctrl_c_absorbed_by_transcribe_still_stops_the_turn(
    monkeypatch, capsys, result, shutdown
):
    """``transcribe``'s own cleanup can swallow our cancel and return or
    fail anyway. That turn must not be stored, remembered or reported."""
    test_task = asyncio.current_task()

    def _act(rig):
        if shutdown:
            _cancel_like_the_runner(test_task)
        else:
            rig.main.cancel()

    rig = _interrupt_first_turn(monkeypatch, "recording", _act, absorbed_result=result)
    if shutdown:
        rig.on.clear()  # no next turn to press for
    remembered: list[str] = []

    async def _writer(_db_path, text, **_kwargs):
        remembered.append(text)

    monkeypatch.setattr("agent.loop.process_turn_for_memory", _writer)

    code = await _run_voice_until_done()
    out = capsys.readouterr().out
    for line in ("[no speech]", "[stt", "[auth]"):
        assert line not in out
    if shutdown:
        assert code == 0
        assert out.count("[goodbye]") == 1
        assert "[stopped]" not in out
        assert rig.turns() == []
        assert remembered == []
    else:
        assert code == 2  # the PTT script ran out
        assert out.count("[stopped]") == 1
        # Only the next turn was stored and remembered.
        assert rig.turns() == [("user", "question 1"), ("assistant", "Fine.")]
        assert remembered == ["question 1"]


async def test_ctrl_c_after_an_absorbed_one_only_stops_its_turn(monkeypatch, capsys):
    """An absorbed cancel must not stay counted, or the next Ctrl+C looks
    like one from outside and ends the session."""
    rig = _interrupt_first_turn(
        monkeypatch,
        "recording",
        lambda rig: rig.main.cancel(),
        absorbed_result=stt.STTError("socket closed"),
        turns=3,
    )

    def _next_turn():
        rig.on["turn end"] = lambda: rig.key(_PRESS, _RELEASE)
        rig.key(_PRESS, _RELEASE)

    rig.on["turn end"] = _next_turn
    rig.on["play:Fine."] = lambda: rig.main.cancel()

    assert await _run_voice_until_done() == 2  # the PTT script ran out
    out = capsys.readouterr().out
    assert out.count("[stopped]") == 2
    assert "[goodbye]" not in out
    assert rig.turns() == [("user", "question 2"), ("assistant", "Fine.")]


async def test_ctrl_c_pending_when_transcribe_returns_only_stops_the_turn(monkeypatch, capsys):
    """The cancel comes while our task is running, so it is not delivered
    until the task suspends. It must not fire again at the idle wait."""
    rig = _VoiceRig(monkeypatch, _PLAIN_TURN, _PLAIN_TURN)
    _track_ptt_queue(monkeypatch, rig)
    rig.on["turn end"] = lambda: rig.key(_PRESS, _RELEASE)
    real_transcribe = stt.transcribe

    async def _transcribe(chunks, release):
        text = await real_transcribe(chunks, release)
        if rig.listens == 1:
            # Let the release watcher finish: reaping a live one would
            # suspend and hide the pending cancel.
            await release.wait()
            await asyncio.sleep(0)
            rig.main.cancel()
        return text

    monkeypatch.setattr("agent.stt.transcribe", _transcribe)

    assert await _run_voice_until_done() == 2  # the PTT script ran out
    out = capsys.readouterr().out
    assert out.count("[stopped]") == 1
    assert "[goodbye]" not in out
    assert rig.turns() == [("user", "question 2"), ("assistant", "Fine.")]


def _cancel_pending_at(monkeypatch, site, call=1):
    """Cancel the running task just before ``site`` makes its n-th call to
    ``_parent_cancel_landed``, as a SIGINT between two bytecodes does."""
    import agent.loop as _loop

    real_landed = _loop._parent_cancel_landed
    hits: list[str] = []

    def _landed(before):
        if sys._getframe(1).f_code.co_name == site:
            hits.append(site)
            if len(hits) == call:
                asyncio.current_task().cancel()
        return real_landed(before)

    monkeypatch.setattr("agent.loop._parent_cancel_landed", _landed)
    return hits


@pytest.mark.parametrize(
    ("site", "press_at"),
    [
        # Before any audio: no mic is open, whose close would suspend.
        ("_speak_segment", "watch on"),
        ("_after_segment", "mic closed"),
        ("_speak_turn", "play:Let me check."),
    ],
)
async def test_ctrl_c_pending_at_a_manual_raise_only_stops_the_turn(
    monkeypatch, capsys, site, press_at
):
    """With Right Alt already pressed both watchers are done, so nothing
    after the raise suspends and only the checkpoint takes the cancel."""
    rig = _tool_turn_rig(monkeypatch, _PLAIN_TURN)
    hits = _cancel_pending_at(monkeypatch, site)
    rig.on[press_at] = lambda: rig.key(_PRESS, _RELEASE)
    rig.on["turn end"] = lambda: rig.key(_PRESS, _RELEASE)

    assert await _run_voice_until_done() == 2  # the PTT script ran out
    assert site in hits
    out = capsys.readouterr().out
    assert out.count("[stopped]") == 1
    assert "[barged in]" not in out
    assert "[goodbye]" not in out
    # Only turn 2 is stored. Which script it plays depends on whether
    # turn 1 got as far as asking Claude.
    assert [role for role, _ in rig.turns()] == ["user", "assistant"]
    assert rig.turns()[0] == ("user", "question 2")


async def test_ctrl_c_pending_at_the_per_turn_raise_does_not_cut_the_teardown_short(monkeypatch):
    """This raise ends the session. A cancel still pending would hit the
    classifier drain and skip the PTT teardown after it."""
    import agent.loop as _loop
    from agent.claude import NetworkError

    _VoiceRig(monkeypatch, _PLAIN_TURN)
    # Call 1 is the release watcher's reap, call 2 the press watcher's.
    hits = _cancel_pending_at(monkeypatch, "voice_loop", call=2)

    async def _fail(*_args, **_kwargs):
        raise NetworkError("down")  # leaves the press watcher to voice_loop

    monkeypatch.setattr("agent.loop.build_messages", _fail)
    drained: list[str] = []

    async def _drain():
        await asyncio.sleep(0)
        drained.append("drained")

    monkeypatch.setattr(_loop, "_drain_classifier_tasks", _drain)

    task = asyncio.create_task(_loop.run())
    await asyncio.wait({task}, timeout=5.0)
    assert task.cancelled()
    assert len(hits) == 2
    assert drained == ["drained"]


def _absorb_in_watcher_reap(monkeypatch, rig):
    """Ctrl+C lands while turn 1's cleanup awaits the release watcher."""
    import agent.loop as _loop

    real_release = _loop._watch_release
    absorbed: list[str] = []

    async def _watch_release(queue, released):
        await real_release(queue, released)
        try:
            await asyncio.Event().wait()
        except asyncio.CancelledError:
            if not absorbed:
                absorbed.append("reap")
                rig.main.cancel()
            raise

    monkeypatch.setattr("agent.loop._watch_release", _watch_release)
    return absorbed


def _absorb_in_tts_close(monkeypatch, rig):
    """Ctrl+C lands in turn 1's TTS close, which swallows it (#134)."""
    real_synthesize = tts.synthesize
    absorbed: list[str] = []

    class _Synth:
        def __init__(self, text_chunks):
            self._chunks = real_synthesize(text_chunks)

        def __aiter__(self):
            return self._chunks

        async def aclose(self):
            if not absorbed:
                absorbed.append("tts")
                rig.main.cancel()
                with contextlib.suppress(asyncio.CancelledError):
                    await asyncio.sleep(0)

    monkeypatch.setattr("agent.tts.synthesize", _Synth)
    return absorbed


@pytest.mark.parametrize("absorb", [_absorb_in_watcher_reap, _absorb_in_tts_close])
async def test_an_absorbed_ctrl_c_does_not_carry_into_the_next_turn(monkeypatch, capsys, absorb):
    """Turn 1 absorbs one, a cancel stops turn 2, and turn 3 works."""
    import agent.loop as _loop

    rig = _VoiceRig(monkeypatch, *[_PLAIN_TURN] * 3)
    absorbed = absorb(monkeypatch, rig)
    at_drain: list[int] = []
    real_drain = _loop._drain_ptt_queue

    def _drain(queue, held):
        at_drain.append(asyncio.current_task().cancelling())
        return real_drain(queue, held)

    monkeypatch.setattr("agent.loop._drain_ptt_queue", _drain)

    def _after_turn_1():
        rig.on["play:Fine."] = lambda: rig.main.cancel()
        rig.on["turn end"] = lambda: rig.key(_PRESS, _RELEASE)
        rig.key(_PRESS, _RELEASE)

    rig.on["turn end"] = _after_turn_1

    assert await _run_voice_until_done() == 2  # the PTT script ran out
    assert len(absorbed) == 1
    out = capsys.readouterr().out
    assert out.count("[stopped]") == 1
    assert "[goodbye]" not in out
    assert [text for role, text in rig.turns() if role == "user"] == ["question 1", "question 3"]
    # The reap takes its own count back; the rest waits for the next turn.
    assert at_drain == [0 if absorb is _absorb_in_watcher_reap else 1, 0, 0]


async def test_ctrl_c_pending_at_the_watcher_reap_does_not_end_the_session(monkeypatch, capsys):
    """Same press, but not delivered yet: it must not fire at idle."""
    rig = _VoiceRig(monkeypatch, _PLAIN_TURN, _PLAIN_TURN)
    _cancel_pending_at(monkeypatch, "voice_loop")
    rig.on["turn end"] = lambda: rig.key(_PRESS, _RELEASE)

    assert await _run_voice_until_done() == 2  # the PTT script ran out
    assert "[goodbye]" not in capsys.readouterr().out
    assert len(rig.turns()) == 4


@pytest.mark.parametrize("stale", [False, True], ids=["clean", "after-an-absorbed-one"])
@pytest.mark.parametrize("when", ["pending", "waiting"])
async def test_ctrl_c_at_idle_says_goodbye(monkeypatch, capsys, stale, when):
    """``pending``: it lands just before the loop is back at idle.
    ``waiting``: it lands during the wait for a press."""
    rig = _VoiceRig(monkeypatch, _PLAIN_TURN, _PLAIN_TURN)
    absorbed = _absorb_in_tts_close(monkeypatch, rig) if stale else []

    async def _press_later():
        for _ in range(5):
            await asyncio.sleep(0)
        rig.main.cancel()

    later: list[asyncio.Task] = []
    if when == "pending":
        rig.on["turn end"] = lambda: rig.main.cancel()
    else:
        rig.on["turn end"] = lambda: later.append(asyncio.create_task(_press_later()))

    assert await _run_voice_until_done() == 0
    assert len(absorbed) == stale
    out = capsys.readouterr().out
    assert out.count("[goodbye]") == 1
    assert "[stopped]" not in out
    assert rig.turns() == [("user", "question 1"), ("assistant", "Fine.")]


async def test_forget_absorbed_cancels_tells_absorbed_from_pending():
    from agent.loop import _forget_absorbed_cancels

    async def _absorbed_then_pending():
        task = asyncio.current_task()
        for _ in range(2):
            task.cancel()
            with contextlib.suppress(asyncio.CancelledError):
                await asyncio.sleep(0)
        await _forget_absorbed_cancels(1)
        counts = [task.cancelling()]
        task.cancel()
        try:
            await _forget_absorbed_cancels(1)
        except asyncio.CancelledError:
            counts.append(task.cancelling())
        return counts

    # The pending one is raised, and not taken back.
    assert await asyncio.create_task(_absorbed_then_pending()) == [1, 2]


async def test_an_outside_cancel_while_recording_is_not_swallowed(monkeypatch, capsys):
    """Two cancels: one is not ours, and the pump is untouched."""

    def _twice(rig):
        rig.main.cancel()
        rig.main.cancel()

    _interrupt_first_turn(monkeypatch, "recording", _twice)
    from agent.loop import run

    task = asyncio.create_task(run())
    await asyncio.wait({task}, timeout=5.0)
    assert task.cancelled()
    out = capsys.readouterr().out
    assert "[stopped]" not in out
    assert "[goodbye]" not in out


async def test_cancelled_pump_at_idle_is_a_shutdown_not_a_ptt_failure(monkeypatch, capsys):
    """Some cleanup swallowed ``voice_loop``'s own cancel, so idle only
    sees the sentinel of the pump the runner cancelled."""
    rig = _VoiceRig(monkeypatch, _PLAIN_TURN, _PLAIN_TURN)

    def _cancel_pump():
        (pump,) = (t for t in asyncio.all_tasks() if t.get_name() == "voice-loop-ptt-pump")
        pump.cancel()

    rig.on["turn end"] = _cancel_pump
    assert await _run_voice_until_done() == 0
    out = capsys.readouterr().out
    assert out.count("[goodbye]") == 1
    assert "[ptt]" not in out


@pytest.mark.parametrize(
    ("ending", "message"),
    [
        ([("raise", OSError("hook died"))], "[ptt] OSError: hook died"),
        ([], "[ptt] event stream ended at idle wait"),
    ],
    ids=["raised", "ended"],
)
async def test_a_dead_pump_is_still_a_ptt_failure(monkeypatch, capsys, ending, message):
    _VoiceRig(monkeypatch, _PLAIN_TURN)
    monkeypatch.setattr("agent.ptt.events", lambda: _scripted_async_gen(ending))
    assert await _run_voice_until_done() == 2
    out = capsys.readouterr().out
    assert message in out
    assert "[goodbye]" not in out


@pytest.fixture
def sigint_calls():
    """A recording SIGINT handler: ``(calls, handler)``."""
    calls: list[int] = []

    def _handler(signum, _frame):
        calls.append(signum)

    before = signal.signal(signal.SIGINT, _handler)
    yield calls, _handler
    signal.signal(signal.SIGINT, before)


async def _run_text_until_eof(monkeypatch):
    from agent.loop import run

    _set_text_argv(monkeypatch)
    _set_all_keys(monkeypatch)
    monkeypatch.setattr("agent.loop.load_dotenv", lambda: None)
    _make_input_script(monkeypatch, [EOFError()])
    return await run()


async def test_run_holds_ctrl_c_while_the_registry_closes(monkeypatch, sigint_calls):
    calls, _handler = sigint_calls

    async def _aclose(self):
        signal.raise_signal(signal.SIGINT)

    monkeypatch.setattr("agent.loop.ToolRegistry.aclose", _aclose)
    assert await _run_text_until_eof(monkeypatch) == 130
    assert calls == []


async def test_run_ends_the_hold_as_soon_as_the_registry_is_closed(monkeypatch, sigint_calls):
    calls, handler = sigint_calls
    assert await _run_text_until_eof(monkeypatch) == 0
    assert signal.getsignal(signal.SIGINT) is handler
    signal.raise_signal(signal.SIGINT)
    assert calls == [signal.SIGINT]


async def test_run_puts_the_sigint_handler_back_when_closing_fails(monkeypatch, sigint_calls):
    _calls, handler = sigint_calls

    async def _aclose(self):
        raise RuntimeError("close failed")

    monkeypatch.setattr("agent.loop.ToolRegistry.aclose", _aclose)
    with pytest.raises(RuntimeError, match="close failed"):
        await _run_text_until_eof(monkeypatch)
    assert signal.getsignal(signal.SIGINT) is handler


# =================================================================
# #149 — the session is saved before the tools are closed
# =================================================================


def _saved_texts():
    from agent.session import default_session_path, load_session

    return [t.content for t in load_session(default_session_path())]


async def test_session_is_saved_while_a_stuck_tool_worker_blocks_the_close(monkeypatch):
    from agent.loop import run

    closing = asyncio.Event()
    release = threading.Event()

    class _Stuck(_StubTool):
        async def aclose(self):
            closing.set()
            await asyncio.to_thread(release.wait)

    monkeypatch.setattr("agent.loop.canvas_tools", lambda: [_Stuck()])
    monkeypatch.setattr("agent.loop.load_dotenv", lambda: None)
    _set_text_argv(monkeypatch)
    _set_all_keys(monkeypatch)
    _make_input_script(monkeypatch, ["one?", "two?", EOFError()])
    _script_turns(monkeypatch, [TextDelta("One.")], [TextDelta("Two.")])

    task = asyncio.create_task(run())
    try:
        await asyncio.wait(
            {task, asyncio.create_task(closing.wait())}, timeout=10, return_when="FIRST_COMPLETED"
        )
        assert closing.is_set()
        assert not task.done()
        assert _saved_texts() == ["one?", "One.", "two?", "Two."]
    finally:
        release.set()
        await asyncio.wait({task}, timeout=10)
    assert task.result() == 0


@pytest.mark.parametrize("code", [0, 2])
async def test_a_failed_early_save_does_not_stop_the_shutdown(monkeypatch, caplog, code):
    from agent.loop import run

    def _boom(*_args):
        raise PermissionError("secret detail")

    monkeypatch.setattr("agent.session.os.replace", _boom)
    built, closed = _track_registries(monkeypatch)
    monkeypatch.setattr("agent.loop.load_dotenv", lambda: None)
    _set_text_argv(monkeypatch)
    _set_all_keys(monkeypatch)

    async def _loop(buffer, registry):
        return code

    monkeypatch.setattr("agent.loop.text_loop", _loop)

    assert await run() == code
    assert closed == built and len(built) == 1
    logged = [r.getMessage() for r in caplog.records if r.name == "agent.session"]
    assert logged == ["session save failed: PermissionError"]


async def test_startup_failure_before_the_load_leaves_the_session_file_alone(monkeypatch):
    from agent.loop import run
    from agent.session import default_session_path

    path = default_session_path()
    path.write_bytes(b"an earlier conversation")

    def _boom(_path):
        raise RecursionError("load failed")

    monkeypatch.setattr("agent.loop.load_session", _boom)
    monkeypatch.setattr("agent.loop.load_dotenv", lambda: None)
    built, closed = _track_registries(monkeypatch)
    _set_text_argv(monkeypatch)
    _set_all_keys(monkeypatch)

    with pytest.raises(RecursionError, match="load failed"):
        await run()
    assert path.read_bytes() == b"an earlier conversation"
    assert closed == built and len(built) == 1


# =================================================================
# #123 — the Canvas tool through both loops
# =================================================================

_CANVAS_URL = "https://canvas.ucsc.edu/feeds/calendars/user_FAKE.ics"


def _script_canvas_turn(monkeypatch, mock_client) -> list[ToolRegistry]:
    """Real ``run()`` wiring and ``stream_turn``; fake Claude and Canvas.

    Returns the list that receives the registry ``run()`` builds.
    """
    import httpx
    from anthropic.types import ToolUseBlock

    from agent import claude
    from tests.test_canvas import calendar, event
    from tests.test_claude import _script_rounds

    # Far-off dates: the result is about wiring, not about the window.
    feed = calendar(event("assignment-1", "Lab 4 [CSE 30]", "20991231"))
    monkeypatch.setenv("CANVAS_CALENDAR_FEED_URL", _CANVAS_URL)
    monkeypatch.setattr(
        "agent.tools.canvas.AsyncHTTPTransport",
        lambda: httpx.MockTransport(lambda _request: httpx.Response(200, content=feed)),
    )
    call = ToolUseBlock(id="toolu_1", name="canvas_due_soon", input={}, type="tool_use")
    _script_rounds(
        mock_client,
        [(["Let me check."], "tool_use", [call]), (["Nothing due."], "end_turn", [])],
    )
    monkeypatch.setattr("agent.loop.stream_turn", claude.stream_turn)
    built, _closed = _track_registries(monkeypatch)
    return built


def _assert_canvas_turn(mock_client, built) -> None:
    """Both requests offer the tool; the second carries its result."""
    from agent.system_prompt import build_system_prompt

    [registry] = built
    first, second = (c.kwargs for c in mock_client.messages.stream.call_args_list)
    for request in (first, second):
        assert [t["name"] for t in request["tools"]] == ["canvas_due_soon"]
        assert request["system"] == build_system_prompt(registry)
        assert "Let me check" in request["system"]
    [block] = second["messages"][-1]["content"]
    assert block["is_error"] is False
    assert "Nothing due in this window." in block["content"]


async def test_text_turn_with_canvas(monkeypatch, capsys, mock_claude_client):
    from agent.loop import run

    built = _script_canvas_turn(monkeypatch, mock_claude_client)
    _set_text_argv(monkeypatch)
    monkeypatch.setenv("ANTHROPIC_API_KEY", "test-key")
    monkeypatch.setattr("agent.loop.load_dotenv", lambda: None)
    buffer = ConversationBuffer()
    monkeypatch.setattr("agent.loop.load_session", lambda path: buffer)
    _make_input_script(monkeypatch, ["what's due this week?", EOFError()])

    assert await run() == 0
    _assert_canvas_turn(mock_claude_client, built)
    assert [(t.role, t.content) for t in buffer] == [
        ("user", "what's due this week?"),
        ("assistant", "Let me check. Nothing due."),
    ]
    out = capsys.readouterr().out
    assert "canvas_due_soon is disabled" not in out
    assert "user_FAKE" not in out


async def test_text_turn_with_stocks(monkeypatch, capsys, mock_claude_client):
    """#124 — real ``run()`` wiring; Claude and the fetch seam are fake."""
    from anthropic.types import ToolUseBlock

    from agent import claude
    from agent.loop import run
    from agent.tools import stocks
    from tests.test_claude import _script_rounds
    from tests.test_stocks import _NEWS, _QUOTE

    asked = []

    def _fetch(self, symbol, budget):
        asked.append(symbol)
        return stocks.RawLookup([_QUOTE], _NEWS)

    monkeypatch.setattr(stocks._Yahoo, "preload", lambda self: None)
    monkeypatch.setattr(stocks._Yahoo, "fetch", _fetch)
    monkeypatch.setenv("FRIDAY_STOCKS_ENABLED", "1")
    monkeypatch.setenv("ANTHROPIC_API_KEY", "test-key")
    call = ToolUseBlock(id="t1", name="stock_quote", input={"symbol": "NVDA"}, type="tool_use")
    _script_rounds(
        mock_claude_client,
        [(["One sec."], "tool_use", [call]), (["Up a touch at the close."], "end_turn", [])],
    )
    monkeypatch.setattr("agent.loop.stream_turn", claude.stream_turn)
    _set_text_argv(monkeypatch)
    monkeypatch.setattr("agent.loop.load_dotenv", lambda: None)
    buffer = ConversationBuffer()
    monkeypatch.setattr("agent.loop.load_session", lambda path: buffer)
    _make_input_script(monkeypatch, ["what's happening with Nvidia?", EOFError()])

    assert await run() == 0
    assert asked == ["NVDA"]
    first, second = (c.kwargs for c in mock_claude_client.messages.stream.call_args_list)
    assert [t["name"] for t in first["tools"]] == ["stock_quote"]
    [block] = second["messages"][-1]["content"]
    assert block["is_error"] is False
    assert "(NVDA): 141.83 USD" in block["content"]
    assert [t.content for t in buffer] == [
        "what's happening with Nvidia?",
        "One sec. Up a touch at the close.",
    ]
    assert "stock_quote is disabled" not in capsys.readouterr().out


async def test_text_turn_with_commute(monkeypatch, capsys, mock_claude_client):
    """#125 — real ``run()`` wiring; Claude and Mapbox are fake."""
    import httpx
    from anthropic.types import ToolUseBlock

    from agent import claude
    from agent.loop import run
    from tests.test_claude import _script_rounds
    from tests.test_commute import ENV, TOKEN, reply

    monkeypatch.setattr(
        "agent.tools.commute.AsyncHTTPTransport",
        lambda: httpx.MockTransport(lambda _request: reply(minutes=20)),
    )
    for name, value in ENV.items():
        monkeypatch.setenv(name, value)
    monkeypatch.setenv("ANTHROPIC_API_KEY", "test-key")
    call = ToolUseBlock(
        id="t1", name="commute_departure", input={"destination": "work"}, type="tool_use"
    )
    _script_rounds(
        mock_claude_client,
        [(["One sec."], "tool_use", [call]), (["Twenty minutes."], "end_turn", [])],
    )
    monkeypatch.setattr("agent.loop.stream_turn", claude.stream_turn)
    _set_text_argv(monkeypatch)
    monkeypatch.setattr("agent.loop.load_dotenv", lambda: None)
    buffer = ConversationBuffer()
    monkeypatch.setattr("agent.loop.load_session", lambda path: buffer)
    _make_input_script(monkeypatch, ["how long to work?", EOFError()])

    assert await run() == 0
    first, second = (c.kwargs for c in mock_claude_client.messages.stream.call_args_list)
    assert [t["name"] for t in first["tools"]] == ["commute_departure"]
    [block] = second["messages"][-1]["content"]
    assert block["is_error"] is False
    assert "Trip: home to work, 20 min" in block["content"]
    assert [t.content for t in buffer] == ["how long to work?", "One sec. Twenty minutes."]
    out = capsys.readouterr().out
    assert "commute_departure is disabled" not in out
    assert TOKEN not in out


async def test_voice_turn_with_canvas(monkeypatch, capsys, mock_claude_client):
    # The rig first: it patches ``stream_turn`` too.
    rig = _VoiceRig(monkeypatch, _PLAIN_TURN)
    built = _script_canvas_turn(monkeypatch, mock_claude_client)

    await _run_voice_until_done()
    _assert_canvas_turn(mock_claude_client, built)
    assert rig.played() == ["Let me check.", "Nothing due."]
    assert rig.turns() == [
        ("user", "question 1"),
        ("assistant", "Let me check. Nothing due."),
    ]
    assert "user_FAKE" not in capsys.readouterr().out
