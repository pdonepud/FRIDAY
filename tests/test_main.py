"""Tests for the ``python -m agent`` entry point (#137, #143)."""

from __future__ import annotations

import asyncio
import functools
import gc
import itertools
import json
import os
import signal
import subprocess
import sys
import textwrap
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pytest

from agent.sigint import hold_sigint
from tests.network_guard import DEAD_URL

_REPO_ROOT = Path(__file__).resolve().parents[1]

# The child plays a plan: per turn, where Ctrl+C lands ("recording",
# "transcribed", just before the transcript is returned, "reply", or
# None for a turn that completes), then one press at idle if
# the session is still running. No sleeps: each step waits on the
# per-turn PTT drain, the last thing a turn does before the idle wait.
_CHILD = textwrap.dedent(
    """
    import asyncio
    import json
    import os
    import runpy
    import signal
    import sys
    import sqlite3
    import threading
    import time
    from datetime import timedelta
    from pathlib import Path

    repo_root, data_dir = sys.argv[1], Path(sys.argv[2])
    plan = json.loads(sys.argv[3])
    press_times = []
    sys.path.insert(0, repo_root)

    # A missed mock must kill this child, not reach the network.
    from tests.network_guard import install_in_child

    install_in_child()

    import agent.audio
    import agent.context
    import agent.heartbeat
    import agent.job_store
    import agent.loop
    import agent.memory
    import agent.paths
    import agent.proactive
    import agent.prompt
    import agent.ptt
    import agent.session
    import agent.stt
    import agent.tools
    import agent.tts
    from agent.events import TextDelta, TurnEnd

    def _patch(owner, name, value):
        # A renamed internal must fail here, not run unmocked and hang.
        if not hasattr(owner, name):
            sys.exit(f"test_main: {owner!r} has no {name!r}; update the patch")
        setattr(owner, name, value)

    # Each module holds its own binding of get_data_dir.
    for module in (agent.paths, agent.memory, agent.session, agent.job_store):
        _patch(module, "get_data_dir", lambda: data_dir)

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

    def _note_press():
        print("<press>")
        press_times.append(time.time())
        (data_dir / "presses").write_text(json.dumps(press_times))

    def _press():
        _note_press()
        signal.raise_signal(signal.SIGINT)

    def _sigint():
        asyncio.get_running_loop().call_soon(_press)

    async def _a_few_steps():
        for _ in range(5):
            await asyncio.sleep(0)

    turn_ended = asyncio.Event()
    real_drain = agent.loop._drain_ptt_queue

    def _drain_ptt_queue(*args, **kwargs):
        result = real_drain(*args, **kwargs)
        turn_ended.set()
        return result

    async def _events():
        for stop in plan["turns"]:
            yield agent.ptt.PTTEvent.PRESSED
            if stop != "recording":
                yield agent.ptt.PTTEvent.RELEASED
            await turn_ended.wait()
            turn_ended.clear()
            if stop == "recording":
                # The key was still down when the turn was stopped.
                yield agent.ptt.PTTEvent.RELEASED
        _before_last_press()
        _sigint()
        await _never()

    turn = 0

    async def _transcribe(_chunks, release):
        global turn
        turn += 1
        if plan["turns"][turn - 1] == "transcribed":
            await release.wait()
            await _a_few_steps()
            _press()  # we are running, so the cancel is left pending
        if plan["turns"][turn - 1] == "recording":
            _sigint()
            await _never()
        return f"question {turn}"

    async def _stream_turn(_messages, _system, _registry):
        if plan.get("job") and not plan.get("no_job"):
            await job_started.wait()
        if plan.get("dies") and turn == 2:
            while any(t.get_name() == "heartbeat" for t in asyncio.all_tasks()):
                await asyncio.sleep(0.01)
        if plan["turns"][turn - 1] == "reply":
            _sigint()
            try:
                await _never()
            finally:
                if plan.get("press_in_teardown") and turn == len(plan["turns"]):
                    _sigint()
                    await _a_few_steps()
        yield TextDelta(f"Answer {turn}.")
        yield TurnEnd("end_turn")

    async def _synthesize(text_chunks):
        async for _ in text_chunks:
            yield b"ab"

    real_aclose = agent.loop.ToolRegistry.aclose

    async def _aclose(self):
        for _ in range(plan.get("presses_in_close", 0)):
            _sigint()
            await _a_few_steps()
        await real_aclose(self)
        print("<registry closed>")

    class _StuckTool:
        spec = agent.tools.ToolSpec("stuck", "stuck", {"type": "object"}, 5.0, True)

        async def aclose(self):
            # A worker that never ends, then a force-stop: no more
            # cleanup and no atexit.
            worker = asyncio.create_task(asyncio.to_thread(threading.Event().wait))
            await asyncio.wait({worker}, timeout=0.2)
            print("<force-stopped>", flush=True)
            os._exit(99)

    # -- #168: the heartbeat with a job that is stuck --------------------

    job_started = asyncio.Event()

    async def _job():
        if plan.get("dies"):
            (data_dir / "jobs.db").unlink()
        job_started.set()
        if plan["job"] == "thread":
            await asyncio.to_thread(time.sleep, 60)
        while plan["job"] == "task":
            try:
                await asyncio.sleep(60)
            except asyncio.CancelledError:
                pass
        return agent.heartbeat.JobResult()

    def _jobs(_registry):
        every = agent.heartbeat.Every(timedelta(hours=1))
        return [agent.heartbeat.Job("probe", "probe", every, _job)]

    def _write_slowly(ready):
        db = sqlite3.connect(data_dir / "memory.db", isolation_level=None)
        db.execute("BEGIN IMMEDIATE")
        db.execute("CREATE TABLE late_write (x)")
        ready.set()
        time.sleep(plan["memory_write_s"])
        db.execute("COMMIT")

    def _before_last_press():
        time.sleep(plan.get("pause_s", 0))
        if plan.get("locked"):
            global locker
            locker = sqlite3.connect(data_dir / "jobs.db", isolation_level=None)
            locker.execute("BEGIN IMMEDIATE")
        if plan.get("memory_write_s"):
            ready = threading.Event()
            threading.Thread(target=_write_slowly, args=(ready,), daemon=True).start()
            ready.wait()

    class _SlowTool:
        def __init__(self, name):
            self.spec = agent.tools.ToolSpec(name, name, {"type": "object"}, 5.0, True)

        async def aclose(self):
            print(f"<closing {self.spec.name}>")
            ends_at = time.monotonic() + plan["tool_close_s"]
            while time.monotonic() < ends_at:
                try:
                    await asyncio.sleep(ends_at - time.monotonic())
                except asyncio.CancelledError:
                    if not plan.get("tool_never_closes"):
                        raise

    def _input(_prompt):
        global turn
        if plan.get("job"):
            print("<blocking input>")
        turn += 1
        if turn <= len(plan["turns"]):
            return f"question {turn}"
        # What input() does when Ctrl+C is pressed in a console.
        _before_last_press()
        _press()
        raise KeyboardInterrupt

    real_ask = agent.prompt.Prompt.ask

    async def _ask(self, message):
        # Types into the real prompt, Ctrl+C included.
        global turn
        turn += 1
        if turn <= len(plan["turns"]):
            keyboard.send_text(f"question {turn}\\r")
        else:
            _before_last_press()
            _note_press()
            keyboard.send_text("\\x03")
        return await real_ask(self, message)

    real_stop = agent.loop.stop_heartbeat

    async def _stop_heartbeat(task):
        started = time.monotonic()
        absorbed = await real_stop(task)
        (data_dir / "stop_s").write_text(str(time.monotonic() - started))
        return absorbed

    _patch(agent.loop, "stop_heartbeat", _stop_heartbeat)
    _patch(agent.proactive, "scheduled_jobs", _jobs)
    if "tool_close_s" in plan:
        _patch(agent.loop, "canvas_tools", lambda: [_SlowTool(n) for n in ("a", "b", "c")])
    if plan.get("save_fails"):
        real_save = agent.session.save_session
        saves = []

        def _save_session(buffer, path):
            saves.append(path)
            return len(saves) > 1 and real_save(buffer, path)

        _patch(agent.session, "save_session", _save_session)
    if plan.get("text"):
        import builtins

        _patch(builtins, "input", _input)
    if plan.get("prompt"):
        from prompt_toolkit.application import create_app_session
        from prompt_toolkit.input import create_pipe_input
        from prompt_toolkit.output import DummyOutput

        # Kept in variables, because being collected would close them.
        pipe = create_pipe_input()
        keyboard = pipe.__enter__()
        session = create_app_session(input=keyboard, output=DummyOutput())
        session.__enter__()
        _patch(agent.prompt, "_in_terminal", lambda: True)
        _patch(agent.prompt.Prompt, "ask", _ask)
    if plan.get("force_stop_in_close"):
        _patch(agent.loop, "canvas_tools", lambda: [_StuckTool()])
    _patch(agent.memory, "classify_turn_for_memory", _noop)
    _patch(agent.loop, "warm_encoder", _noop)
    # Skip tiktoken: a cold cache would download the vocab.
    _patch(agent.context, "_encoder_available", False)
    _patch(agent.loop, "_drain_ptt_queue", _drain_ptt_queue)
    _patch(agent.loop, "stream_turn", _stream_turn)
    _patch(agent.loop.ToolRegistry, "aclose", _aclose)
    _patch(agent.audio, "probe_input_device", lambda *a, **kw: None)
    _patch(agent.audio, "probe_output_device", lambda *a, **kw: None)
    _patch(agent.audio, "capture", _no_chunks)
    _patch(agent.audio, "playback", _drain)
    _patch(agent.ptt, "events", _events)
    _patch(agent.stt, "transcribe", _transcribe)
    _patch(agent.stt, "detect_barge_in", _never)
    _patch(agent.tts, "synthesize", _synthesize)

    sys.argv = ["agent", "--text"] if plan.get("text") else ["agent"]
    runpy.run_module("agent", run_name="__main__")
    """
)


_STOP = ["<press>", "[stopped]"]
_EXIT = ["<press>", "[goodbye]"]
_CLOSED = ["<registry closed>"]


# id: (plan, expected markers in order, turns saved)
_SCENARIOS = {
    "idle": ({"turns": [None, "reply"]}, [*_STOP, *_EXIT, *_CLOSED], [1]),
    # The first press stops a recording and the next turn works.
    "recording-then-a-full-turn": (
        {"turns": ["recording", None]},
        [*_STOP, *_EXIT, *_CLOSED],
        [2],
    ),
    "transcribed-then-a-full-turn": (
        {"turns": ["transcribed", None]},
        [*_STOP, *_EXIT, *_CLOSED],
        [2],
    ),
    "recording": (
        {"turns": [None, "recording", "recording"]},
        [*_STOP, *_EXIT, *_CLOSED],
        [1],
    ),
    "reply": ({"turns": [None, "reply", "reply"]}, [*_STOP, *_EXIT, *_CLOSED], [1]),
    "close-after-one-press": (
        {"turns": [None], "presses_in_close": 2},
        [*_EXIT, "<press>", "<press>", *_CLOSED],
        [1],
    ),
    "close-after-two-presses": (
        {"turns": [None, "reply"], "presses_in_close": 2},
        [*_STOP, *_EXIT, "<press>", "<press>", *_CLOSED],
        [1],
    ),
    "voice-teardown": (
        {"turns": [None, "reply", "reply"], "press_in_teardown": True},
        [*_STOP, "<press>", "<press>", "[goodbye]", *_CLOSED],
        [1],
    ),
}


def _run_child(plan, data_dir):
    env = {
        **os.environ,
        "ANTHROPIC_BASE_URL": DEAD_URL,
        "ANTHROPIC_API_KEY": "test-key",
        "DEEPGRAM_API_KEY": "test-key",
        "ELEVENLABS_API_KEY": "test-key",
        "FRIDAY_HEARTBEAT_ENABLED": "1" if plan.get("job") else "",
    }
    # subprocess.run kills the child if the timeout expires.
    return subprocess.run(
        [sys.executable, "-I", "-c", _CHILD, str(_REPO_ROOT), str(data_dir), json.dumps(plan)],
        capture_output=True,
        encoding="utf-8",
        env=env,
        timeout=100,
        check=False,
    )


@pytest.fixture(scope="module")
def children(tmp_path_factory):
    """Every scenario's child, started together: ``{id: (future, dir)}``.

    Nearly all of a child's time is SDK imports, which take many seconds
    on a cold machine, so running them one by one is slow.
    """
    with ThreadPoolExecutor(max_workers=4) as pool:
        started = {}
        for name, (plan, _expected, _saved) in _SCENARIOS.items():
            data_dir = tmp_path_factory.mktemp(name)
            started[name] = (pool.submit(_run_child, plan, data_dir), data_dir)
        yield started


@pytest.mark.parametrize("scenario", _SCENARIOS)
def test_ctrl_c_ends_the_session_cleanly(children, scenario):
    """The real ``__main__`` exits cleanly, with all shutdown work done.

    The child raises SIGINT on itself. That runs Python's real handler on
    Windows and Linux alike, whereas ``CTRL_C_EVENT`` goes to the whole
    console group and could interrupt pytest.

    These also guard what ``_shutting_down`` relies on: the runner marks
    the PTT pump as cancelled before ``voice_loop`` resumes.
    """
    _plan, expected, saved_turns = _SCENARIOS[scenario]
    child, data_dir = children[scenario]
    result = child.result()
    detail = f"stdout={result.stdout!r} stderr={result.stderr!r}"

    assert "Traceback" not in result.stderr, detail
    assert "KeyboardInterrupt" not in result.stderr, detail
    assert result.returncode == 130, detail

    markers = {"<press>", "[stopped]", "[goodbye]", "<registry closed>"}
    assert [line for line in result.stdout.splitlines() if line in markers] == expected, detail
    assert "[ptt]" not in result.stdout, detail

    # Completed turns were saved; stopped ones were dropped.
    session = json.loads((data_dir / "session.json").read_text(encoding="utf-8"))
    assert [t["content"] for t in session["turns"]] == [
        text for n in saved_turns for text in (f"question {n}", f"Answer {n}.")
    ]


def test_session_survives_a_force_stop_during_tool_cleanup(tmp_path):
    """#149: Ctrl+C, then the process is killed while a tool is closing."""
    result = _run_child({"turns": [None], "force_stop_in_close": True}, tmp_path)
    detail = f"stdout={result.stdout!r} stderr={result.stderr!r}"

    assert result.returncode == 99, detail
    lines = [line for line in result.stdout.splitlines() if line]
    assert lines[-3:] == ["<press>", "[goodbye]", "<force-stopped>"], detail
    session = json.loads((tmp_path / "session.json").read_text(encoding="utf-8"))
    assert [t["content"] for t in session["turns"]] == ["question 1", "Answer 1."]


@pytest.mark.parametrize("code", [0, 1, 2])
def test_main_returns_run_exit_code(monkeypatch, code):
    """Without an interrupt, ``run()``'s exit code passes through."""
    import agent.__main__ as agent_main

    async def _run():
        return code

    monkeypatch.setattr(agent_main, "run", _run)
    assert agent_main.main() == code


@pytest.fixture
def default_sigint():
    """Python's own SIGINT handler, whatever ran before; restored after."""
    before = signal.signal(signal.SIGINT, signal.default_int_handler)
    yield signal.default_int_handler
    signal.signal(signal.SIGINT, before)


def _run_pressing_ctrl_c(log):
    """A ``run()`` that is interrupted twice, then once in its cleanup."""

    async def _run():
        loop = asyncio.get_running_loop()
        try:
            for _ in range(2):
                loop.call_soon(signal.raise_signal, signal.SIGINT)
                try:
                    await asyncio.Event().wait()
                except asyncio.CancelledError:
                    asyncio.current_task().uncancel()
        finally:
            loop.call_soon(signal.raise_signal, signal.SIGINT)
            for _ in range(5):
                await asyncio.sleep(0)
            log.append("cleaned up")

    return _run


def test_main_holds_ctrl_c_only_while_the_runner_closes(monkeypatch, default_sigint):
    """The press during cleanup is held; one right after ``main`` is not."""
    import agent.__main__ as agent_main

    log: list[str] = []
    monkeypatch.setattr(agent_main, "run", _run_pressing_ctrl_c(log))

    assert agent_main.main() == 130
    assert log == ["cleaned up"]
    assert signal.getsignal(signal.SIGINT) is default_sigint
    with pytest.raises(KeyboardInterrupt):
        signal.raise_signal(signal.SIGINT)


def _return_then_press_in_teardown(code, log):
    """A ``run()`` that returns ``code`` and leaves a task behind, whose
    cleanup is interrupted while the runner closes."""

    async def _leftover():
        try:
            await asyncio.Event().wait()
        finally:
            asyncio.get_running_loop().call_soon(signal.raise_signal, signal.SIGINT)
            for _ in range(5):
                await asyncio.sleep(0)
            log.append("cleaned up")

    async def _run():
        log.append(asyncio.create_task(_leftover()))
        await asyncio.sleep(0)  # let it start
        log.clear()
        return code

    return _run


@pytest.mark.parametrize("code", [0, 2])
def test_ctrl_c_in_teardown_after_a_normal_return(monkeypatch, default_sigint, code):
    """The teardown completes and ``run()``'s exit code stands."""
    import agent.__main__ as agent_main

    log: list = []
    monkeypatch.setattr(agent_main, "run", _return_then_press_in_teardown(code, log))

    assert agent_main.main() == code
    assert log == ["cleaned up"]
    assert signal.getsignal(signal.SIGINT) is default_sigint


def test_exit_code_stands_when_a_press_outlasts_the_hold(monkeypatch, default_sigint):
    """Past the ceiling the teardown is cut short, but ``run()`` had
    already returned, so this is still not a session ended by Ctrl+C."""
    import agent.__main__ as agent_main

    log: list = []
    monkeypatch.setattr(agent_main, "run", _return_then_press_in_teardown(2, log))
    monkeypatch.setattr(
        agent_main, "hold_sigint", functools.partial(agent_main.hold_sigint, ceiling_s=0)
    )

    assert agent_main.main() == 2
    gc.collect()  # as in the test below
    assert log == []


def test_a_hold_ending_during_the_teardown_leaves_it_protected(monkeypatch, default_sigint):
    """On a second Ctrl+C, ``run()``'s hold starts and ends inside
    ``main()``'s. Cleanup after it must still be held."""
    import agent.__main__ as agent_main

    log: list[str] = []

    async def _run():
        loop = asyncio.get_running_loop()
        try:
            loop.call_soon(signal.default_int_handler, signal.SIGINT, None)
            await asyncio.Event().wait()
        finally:
            with hold_sigint():  # as run() does for registry.aclose()
                await asyncio.sleep(0)
            loop.call_soon(signal.raise_signal, signal.SIGINT)
            for _ in range(5):
                await asyncio.sleep(0)
            log.append("cleaned up")

    monkeypatch.setattr(agent_main, "run", _run)

    assert agent_main.main() == 130
    gc.collect()
    assert log == ["cleaned up"]
    assert signal.getsignal(signal.SIGINT) is default_sigint


@pytest.mark.parametrize(
    ("during", "code"),
    [
        # Before the request is sent.
        ("memory", 0),
        ("context", 0),
        ("reply", 0),
        ("tool", 0),
        # A second press while the first is being handled.
        ("goodbye", 130),
        # While a network error is handled: the cancel lands on question 3.
        ("network_error", 0),
    ],
)
def test_ctrl_c_in_text_mode_saves_only_completed_turns(
    monkeypatch, capsys, default_sigint, mock_claude_client, during, code
):
    """#177: the unanswered question must not be there at the next start."""
    import agent.loop

    pressed_during: list[str] = []

    async def _press_and_wait(where):
        pressed_during.append(where)
        asyncio.get_running_loop().call_soon(signal.raise_signal, signal.SIGINT)
        await asyncio.Event().wait()

    def _press_on_second_call(name, where):
        real = getattr(agent.loop, name)
        calls = itertools.count(1)

        async def _wrapped(*args, **kwargs):
            if next(calls) == 2:
                await _press_and_wait(where)
            return await real(*args, **kwargs)

        monkeypatch.setattr(agent.loop, name, _wrapped)

    async def _run_tool(_inp):
        await _press_and_wait("tool")

    async def _unfinished_reply():
        yield "Let me "
        if during == "network_error":
            raise agent.loop.NetworkError("dropped")
        await _press_and_wait("reply")

    def _print(*args, **kwargs):
        text = str(args[0]) if args else ""
        if (during == "goodbye" and "[goodbye]" in text) or (
            during == "network_error" and "[net]" in text
        ):
            pressed_during.append(during)
            signal.raise_signal(signal.SIGINT)
        print(*args, **kwargs)

    if during == "memory":
        _press_on_second_call("process_turn_for_memory", "memory")
    elif during == "context":
        _press_on_second_call("build_messages", "context")
    monkeypatch.setattr(agent.loop, "print", _print, raising=False)
    reply = None if during == "tool" else _unfinished_reply()
    _script_text_session(monkeypatch, mock_claude_client, _run_tool, reply)

    assert _run_text_session() == (code, ["question 1", "Answer 1."])
    assert pressed_during == (["reply", "goodbye"] if during == "goodbye" else [during])
    # The second press interrupts the goodbye itself.
    assert capsys.readouterr().out.count("[goodbye]") == (0 if during == "goodbye" else 1)


def test_text_mode_drops_the_question_when_building_the_request_fails(
    monkeypatch, capsys, default_sigint, mock_claude_client
):
    """#177: the session goes on, as after any other failed reply."""
    import agent.loop

    real = agent.loop.build_messages
    calls = itertools.count(1)

    async def _build(*args, **kwargs):
        if next(calls) == 2:
            raise ValueError("bad context")
        return await real(*args, **kwargs)

    monkeypatch.setattr(agent.loop, "build_messages", _build)

    async def _reply():
        yield "Answer 3."

    _script_text_session(monkeypatch, mock_claude_client, None, _reply())

    assert _run_text_session() == (0, ["question 1", "Answer 1.", "question 3", "Answer 3."])
    assert "[err] ValueError: bad context" in capsys.readouterr().out


def test_text_mode_failed_login_still_keeps_the_question(
    monkeypatch, default_sigint, mock_claude_client
):
    """Out of scope for #177, so unchanged."""
    from unittest.mock import MagicMock

    from agent.claude import AuthenticationError

    async def _reply():
        raise AuthenticationError("401", response=MagicMock(), body=None)
        yield

    _script_text_session(monkeypatch, mock_claude_client, None, _reply())

    assert _run_text_session() == (2, ["question 1", "Answer 1.", "question 2"])


def _script_text_session(monkeypatch, client, run_tool, second_reply):
    """Three questions, then EOF. The first is answered.

    The next request streams ``second_reply``, or calls a tool if that
    is None.
    """
    from anthropic.types import ToolUseBlock

    from agent import claude
    from tests.test_claude import _registry_with, _script_rounds

    async def _noop(*_args):
        return None

    call = ToolUseBlock(id="toolu_1", name="lookup", input={}, type="tool_use")
    second = ([], "end_turn", []) if second_reply else (["Let me check."], "tool_use", [call])
    contexts = _script_rounds(client, [(["Answer 1."], "end_turn", []), second])
    if second_reply:
        contexts[1].__aenter__.return_value.text_stream = second_reply

    questions = iter(["question 1", "question 2", "question 3"])

    def _input(_prompt):
        try:
            return next(questions)
        except StopIteration:
            raise EOFError from None

    monkeypatch.setattr("builtins.input", _input)
    monkeypatch.setattr("sys.argv", ["agent", "--text"])
    monkeypatch.setenv("ANTHROPIC_API_KEY", "test-key")
    monkeypatch.setattr("agent.loop.load_dotenv", lambda: None)
    monkeypatch.setattr("agent.loop.warm_encoder", _noop)
    monkeypatch.setattr("agent.context._encoder_available", False)
    monkeypatch.setattr("agent.memory.classify_turn_for_memory", _noop)
    monkeypatch.setattr("agent.loop.stream_turn", claude.stream_turn)
    registry = _registry_with("lookup", run_tool)
    monkeypatch.setattr("agent.loop.ToolRegistry", lambda _tools: registry)


def _run_text_session():
    """Run the real ``main()``: ``(exit code, contents of the saved turns)``."""
    import agent.__main__ as agent_main
    from agent.session import default_session_path

    code = agent_main.main()
    session = json.loads(default_session_path().read_text(encoding="utf-8"))
    return code, [turn["content"] for turn in session["turns"]]


def test_main_puts_the_handler_back_when_closing_fails(monkeypatch, default_sigint):
    import agent.__main__ as agent_main

    real_close = asyncio.Runner.close

    def _close(self):
        was_open = self._state is not asyncio.runners._State.CLOSED
        real_close(self)
        if was_open:
            raise RuntimeError("close failed")

    monkeypatch.setattr(asyncio.Runner, "close", _close)
    monkeypatch.setattr(agent_main, "run", _run_pressing_ctrl_c([]))

    with pytest.raises(RuntimeError, match="close failed"):
        agent_main.main()
    assert signal.getsignal(signal.SIGINT) is default_sigint


def test_main_exits_130_when_a_press_outlasts_the_hold(monkeypatch, default_sigint):
    """Past the ceiling, Ctrl+C abandons a cleanup that is stuck."""
    import agent.__main__ as agent_main

    log: list[str] = []
    monkeypatch.setattr(agent_main, "run", _run_pressing_ctrl_c(log))
    monkeypatch.setattr(
        agent_main, "hold_sigint", functools.partial(agent_main.hold_sigint, ceiling_s=0)
    )

    assert agent_main.main() == 130
    # Collect the abandoned task now, so asyncio's complaint about it is
    # captured here and not printed after the run.
    gc.collect()
    assert log == []
    assert signal.getsignal(signal.SIGINT) is default_sigint
