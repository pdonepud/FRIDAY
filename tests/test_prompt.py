"""Tests for the prompt that is used with the heartbeat on (#170).

They type into the real ``prompt_toolkit`` through its own test input, and
it draws on a text stream instead of a screen.
"""

import asyncio
import io
import logging
import signal
import subprocess
import sys
from datetime import UTC, datetime, timedelta
from pathlib import Path

import pytest
from prompt_toolkit.application import get_app_session
from prompt_toolkit.data_structures import Size
from prompt_toolkit.input import create_pipe_input
from prompt_toolkit.output.vt100 import Vt100_Output

from agent import loop, proactive, prompt
from agent.buffer import ConversationBuffer
from agent.delivery import TextDelivery
from agent.heartbeat import Every, Job, JobResult
from agent.job_store import NewNotice, open_job_store
from agent.tools import ToolRegistry

REPO = Path(__file__).resolve().parents[1]


@pytest.fixture
def screen(monkeypatch):
    """What the terminal shows. pytest replaces ``sys.stdout`` after the
    fixtures, so a test whose prints count has to redirect it itself."""
    monkeypatch.setattr(prompt, "_in_terminal", lambda: True)
    return io.StringIO()


@pytest.fixture
def keyboard(screen, monkeypatch):
    output = Vt100_Output(screen, lambda: Size(24, 80), term="xterm", enable_cpr=False)
    # The shared session, which FRIDAY uses too. The library's output thread
    # can't see one made with create_app_session().
    session = get_app_session()
    with create_pipe_input() as pipe:
        monkeypatch.setattr(session, "_input", pipe)
        monkeypatch.setattr(session, "_output", output)
        yield pipe


async def until(condition):
    async with asyncio.timeout(10):
        while not condition():
            await asyncio.sleep(0.01)


async def ask(keyboard, keys):
    keyboard.send_text(keys)
    return await asyncio.wait_for(prompt.open_prompt().ask("you > "), 10)


async def test_it_reads_lines(keyboard):
    opened = prompt.open_prompt()
    for line in ("first", "", "  second "):
        keyboard.send_text(line + "\r")
        assert await asyncio.wait_for(opened.ask("you > "), 10) == line


async def test_typed_text_survives_what_is_printed(keyboard, screen, monkeypatch):
    monkeypatch.setattr("sys.stdout", screen)
    opened = prompt.open_prompt()
    asked = asyncio.create_task(opened.ask("you > "))
    keyboard.send_text("hello wor")
    await until(lambda: "hello wor" in screen.getvalue())
    calls = []
    await opened.print_above("[notice] one", lambda: calls.append(screen.getvalue()))
    assert calls[0].endswith("[notice] one\n")
    print("[jobs] from elsewhere")
    await until(lambda: "[jobs] from elsewhere" in screen.getvalue())
    # The whole line is drawn again below each of them.
    await until(lambda: "hello wor" in screen.getvalue().split("[jobs] from elsewhere")[1])
    assert "hello wor" in screen.getvalue().split("[notice] one")[1].split("[jobs]")[0]
    keyboard.send_text("ld\r")
    assert await asyncio.wait_for(asked, 10) == "hello world"


async def test_ctrl_c_is_a_real_signal(keyboard, monkeypatch):
    raised = []
    monkeypatch.setattr(signal, "raise_signal", raised.append)
    # The fake signal doesn't end the prompt, so Enter does.
    await ask(keyboard, "\x03\r")
    assert raised == [signal.SIGINT]


@pytest.mark.parametrize("line", ["\x1a", "\x1aignored"])
async def test_ctrl_z_then_enter_ends_the_session_on_windows(keyboard, monkeypatch, line):
    monkeypatch.setattr(prompt, "_WINDOWS", True)
    with pytest.raises(EOFError):
        await ask(keyboard, line + "\r")


async def test_ctrl_z_later_in_a_line_does_not(keyboard, monkeypatch):
    """As with ``input()`` in a Windows console."""
    monkeypatch.setattr(prompt, "_WINDOWS", True)
    assert await ask(keyboard, "a\x1a\r") == "a\x1a"


async def test_ctrl_z_suspends_elsewhere(keyboard, monkeypatch):
    from prompt_toolkit.application import Application

    suspended = []
    monkeypatch.setattr(prompt, "_WINDOWS", False)
    # By module name: the package has a function that is also called prompt.
    module = sys.modules["prompt_toolkit.shortcuts.prompt"]
    monkeypatch.setattr(module, "suspend_to_background_supported", lambda: True)
    monkeypatch.setattr(Application, "suspend_to_background", lambda _app: suspended.append(1))
    assert await ask(keyboard, "a\x1a\r") == "a"
    assert suspended == [1]


async def test_ctrl_d_ends_the_session(keyboard):
    with pytest.raises(EOFError):
        await ask(keyboard, "\x04")


# -- When it isn't used ----------------------------------------------------


@pytest.mark.parametrize(
    ("stdin", "stdout", "expected"),
    [(True, True, True), (True, False, False), (False, True, False), (None, True, False)],
)
def test_both_ends_must_be_a_terminal(monkeypatch, stdin, stdout, expected):
    class Stream:
        def __init__(self, tty):
            self.isatty = lambda: tty

    monkeypatch.setattr("sys.stdin", None if stdin is None else Stream(stdin))
    monkeypatch.setattr("sys.stdout", Stream(stdout))
    assert prompt._in_terminal() is expected


def test_no_prompt_outside_a_terminal(monkeypatch):
    monkeypatch.setattr(prompt, "_in_terminal", lambda: False)
    assert prompt.open_prompt() is None


def test_a_terminal_it_cannot_use_is_one_line(monkeypatch, capsys):
    monkeypatch.setattr(prompt, "_in_terminal", lambda: True)
    monkeypatch.setattr(prompt.Prompt, "__init__", lambda _self: 1 / 0)
    assert prompt.open_prompt() is None
    out = capsys.readouterr().out
    assert out.startswith("[input] Can't show notices while you type: ZeroDivisionError.")
    assert out.count("\n") == 1


def test_the_library_is_not_loaded_with_the_heartbeat_off():
    code = "import sys, agent.loop; sys.exit('prompt_toolkit' in sys.modules)"
    result = subprocess.run([sys.executable, "-c", code], cwd=REPO, timeout=100, check=False)
    assert result.returncode == 0


# -- In the text loop ------------------------------------------------------


@pytest.fixture
async def store(monkeypatch):
    monkeypatch.setenv(proactive.ENABLED_ENV, "1")
    return await open_job_store(now=datetime.now(UTC))


async def test_with_the_heartbeat_off_it_is_input(keyboard, monkeypatch):
    def refuse(*_args):
        raise AssertionError("must not be used")

    asked = []

    def typed(message):
        asked.append(message)
        raise EOFError

    monkeypatch.setattr(loop, "open_prompt", refuse)
    monkeypatch.setattr(loop, "_ask", refuse)
    monkeypatch.setattr("builtins.input", typed)
    assert await loop.text_loop(ConversationBuffer(), ToolRegistry([])) == 0
    assert asked == ["you > "]


async def test_a_job_runs_and_its_reminder_appears_while_typing(
    keyboard, screen, store, monkeypatch
):
    """The gate of #170: real heartbeat, store, delivery, prompt and loop."""
    monkeypatch.setattr("sys.stdout", screen)
    typed = asyncio.Event()

    def blocking(_message):
        # What text mode did before. No job could run meanwhile.
        raise EOFError

    async def job():
        await typed.wait()
        due = datetime.now(UTC) + timedelta(hours=1)
        reminder = NewNotice.due_soon(title="Essay", course=None, source_id="e1", due=due)
        return JobResult([reminder, NewNotice.source_failed(source="other", code="X")])

    monkeypatch.setattr("builtins.input", blocking)
    monkeypatch.setattr(
        proactive,
        "scheduled_jobs",
        lambda _registry: [Job("due_soon", "canvas", Every(timedelta(hours=1)), job)],
    )
    registry = ToolRegistry([])
    texts = TextDelivery(store)
    heartbeat = proactive.start_heartbeat(store, registry, texts.signal)
    session = asyncio.create_task(loop.text_loop(ConversationBuffer(), registry, texts))
    keyboard.send_text("  ")
    await until(lambda: "you >" in screen.getvalue())
    typed.set()
    await until(lambda: "[notice] #1: Due" in screen.getvalue())
    await until(lambda: "you >" in screen.getvalue().split("[notice] #1")[1])
    assert "[notice] #2" not in screen.getvalue()
    # An empty line brings the next prompt, and the other notice before it.
    keyboard.send_text("\r")
    await until(lambda: "[notice] #2: FRIDAY couldn't check other" in screen.getvalue())
    keyboard.send_text("\x04")
    assert await asyncio.wait_for(session, 10) == 0
    assert await proactive.stop_heartbeat(heartbeat) is False
    assert screen.getvalue().count("[notice]") == 2
    assert [n.status for n in await store.list_notices(("held", "announced"))] == ["announced"] * 2


@pytest.mark.parametrize("where", ["prompt", "notices"])
async def test_ctrl_c_gives_130_and_one_goodbye(keyboard, screen, store, monkeypatch, where):
    monkeypatch.setattr("sys.stdout", screen)
    texts = TextDelivery(store)
    if where == "notices":
        texts.before_prompt = asyncio.Event().wait
    session = asyncio.create_task(loop.text_loop(ConversationBuffer(), ToolRegistry([]), texts))
    if where == "prompt":
        keyboard.send_text("half typed")
        await until(lambda: "half typed" in screen.getvalue())
    else:
        await asyncio.sleep(0.05)
    session.cancel()  # what asyncio.Runner does on the first press
    assert await asyncio.wait_for(session, 10) == 130
    assert screen.getvalue().count("[goodbye]") == 1
    assert not [t for t in asyncio.all_tasks() if t is not asyncio.current_task()]


async def test_without_a_terminal_notices_come_before_input(store, monkeypatch, capsys, caplog):
    caplog.set_level(logging.INFO)
    now = datetime.now(UTC)
    await store.register_job("j")
    run = await store.claim_run("j", now, now)
    await store.finish_run(
        run, "ok", now, notices=[NewNotice.source_failed(source="canvas", code="X")]
    )
    seen = []

    def typed(_message):
        seen.append(capsys.readouterr().out)
        raise EOFError

    monkeypatch.setattr(prompt, "_in_terminal", lambda: False)
    monkeypatch.setattr("builtins.input", typed)
    code = await loop.text_loop(ConversationBuffer(), ToolRegistry([]), TextDelivery(store))
    assert code == 0
    assert "[notice] #1: FRIDAY couldn't check canvas" in seen[0]
