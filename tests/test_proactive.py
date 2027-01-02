"""Tests for starting and stopping the heartbeat with FRIDAY (#168)."""

from __future__ import annotations

import asyncio
import json
import sqlite3
import time
from concurrent.futures import ThreadPoolExecutor
from datetime import UTC, datetime, timedelta

import pytest

from agent import proactive
from agent.heartbeat import Every, Heartbeat, Job, JobResult
from agent.job_store import default_job_db_path, open_job_store
from agent.tools import ToolRegistry
from tests.test_main import _run_child

ON = {proactive.ENABLED_ENV: "1"}


def _lock(path, how="IMMEDIATE"):
    db = sqlite3.connect(path, isolation_level=None)
    db.execute(f"BEGIN {how}")
    return db


# -- The setting and the database ------------------------------------------


@pytest.mark.parametrize("value", [None, "", "  ", "0", "off", "maybe"])
async def test_off_opens_no_database(capsys, value):
    env = {} if value is None else {proactive.ENABLED_ENV: value}
    assert await proactive.open_jobs(env) is None
    assert not default_job_db_path().exists()
    lines = capsys.readouterr().out.splitlines()
    if (value or "").strip():
        assert len(lines) == 1
        assert lines[0].startswith("[jobs] FRIDAY_HEARTBEAT_ENABLED isn't")
    else:
        assert lines == []


@pytest.mark.parametrize("value", ["1", "true", " YES ", "On"])
async def test_on_opens_the_database(monkeypatch, capsys, value):
    monkeypatch.setenv(proactive.ENABLED_ENV, value)
    assert await proactive.open_jobs() is not None
    assert default_job_db_path().exists()
    assert capsys.readouterr().out == ""


@pytest.mark.parametrize("how", ["IMMEDIATE", "EXCLUSIVE"])
async def test_a_locked_database_delays_startup_by_about_a_second(capsys, how):
    store = await open_job_store(now=datetime.now(UTC))
    other = _lock(default_job_db_path(), how)
    started = time.perf_counter()
    assert await proactive.open_jobs(ON) is None
    took = time.perf_counter() - started
    assert 0.9 < took < 2.0
    lines = capsys.readouterr().out.splitlines()
    assert len(lines) == 1
    assert "it is busy" in lines[0]

    # Normal writes still wait for longer than that.
    writing = asyncio.create_task(store.beat(datetime.now(UTC)))
    await asyncio.sleep(1.5)
    assert not writing.done()
    other.close()
    await writing


async def test_an_unexpected_error_at_opening_is_one_line(monkeypatch, capsys):
    async def broken(**_kwargs):
        raise RuntimeError("private text")

    monkeypatch.setattr(proactive, "open_job_store", broken)
    assert await proactive.open_jobs(ON) is None
    out = capsys.readouterr().out
    assert out.startswith("[jobs] Can't open the job database: RuntimeError.")
    assert out.count("\n") == 1
    assert "private" not in out


# -- Start and stop --------------------------------------------------------


@pytest.fixture
async def store():
    return await proactive.open_jobs(ON)


def _instances():
    db = sqlite3.connect(default_job_db_path())
    rows = db.execute("SELECT * FROM instances").fetchall()
    db.close()
    return rows


async def test_it_runs_without_jobs_and_frees_its_claims(store, capsys):
    task = proactive.start_heartbeat(store, ToolRegistry([]), lambda: None)
    await asyncio.sleep(0.2)
    assert not task.done()
    assert await proactive.stop_heartbeat(task) is False
    assert task.cancelled()
    assert _instances() == []
    assert capsys.readouterr().out == ""


async def test_an_error_at_the_start_is_one_line(monkeypatch, store, capsys):
    monkeypatch.setattr(proactive, "scheduled_jobs", lambda _registry: 1 / 0)
    assert proactive.start_heartbeat(store, ToolRegistry([]), lambda: None) is None
    out = capsys.readouterr().out
    assert out.startswith("[jobs] Can't start: ZeroDivisionError.")
    assert out.count("\n") == 1


@pytest.mark.parametrize("how", ["damaged", "escapes"])
async def test_a_heartbeat_that_stops_says_so_once(monkeypatch, store, capsys, how):
    if how == "damaged":
        default_job_db_path().unlink()
        reason = "it is missing or damaged"
    else:

        async def broken(_self):
            raise RuntimeError("private text")

        monkeypatch.setattr(Heartbeat, "run", broken)
        reason = "unexpected RuntimeError"
    task = proactive.start_heartbeat(store, ToolRegistry([]), lambda: None)
    await asyncio.wait({task}, timeout=5)
    assert task.exception() is None
    assert capsys.readouterr().out == f"[jobs] Stopped: {reason}. {proactive._OFF}\n"
    assert await proactive.stop_heartbeat(task) is False


async def test_a_second_cancel_does_not_keep_the_claims(monkeypatch, store):
    """Ctrl+C twice: the runner cancels every task before ``run()`` does."""
    started = asyncio.Event()

    async def slow_to_end():
        started.set()
        try:
            await asyncio.Event().wait()
        finally:
            await asyncio.sleep(0.2)
        return JobResult()

    job = Job("probe", "probe", Every(timedelta(hours=1)), slow_to_end)
    monkeypatch.setattr(proactive, "scheduled_jobs", lambda _registry: [job])
    task = proactive.start_heartbeat(store, ToolRegistry([]), lambda: None)
    await started.wait()
    await asyncio.sleep(0.1)
    task.cancel()
    await asyncio.sleep(0.05)  # it is now waiting for the job
    await proactive.stop_heartbeat(task)
    assert task.cancelled()
    assert _instances() == []


async def _never_ends():
    give_up_at = time.monotonic() + 3
    while time.monotonic() < give_up_at:
        try:
            await asyncio.sleep(0.1)
        except asyncio.CancelledError:
            pass


@pytest.mark.parametrize("cancel", [None, "before", "during"])
async def test_stopping_is_capped_and_absorbs_a_cancel(cancel):
    async def caller():
        task = asyncio.create_task(_never_ends())
        await asyncio.sleep(0)
        if cancel == "before":
            asyncio.current_task().cancel()
        elif cancel == "during":
            asyncio.get_running_loop().call_later(0.3, asyncio.current_task().cancel)
        started = time.perf_counter()
        absorbed = await proactive.stop_heartbeat(task)
        took = time.perf_counter() - started
        await asyncio.sleep(0)  # the next step of the cleanup isn't cut off
        return absorbed, took, task

    absorbed, took, task = await asyncio.create_task(caller())
    assert absorbed is (cancel is not None)
    assert 0.9 < took < 1.3
    await task


async def test_a_stopped_heartbeat_still_absorbs_a_pending_cancel():
    async def caller():
        task = asyncio.create_task(asyncio.sleep(0))
        await asyncio.wait({task})
        asyncio.current_task().cancel()
        absorbed = await proactive.stop_heartbeat(task)
        await asyncio.sleep(0)  # the next step of the cleanup isn't cut off
        return absorbed

    assert await asyncio.create_task(caller()) is True


async def test_stopping_nothing():
    assert await proactive.stop_heartbeat(None) is False


# -- The order in run() ----------------------------------------------------


@pytest.fixture
def text_run(monkeypatch):
    """A text session in this process, with the steps of its exit logged."""
    from agent import exit_limit, loop

    steps = []

    async def noop(*_args):
        return None

    async def conversation(_buffer, _registry, _delivery=None):
        await asyncio.sleep(0.2)
        steps.append("talked")
        return 0

    def logged(name, real):
        def call(*args):
            steps.append(name)
            return real(*args)

        return call

    monkeypatch.setattr("sys.argv", ["agent", "--text"])
    monkeypatch.setenv("ANTHROPIC_API_KEY", "test-key")
    monkeypatch.setattr(loop, "load_dotenv", lambda: None)
    monkeypatch.setattr(loop, "warm_encoder", noop)
    monkeypatch.setattr(loop, "text_loop", conversation)
    monkeypatch.setattr(loop, "save_before_cleanup", logged("save", loop.save_before_cleanup))
    monkeypatch.setattr(loop, "stop_heartbeat", logged("heartbeat", loop.stop_heartbeat))
    monkeypatch.setattr(ToolRegistry, "aclose", logged("tools", ToolRegistry.aclose))
    monkeypatch.setattr(exit_limit, "begin", lambda *_args: steps.append("limit on"))
    return steps


async def test_run_saves_then_stops_the_heartbeat_then_closes_the_tools(text_run, monkeypatch):
    from agent import loop

    monkeypatch.setenv(proactive.ENABLED_ENV, "1")
    assert await loop.run() == 0
    assert text_run == ["limit on", "talked", "save", "heartbeat", "tools"]
    assert _instances() == []


async def test_run_with_the_setting_off_starts_nothing(text_run, monkeypatch):
    from agent import loop

    monkeypatch.setattr(loop, "start_heartbeat", lambda *_args: text_run.append("started"))
    assert await loop.run() == 0
    assert text_run == ["talked", "save", "heartbeat", "tools"]
    assert not default_job_db_path().exists()


@pytest.mark.parametrize("state", ["damaged", "newer"])
async def test_run_works_without_a_usable_database(text_run, monkeypatch, capsys, state):
    from agent import loop

    path = default_job_db_path()
    if state == "damaged":
        path.write_bytes(b"not a database" * 500)
    else:
        await open_job_store(now=datetime.now(UTC))
        db = sqlite3.connect(path)
        db.execute("UPDATE schema_version SET version = 99")
        db.commit()
        db.close()
    before = path.read_bytes()
    monkeypatch.setenv(proactive.ENABLED_ENV, "1")

    assert await loop.run() == 0
    assert text_run == ["talked", "save", "heartbeat", "tools"]
    lines = [x for x in capsys.readouterr().out.splitlines() if x.startswith("[jobs]")]
    assert len(lines) == 1
    assert path.read_bytes() == before


# -- One Ctrl+C with a stuck job, in the real process ----------------------

_TEXT = {"turns": [None], "text": True}
_PROMPT = {**_TEXT, "prompt": True}
_VOICE = {"turns": [None]}
#: id: (plan, exit code). One press at idle exits 0 in voice mode and 130
#: at the text prompt, as it does without the heartbeat.
_STUCK = {
    "voice-task": ({**_VOICE, "job": "task"}, 0),
    "voice-thread": ({**_VOICE, "job": "thread"}, 0),
    "text-task": ({**_TEXT, "job": "task", "tool_close_s": 0.05}, 130),
    "text-thread": ({**_TEXT, "job": "thread", "tool_close_s": 0.05}, 130),
    "locked-database": ({**_VOICE, "job": "task", "locked": True, "tool_close_s": 0.05}, 0),
    # Three tools that each use up their 3 s, after a job that uses up its own.
    "worst-case": ({**_VOICE, "job": "task", "locked": True, "tool_close_s": 60}, 0),
    # run() itself never ends, so only the total limit can end this one.
    "tool-never-closes": (
        {**_VOICE, "job": "task", "tool_close_s": 60, "tool_never_closes": True},
        0,
    ),
    # The second press comes while that tool is closing.
    "press-while-closing": (
        {
            **_VOICE,
            "job": "task",
            "tool_close_s": 60,
            "tool_never_closes": True,
            "presses_in_close": 1,
        },
        130,
    ),
    # The same with the prompt that is used in a terminal (#170).
    "prompt": ({**_PROMPT, "job": "off", "tool_close_s": 0.05}, 130),
    "prompt-task": ({**_PROMPT, "job": "task", "tool_close_s": 0.05}, 130),
    "prompt-thread": ({**_PROMPT, "job": "thread", "tool_close_s": 0.05}, 130),
    "worst-case-prompt": ({**_PROMPT, "job": "task", "locked": True, "tool_close_s": 60}, 130),
    "worst-case-text": ({**_TEXT, "job": "task", "locked": True, "tool_close_s": 60}, 130),
    "memory-write": ({**_VOICE, "job": "thread", "memory_write_s": 5}, 0),
    # The first press only stops a reply, 4 s before the one that exits.
    "after-a-stopped-reply": (
        {"turns": [None, "reply"], "job": "task", "tool_close_s": 60, "pause_s": 4},
        130,
    ),
    "save-fails-once": ({**_VOICE, "job": "thread", "save_fails": True}, 0),
}

#: Those that read with ``input()``, because a child has no terminal.
_BLOCKING = {name for name, (plan, _) in _STUCK.items() if "text" in plan and "prompt" not in plan}


@pytest.fixture(scope="module")
def stuck_children(tmp_path_factory):
    """Started together, because most of their time is waiting."""

    def run(plan, data_dir):
        result = _run_child(plan, data_dir)
        return result, time.time()

    with ThreadPoolExecutor(max_workers=4) as pool:
        started = {}
        for name, (plan, _code) in _STUCK.items():
            data_dir = tmp_path_factory.mktemp(name)
            started[name] = (pool.submit(run, plan, data_dir), data_dir)
        yield started


@pytest.mark.parametrize("scenario", _STUCK)
def test_one_ctrl_c_ends_a_session_with_a_stuck_job(stuck_children, scenario):
    plan, code = _STUCK[scenario]
    child, data_dir = stuck_children[scenario]
    result, ended_at = child.result()
    detail = f"stdout={result.stdout!r} stderr={result.stderr!r}"

    assert result.returncode == code, detail
    assert "Traceback" not in result.stderr, detail
    presses = json.loads((data_dir / "presses").read_text())
    # The one that ended the session. Later ones don't give it more time.
    ending = presses[0] if "presses_in_close" in plan else presses[-1]
    assert ended_at - ending <= 10, detail
    if scenario == "after-a-stopped-reply":
        # The tools had nearly all of the time since the second press.
        assert len(presses) == 2
        assert ended_at - presses[-1] > 8, detail
    # Printed to a pipe, so it is only there if the output was flushed.
    assert result.stdout.count("[goodbye]") == 1, detail
    assert ("<blocking input>" in result.stdout) == (scenario in _BLOCKING), detail
    assert float((data_dir / "stop_s").read_text()) < 1.2, detail
    session = json.loads((data_dir / "session.json").read_text(encoding="utf-8"))
    assert [t["content"] for t in session["turns"]] == ["question 1", "Answer 1."]
    if "tool_close_s" in plan:
        closing = [name for name in "abc" if f"<closing {name}>" in result.stdout]
        assert closing == (["a"] if plan.get("tool_never_closes") else ["a", "b", "c"]), detail
    if "memory_write_s" in plan:
        # Cut off, it would have been rolled back.
        db = sqlite3.connect(data_dir / "memory.db")
        assert db.execute("SELECT * FROM late_write").fetchall() == []
        db.close()


def test_the_conversation_goes_on_when_the_database_is_damaged(tmp_path):
    """A full turn and a clean exit, in the real process."""
    (tmp_path / "jobs.db").write_bytes(b"not a database" * 500)
    result = _run_child({"turns": [None], "job": "off", "no_job": True}, tmp_path)
    assert result.returncode == 0, result
    assert result.stdout.count("[jobs]") == 1
    assert result.stdout.count("[goodbye]") == 1
    session = json.loads((tmp_path / "session.json").read_text(encoding="utf-8"))
    assert [t["content"] for t in session["turns"]] == ["question 1", "Answer 1."]


def test_the_conversation_goes_on_when_the_heartbeat_stops(tmp_path):
    result = _run_child({"turns": [None, None], "job": "off", "dies": True}, tmp_path)
    assert result.returncode == 0, result
    assert result.stdout.count("[jobs] Stopped: it is missing or damaged.") == 1
    session = json.loads((tmp_path / "session.json").read_text(encoding="utf-8"))
    assert len(session["turns"]) == 4


def test_the_tools_close_when_the_heartbeat_stopped_before_ctrl_c(tmp_path):
    plan = {"turns": [None, None], "text": True, "job": "off", "dies": True, "tool_close_s": 0.05}
    result = _run_child(plan, tmp_path)
    assert result.returncode == 130, result
    assert result.stdout.count("[jobs] Stopped: it is missing or damaged.") == 1
    assert [n for n in "abc" if f"<closing {n}>" in result.stdout] == ["a", "b", "c"]
    assert "<registry closed>" in result.stdout
