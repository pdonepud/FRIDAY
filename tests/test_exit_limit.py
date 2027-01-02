"""Tests for the limit on how long FRIDAY takes to exit (#168).

``_end_process`` is always replaced here: the real one would end pytest.
The real one runs in child processes, in ``test_proactive.py``.
"""

from __future__ import annotations

import asyncio
import logging
import signal
import sqlite3
import threading
import time

import pytest

from agent import exit_limit, memory
from agent.sigint import hold_sigint


class Ended:
    def __init__(self):
        self._event = threading.Event()
        self.code = None
        self.at = None

    def __call__(self, code):
        self.code, self.at = code, time.monotonic()
        self._event.set()

    def wait(self, timeout=5):
        return self._event.wait(timeout)


@pytest.fixture
def ended(monkeypatch):
    """A fast limit: 1 s in all, 0.2 s after run(). Restores SIGINT."""
    before = signal.signal(signal.SIGINT, lambda *_args: None)
    ended = Ended()
    monkeypatch.setattr(exit_limit, "_end_process", ended)
    monkeypatch.setattr(exit_limit, "_limit", None)
    monkeypatch.setattr(exit_limit, "TOTAL_S", 1.0)
    monkeypatch.setattr(exit_limit, "AFTER_RUN_S", 0.2)
    monkeypatch.setattr(exit_limit, "_LAST_WORK_S", 0.4)
    monkeypatch.setattr(exit_limit, "_FLUSH_S", 0.1)
    yield ended
    if exit_limit._limit is not None and exit_limit._limit._ends_at is not None:
        assert ended.wait()  # or its thread would call the real one
    signal.signal(signal.SIGINT, before)


def _begin(save=lambda: True, wait=lambda _s: None):
    exit_limit.begin(save, wait)


def test_nothing_happens_when_the_heartbeat_is_off(ended):
    handler = signal.getsignal(signal.SIGINT)
    exit_limit.session_goes_on()
    exit_limit.session_ends(2)
    with hold_sigint() as hold:
        exit_limit.cleanup_starts(hold)
    exit_limit.session_saved()
    exit_limit.run_ended()
    exit_limit.runner_returned(0)
    assert signal.getsignal(signal.SIGINT) is handler
    assert not ended.wait(1.2)


def test_it_ends_the_process_soon_after_run(ended):
    _begin()
    started = time.monotonic()
    exit_limit.session_ends(2)
    exit_limit.session_saved()
    exit_limit.run_ended()
    assert ended.wait()
    assert ended.code == 2
    assert 0.2 <= ended.at - started < 0.6


@pytest.mark.parametrize("stuck", ["save", "writers", "flush"])
def test_the_total_holds_whatever_is_stuck(ended, monkeypatch, stuck):
    """Run never ends, and neither does one part of the last work."""
    release = threading.Event()

    def block(*_args):
        release.wait(5)

    if stuck == "flush":
        monkeypatch.setattr(exit_limit, "_flush", block)
    _begin(block if stuck == "save" else lambda: True, block if stuck == "writers" else id)
    signal.raise_signal(signal.SIGINT)
    pressed = time.monotonic()
    time.sleep(0.2)  # it counts from the press, not from here
    exit_limit.session_ends()
    assert ended.wait()
    release.set()
    assert ended.code == 130
    assert ended.at - pressed < 1.1


def test_a_blocked_log_does_not_hold_up_the_end(ended, monkeypatch):
    """With ``--debug``, when nothing reads stderr."""
    release = threading.Event()

    class Blocked(logging.Handler):
        def emit(self, _record):
            release.wait(5)

    log = logging.getLogger("agent")
    monkeypatch.setattr(log, "handlers", [Blocked()])
    level = log.level
    log.setLevel(logging.DEBUG)
    try:
        _begin()
        started = time.monotonic()
        exit_limit.session_ends(0)
        assert ended.wait()
        assert ended.at - started < 1.1
    finally:
        release.set()
        log.setLevel(level)


def test_a_press_that_only_stopped_a_turn_does_not_count(ended):
    _begin()
    signal.raise_signal(signal.SIGINT)
    exit_limit.session_goes_on()
    time.sleep(0.7)
    signal.raise_signal(signal.SIGINT)
    started = time.monotonic()
    exit_limit.session_ends()
    assert ended.wait()
    assert ended.at - started > 0.5


def test_a_press_still_reaches_the_handler_from_before(ended):
    seen = []
    signal.signal(signal.SIGINT, lambda *args: seen.append(args[0]))
    _begin()
    signal.raise_signal(signal.SIGINT)
    assert seen == [signal.SIGINT]
    exit_limit.runner_returned(0)
    assert signal.getsignal(signal.SIGINT) is signal.default_int_handler


def test_the_code_from_main_is_final(ended):
    """After a second Ctrl+C ``run()`` ends later, with a code of its own."""
    _begin()
    exit_limit.runner_returned(130)
    exit_limit.session_ends(0)
    exit_limit.run_ended()
    assert ended.wait()
    assert ended.code == 130


@pytest.mark.parametrize(("run_returned", "code"), [(False, 130), (True, 0)])
def test_a_press_while_the_cleanup_is_stuck(ended, run_returned, code):
    """It makes the code 130, unless ``run()`` has already returned one."""
    _begin()
    exit_limit.session_ends(0)
    with hold_sigint() as hold:
        exit_limit.cleanup_starts(hold)
        if run_returned:
            exit_limit.runner_returned(0)
        signal.raise_signal(signal.SIGINT)
        assert hold.pressed
        assert ended.wait()
    assert ended.code == code


@pytest.mark.parametrize("saved", [True, False])
def test_an_unsaved_session_is_saved_before_the_end(ended, saved):
    saves = []
    _begin(lambda: bool(saves.append(1)) or True)
    exit_limit.session_ends()
    if saved:
        exit_limit.session_saved()
    exit_limit.run_ended()
    assert ended.wait()
    assert saves == ([] if saved else [1])


def test_output_is_flushed_after_the_writes(ended, monkeypatch):
    order = []

    class Stream:
        def __init__(self, error=None):
            self.error = error

        def flush(self):
            order.append("flush")
            if self.error:
                raise self.error

    monkeypatch.setattr(exit_limit.sys, "stdout", Stream(ValueError("closed")))
    monkeypatch.setattr(exit_limit.sys, "stderr", Stream())
    _begin(wait=lambda _s: order.append("writes"))
    exit_limit.session_ends()
    exit_limit.run_ended()
    assert ended.wait()
    assert order == ["writes", "flush", "flush"]


# -- Memory writes ---------------------------------------------------------


@pytest.fixture
async def memory_db(tmp_path):
    path = tmp_path / "memory #1.db"  # a name that a URI has to quote
    await memory.bootstrap_db(path)
    return path


async def test_it_waits_for_a_classifier_task(memory_db):
    task = asyncio.create_task(asyncio.sleep(0.3))
    memory._pending_tasks.add(task)
    try:
        held = await asyncio.to_thread(memory.wait_for_writers, memory_db, 5)
        assert task.done()
        assert held is not None
        held.close()
    finally:
        memory._pending_tasks.discard(task)


async def test_it_gives_up_on_a_classifier_task_that_never_ends(memory_db):
    task = asyncio.create_task(asyncio.Event().wait())
    memory._pending_tasks.add(task)
    try:
        assert await asyncio.to_thread(memory.wait_for_writers, memory_db, 0.1) is None
    finally:
        memory._pending_tasks.discard(task)
        task.cancel()


def _write(path, ready, hold_s):
    with sqlite3.connect(path, isolation_level=None) as db:
        db.execute("BEGIN IMMEDIATE")
        db.execute("CREATE TABLE late_write (x)")
        ready.set()
        time.sleep(hold_s)
        db.execute("COMMIT")
    db.close()


async def test_it_waits_for_a_write_and_then_keeps_others_out(memory_db):
    ready = threading.Event()
    writer = threading.Thread(target=_write, args=(memory_db, ready, 0.3))
    writer.start()
    ready.wait()
    held = memory.wait_for_writers(memory_db, 5)
    writer.join()
    assert held is not None
    assert held.execute("SELECT * FROM late_write").fetchall() == []
    other = sqlite3.connect(memory_db, timeout=0)
    with pytest.raises(sqlite3.OperationalError, match="locked"):
        other.execute("INSERT INTO late_write VALUES (1)")
    other.close()
    held.close()


async def test_it_gives_up_on_a_write_that_takes_too_long(memory_db):
    ready = threading.Event()
    writer = threading.Thread(target=_write, args=(memory_db, ready, 0.5))
    writer.start()
    ready.wait()
    assert memory.wait_for_writers(memory_db, 0.1) is None
    writer.join()


def test_it_creates_no_database(tmp_path):
    assert memory.wait_for_writers(tmp_path / "memory.db", 0.1) is None
    assert list(tmp_path.iterdir()) == []
