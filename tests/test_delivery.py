"""Tests for printing notices in text mode (#170). Times come from a fake clock."""

import asyncio
import sqlite3
import subprocess
import sys
import textwrap
import time
from datetime import UTC, datetime, timedelta
from pathlib import Path

import pytest

from agent import delivery
from agent.delivery import TextDelivery, is_urgent
from agent.job_store import (
    JobStoreBusyError,
    JobStoreUnavailableError,
    NewNotice,
    default_job_db_path,
    open_job_store,
)

REPO = Path(__file__).resolve().parents[1]
T0 = datetime(2030, 1, 8, 18, 0, tzinfo=UTC)
SECOND = timedelta(seconds=1)
MINUTE = timedelta(minutes=1)
HOUR = timedelta(hours=1)
ALL = ("held", "announced")


class Clock:
    def __init__(self):
        self.time = T0

    def __call__(self):
        return self.time


class Screen:
    """Stands in for the prompt's ``print_above``."""

    def __init__(self):
        self.lines = []
        self.shown = asyncio.Event()

    async def __call__(self, text, printed):
        self.lines.append(text)
        printed()
        self.shown.set()


@pytest.fixture
def clock():
    return Clock()


@pytest.fixture
async def store():
    opened = await open_job_store(now=T0)
    await opened.register_job("due_soon")
    await opened.register_job("briefing", day_only=True)
    return opened


@pytest.fixture
def texts(store, clock):
    return TextDelivery(store, clock)


@pytest.fixture
def screen():
    return Screen()


def reminder(title, due):
    return NewNotice.due_soon(title=title, course="TEST 1", source_id=title, due=due)


async def add(store, *notices, job="due_soon"):
    run = await store.claim_run(job, T0 + len(await store.list_notices(ALL)) * HOUR, T0)
    assert await store.finish_run(run, "ok", T0, notices=notices)


async def statuses(store):
    return {n.id: n.status for n in await store.list_notices(ALL)}


async def stop(watcher):
    """Cancel it while it waits, so no database call outlives the test."""
    await asyncio.sleep(0.3)
    watcher.cancel()
    await asyncio.wait({watcher}, timeout=5)


FAILED = NewNotice.source_failed(source="canvas", code="Timeout")


# -- What is urgent --------------------------------------------------------


@pytest.mark.parametrize(
    ("now", "urgent"),
    [
        (-4 * HOUR - SECOND, False),
        (-4 * HOUR, True),
        (-SECOND, True),
        (0 * HOUR, False),
        (SECOND, False),
    ],
)
async def test_urgent_from_the_reminder_time_to_the_deadline(store, now, urgent):
    due = T0 + 10 * HOUR
    await add(store, reminder("Essay", due))
    [notice] = await store.list_notices()
    assert is_urgent(notice, due + now) is urgent


async def test_nothing_else_is_urgent(store):
    await add(store, FAILED, reminder("Passed", T0 + HOUR))
    await add(store, NewNotice.briefing(), job="briefing")
    await store.mark_passed_deadlines(T0 + HOUR)
    notices = await store.list_notices()
    assert {n.kind for n in notices} == {"source_failed", "deadline_passed", "briefing"}
    for minutes in range(-300, 120, 10):
        assert not any(is_urgent(n, T0 + HOUR + minutes * MINUTE) for n in notices)


# -- When each is printed --------------------------------------------------


async def test_urgent_now_and_the_rest_before_the_next_prompt(store, texts, screen, capsys):
    await add(store, FAILED, reminder("Soon", T0 + HOUR), reminder("Later", T0 + 9 * HOUR))
    await add(store, NewNotice.briefing(), job="briefing")
    await texts._deliver(screen, urgent_only=True)
    assert screen.lines == [
        '[notice] #2: Due Tue Jan 8, 11:00 AM PST | "Soon" | "TEST 1"'
        " | FRIDAY can't see whether it was handed in"
    ]
    assert await statuses(store) == {1: "held", 2: "announced", 3: "held", 4: "held"}

    await texts.before_prompt()
    first, second = capsys.readouterr().out.splitlines()
    assert first == "[notice] #1: FRIDAY couldn't check canvas (Timeout). It hasn't worked since"
    assert '"Later"' in second
    # The briefing has no text until #173, so it must not be used up.
    assert await statuses(store) == {1: "announced", 2: "announced", 3: "announced", 4: "held"}

    await texts.before_prompt()
    assert capsys.readouterr().out == ""


async def test_a_signal_prints_at_once(store, texts, screen):
    watcher = asyncio.create_task(texts.while_waiting(screen))
    await asyncio.sleep(0.2)
    assert screen.lines == []
    await add(store, reminder("Soon", T0 + HOUR))
    texts.signal()
    await asyncio.wait_for(screen.shown.wait(), 5)
    await stop(watcher)
    assert watcher.cancelled()
    assert len(screen.lines) == 1


async def test_a_held_reminder_becomes_urgent_without_a_signal(
    store, texts, screen, clock, monkeypatch
):
    monkeypatch.setattr(delivery, "_CHECK_S", 0.05)
    await add(store, reminder("Later", T0 + 4 * HOUR + MINUTE))
    watcher = asyncio.create_task(texts.while_waiting(screen))
    await asyncio.sleep(0.3)
    assert screen.lines == []
    clock.time = T0 + MINUTE
    monkeypatch.setattr(delivery, "_CHECK_S", 60)
    await asyncio.wait_for(screen.shown.wait(), 5)
    await stop(watcher)


async def test_a_title_cannot_drive_the_terminal(store, texts, capsys):
    await add(store, reminder('x" | y\n[notice] #9\x1b[2J\u202e', T0 + HOUR))
    await texts.before_prompt()
    out = capsys.readouterr().out
    assert out.count("\n") == 1
    assert "\x1b" not in out and "\u202e" not in out


# -- Passed deadlines ------------------------------------------------------


async def test_a_passed_deadline_waits_for_the_next_prompt(store, texts, screen, clock, capsys):
    await add(store, reminder("Essay", T0 + HOUR))
    clock.time = T0 + HOUR
    await store.beat(clock.time)
    await texts._deliver(screen, urgent_only=True)
    assert screen.lines == []
    await texts.before_prompt()
    assert capsys.readouterr().out.startswith("[notice] #1: Deadline passed Tue Jan 8, 11:00 AM")


async def test_a_deadline_that_passes_during_the_claim(
    store, texts, screen, clock, capsys, monkeypatch
):
    await add(store, reminder("Essay", T0 + MINUTE))
    claim = store.claim_notice

    async def slow_claim(*args):
        claimed = await claim(*args)
        clock.time = T0 + MINUTE
        return claimed

    monkeypatch.setattr(store, "claim_notice", slow_claim)
    await texts._deliver(screen, urgent_only=True)
    assert screen.lines == []
    await texts.before_prompt()
    assert "Deadline passed" in capsys.readouterr().out


# -- Claimed, printed, marked ----------------------------------------------


async def test_a_notice_that_could_not_be_printed_is_kept(store, texts, screen):
    await add(store, FAILED)

    async def broken(_text, _printed):
        raise OSError("closed")

    await texts._deliver(broken, urgent_only=False)
    assert await statuses(store) == {1: "held"}
    await texts._deliver(screen, urgent_only=False)
    assert len(screen.lines) == 1
    assert await statuses(store) == {1: "announced"}


@pytest.mark.parametrize("claim_lost", [False, True])
async def test_a_printed_notice_is_marked_later_not_printed_again(
    store, texts, screen, monkeypatch, claim_lost
):
    await add(store, FAILED)

    async def busy(*_args):
        raise JobStoreBusyError("busy")

    with monkeypatch.context() as patch:
        patch.setattr(store, "mark_announced", busy)
        await texts._deliver(screen, urgent_only=False)
    assert await statuses(store) == {1: "held"}
    if claim_lost:
        await store.release_notice(1)
    await texts._deliver(screen, urgent_only=True)
    assert len(screen.lines) == 1
    assert await statuses(store) == {1: "announced"}


async def test_cancelled_after_printing_it_is_not_printed_again(store, texts, screen):
    await add(store, FAILED)

    async def cut_off(text, printed):
        await screen(text, printed)
        raise asyncio.CancelledError

    with pytest.raises(asyncio.CancelledError):
        await texts._deliver(cut_off, urgent_only=False)
    await texts._deliver(screen, urgent_only=False)
    assert len(screen.lines) == 1
    assert await statuses(store) == {1: "announced"}


async def test_two_processes_print_a_notice_once(store, texts, screen, clock):
    await add(store, *(NewNotice.source_failed(source=f"s{i}", code="X") for i in range(5)))
    other = TextDelivery(await open_job_store(now=T0), clock)

    async def slowly(text, printed):
        await screen(text, printed)
        await asyncio.sleep(0.05)

    await asyncio.gather(
        texts._deliver(slowly, urgent_only=False), other._deliver(slowly, urgent_only=False)
    )
    assert len(screen.lines) == 5
    assert set((await statuses(store)).values()) == {"announced"}


_CRASH = textwrap.dedent(
    """
    import asyncio, os, sys
    from datetime import datetime
    sys.path.insert(0, sys.argv[1])
    from agent.delivery import TextDelivery
    from agent.job_store import open_job_store

    async def main():
        now = datetime.fromisoformat(sys.argv[2])
        store = await open_job_store(now=now)

        async def crash(*_args):
            os._exit(7)

        store.mark_announced = crash
        await TextDelivery(store, lambda: now).before_prompt()

    asyncio.run(main())
    """
)


async def test_a_crash_after_printing_repeats_the_notice(store, texts, clock, capsys):
    await add(store, FAILED)
    # Seven seconds to start one, plus the imports. Uses conftest's folder.
    result = await asyncio.to_thread(
        subprocess.run,
        [sys.executable, "-c", _CRASH, str(REPO), T0.isoformat()],
        capture_output=True,
        encoding="utf-8",
        timeout=60,
        check=False,
    )
    assert result.returncode == 7, result
    assert result.stdout.startswith("[notice] #1")

    async def printed_at(now):
        clock.time = now
        await store.beat(now)
        await texts.before_prompt()
        return capsys.readouterr().out.count("[notice] #1")

    # The dead process's claim has to run out first.
    assert await printed_at(T0 + 2 * MINUTE) == 0
    assert await statuses(store) == {1: "held"}
    assert await printed_at(T0 + 4 * MINUTE) == 1
    assert await statuses(store) == {1: "announced"}


# -- The store misbehaves --------------------------------------------------


async def test_a_locked_database_holds_up_the_prompt_for_a_second(store, texts, capsys):
    await add(store, FAILED)
    other = sqlite3.connect(default_job_db_path(), isolation_level=None)
    other.execute("BEGIN IMMEDIATE")
    started = time.perf_counter()
    await texts.before_prompt()
    assert time.perf_counter() - started < 2
    assert capsys.readouterr().out == ""
    other.close()
    await texts.before_prompt()
    assert "[notice] #1" in capsys.readouterr().out


async def test_a_missing_database_is_quiet(texts, screen, capsys):
    default_job_db_path().unlink()
    with pytest.raises(JobStoreUnavailableError):
        await texts._store.list_notices()
    await texts.before_prompt()
    await texts._deliver(screen, urgent_only=True)
    assert screen.lines == [] and capsys.readouterr().out == ""


async def test_delivery_never_stores_its_time(store, texts, clock):
    """It would give a briefing's time away (Decision 9)."""
    await add(store, FAILED)

    def beats():
        db = sqlite3.connect(default_job_db_path())
        rows = db.execute("SELECT * FROM instances").fetchall()
        db.close()
        return rows

    before = beats()
    clock.time = T0 + MINUTE
    await texts.before_prompt()
    assert beats() == before
    assert await statuses(store) == {1: "announced"}
