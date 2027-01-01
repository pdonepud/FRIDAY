"""Tests for :mod:`agent.heartbeat` (#166). Fake jobs, and no real-time waits."""

import asyncio
import logging
import sqlite3
import subprocess
import sys
import threading
import time as real_time
from datetime import UTC, date, datetime, time, timedelta
from pathlib import Path
from zoneinfo import ZoneInfo

import pytest

from agent import heartbeat, job_store
from agent.heartbeat import (
    Daily,
    Every,
    Heartbeat,
    Job,
    JobResult,
    SourceError,
    SystemClock,
)
from agent.job_store import (
    JobStoreBusyError,
    JobStoreUnavailableError,
    NewNotice,
    open_job_store,
)

REPO = Path(__file__).resolve().parents[1]
PACIFIC = ZoneInfo("America/Los_Angeles")
MINUTE = timedelta(minutes=1)
HOUR = timedelta(hours=1)
DAY = timedelta(days=1)
SECRET = "https://example.invalid/private"

HOURLY = Every(HOUR)
MORNING = Daily(time(7), useful_for=5 * HOUR)


def pacific(*args, fold=0):
    return datetime(*args, tzinfo=PACIFIC, fold=fold).astimezone(UTC)


T0 = pacific(2030, 1, 8, 10, 0)


class FakeClock:
    """Both clocks move together, unless a test sets ``time`` by itself."""

    def __init__(self, now=T0):
        self.time = now
        self.elapsed = 1000.0

    def now(self):
        return self.time

    def monotonic(self):
        return self.elapsed

    def advance(self, by):
        self.time += by
        self.elapsed += by.total_seconds()


class FakeJob:
    """Counts its runs and does the next thing in ``script`` (the last one stays)."""

    def __init__(self, clock, *script):
        self.clock = clock
        self.script = list(script) or [JobResult()]
        self.runs = []

    async def __call__(self):
        self.runs.append(self.clock.now())
        step = self.script.pop(0) if len(self.script) > 1 else self.script[0]
        if isinstance(step, Exception):
            raise step
        if callable(step):
            return await step()
        return step


async def turn_loop():
    for _ in range(10):
        await asyncio.sleep(0)


async def hang():
    await asyncio.Event().wait()


class Stubborn:
    """Ignores cancellation until ``let_go`` is set."""

    def __init__(self):
        self.let_go = asyncio.Event()

    async def __call__(self):
        while not self.let_go.is_set():
            try:
                await self.let_go.wait()
            except asyncio.CancelledError:
                continue
        return JobResult()


class Rig:
    """An engine on a real store, driven tick by tick."""

    def __init__(self, path, clock):
        self.path, self.clock = path, clock
        self.signals = 0
        self.jobs = []
        self.stubborn = []
        self.engine = None
        self.store = None

    def job(self, *script, job_id="check", source="canvas", schedule=HOURLY, **kwargs):
        fake = FakeJob(self.clock, *script)
        self.jobs.append(Job(job_id, source, schedule, fake, **kwargs))
        return fake

    def ignore_cancellation(self):
        self.stubborn.append(Stubborn())
        return self.stubborn[-1]

    def _signal(self):
        self.signals += 1

    async def start(self, **kwargs):
        """Start FRIDAY, or start her again after a crash."""
        self.store = await open_job_store(now=self.clock.now(), path=self.path)
        self.engine = Heartbeat(self.store, self.clock, self.jobs, self._signal, **kwargs)
        return self

    async def tick(self):
        """One tick, and let the job it started get as far as it can."""
        delay = await self.engine.tick(self.clock.now())
        await turn_loop()
        return delay

    async def step(self):
        """Start what is due and store its result, at one moment."""
        await self.tick()
        if self.engine._running is not None:
            await self.tick()

    async def pass_time(self, total, by=MINUTE):
        """Tick on time, as the loop would."""
        end = self.clock.elapsed + total.total_seconds()
        while self.clock.elapsed < end:
            self.clock.advance(by)
            await self.step()

    def sleep(self, total):
        """The laptop sleeps: both clocks move, and nothing ticks."""
        self.clock.advance(total)

    def query(self, sql, *params):
        db = sqlite3.connect(self.path)
        try:
            return db.execute(sql, params).fetchall()
        finally:
            db.close()

    def statuses(self, job_id="check"):
        rows = self.query("SELECT status FROM runs WHERE job_id = ? ORDER BY run_key", job_id)
        return [status for (status,) in rows]

    def failure_notices(self):
        return self.query("SELECT source, code FROM notices WHERE kind = 'source_failed'")


@pytest.fixture
def clock():
    return FakeClock()


@pytest.fixture
async def rig(tmp_path, clock):
    rig = Rig(tmp_path / "jobs.db", clock)
    yield rig
    # Or a test that fails would hang here, waiting for them to end.
    for stubborn in rig.stubborn:
        stubborn.let_go.set()
    await turn_loop()


def reminder(source_id="event-assignment-1"):
    return NewNotice.due_soon(title="Essay", course="TEST 1", source_id=source_id, due=T0 + HOUR)


# -- Schedules -------------------------------------------------------------


def occurrences(schedule, start, end):
    """Every scheduled time that a clock ticking each minute would see."""
    seen, now, announced = [], start, None
    while now < end:
        latest = schedule.latest(now)
        assert latest <= now < schedule.following(now)
        if latest not in seen:
            # The engine stores this right after a run.
            assert announced in (None, latest)
            announced = schedule.following(latest)
            seen.append(latest)
        now += MINUTE
    return [time_ for time_ in seen if time_ > start]


@pytest.mark.parametrize(
    "at, expected",
    [
        (time(1, 30), pacific(2030, 3, 10, 1, 30)),
        # 2:30 doesn't exist that day, so it runs at 3:30.
        (time(2, 30), pacific(2030, 3, 10, 3, 30)),
        (time(7), pacific(2030, 3, 10, 7)),
    ],
)
def test_daily_runs_once_a_day_when_clocks_go_forward(at, expected):
    schedule = Daily(at, useful_for=HOUR)
    times = occurrences(schedule, pacific(2030, 3, 9, 0), pacific(2030, 3, 12, 0))
    assert [t.astimezone(PACIFIC).day for t in times] == [9, 10, 11]
    assert times[1] == expected
    assert schedule.useful_until(expected) == expected + HOUR


@pytest.mark.parametrize("at", [time(1, 30), time(2, 30), time(7)])
def test_daily_runs_once_a_day_when_clocks_go_back(at):
    schedule = Daily(at, useful_for=HOUR)
    times = occurrences(schedule, pacific(2030, 11, 2, 0), pacific(2030, 11, 5, 0))
    assert [t.astimezone(PACIFIC).day for t in times] == [2, 3, 4]
    # The first 1:30, and the same time on the clock for the others.
    assert times[1] == pacific(2030, 11, 3, at.hour, at.minute)
    assert times[2].astimezone(PACIFIC).time() == at


def test_daily_ignores_fold():
    now = pacific(2030, 11, 3, 12)
    assert Daily(time(1, 30, fold=1), useful_for=HOUR).latest(now) == pacific(2030, 11, 3, 1, 30)
    now = pacific(2030, 3, 10, 12)
    assert Daily(time(2, 30, fold=1), useful_for=HOUR).latest(now) == pacific(2030, 3, 10, 3, 30)


def test_daily_accepts_a_pacific_now_in_the_repeated_hour():
    second = datetime(2030, 11, 3, 1, 10, tzinfo=PACIFIC, fold=1)
    schedule = Daily(time(1, 30), useful_for=HOUR)
    assert schedule.latest(second) == pacific(2030, 11, 3, 1, 30)


def test_every_uses_the_same_moments_whenever_it_starts():
    assert HOURLY.latest(T0 + 59 * MINUTE) == T0
    assert HOURLY.latest(T0 + 61 * MINUTE) == T0 + HOUR
    assert HOURLY.following(T0) == HOURLY.useful_until(T0) == T0 + HOUR


@pytest.mark.parametrize(
    "make",
    [
        lambda: Every(timedelta(seconds=30)),
        lambda: Daily(time(7), useful_for=timedelta(0)),
        lambda: Daily(time(7, tzinfo=UTC), useful_for=HOUR),
        # The store keeps whole seconds.
        lambda: Every(HOUR + timedelta(microseconds=500_000)),
        lambda: Daily(time(7, microsecond=500_000), useful_for=HOUR),
        lambda: Daily(time(7), useful_for=HOUR + timedelta(microseconds=1)),
    ],
)
def test_schedules_that_make_no_sense_are_refused(make):
    with pytest.raises(ValueError):
        make()


async def test_a_day_only_job_runs_once_on_each_clock_change_day(rig, clock):
    for start in (pacific(2030, 3, 9, 12), pacific(2030, 11, 2, 12)):
        clock.time = start
        rig.jobs.clear()
        name = f"briefing-{start.month}"
        job = rig.job(job_id=name, schedule=Daily(time(1, 30), useful_for=3 * HOUR), day_only=True)
        await rig.start()
        await rig.pass_time(2 * DAY, by=30 * MINUTE)
        assert [t.astimezone(PACIFIC).day for t in job.runs] == [start.day + 1, start.day + 2]


# -- What is due -----------------------------------------------------------


async def test_a_new_job_runs_at_once_if_its_window_is_open(rig, clock):
    job = rig.job(schedule=MORNING)
    await rig.start()
    await rig.step()
    assert job.runs == [T0]
    await rig.pass_time(HOUR, by=5 * MINUTE)
    assert len(job.runs) == 1
    state = await rig.store.get_job("check")
    assert state.next_run == pacific(2030, 1, 9, 7)


@pytest.mark.parametrize("day_only", [False, True])
async def test_a_new_job_whose_window_has_closed_waits_and_missed_nothing(rig, clock, day_only):
    clock.time = pacific(2030, 1, 8, 15)
    job = rig.job(schedule=MORNING, day_only=day_only)
    await rig.start()
    await rig.step()
    await rig.step()
    assert job.runs == []
    assert rig.statuses() == []
    assert (await rig.store.get_job("check")).next_run == pacific(2030, 1, 9, 7)


async def test_a_long_sleep_gives_one_run(rig, clock):
    job = rig.job()
    await rig.start()
    await rig.step()
    rig.sleep(9 * HOUR)
    await rig.step()
    await rig.step()
    assert job.runs == [T0, T0 + 9 * HOUR]
    # One row for the whole gap, not one for each hour of it.
    assert rig.statuses() == ["ok", "missed", "ok"]


async def test_after_a_long_sleep_a_run_that_is_too_late_is_missed(rig, clock):
    job = rig.job(schedule=MORNING)
    await rig.start()
    await rig.step()
    clock.advance(pacific(2030, 1, 11, 12) - clock.time)  # exactly when it stops being useful
    await rig.step()
    assert job.runs == [T0]
    assert rig.statuses() == ["ok", "missed", "missed"]
    state = await rig.store.get_job("check")
    assert (state.last_outcome, state.next_run) == ("missed", pacific(2030, 1, 12, 7))
    # Nothing was tried, so no source failed.
    assert rig.failure_notices() == []
    assert rig.signals == 0


async def test_after_a_restart_a_run_is_not_repeated(rig, clock):
    job = rig.job(schedule=MORNING)
    await rig.start()
    await rig.step()
    clock.advance(MINUTE)
    await rig.start()
    await rig.step()
    assert len(job.runs) == 1


async def test_a_run_cut_off_by_a_crash_is_taken_again(rig, clock):
    job = rig.job(hang, JobResult(), schedule=MORNING)
    await rig.start()
    await rig.tick()
    await rig.start()  # the first process is gone, and never released its claim
    await rig.step()
    assert len(job.runs) == 1
    await rig.pass_time(5 * MINUTE)
    assert len(job.runs) == 2
    assert rig.statuses() == ["ok"]


async def test_claims_from_before_a_sleep_are_kept(rig, clock):
    """The first store write after a sleep is the beat."""
    rig.job(hang)
    await rig.start()
    await rig.tick()
    rig.sleep(5 * MINUTE)
    calls = []
    for name in ("beat", "get_job", "finish_run", "claim_run"):
        original = getattr(rig.store, name)

        def spy(*args, _name=name, _original=original, **kwargs):
            calls.append(_name)
            return _original(*args, **kwargs)

        setattr(rig.store, name, spy)
    rig.engine._running.task.cancel()
    await turn_loop()
    await rig.tick()
    assert calls[0] == "beat"
    assert "finish_run" in calls


@pytest.mark.parametrize("back", [10 * MINUTE, 3 * HOUR, DAY, 5 * 365 * DAY])
async def test_a_clock_that_moves_back_repeats_and_loses_nothing(rig, clock, back):
    """It was ahead by ``back`` when the job ran, and is then put right."""
    job = rig.job(schedule=MORNING, day_only=True)
    right = pacific(2030, 1, 8, 7, 5)
    clock.time = right + back
    await rig.start()
    await rig.step()
    wrong_days = {_day(t) for t in job.runs}
    clock.time = right
    await rig.pass_time(3 * DAY, by=30 * MINUTE)
    days = [_day(t) for t in job.runs]
    assert len(days) == len(set(days))
    # A date that the wrong clock has used up doesn't come again.
    assert set(days) == {date(2030, 1, d) for d in (8, 9, 10, 11)} | wrong_days


async def test_a_clock_that_moves_back_over_the_scheduled_time(rig, clock):
    clock.time = pacific(2030, 1, 8, 7, 5)
    job = rig.job(schedule=MORNING)
    await rig.start()
    await rig.step()
    clock.time = pacific(2030, 1, 8, 6, 55)
    await rig.pass_time(HOUR, by=5 * MINUTE)
    assert len(job.runs) == 1
    await rig.pass_time(DAY, by=30 * MINUTE)
    assert [_day(t).day for t in job.runs] == [8, 9]


@pytest.mark.parametrize("day_only", [False, True])
async def test_a_retry_from_a_clock_that_was_ahead_does_not_hide_todays_run(rig, clock, day_only):
    clock.time = pacific(2030, 1, 9, 10)
    job = rig.job(SourceError("Down"), JobResult(), schedule=MORNING, day_only=day_only)
    await rig.start()
    await rig.step()
    clock.time = pacific(2030, 1, 8, 10)
    await rig.step()
    assert job.runs[1:] == [pacific(2030, 1, 8, 10)]
    assert rig.statuses() == ["ok", "retry"]
    await rig.pass_time(DAY + HOUR, by=30 * MINUTE)
    assert len(job.runs) == 3
    assert rig.statuses() == ["ok", "ok"]


@pytest.mark.parametrize("day_only", [False, True])
async def test_a_retry_from_a_clock_that_was_ahead_repeats_nothing(rig, clock, day_only):
    down = SourceError("Down")
    job = rig.job(JobResult(), down, JobResult(), schedule=MORNING, day_only=day_only)
    await rig.start()
    await rig.step()
    clock.time = pacific(2030, 1, 9, 10)
    await rig.step()
    clock.time = pacific(2030, 1, 8, 10, 30)
    await rig.pass_time(3 * HOUR, by=10 * MINUTE)
    assert len(job.runs) == 2
    assert rig.statuses() == ["ok", "retry"]


async def test_changing_the_time_of_a_job_that_waits_for_a_retry(rig, clock):
    clock.time = pacific(2030, 1, 8, 7, 20)
    rig.job(SourceError("Down"), schedule=MORNING)
    await rig.start()
    await rig.step()
    rig.jobs.clear()
    job = rig.job(schedule=Daily(time(8), useful_for=5 * HOUR))
    await rig.start()
    await rig.pass_time(HOUR, by=10 * MINUTE)
    assert job.runs == [pacific(2030, 1, 8, 8)]
    # The old run and the new one, and nothing for the day before.
    assert rig.statuses() == ["missed", "ok"]


def _day(value):
    return value.astimezone(PACIFIC).date()


async def test_changing_the_time_of_a_day_only_job_keeps_todays_run(rig, clock):
    clock.time = pacific(2030, 1, 7, 7)
    rig.job(schedule=MORNING, day_only=True)
    await rig.start()
    await rig.step()
    rig.jobs.clear()
    job = rig.job(schedule=Daily(time(8), useful_for=5 * HOUR), day_only=True)
    clock.time = pacific(2030, 1, 8, 9)
    await rig.start()
    await rig.step()
    assert len(job.runs) == 1


async def test_moving_a_day_only_job_earlier_keeps_todays_run(rig, clock):
    clock.time = pacific(2030, 1, 7, 7)
    rig.job(schedule=MORNING, day_only=True)
    await rig.start()
    await rig.step()
    rig.jobs.clear()
    job = rig.job(schedule=Daily(time(6), useful_for=5 * HOUR), day_only=True)
    clock.time = pacific(2030, 1, 8, 6, 5)
    await rig.start()
    await rig.step()
    assert job.runs == [pacific(2030, 1, 8, 6, 5)]
    # Not again at the old time, and the next one is at the new time.
    await rig.pass_time(DAY, by=5 * MINUTE)
    assert job.runs == [pacific(2030, 1, 8, 6, 5), pacific(2030, 1, 9, 6)]
    assert rig.statuses() == ["ok", "ok", "ok"]


async def test_a_job_that_keeps_hanging_does_not_starve_the_others(rig, clock):
    # Each is due again by the time it has reached its limit.
    first = rig.job(hang, job_id="first", schedule=Every(MINUTE))
    second = rig.job(hang, job_id="second", schedule=Every(MINUTE))
    third = rig.job(job_id="third", source="other")
    await rig.start()
    await rig.step()
    await rig.pass_time(4 * MINUTE)
    assert len(third.runs) == 1
    assert len(first.runs) >= 2
    assert len(second.runs) >= 2


async def test_two_engines_run_a_job_once(rig, clock):
    job = rig.job(hang)
    await rig.start()
    first = rig.engine
    await rig.start()
    await first.tick(clock.now())
    await rig.tick()
    assert len(job.runs) == 1


# -- Failures --------------------------------------------------------------


async def test_a_job_that_raises_leaves_the_others_running(rig, clock, caplog):
    caplog.set_level(logging.DEBUG)
    bad = rig.job(RuntimeError(SECRET), job_id="bad")
    good = rig.job(job_id="good", source="other")
    await rig.start()
    await rig.pass_time(2 * MINUTE)
    assert bad.runs and good.runs
    assert rig.statuses("good") == ["ok"]
    assert rig.query("SELECT error_class FROM runs WHERE job_id = 'bad'") == [("RuntimeError",)]
    assert SECRET not in "\n".join(sqlite3.connect(rig.path).iterdump())
    assert SECRET not in caplog.text


async def test_retries_come_after_growing_delays(rig, clock):
    job = rig.job(SourceError("Down"), schedule=MORNING)
    clock.time = pacific(2030, 1, 8, 7)
    await rig.start()
    await rig.step()
    await rig.pass_time(4 * HOUR + 58 * MINUTE, by=2 * MINUTE)
    gaps = [(b - a) // MINUTE for a, b in zip(job.runs, job.runs[1:], strict=False)]
    assert gaps == [2, 10, 30, 60, 60, 60, 60]
    assert rig.statuses() == ["failed"]


async def test_a_day_only_job_waits_too_and_stores_no_time(rig, clock):
    job = rig.job(SourceError("Down"), schedule=MORNING, day_only=True)
    await rig.start()
    await rig.step()
    await rig.pass_time(12 * MINUTE)
    assert [(t - T0) // MINUTE for t in job.runs] == [0, 2, 12]
    assert rig.query("SELECT retry_at FROM runs") == [(None,)]


async def test_a_day_only_retry_comes_after_a_sleep_that_monotonic_time_ignores(rig, clock):
    """As on Linux, where it stops while the machine is suspended."""
    job = rig.job(SourceError("Down"), JobResult(), schedule=MORNING, day_only=True)
    await rig.start()
    await rig.step()
    clock.time = pacific(2030, 1, 8, 11, 59)
    await rig.step()
    assert job.runs == [T0, clock.time]
    assert rig.statuses() == ["ok"]


async def test_a_day_only_retry_is_not_late_when_the_clock_moves_back(rig, clock):
    job = rig.job(SourceError("Down"), JobResult(), schedule=MORNING, day_only=True)
    await rig.start()
    await rig.step()
    clock.time -= HOUR
    await rig.pass_time(MINUTE)
    assert len(job.runs) == 1
    await rig.pass_time(MINUTE)
    assert len(job.runs) == 2
    assert rig.statuses() == ["ok"]


async def test_a_restart_keeps_the_retry_time_and_the_failure_count(rig, clock):
    job = rig.job(SourceError("Down"), schedule=MORNING)
    await rig.start()
    await rig.step()
    await rig.pass_time(2 * MINUTE)
    assert len(job.runs) == 2
    await rig.start()
    await rig.pass_time(9 * MINUTE)
    assert len(job.runs) == 2
    assert rig.failure_notices() == []
    await rig.pass_time(MINUTE)
    assert len(job.runs) == 3
    assert rig.failure_notices() == [("canvas", "Down")]


async def test_one_notice_per_source_until_it_works_again(rig, clock):
    job = rig.job(SourceError("Down"))
    rig.job(SourceError("Down"), job_id="another")
    await rig.start()
    await rig.pass_time(11 * MINUTE)
    assert rig.failure_notices() == []
    await rig.pass_time(5 * HOUR, by=10 * MINUTE)
    assert len(rig.failure_notices()) == 1
    assert rig.signals

    # Dismissing it doesn't bring it back while the source is down.
    (notice,) = await rig.store.list_notices()
    await rig.store.dismiss_notice(notice.id, clock.now())
    await rig.pass_time(2 * HOUR, by=10 * MINUTE)
    assert len(rig.failure_notices()) == 1

    rig.jobs[1].run.script = [JobResult()]
    job.script = [JobResult()]
    await rig.pass_time(HOUR, by=5 * MINUTE)
    assert rig.query("SELECT recovered FROM notices") == [(1,)]
    job.script = [SourceError("Down")]
    rig.jobs[1].run.script = [SourceError("Down")]
    await rig.pass_time(2 * HOUR, by=10 * MINUTE)
    assert len(rig.failure_notices()) == 2


async def test_a_source_the_user_must_fix_is_reported_at_once(rig, clock):
    job = rig.job(SourceError("LinkExpired", needs_user=True))
    await rig.start()
    await rig.step()
    assert rig.failure_notices() == [("canvas", "LinkExpired")]
    assert rig.signals == 1
    await rig.pass_time(55 * MINUTE, by=5 * MINUTE)
    assert len(job.runs) == 1  # trying again can't help
    await rig.pass_time(5 * MINUTE, by=5 * MINUTE)
    assert len(job.runs) == 2
    assert len(rig.failure_notices()) == 1


async def test_a_daily_run_that_is_given_up_is_reported(rig, clock):
    clock.time = pacific(2030, 1, 8, 11, 59)
    rig.job(SourceError("Down"), schedule=MORNING)
    await rig.start()
    await rig.step()
    assert rig.statuses() == ["failed"]
    assert rig.failure_notices() == [("canvas", "Down")]


@pytest.mark.parametrize("day_only", [False, True])
@pytest.mark.parametrize(
    "wake, statuses",
    [
        (pacific(2030, 1, 8, 12), ["missed"]),
        # The next day's run doesn't make up for this one.
        (pacific(2030, 1, 9, 7), ["missed", "ok"]),
    ],
)
async def test_a_daily_retry_that_never_came_is_reported(rig, clock, day_only, wake, statuses):
    clock.time = pacific(2030, 1, 8, 11, 57)
    rig.job(SourceError("Down"), JobResult(), schedule=MORNING, day_only=day_only)
    await rig.start()
    await rig.step()
    assert rig.statuses() == ["retry"]
    assert rig.failure_notices() == []
    rig.sleep(wake - clock.time)
    await rig.step()
    assert rig.statuses() == statuses
    assert rig.failure_notices() == [("canvas", "Down")]
    assert rig.signals == 1
    await rig.pass_time(5 * MINUTE)
    assert len(rig.failure_notices()) == 1
    assert rig.signals == 1


@pytest.mark.parametrize(
    "script, notices",
    [
        ([SourceError("Down"), hang], [("canvas", "Down")]),
        ([hang], []),  # cut off, but it never failed
    ],
)
async def test_a_daily_run_cut_off_and_then_too_late(rig, clock, script, notices):
    clock.time = pacific(2030, 1, 8, 11, 50)
    rig.job(*script, schedule=MORNING)
    await rig.start()
    await rig.step()
    if len(script) > 1:
        rig.sleep(2 * MINUTE)
        await rig.tick()
    rig.sleep(HOUR)
    await rig.start()  # after a crash
    await rig.step()
    assert rig.statuses() == ["missed"]
    assert rig.failure_notices() == notices


async def test_a_result_that_came_too_late_does_not_clear_a_notice(rig, clock):
    finish = asyncio.Event()

    async def slow():
        await finish.wait()
        return JobResult()

    rig.job(slow, SourceError("LinkExpired", needs_user=True))
    await rig.start()
    await rig.tick()
    first = rig.engine
    # It stands still for so long that another engine takes over its run.
    rig.sleep(10 * MINUTE)
    await rig.start()
    await rig.step()
    assert rig.failure_notices() == [("canvas", "LinkExpired")]
    finish.set()
    await turn_loop()
    await first.tick(clock.now())
    assert rig.statuses() == ["failed"]
    assert rig.query("SELECT recovered FROM notices") == [(0,)]


async def test_a_retry_that_a_newer_run_replaces_is_closed(rig, clock):
    rig.job(SourceError("Down"), JobResult())
    await rig.start()
    await rig.step()
    assert rig.statuses() == ["retry"]
    rig.sleep(3 * HOUR)
    await rig.step()
    assert rig.statuses() == ["missed", "ok"]
    assert rig.failure_notices() == []


async def test_a_failing_job_waits_for_its_next_run_if_that_is_sooner(rig, clock):
    clock.time = T0 + 59 * MINUTE
    job = rig.job(SourceError("Down"), JobResult())
    await rig.start()
    await rig.step()
    assert rig.failure_notices() == []  # the next run takes over
    await rig.pass_time(MINUTE)
    assert job.runs == [T0 + 59 * MINUTE, T0 + HOUR]
    assert rig.statuses() == ["failed", "ok"]


class _PrivateError(Exception):
    pass


async def cancel_itself():
    raise asyncio.CancelledError


@pytest.mark.parametrize(
    "script, code",
    [
        (_PrivateError(), "JobError"),
        (SourceError(SECRET), "JobError"),
        (SourceError(None), "JobError"),
        (cancel_itself, "CancelledError"),
        ("not a result", "TypeError"),
        (lambda: _result(item_count="3"), "TypeError"),
        (lambda: _result(notices=["text"]), "TypeError"),
        # Refused by the store: only a day-only job may have a briefing.
        (lambda: _result(notices=[NewNotice.briefing()]), "IntegrityError"),
        (lambda: _result(notices=[NewNotice("due_soon", source_id="x")]), "AttributeError"),
    ],
)
async def test_whatever_a_job_does_its_run_is_settled(rig, clock, script, code):
    rig.job(script)
    await rig.start()
    await rig.step()
    assert rig.query("SELECT status, claimed_by, error_class FROM runs") == [("retry", None, code)]


async def _result(**kwargs):
    return JobResult(**kwargs)


async def test_a_result_that_is_always_refused_is_reported_once(rig, clock):
    rig.job(JobResult(notices=[NewNotice.briefing()]))
    await rig.start()
    await rig.pass_time(6 * HOUR, by=10 * MINUTE)
    assert rig.failure_notices() == [("canvas", "IntegrityError")]


# -- Results ---------------------------------------------------------------


async def test_notices_are_stored_before_the_signal(rig, clock):
    rig.job(JobResult(notices=[reminder()], item_count=4))
    await rig.start()
    seen = []

    def signal():
        seen.append(rig.query("SELECT kind, title FROM notices"))
        raise RuntimeError(SECRET)  # and its errors stay out of the engine

    rig.engine._on_notices = signal
    await rig.step()
    assert seen == [[("due_soon", "Essay")]]
    assert rig.query("SELECT status, item_count FROM runs") == [("ok", 4)]
    await rig.pass_time(HOUR, by=5 * MINUTE)
    assert rig.statuses() == ["ok", "ok"]


async def test_no_signal_when_nothing_was_found(rig, clock):
    rig.job()
    await rig.start()
    await rig.step()
    assert rig.signals == 0


async def test_a_busy_store_keeps_the_result(rig, clock, monkeypatch):
    job = rig.job(JobResult(notices=[reminder()]))
    await rig.start()
    await rig.tick()
    finish = rig.store.finish_run

    async def busy(*args, **kwargs):
        raise JobStoreBusyError("busy")

    monkeypatch.setattr(rig.store, "finish_run", busy)
    assert await rig.tick() == 60
    monkeypatch.setattr(rig.store, "finish_run", finish)
    clock.advance(MINUTE)
    await rig.tick()
    assert len(job.runs) == 1
    assert rig.statuses() == ["ok"]
    assert len(await rig.store.list_notices()) == 1


async def test_a_success_does_not_clear_a_failure_stored_right_after_it(rig, clock, monkeypatch):
    rig.job(job_id="good")
    rig.job(SourceError("LinkExpired", needs_user=True), job_id="bad")
    await rig.start()
    first = rig.engine
    await rig.tick()
    finish = rig.store.finish_run

    async def then_the_other_engine_fails(*args, **kwargs):
        stored = await finish(*args, **kwargs)
        await rig.start()
        await rig.step()
        return stored

    monkeypatch.setattr(rig.store, "finish_run", then_the_other_engine_fails)
    await first.tick(clock.now())
    assert rig.statuses("good") == ["ok"]
    assert rig.query("SELECT code, recovered FROM notices") == [("LinkExpired", 0)]


async def test_a_crash_right_after_a_success_keeps_the_recovery(rig, clock, monkeypatch):
    dead = SourceError("LinkExpired", needs_user=True)
    rig.job(dead, JobResult(), dead)
    await rig.start()
    await rig.step()
    clock.advance(HOUR)
    await rig.tick()
    finish = rig.store.finish_run

    async def crash(*args, **kwargs):
        await finish(*args, **kwargs)
        raise RuntimeError("crash")

    monkeypatch.setattr(rig.store, "finish_run", crash)
    with pytest.raises(RuntimeError, match="crash"):
        await rig.engine.tick(clock.now())
    clock.advance(HOUR)
    await rig.start()
    await rig.step()
    assert rig.statuses() == ["failed", "ok", "failed"]
    # The new outage has a notice of its own.
    assert rig.query("SELECT recovered FROM notices ORDER BY id") == [(1,), (0,)]


# -- Hanging jobs ----------------------------------------------------------


async def test_a_job_that_hangs_is_ended_at_its_limit(rig, clock):
    job = rig.job(hang, JobResult(), time_limit_s=20)
    other = rig.job(job_id="other", source="other")
    await rig.start()
    assert await rig.tick() == 20  # wakes for the limit, not a minute later
    clock.advance(timedelta(seconds=19))
    assert await rig.tick() == 1
    assert other.runs == []
    clock.advance(timedelta(seconds=1))
    await rig.tick()
    await rig.step()
    assert rig.query("SELECT status, error_class FROM runs WHERE job_id = 'check'") == [
        ("retry", "TimeLimit")
    ]
    assert len(other.runs) == 1
    await rig.pass_time(3 * MINUTE)
    assert len(job.runs) == 2
    assert rig.statuses() == ["ok"]


async def test_a_job_that_ignores_cancellation_is_abandoned(rig, clock):
    stubborn = rig.ignore_cancellation()
    job = rig.job(stubborn, JobResult(), time_limit_s=20)
    other = rig.job(job_id="other", source="other")
    await rig.start()
    await rig.tick()
    clock.advance(timedelta(seconds=20))
    assert await rig.tick() == 5
    clock.advance(timedelta(seconds=5))
    await rig.step()
    assert rig.statuses() == ["retry"]
    assert len(other.runs) == 1

    # It isn't started a second time while the first is still there.
    await rig.pass_time(2 * HOUR, by=10 * MINUTE)
    assert len(job.runs) == 1
    assert len(other.runs) == 3
    stubborn.let_go.set()
    await turn_loop()
    await rig.pass_time(MINUTE)
    assert len(job.runs) == 2


async def test_an_abandoned_job_is_recorded_even_if_the_store_was_busy(rig, clock, monkeypatch):
    stubborn = rig.ignore_cancellation()
    rig.job(stubborn, time_limit_s=20)
    await rig.start()
    await rig.tick()
    clock.advance(timedelta(seconds=20))
    await rig.tick()
    clock.advance(timedelta(seconds=5))
    beat = rig.store.beat

    async def busy(now):
        raise JobStoreBusyError("busy")

    monkeypatch.setattr(rig.store, "beat", busy)
    await rig.tick()
    monkeypatch.setattr(rig.store, "beat", beat)
    clock.advance(MINUTE)
    await rig.tick()
    assert rig.statuses() == ["retry"]


async def test_time_the_loop_stood_still_does_not_count(rig, clock):
    release = asyncio.Event()

    async def slow():
        await release.wait()
        return JobResult()

    rig.job(slow, time_limit_s=20)
    await rig.start()
    await rig.tick()
    rig.sleep(10 * MINUTE)
    assert await rig.tick() == 20
    release.set()
    await turn_loop()
    await rig.tick()
    assert rig.statuses() == ["ok"]


async def test_a_cancelled_job_also_gets_its_grace_again_after_a_stall(rig, clock):
    stubborn = rig.ignore_cancellation()
    rig.job(stubborn, time_limit_s=20)
    await rig.start()
    await rig.tick()
    clock.advance(timedelta(seconds=20))
    await rig.tick()
    rig.sleep(10 * MINUTE)
    assert await rig.tick() == 5


# -- The loop --------------------------------------------------------------


class FakeWait:
    """Moves the clock instead of waiting. Cancels the engine after ``turns``."""

    def __init__(self, clock, turns):
        self.clock, self.turns, self.calls = clock, turns, []

    async def __call__(self, tasks, timeout_s):
        self.calls.append((len(tasks), timeout_s))
        await turn_loop()
        if not tasks or not all(task.done() for task in tasks):
            self.clock.advance(timedelta(seconds=timeout_s))
        self.turns -= 1
        if self.turns == 0:
            raise asyncio.CancelledError


async def test_run_ticks_until_cancelled_and_frees_its_claims(rig, clock):
    job = rig.job(JobResult(), JobResult(), hang)
    wait = FakeWait(clock, turns=125)
    await rig.start(wait=wait)
    with pytest.raises(asyncio.CancelledError):
        await rig.engine.run()
    assert len(job.runs) == 3
    assert all(timeout <= 60 for _, timeout in wait.calls)
    assert rig.query("SELECT * FROM instances") == []


async def test_stopping_cancels_the_job_and_lets_a_restart_take_its_run(rig, clock):
    job = rig.job(hang, JobResult())
    wait = FakeWait(clock, turns=1)
    await rig.start(wait=wait)
    with pytest.raises(asyncio.CancelledError):
        await rig.engine.run()
    assert wait.calls == [(1, 60.0), (1, 0.5)]
    assert rig.engine._running.task.cancelled()
    await rig.start()
    await rig.step()
    assert len(job.runs) == 2
    assert rig.statuses() == ["ok"]


async def test_stopping_does_not_wait_for_a_job_that_ignores_it(rig, clock):
    stubborn = rig.ignore_cancellation()
    rig.job(stubborn, time_limit_s=20)
    wait = FakeWait(clock, turns=4)
    await rig.start(wait=wait)
    with pytest.raises(asyncio.CancelledError):
        await rig.engine.run()
    assert wait.calls[-1] == (1, 0.5)
    assert rig.query("SELECT * FROM instances") == []


@pytest.mark.parametrize("during_tick", [False, True])
async def test_stopping_with_a_locked_store_takes_at_most_a_second(rig, clock, during_tick, capsys):
    """The worst case: the job ignores it too. Measured in real time."""
    job = rig.job(rig.ignore_cancellation(), JobResult())
    await rig.start()
    if during_tick:
        await rig.tick()
    other = sqlite3.connect(rig.path, isolation_level=None)
    if during_tick:
        other.execute("BEGIN IMMEDIATE")
    running = asyncio.create_task(rig.engine.run())
    if during_tick:
        await asyncio.sleep(0.05)  # the tick is waiting for the lock
    else:
        while rig.engine._expected_at is None:  # until the first tick is over
            await asyncio.sleep(0.01)
        other.execute("BEGIN IMMEDIATE")

    started = real_time.perf_counter()
    running.cancel()
    await asyncio.wait([running])
    took = real_time.perf_counter() - started
    other.close()
    with capsys.disabled():  # so that CI shows how much room is left
        print(f" [stopped in {took:.2f} s] ", end="")
    assert running.cancelled()
    # The target is a second. The rest is room for a slow CI machine.
    assert took < 2.0
    assert len(rig.query("SELECT * FROM instances")) == 1  # it gave up on releasing

    await rig.start()
    await rig.pass_time(3 * MINUTE)
    assert len(job.runs) == 1  # the claim still holds
    await rig.pass_time(MINUTE)
    assert len(job.runs) == 2
    assert rig.statuses() == ["ok"]


async def test_a_result_that_cannot_be_stored_does_not_spin(rig, clock, monkeypatch):
    rig.job()
    wait = FakeWait(clock, turns=5)
    await rig.start(wait=wait)

    async def busy(*args, **kwargs):
        raise JobStoreBusyError("full")

    monkeypatch.setattr(rig.store, "finish_run", busy)
    with pytest.raises(asyncio.CancelledError):
        await rig.engine.run()
    assert wait.calls[1:] == [(0, 60.0)] * 4


async def test_a_damaged_store_ends_the_heartbeat_with_a_reason(rig, clock):
    rig.job()
    await rig.start()
    rig.path.unlink()
    assert await rig.engine.run() == "it is missing or damaged"


async def test_a_bug_ends_the_heartbeat_without_its_message(rig, clock, monkeypatch, caplog):
    rig.job()
    await rig.start()

    async def broken(now):
        raise RuntimeError(SECRET)

    monkeypatch.setattr(rig.store, "beat", broken)
    assert await rig.engine.run() == "unexpected RuntimeError"
    assert SECRET not in caplog.text


async def test_the_real_wait_ends_with_the_job(rig, clock):
    task = asyncio.create_task(asyncio.sleep(0))
    await heartbeat._wait([task], 3600)
    assert task.done()
    await heartbeat._wait([], 0)


def test_the_real_clock():
    clock = SystemClock()
    assert clock.now().tzinfo is UTC
    assert clock.monotonic() <= clock.monotonic()


# -- Not delaying speech, recording or typing ------------------------------


async def test_the_loop_keeps_turning_while_a_job_blocks_a_thread(rig, clock):
    release = threading.Event()

    async def blocking():
        # The timeout only keeps a broken engine from hanging the suite.
        await asyncio.to_thread(release.wait, 10)
        return JobResult()

    rig.job(blocking)
    await rig.start()
    await rig.engine.tick(clock.now())  # returns with the job still going
    task = rig.engine._running.task
    await turn_loop()
    assert not task.done()
    release.set()
    await task
    await rig.tick()
    assert rig.statuses() == ["ok"]


async def test_the_loop_keeps_turning_while_the_database_is_locked(rig, clock):
    rig.job()
    await rig.start()
    other = sqlite3.connect(rig.path, isolation_level=None)
    other.execute("BEGIN IMMEDIATE")
    tick = asyncio.create_task(rig.engine.tick(clock.now()))
    for _ in range(200):
        await asyncio.sleep(0)
    assert not tick.done()
    other.execute("ROLLBACK")
    other.close()
    await tick
    assert rig.engine._running is not None


async def test_the_time_limit_holds_while_the_database_is_locked(rig, clock, monkeypatch):
    rig.job(hang, time_limit_s=20)
    await rig.start()
    await rig.tick()
    monkeypatch.setattr(job_store, "_BUSY_TIMEOUT_S", 0.0)
    other = sqlite3.connect(rig.path, isolation_level=None)
    other.execute("BEGIN IMMEDIATE")
    clock.advance(timedelta(seconds=20))
    await rig.tick()
    other.close()
    assert rig.engine._running.task.cancelled()


# -- Setup -----------------------------------------------------------------


async def test_bad_jobs_are_refused_when_the_engine_is_made(rig, clock):
    rig.job()
    rig.job()
    with pytest.raises(ValueError, match="same ID"):
        await rig.start()
    rig.jobs.clear()
    rig.job(source=SECRET)
    with pytest.raises(ValueError, match="identifier"):
        await rig.start()


def test_importing_it_brings_in_no_loop_audio_tools_or_claude():
    code = (
        "import sys, agent.heartbeat\n"
        "print(*sorted(m for m in sys.modules if m.partition('.')[0] in "
        "('agent', 'anthropic', 'httpx', 'httpx2', 'sounddevice', 'pynput', 'deepgram', "
        "'websockets', 'elevenlabs')))"
    )
    done = subprocess.run(
        [sys.executable, "-c", code], cwd=REPO, capture_output=True, text=True, check=True
    )
    assert done.stdout.split() == ["agent", "agent.heartbeat", "agent.job_store", "agent.paths"]


async def test_the_store_error_reaches_whoever_ticks(rig, clock):
    rig.job()
    await rig.start()
    rig.path.unlink()
    with pytest.raises(JobStoreUnavailableError):
        await rig.engine.tick(clock.now())
