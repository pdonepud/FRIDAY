"""Runs scheduled jobs when they are due (ADR-0011 Decisions 1, 3 and 8).

The engine is given its store, clock, jobs and notice signal. It imports
nothing from the loops, audio, push-to-talk, the tools or Claude, so
another host can run it later (#132). :mod:`agent.proactive` starts it.

:meth:`Heartbeat.tick` does one check. It never sleeps and never waits for
a job, which runs as a task of its own. :meth:`Heartbeat.run` repeats it.

Which run is due comes from comparing the current time with the schedule,
in UTC. The job's ``next_run`` in the store points to the run that isn't
settled yet, so one a newer run has replaced can be closed.

Rules for a job:

* One job runs at a time, on the event loop that also carries speech and
  typing. Anything that blocks must go in a thread and have a time limit
  of its own: the engine can only end a job that is waiting.
* An error's message may quote a source. Only class names and short codes
  are stored or logged.
"""

from __future__ import annotations

import asyncio
import contextlib
import logging
import sqlite3
import time as _time
from collections.abc import Awaitable, Callable, Collection, Sequence
from dataclasses import dataclass
from datetime import UTC, date, datetime, time, timedelta
from typing import Any, Final, Protocol
from zoneinfo import ZoneInfo

from agent.job_store import (
    BEAT_INTERVAL,
    JobStore,
    JobStoreBusyError,
    JobStoreError,
    JobStoreUnavailableError,
    NewNotice,
)

_log = logging.getLogger("agent.heartbeat")

_PACIFIC: Final[ZoneInfo] = ZoneInfo("America/Los_Angeles")

#: Longest time between two ticks.
_TICK_S: Final[float] = BEAT_INTERVAL.total_seconds()

#: Wait after the first, second, third and every later failure in a row.
_RETRY_DELAYS: Final[tuple[timedelta, ...]] = tuple(
    timedelta(minutes=minutes) for minutes in (2, 10, 30, 60)
)

#: Failures in a row before the user is told.
_FAILURES_BEFORE_NOTICE: Final[int] = 3

#: How long a cancelled job may take to end before it is abandoned.
_CANCEL_GRACE_S: Final[float] = 5.0

#: The same when the heartbeat is stopped. Stopping may take 1 second in
#: all. The rest is for the database: a call that was under way, then the
#: release of the claims.
_STOP_GRACE_S: Final[float] = 0.5

#: A tick this late means that the event loop stood still, for example
#: while the laptop slept.
_STALL_S: Final[float] = 5.0

#: What the store raises for a result it can't accept.
_REFUSED: Final = (
    sqlite3.IntegrityError,
    ValueError,
    TypeError,
    AttributeError,
    OverflowError,
)


class Clock(Protocol):
    def now(self) -> datetime:
        """The current time, with a time zone. Decides what is due."""
        ...

    def monotonic(self) -> float:
        """Seconds that never go backwards. Measures how long a job takes."""
        ...


class SystemClock:
    def now(self) -> datetime:
        return datetime.now(UTC)

    def monotonic(self) -> float:
        return _time.monotonic()


# -- Schedules -------------------------------------------------------------


class Schedule(Protocol):
    """When a job runs. Must depend on nothing but its arguments.

    Times are in whole seconds, because that is what the store keeps.
    """

    def latest(self, now: datetime) -> datetime:
        """The last scheduled time at or before ``now``."""
        ...

    def following(self, now: datetime) -> datetime:
        """The first scheduled time after ``now``."""
        ...

    def useful_until(self, scheduled: datetime) -> datetime:
        """When it is too late to start the run of ``scheduled``."""
        ...


@dataclass(frozen=True)
class Daily:
    """Every day at ``at`` Pacific time, worth running for ``useful_for``.

    Runs once on both clock-change days: a time that is skipped in spring
    runs an hour later, and one that comes twice in autumn runs the first
    time.
    """

    at: time
    useful_for: timedelta

    def __post_init__(self) -> None:
        if self.at.tzinfo is not None:
            raise ValueError("at is always Pacific time, so it takes no zone")
        if self.useful_for <= timedelta(0):
            raise ValueError("useful_for must be positive")
        if self.at.microsecond or self.useful_for.microseconds:
            raise ValueError("at and useful_for must be in whole seconds")

    def latest(self, now: datetime) -> datetime:
        today = _pacific_date(now)
        scheduled = self._on(today)
        return scheduled if scheduled <= now else self._on(today - timedelta(days=1))

    def following(self, now: datetime) -> datetime:
        today = _pacific_date(now)
        scheduled = self._on(today)
        return scheduled if scheduled > now else self._on(today + timedelta(days=1))

    def useful_until(self, scheduled: datetime) -> datetime:
        return scheduled + self.useful_for

    def _on(self, day: date) -> datetime:
        # UTC, because Python ignores the clock change when it compares or
        # adds to times that share a zone.
        # Fold 0 is the first of two equal times, and later for a skipped one.
        return datetime.combine(day, self.at.replace(fold=0), _PACIFIC).astimezone(UTC)


@dataclass(frozen=True)
class Every:
    """Every ``interval``, at the same moments whenever FRIDAY started."""

    interval: timedelta

    def __post_init__(self) -> None:
        if self.interval < BEAT_INTERVAL:
            raise ValueError("interval is shorter than the time between two checks")
        if self.interval.microseconds:
            raise ValueError("interval must be in whole seconds")

    def latest(self, now: datetime) -> datetime:
        epoch = datetime(1970, 1, 1, tzinfo=UTC)
        return epoch + (now - epoch) // self.interval * self.interval

    def following(self, now: datetime) -> datetime:
        return self.latest(now) + self.interval

    def useful_until(self, scheduled: datetime) -> datetime:
        return scheduled + self.interval


def _pacific_date(value: datetime) -> date:
    return value.astimezone(_PACIFIC).date()


# -- Jobs ------------------------------------------------------------------


class SourceError(Exception):
    """Raised by a job whose source failed.

    ``code`` is a short identifier. ``needs_user`` means that trying again
    won't help until the user fixes something.
    """

    def __init__(self, code: str, *, needs_user: bool = False) -> None:
        super().__init__(code)
        self.code = code
        self.needs_user = needs_user


@dataclass(frozen=True)
class JobResult:
    notices: Sequence[NewNotice] = ()
    item_count: int | None = None

    def __post_init__(self) -> None:
        # Raises inside the job, so it counts as that job's failure.
        if not all(isinstance(notice, NewNotice) for notice in self.notices):
            raise TypeError("notices must be NewNotice objects")
        if not isinstance(self.item_count, int | None):
            raise TypeError("item_count must be a whole number")


@dataclass(frozen=True)
class Job:
    """``source`` names what the job reads, for its failure notice."""

    job_id: str
    source: str
    schedule: Schedule
    run: Callable[[], Awaitable[JobResult]]
    #: Must be a job that stores dates only (see :mod:`agent.job_store`).
    day_only: bool = False
    time_limit_s: float = 60.0


@dataclass
class _Run:
    job: Job
    scheduled: datetime
    run_id: int
    task: asyncio.Task[JobResult]
    #: Monotonic time at which to cancel the task, and then to abandon it.
    limit_at: float
    timed_out: bool = False
    abandoned: bool = False


Wait = Callable[[Collection[asyncio.Task[Any]], float], Awaitable[None]]


async def _wait(tasks: Collection[asyncio.Task[Any]], timeout_s: float) -> None:
    """Wait for all of ``tasks``, or for the whole time if there are none."""
    if tasks:
        await asyncio.wait(tasks, timeout=timeout_s)
    else:
        await asyncio.sleep(timeout_s)


async def _call(job: Job) -> JobResult:
    """Run the job, so that anything it raises ends up in its task."""
    result = await job.run()
    if not isinstance(result, JobResult):
        raise TypeError("a job must return a JobResult")
    return result


def _discard_error(task: asyncio.Task[Any]) -> None:
    """Keep asyncio from logging the error of a task nobody asks about."""
    if not task.cancelled():
        task.exception()


# -- Engine ----------------------------------------------------------------


class Heartbeat:
    """Runs ``jobs`` when due and stores what they produce.

    ``on_notices`` is called after notices were stored. It means "look at
    the store": there may be nothing new.
    """

    def __init__(
        self,
        store: JobStore,
        clock: Clock,
        jobs: Sequence[Job],
        on_notices: Callable[[], None],
        *,
        wait: Wait = _wait,
    ) -> None:
        if len({job.job_id for job in jobs}) != len(jobs):
            raise ValueError("two jobs have the same ID")
        for job in jobs:
            # Refuses a bad source now instead of when it first fails.
            NewNotice.source_failed(source=job.source, code="check")
        self._store = store
        self._clock = clock
        self._jobs = tuple(jobs)
        #: Where the next search for a due job begins.
        self._next_job = 0
        self._on_notices = on_notices
        self._wait = wait
        self._registered = False
        self._running: _Run | None = None
        #: Abandoned tasks by job. The job waits until its task has ended.
        self._stuck: dict[str, asyncio.Task[JobResult]] = {}
        #: Retries of day-only jobs, whose times may not be stored: the
        #: scheduled time, then when to retry in both kinds of time. The
        #: first to come counts. Monotonic time may stand still while the
        #: machine sleeps, and the clock may be moved back.
        self._retries: dict[str, tuple[datetime, datetime, float]] = {}
        self._expected_at: float | None = None

    async def run(self) -> str:
        """Tick until cancelled. If it can't go on, return why.

        The reason is safe to print. A failure here ends the heartbeat and
        nothing else.
        """
        try:
            while True:
                delay = await self.tick(self._clock.now())
                run = self._running
                # A task that has ended is one whose result couldn't be
                # stored. Waiting for it would return at once.
                waiting = [run.task] if run is not None and not run.task.done() else []
                await self._wait(waiting, delay)
        except JobStoreUnavailableError as exc:
            return str(exc)
        except Exception as exc:
            # Not a warning: whoever runs this prints the reason.
            _log.info("heartbeat stopped: %s", type(exc).__name__)
            return f"unexpected {type(exc).__name__}"
        finally:
            await self._stop()

    async def tick(self, now: datetime) -> float:
        """Do what is due at ``now``. Returns the seconds until the next tick.

        Raises :class:`~agent.job_store.JobStoreUnavailableError` if the
        store can't be used any more.
        """
        self._check_time_limit()
        # A busy store is tried again at the next tick.
        with contextlib.suppress(JobStoreBusyError):
            # Before any other write, or claims from before a sleep are lost.
            await self._store.beat(now)
            if not self._registered:
                for job in self._jobs:
                    await self._store.register_job(job.job_id, day_only=job.day_only)
                self._registered = True
            await self._settle(now)
            if self._running is None:
                await self._start_due(now)

        monotonic, delay = self._clock.monotonic(), _TICK_S
        run = self._running
        if run is not None and not (run.task.done() or run.abandoned):
            delay = min(delay, max(0.0, run.limit_at - monotonic))
        self._expected_at = monotonic + delay
        return delay

    async def _stop(self) -> None:
        """Cancel what is running, and free this process's claims.

        Takes at most about a second, whatever the job or the database does.
        """
        tasks = [*self._stuck.values()]
        if self._running is not None:
            tasks.append(self._running.task)
        tasks = [task for task in tasks if not task.done()]
        for task in tasks:
            task.cancel()
        if tasks:
            await self._wait(tasks, _STOP_GRACE_S)
        # If the database is locked, the claims expire by themselves.
        with contextlib.suppress(JobStoreError):
            await self._store.release(wait_for_lock=False)

    # -- The running job ---------------------------------------------------

    def _check_time_limit(self) -> None:
        """Cancel a job at its limit, and abandon it if it doesn't end."""
        run, monotonic = self._running, self._clock.monotonic()
        if run is None or run.abandoned or run.task.done():
            return
        if self._expected_at is not None and monotonic - self._expected_at > _STALL_S:
            # The job stood still too, so that time doesn't count.
            run.limit_at = monotonic + (_CANCEL_GRACE_S if run.timed_out else run.job.time_limit_s)
        if monotonic < run.limit_at:
            return
        if run.timed_out:
            run.abandoned = True
            self._stuck[run.job.job_id] = run.task
            _log.warning("job %s ignored its time limit and was abandoned", run.job.job_id)
        else:
            run.timed_out = True
            run.limit_at = monotonic + _CANCEL_GRACE_S
            run.task.cancel()

    async def _settle(self, now: datetime) -> None:
        """Store the result of the running job if it has ended."""
        run = self._running
        if run is None or not (run.task.done() or run.abandoned):
            return
        needs_user = False
        if run.timed_out:
            code = "TimeLimit"
        elif run.task.cancelled():
            code = "CancelledError"
        elif (error := run.task.exception()) is not None:
            code = type(error).__name__
            if isinstance(error, SourceError):
                code, needs_user = error.code, error.needs_user
        else:
            try:
                await self._store_result(run, run.task.result(), now)
            except _REFUSED as exc:
                # Without this the run would stay claimed by a live process.
                code = type(exc).__name__
            else:
                self._running = None
                return
        await self._store_failure(run, code, needs_user, now)
        self._running = None

    async def _store_result(self, run: _Run, result: JobResult, now: datetime) -> None:
        stored = await self._store.finish_run(
            run.run_id,
            "ok",
            now,
            next_run=run.job.schedule.following(run.scheduled),
            notices=result.notices,
            item_count=result.item_count,
            recovered_source=run.job.source,
        )
        if stored and result.notices:
            self._signal()

    async def _store_failure(self, run: _Run, code: str, needs_user: bool, now: datetime) -> None:
        job, schedule = run.job, run.job.schedule
        state = await self._store.get_job(job.job_id)
        failures = 1 + (0 if state is None else state.failures)
        delay = _RETRY_DELAYS[min(failures, len(_RETRY_DELAYS)) - 1]
        following = schedule.following(run.scheduled)
        useful_until = schedule.useful_until(run.scheduled)
        retry = not needs_user and now + delay < min(useful_until, following)
        lost = not retry and _leaves_a_gap(schedule, run.scheduled)

        try:
            notice = NewNotice.source_failed(source=job.source, code=code)
        except (TypeError, ValueError):  # such as a class named _Private
            notice = NewNotice.source_failed(source=job.source, code="JobError")
        tell = needs_user or lost or failures >= _FAILURES_BEFORE_NOTICE
        if retry and job.day_only:
            self._retries[job.job_id] = (
                run.scheduled,
                now + delay,
                self._clock.monotonic() + delay.total_seconds(),
            )
        stored = await self._store.finish_run(
            run.run_id,
            "retry" if retry else "failed",
            now,
            next_run=run.scheduled if retry else following,
            retry_at=now + delay if retry and not job.day_only else None,
            # The store keeps one per source until it works again.
            notices=(notice,) if tell else (),
            error_class=notice.code,
        )
        _log.info("job %s failed: %s", job.job_id, notice.code)
        if stored and tell:
            self._signal()

    def _signal(self) -> None:
        try:
            self._on_notices()
        except Exception as exc:
            _log.warning("notice signal failed: %s", type(exc).__name__)

    # -- Starting ----------------------------------------------------------

    async def _start_due(self, now: datetime) -> None:
        """Start the next job that is due and can be claimed.

        The search begins after the job that started last. Otherwise one that
        is always due again would keep the jobs after it from running.
        """
        count = len(self._jobs)
        for index in [(self._next_job + offset) % count for offset in range(count)]:
            job = self._jobs[index]
            stuck = self._stuck.get(job.job_id)
            if stuck is not None:
                if not stuck.done():
                    continue
                del self._stuck[job.job_id]
            scheduled = await self._due(job, now)
            if scheduled is None:
                continue
            run_id = await self._store.claim_run(job.job_id, scheduled, now)
            if run_id is None:
                continue  # another process has it, it is done, or it is too early to retry
            task = asyncio.create_task(_call(job), name=f"job-{job.job_id}")
            task.add_done_callback(_discard_error)
            limit_at = self._clock.monotonic() + job.time_limit_s
            self._running = _Run(job, scheduled, run_id, task, limit_at)
            self._next_job = index + 1
            return

    async def _due(self, job: Job, now: datetime) -> datetime | None:
        """The run to try at ``now``, after closing those it replaces."""
        latest = _whole_second(job.schedule.latest(now))
        following = _whole_second(job.schedule.following(now))
        state = await self._store.get_job(job.job_id)
        pending = None if state is None else state.next_run
        # A day-only run is stored under its date. If the time of day was
        # changed, both are the same run, and it is still to come.
        same_run = (
            pending is not None and job.day_only and _pacific_date(pending) == _pacific_date(latest)
        )
        # A next run later than ``following`` was set by a clock that was
        # ahead. So was one that waits for a retry before its time has come.
        # The latest one is tried instead, and the store knows if it has
        # been done.
        early_retry = (
            pending is not None
            and pending > now
            and state is not None
            and state.last_outcome == "retry"
        )
        settled = pending is not None and latest < pending <= following
        if settled and not same_run and not early_retry:
            return None

        if pending is not None and pending < latest and not same_run:
            await self._give_up(job, pending, now)

        if now >= job.schedule.useful_until(latest):
            if pending is None:  # a new job hasn't missed anything
                await self._store.set_next_run(job.job_id, following)
            else:
                await self._give_up(job, latest, now, next_run=following)
            return None

        retry_of, at, monotonic_at = self._retries.get(job.job_id, (None, now, 0.0))
        if retry_of == latest and now < at and self._clock.monotonic() < monotonic_at:
            return None
        if pending != latest:
            await self._store.set_next_run(job.job_id, latest)
        return latest

    async def _give_up(
        self, job: Job, scheduled: datetime, now: datetime, *, next_run: datetime | None = None
    ) -> None:
        """Close a run that is too late, and tell the user if it had failed."""
        source = job.source if _leaves_a_gap(job.schedule, scheduled) else None
        closed = await self._store.record_missed(
            job.job_id, scheduled, now, next_run=next_run, failed_source=source
        )
        if closed == "failed":
            self._signal()


def _leaves_a_gap(schedule: Schedule, scheduled: datetime) -> bool:
    """Whether a run that is given up has no newer one to take over at once.

    True for a daily run that won't come.
    """
    return schedule.useful_until(scheduled) < schedule.following(scheduled)


def _whole_second(value: datetime) -> datetime:
    """As the store keeps it, so that both can be compared."""
    return value.astimezone(UTC).replace(microsecond=0)
