"""Durable state for scheduled jobs and notices (ADR-0011 Decisions 2, 5 and 9).

The only module that touches ``<data_dir>/jobs.db``. It is kept apart
from ``memory.db``: damage here turns the heartbeat off and nothing else.
It knows nothing about schedules, delivery, the loops or Claude, and
takes ``now`` from the caller, so tests need no waiting.

What may be stored:

* Never an error message, URL, fetched text or route result. Errors are
  kept as a class name or a short code.
* A ``day_only`` job (the briefing) records its runs and notices by
  Pacific date alone. It goes out a fixed time before the leave-by time
  on a van day, so any time stored for it would give that away. ``CHECK``
  rules in the schema refuse one. ``next_run`` is the caller's
  responsibility: for a day-only job it must be a fixed check time.

Claims (a run before it starts, a notice before it is announced):

* A claim stores the owner's token and no time, for the reason above.
  Each open store has a token and calls :meth:`JobStore.beat` about once
  a minute. A claim is dead when its owner has stopped doing so.
* Claiming never beats: that would store the time of the claim.
* Writes that end a claim check that it is still theirs. A process that
  slept through losing its claim can't change anything.

Migrations follow :mod:`agent.memory`'s rules: ``isolation_level=None``,
one statement per ``execute`` inside ``BEGIN IMMEDIATE``, and a migration
never changes once it has shipped.
"""

from __future__ import annotations

import os
import re
import secrets
import sqlite3
from collections.abc import AsyncIterator, Collection, Iterator, Sequence
from contextlib import asynccontextmanager, closing, contextmanager
from dataclasses import dataclass
from datetime import UTC, date, datetime, time, timedelta
from pathlib import Path
from time import monotonic
from typing import Final, Literal
from urllib.parse import quote
from zoneinfo import ZoneInfo

import aiosqlite

from agent.paths import get_data_dir

JOB_DB_FILENAME: Final[str] = "jobs.db"

#: How often the owner of a store should call :meth:`JobStore.beat`.
BEAT_INTERVAL: Final[timedelta] = timedelta(seconds=60)

#: A claim is dead once its owner's last beat is further than this from
#: now, in either direction. A beat in the future means the clock moved
#: back, and must not hold a claim until it catches up.
CLAIM_TIMEOUT: Final[timedelta] = timedelta(minutes=3)

#: How long finished runs and closed notices are kept.
RETENTION: Final[timedelta] = timedelta(days=30)

#: How long to wait for another process's lock.
_BUSY_TIMEOUT_S: Final[float] = 5.0

#: That wait is made of steps this long. SQLite can't be interrupted during
#: one, so cancelling a store call takes about this long.
_LOCK_STEP_S: Final[float] = 0.1

_PACIFIC: Final[ZoneInfo] = ZoneInfo("America/Los_Angeles")
_MAX_TEXT: Final[int] = 300

#: Job IDs, sources, codes and error class names. No dots, spaces or
#: slashes, so a message, host or URL can't be passed off as one.
_IDENTIFIER: Final[re.Pattern[str]] = re.compile(r"[A-Za-z][A-Za-z0-9_-]{0,63}")

#: SQLite errors that can clear up by themselves (primary result codes).
_TEMPORARY_ERRORS: Final[frozenset[int]] = frozenset(
    {
        sqlite3.SQLITE_BUSY,
        sqlite3.SQLITE_LOCKED,
        sqlite3.SQLITE_NOMEM,
        sqlite3.SQLITE_IOERR,
        sqlite3.SQLITE_FULL,
    }
)

#: Part of migration 1, so it must never change.
_V1_DAY: Final[str] = "GLOB '[0-9][0-9][0-9][0-9]-[0-9][0-9]-[0-9][0-9]'"

_MIGRATIONS: Final[list[tuple[int, list[str]]]] = [
    (
        1,
        [
            """
            CREATE TABLE instances (
                token   TEXT PRIMARY KEY,
                beat_at TEXT NOT NULL
            )
            """,
            f"""
            CREATE TABLE jobs (
                job_id       TEXT PRIMARY KEY,
                day_only     INTEGER NOT NULL CHECK (day_only IN (0, 1)),
                next_run     TEXT,
                last_run     TEXT,
                last_outcome TEXT,
                failures     INTEGER NOT NULL DEFAULT 0,
                CHECK (day_only = 0 OR last_run IS NULL OR last_run {_V1_DAY})
            )
            """,
            f"""
            CREATE TABLE runs (
                id          INTEGER PRIMARY KEY AUTOINCREMENT,
                job_id      TEXT NOT NULL,
                run_key     TEXT NOT NULL,
                day_only    INTEGER NOT NULL CHECK (day_only IN (0, 1)),
                status      TEXT NOT NULL
                    CHECK (status IN ('running', 'retry', 'ok', 'failed', 'missed')),
                attempts    INTEGER NOT NULL DEFAULT 0,
                claimed_by  TEXT,
                retry_at    TEXT,
                finished    TEXT,
                item_count  INTEGER,
                error_class TEXT,
                UNIQUE (job_id, run_key),
                CHECK ((status = 'running') = (claimed_by IS NOT NULL)),
                CHECK (day_only = 0 OR run_key {_V1_DAY}),
                CHECK (day_only = 0 OR retry_at IS NULL),
                CHECK (day_only = 0 OR finished IS NULL OR finished {_V1_DAY})
            )
            """,
            f"""
            CREATE TABLE notices (
                id            INTEGER PRIMARY KEY AUTOINCREMENT,
                job_id        TEXT NOT NULL,
                kind          TEXT NOT NULL CHECK (
                    kind IN ('due_soon', 'deadline_passed', 'briefing', 'source_failed')),
                subject       TEXT NOT NULL,
                day_only      INTEGER NOT NULL CHECK (day_only IN (0, 1)),
                status        TEXT NOT NULL DEFAULT 'held' CHECK (
                    status IN ('held', 'announced', 'dismissed', 'expired', 'missed')),
                claimed_by    TEXT,
                created       TEXT NOT NULL,
                announced     TEXT,
                closed        TEXT,
                title         TEXT,
                course        TEXT,
                source_id     TEXT,
                due_at        TEXT,
                due_date_only INTEGER NOT NULL DEFAULT 0,
                source        TEXT,
                code          TEXT,
                recovered     INTEGER NOT NULL DEFAULT 0,
                CHECK (claimed_by IS NULL OR status = 'held'),
                CHECK (status != 'missed' OR kind = 'briefing'),
                CHECK (kind != 'briefing' OR day_only = 1),
                CHECK ((status IN ('dismissed', 'expired', 'missed')) = (closed IS NOT NULL)),
                CHECK (day_only = 0 OR created {_V1_DAY}),
                CHECK (day_only = 0 OR announced IS NULL OR announced {_V1_DAY}),
                CHECK (day_only = 0 OR closed IS NULL OR closed {_V1_DAY})
            )
            """,
            # One reminder per deadline and one briefing per day. A passed
            # deadline is the same row with another kind, so it counts.
            """
            CREATE UNIQUE INDEX notices_once ON notices (job_id, subject)
            WHERE kind != 'source_failed'
            """,
            # One notice per failing source until it works again.
            """
            CREATE UNIQUE INDEX notices_one_failure ON notices (source)
            WHERE kind = 'source_failed' AND recovered = 0
            """,
        ],
    ),
]

SCHEMA_VERSION: Final[int] = _MIGRATIONS[-1][0]

NoticeKind = Literal["due_soon", "deadline_passed", "briefing", "source_failed"]
NoticeStatus = Literal["held", "announced", "dismissed", "expired", "missed"]


class JobStoreError(Exception):
    """Base class. The message is safe to print."""


class JobStoreUnavailableError(JobStoreError):
    """Missing, damaged or from a newer version: turn the heartbeat off."""


class JobStoreBusyError(JobStoreError):
    """Locked, full or a read/write error: try again at the next check."""


@dataclass(frozen=True)
class NewNotice:
    """A notice to create. Use one of the constructors below."""

    kind: NoticeKind
    title: str | None = None
    course: str | None = None
    source_id: str | None = None
    due_at: datetime | None = None
    due_date_only: bool = False
    source: str | None = None
    code: str | None = None

    @classmethod
    def due_soon(
        cls, *, title: str, course: str | None, source_id: str, due: datetime | date
    ) -> NewNotice:
        """A reminder. A bare date means 11:59 PM Pacific that day."""
        # The source ID is stored whole, because a shortened one could
        # match another deadline.
        if not source_id or len(source_id) > _MAX_TEXT or "://" in source_id:
            raise ValueError("source_id must be a short ID, not a URL")
        try:
            source_id.encode("utf-8")
        except UnicodeEncodeError:
            raise ValueError("source_id has a character that can't be stored") from None
        date_only = not isinstance(due, datetime)
        if date_only:
            due = datetime.combine(due, time(23, 59), tzinfo=_PACIFIC)
        _utc(due)  # refuses a time without a zone
        return cls(
            "due_soon",
            title=_clip(title),
            course=None if course is None else _clip(course),
            source_id=source_id,
            due_at=due,
            due_date_only=date_only,
        )

    @classmethod
    def briefing(cls) -> NewNotice:
        """The day's briefing. Its text is never stored."""
        return cls("briefing")

    @classmethod
    def source_failed(cls, *, source: str, code: str) -> NewNotice:
        """A source keeps failing or needs the user to fix something."""
        return cls("source_failed", source=_identifier(source), code=_identifier(code))


@dataclass(frozen=True)
class Job:
    job_id: str
    day_only: bool
    next_run: datetime | None
    #: A UTC time, or a Pacific date for a day-only job.
    last_run: str | None
    last_outcome: str | None
    failures: int


@dataclass(frozen=True)
class Notice:
    id: int
    job_id: str
    kind: NoticeKind
    status: NoticeStatus
    title: str | None
    course: str | None
    source_id: str | None
    due_at: datetime | None
    due_date_only: bool
    source: str | None
    code: str | None
    recovered: bool
    #: UTC times, or Pacific dates for a day-only job.
    created: str
    announced: str | None
    closed: str | None


def default_job_db_path() -> Path:
    """Return ``<data_dir>/jobs.db``."""
    return get_data_dir() / JOB_DB_FILENAME


async def open_job_store(
    *, now: datetime, path: Path | None = None, lock_wait_s: float = _BUSY_TIMEOUT_S
) -> JobStore | None:
    """Open the store, creating it if needed, and clean up old rows.

    Returns None after printing one line if the file can't be used. The
    caller then leaves the heartbeat off. The file is never replaced:
    it may be recoverable, or belong to a newer FRIDAY.

    ``lock_wait_s`` is how long to wait in all for another process's lock.
    Later calls on the store wait as long as usual.
    """
    where = JOB_DB_FILENAME
    give_up_at = monotonic() + lock_wait_s
    try:
        path = path or default_job_db_path()
        where = str(path)
        await _bootstrap(path, lock_wait_s)
        store = JobStore(path, secrets.token_hex(8))
        await store.beat(now, lock_wait_s=give_up_at - monotonic())
        await store.cleanup(now, lock_wait_s=give_up_at - monotonic())
    except (JobStoreError, OSError) as exc:
        reason = str(exc) if isinstance(exc, JobStoreError) else type(exc).__name__
        print(
            f"[jobs] Can't use {where}: {reason}. "
            "Reminders and the briefing are off for now. Everything else works."
        )
        return None
    return store


class JobStore:
    """An open store. Get one from :func:`open_job_store`.

    Every method opens its own connection and runs in one transaction. Any
    of them can raise :class:`JobStoreUnavailableError` or
    :class:`JobStoreBusyError`.
    """

    def __init__(self, path: Path, token: str) -> None:
        self._path = path
        self._token = token

    # -- This process ------------------------------------------------------

    async def beat(self, now: datetime, *, lock_wait_s: float = _BUSY_TIMEOUT_S) -> None:
        """Keep this store's claims alive. Call first after a sleep."""
        async with _transaction(self._path, lock_wait_s=lock_wait_s) as db:
            await db.execute(
                "INSERT INTO instances (token, beat_at) VALUES (?, ?) "
                "ON CONFLICT (token) DO UPDATE SET beat_at = excluded.beat_at",
                (self._token, _utc(now)),
            )

    async def release(self, *, wait_for_lock: bool = True) -> None:
        """Drop this store's claims at once, so nobody waits for the timeout.

        Without ``wait_for_lock`` it gives up on a locked database almost at
        once. The claims then expire after :data:`CLAIM_TIMEOUT`.
        """
        lock_wait_s = _BUSY_TIMEOUT_S if wait_for_lock else 0.0
        async with _transaction(self._path, lock_wait_s=lock_wait_s) as db:
            await db.execute("DELETE FROM instances WHERE token = ?", (self._token,))

    # -- Jobs and runs -----------------------------------------------------

    async def register_job(self, job_id: str, *, day_only: bool = False) -> None:
        """Add a job, or leave its state alone if it is already there.

        ``day_only`` is fixed for good: rows already stored follow it.
        """
        _identifier(job_id)
        async with _transaction(self._path) as db:
            await db.execute(
                "INSERT INTO jobs (job_id, day_only) VALUES (?, ?) ON CONFLICT DO NOTHING",
                (job_id, int(day_only)),
            )
            if await _is_day_only(db, job_id) != day_only:
                raise ValueError("a job can't change whether it is day-only")

    async def get_job(self, job_id: str) -> Job | None:
        async with _transaction(self._path) as db:
            row = await _one(db, "SELECT * FROM jobs WHERE job_id = ?", (job_id,))
            return None if row is None else _to_job(row)

    async def set_next_run(self, job_id: str, next_run: datetime) -> None:
        """For a day-only job this must be a fixed check time."""
        async with _transaction(self._path) as db:
            await _set_next_run(db, job_id, next_run)

    async def claim_run(self, job_id: str, scheduled: datetime, now: datetime) -> int | None:
        """Claim one scheduled run. Returns its ID, or None if not ours.

        None if another live process has it, it is finished, its retry
        isn't due, or this store hasn't called :meth:`beat` lately.
        """
        async with _transaction(self._path) as db:
            day_only = await _is_day_only(db, job_id)
            key = _stamp(scheduled, day_only)
            if not await _is_live(db, self._token, now):
                return None
            row = await _one(
                db, "SELECT * FROM runs WHERE job_id = ? AND run_key = ?", (job_id, key)
            )
            if row is None:
                cursor = await db.execute(
                    "INSERT INTO runs (job_id, run_key, day_only, status, attempts, claimed_by) "
                    "VALUES (?, ?, ?, 'running', 1, ?)",
                    (job_id, key, int(day_only), self._token),
                )
                return cursor.lastrowid
            if not await _can_take(db, row, now):
                return None
            await db.execute(
                "UPDATE runs SET status = 'running', attempts = attempts + 1, "
                "claimed_by = ?, retry_at = NULL WHERE id = ?",
                (self._token, row["id"]),
            )
            return row["id"]

    async def finish_run(
        self,
        run_id: int,
        outcome: Literal["ok", "failed", "retry"],
        now: datetime,
        *,
        next_run: datetime | None = None,
        retry_at: datetime | None = None,
        notices: Sequence[NewNotice] = (),
        item_count: int | None = None,
        error_class: str | None = None,
        recovered_source: str | None = None,
    ) -> bool:
        """End a claimed run and store everything it produced at once.

        Returns False, storing nothing, if the claim was lost. A day-only
        job keeps its retry time in memory, so ``retry_at`` is refused.
        ``recovered_source`` allows a new failure notice the next time that
        source fails.
        """
        if recovered_source is not None and outcome != "ok":
            raise ValueError("recovered_source is only for a run that worked")
        if error_class is not None:
            _identifier(error_class)
        async with _transaction(self._path) as db:
            run = await _one(
                db,
                "SELECT * FROM runs WHERE id = ? AND status = 'running' AND claimed_by = ?",
                (run_id, self._token),
            )
            if run is None:
                return False
            day_only = bool(run["day_only"])
            if retry_at is not None and (day_only or outcome != "retry"):
                raise ValueError("retry_at is only for retries of jobs that store times")
            stamp = _stamp(now, day_only)
            await db.execute(
                "UPDATE runs SET status = ?, claimed_by = NULL, retry_at = ?, finished = ?, "
                "item_count = ?, error_class = ? WHERE id = ?",
                (
                    outcome,
                    None if retry_at is None else _utc(retry_at),
                    None if outcome == "retry" else stamp,
                    item_count,
                    error_class,
                    run_id,
                ),
            )
            await db.execute(
                "UPDATE jobs SET last_run = ?, last_outcome = ?, "
                "failures = CASE WHEN ? THEN 0 ELSE failures + 1 END WHERE job_id = ?",
                (stamp, outcome, outcome == "ok", run["job_id"]),
            )
            if next_run is not None:
                await _set_next_run(db, run["job_id"], next_run)
            if recovered_source is not None:
                await db.execute(
                    "UPDATE notices SET recovered = 1 "
                    "WHERE kind = 'source_failed' AND source = ? AND recovered = 0",
                    (recovered_source,),
                )
            for notice in notices:
                await _add_notice(db, run, notice, stamp)
            return True

    async def record_missed(
        self,
        job_id: str,
        scheduled: datetime,
        now: datetime,
        *,
        next_run: datetime | None = None,
        failed_source: str | None = None,
    ) -> Literal["missed", "failed"] | None:
        """Record a run as too late to be useful. None if it isn't free.

        ``failed_source`` adds a failure notice for that source if the run
        was tried before and failed. The answer is then "failed".
        """
        async with _transaction(self._path) as db:
            day_only = await _is_day_only(db, job_id)
            key = _stamp(scheduled, day_only)
            row = await _one(
                db, "SELECT * FROM runs WHERE job_id = ? AND run_key = ?", (job_id, key)
            )
            # A retry that isn't due yet can still be given up on.
            if row is not None and row["status"] != "retry" and not await _can_take(db, row, now):
                return None
            await db.execute(
                "INSERT INTO runs (job_id, run_key, day_only, status, finished) "
                "VALUES (?, ?, ?, 'missed', ?) ON CONFLICT (job_id, run_key) DO UPDATE "
                "SET status = 'missed', finished = excluded.finished, "
                "claimed_by = NULL, retry_at = NULL",
                (job_id, key, int(day_only), _stamp(now, day_only)),
            )
            await db.execute("UPDATE jobs SET last_outcome = 'missed' WHERE job_id = ?", (job_id,))
            if next_run is not None:
                await _set_next_run(db, job_id, next_run)
            if failed_source is None or row is None or row["error_class"] is None:
                return "missed"
            notice = NewNotice.source_failed(source=failed_source, code=row["error_class"])
            await _add_notice(db, row, notice, _stamp(now, day_only))
            return "failed"

    # -- Notices -----------------------------------------------------------

    async def list_notices(self, statuses: Collection[NoticeStatus] = ("held",)) -> list[Notice]:
        """Notices with one of ``statuses``, oldest first."""
        marks = ", ".join("?" * len(statuses))
        async with _transaction(self._path) as db:
            cursor = await db.execute(
                f"SELECT * FROM notices WHERE status IN ({marks}) ORDER BY id", tuple(statuses)
            )
            return [_to_notice(row) for row in await cursor.fetchall()]

    async def claim_notice(self, notice_id: int, now: datetime) -> bool:
        """Claim a held notice before announcing it. It stays held."""
        async with _transaction(self._path) as db:
            if not await _is_live(db, self._token, now):
                return False
            row = await _free_held_notice(db, notice_id, now)
            if row is None:
                return False
            await db.execute(
                "UPDATE notices SET claimed_by = ? WHERE id = ?", (self._token, notice_id)
            )
            return True

    async def release_notice(self, notice_id: int) -> None:
        """Give a claimed notice back unannounced."""
        async with _transaction(self._path) as db:
            await db.execute(
                "UPDATE notices SET claimed_by = NULL WHERE id = ? AND claimed_by = ?",
                (notice_id, self._token),
            )

    async def mark_announced(self, notice_id: int, now: datetime) -> bool:
        """Call only after the notice was spoken or printed."""
        async with _transaction(self._path) as db:
            cursor = await db.execute(
                "UPDATE notices SET status = 'announced', claimed_by = NULL, "
                "announced = CASE WHEN day_only THEN ? ELSE ? END WHERE id = ? AND claimed_by = ?",
                (_stamp(now, True), _stamp(now, False), notice_id, self._token),
            )
            return cursor.rowcount == 1

    async def dismiss_notice(self, notice_id: int, now: datetime) -> bool:
        return await self._close(notice_id, now, "dismissed", "status IN ('held', 'announced')")

    async def expire_notice(self, notice_id: int, now: datetime) -> bool:
        """Only an announced notice can expire."""
        return await self._close(notice_id, now, "expired", "status = 'announced'")

    async def mark_briefing_missed(self, notice_id: int, now: datetime) -> bool:
        """For a held briefing that is no longer useful, and nothing else."""
        async with _transaction(self._path) as db:
            row = await _free_held_notice(db, notice_id, now)
            if row is None or row["kind"] != "briefing":
                return False
            return await _close_notice(db, notice_id, now, "missed", "status = 'held'")

    async def restore_notice(self, notice_id: int) -> bool:
        """Undo a dismissal, back to held if it was never announced."""
        async with _transaction(self._path) as db:
            cursor = await db.execute(
                "UPDATE notices SET closed = NULL, "
                "status = CASE WHEN announced IS NULL THEN 'held' ELSE 'announced' END "
                "WHERE id = ? AND status = 'dismissed'",
                (notice_id,),
            )
            return cursor.rowcount == 1

    async def mark_passed_deadlines(self, now: datetime) -> int:
        """Turn held reminders whose deadline has passed into notices of that."""
        async with _transaction(self._path) as db:
            cursor = await db.execute(
                "SELECT id FROM notices "
                "WHERE kind = 'due_soon' AND status = 'held' AND due_at <= ?",
                (_utc(now),),
            )
            changed = 0
            for (notice_id,) in await cursor.fetchall():
                if await _free_held_notice(db, notice_id, now) is None:
                    continue  # being announced right now
                await db.execute(
                    "UPDATE notices SET kind = 'deadline_passed', claimed_by = NULL WHERE id = ?",
                    (notice_id,),
                )
                changed += 1
            return changed

    async def _close(
        self, notice_id: int, now: datetime, status: NoticeStatus, allowed: str
    ) -> bool:
        async with _transaction(self._path) as db:
            return await _close_notice(db, notice_id, now, status, allowed)

    # -- Cleanup -----------------------------------------------------------

    async def cleanup(self, now: datetime, *, lock_wait_s: float = _BUSY_TIMEOUT_S) -> None:
        """Remove finished runs and closed notices after :data:`RETENTION`.

        Held notices, claims and retries stay, and so does the notice for
        a source that is still failing, or it would be announced again.
        """
        cutoff = now - RETENTION
        times = (_stamp(cutoff, True), _stamp(cutoff, False))
        async with _transaction(self._path, lock_wait_s=lock_wait_s) as db:
            await db.execute(
                "DELETE FROM runs WHERE status IN ('ok', 'failed', 'missed') "
                "AND finished < CASE WHEN day_only THEN ? ELSE ? END",
                times,
            )
            await db.execute(
                "DELETE FROM notices WHERE status IN ('dismissed', 'expired', 'missed') "
                "AND NOT (kind = 'source_failed' AND recovered = 0) "
                "AND closed < CASE WHEN day_only THEN ? ELSE ? END",
                times,
            )
            await db.execute(
                "DELETE FROM instances WHERE beat_at < ? OR beat_at > ?",
                (_utc(now - CLAIM_TIMEOUT), _utc(now + CLAIM_TIMEOUT)),
            )


# -- Values ----------------------------------------------------------------


def _utc(value: datetime) -> str:
    """UTC to the second, in a form that sorts by time."""
    if value.tzinfo is None:
        raise ValueError("expected a time with a time zone")
    return value.astimezone(UTC).isoformat(timespec="seconds")


def _stamp(value: datetime, day_only: bool) -> str:
    """How a job's own times are stored: a Pacific date if day-only."""
    utc = _utc(value)
    return value.astimezone(_PACIFIC).date().isoformat() if day_only else utc


def _identifier(value: str) -> str:
    if not _IDENTIFIER.fullmatch(value):
        # The value stays out of the message: it may be what we must not log.
        raise ValueError("expected a short identifier")
    return value


def _clip(text: str) -> str:
    """Shorten, and replace lone surrogates, which SQLite can't store."""
    return text[:_MAX_TEXT].encode("utf-8", "replace").decode("utf-8")


# -- Database --------------------------------------------------------------


@contextmanager
def _translated_errors() -> Iterator[None]:
    """Sort SQLite errors into the two kinds a caller acts on."""
    try:
        yield
    except sqlite3.IntegrityError:
        raise  # our own bug, not the state of the file
    except sqlite3.Error as exc:
        code = getattr(exc, "sqlite_errorcode", None)
        if code is not None and code & 0xFF in _TEMPORARY_ERRORS:
            raise JobStoreBusyError("it is busy or can't be written right now") from exc
        raise JobStoreUnavailableError("it is missing or damaged") from exc


@asynccontextmanager
async def _connect(path: Path, timeout_s: float) -> AsyncIterator[aiosqlite.Connection]:
    # ``mode=rw``: plain SQLite would quietly replace a deleted database
    # with an empty one.
    name = path.absolute().as_posix()
    uri = f"file://{'' if name.startswith('/') else '/'}{quote(name)}?mode=rw"
    with _translated_errors():
        async with aiosqlite.connect(uri, uri=True, isolation_level=None, timeout=timeout_s) as db:
            db.row_factory = aiosqlite.Row
            yield db


@asynccontextmanager
async def _transaction(
    path: Path, *, lock_wait_s: float = _BUSY_TIMEOUT_S
) -> AsyncIterator[aiosqlite.Connection]:
    """One write transaction. Leaving early closes it, which rolls back."""
    async with _connect(path, _LOCK_STEP_S) as db:
        await _execute_when_free(db, "BEGIN IMMEDIATE", lock_wait_s)
        yield db
        await _execute_when_free(db, "COMMIT", lock_wait_s)


async def _execute_when_free(
    db: aiosqlite.Connection, statement: str, patience_s: float
) -> aiosqlite.Cursor:
    """Try ``statement`` until the lock is free, at least once.

    Only for ``BEGIN IMMEDIATE``, ``COMMIT`` and a read outside a
    transaction: SQLite allows these to be repeated, and nothing else waits
    for a lock.
    """
    give_up_at = monotonic() + patience_s
    while True:
        try:
            return await db.execute(statement)
        except sqlite3.OperationalError as exc:
            if exc.sqlite_errorcode & 0xFF != sqlite3.SQLITE_BUSY or monotonic() >= give_up_at:
                raise


async def _one(
    db: aiosqlite.Connection, sql: str, params: tuple[object, ...] = ()
) -> aiosqlite.Row | None:
    return await (await db.execute(sql, params)).fetchone()


async def _bootstrap(path: Path, lock_wait_s: float = _BUSY_TIMEOUT_S) -> None:
    """Create or migrate the database, or raise :class:`JobStoreError`."""
    give_up_at = monotonic() + lock_wait_s
    if not path.exists():
        # Never readable by others, whatever the umask. On Windows the
        # data directory's ACL protects it.
        os.close(os.open(path, os.O_CREAT | os.O_RDWR, 0o600))

    async with _connect(path, _LOCK_STEP_S) as db:
        # Reading the version can work while other pages are damaged.
        cursor = await _execute_when_free(db, "PRAGMA quick_check(1)", lock_wait_s)
        check = await cursor.fetchone()
        if check is None or check[0] != "ok":
            raise JobStoreUnavailableError("it is damaged")

    async with _transaction(path, lock_wait_s=give_up_at - monotonic()) as db:
        version = await _read_version(db)
        if version > SCHEMA_VERSION:
            raise JobStoreUnavailableError("it was made by a newer version of FRIDAY")
        for number, statements in _MIGRATIONS:
            if number > version:
                for statement in statements:
                    await db.execute(statement)
        # The right version number doesn't prove the tables are there.
        cursor = await db.execute(_SCHEMA_SQL)
        if not _expected_schema() <= {tuple(row) for row in await cursor.fetchall()}:
            raise JobStoreUnavailableError("it is damaged")
        if version == SCHEMA_VERSION:
            return
        await db.execute("CREATE TABLE IF NOT EXISTS schema_version (version INTEGER NOT NULL)")
        await db.execute("DELETE FROM schema_version")
        await db.execute("INSERT INTO schema_version (version) VALUES (?)", (SCHEMA_VERSION,))


_SCHEMA_SQL: Final[str] = "SELECT type, name, sql FROM sqlite_master WHERE sql IS NOT NULL"


def _expected_schema() -> set[tuple[str, str, str]]:
    """What the migrations create, rules and indexes included."""
    with closing(sqlite3.connect(":memory:")) as db:
        for _, statements in _MIGRATIONS:
            for statement in statements:
                db.execute(statement)
        return set(db.execute(_SCHEMA_SQL))


async def _read_version(db: aiosqlite.Connection) -> int:
    """0 for an empty database. Anything unexpected counts as damage."""
    cursor = await db.execute("SELECT name FROM sqlite_master WHERE type = 'table'")
    tables = {row[0] for row in await cursor.fetchall()}
    if not tables:
        return 0
    if "schema_version" in tables:
        cursor = await db.execute("SELECT version FROM schema_version")
        rows = await cursor.fetchall()
        if len(rows) == 1 and isinstance(rows[0][0], int) and rows[0][0] > 0:
            return rows[0][0]
    raise JobStoreUnavailableError("it isn't a FRIDAY job database")


async def _is_day_only(db: aiosqlite.Connection, job_id: str) -> bool:
    row = await _one(db, "SELECT day_only FROM jobs WHERE job_id = ?", (job_id,))
    if row is None:
        raise ValueError("job is not registered")
    return bool(row["day_only"])


async def _set_next_run(db: aiosqlite.Connection, job_id: str, next_run: datetime) -> None:
    await db.execute("UPDATE jobs SET next_run = ? WHERE job_id = ?", (_utc(next_run), job_id))


async def _is_live(db: aiosqlite.Connection, token: str, now: datetime) -> bool:
    row = await _one(
        db,
        "SELECT 1 FROM instances WHERE token = ? AND beat_at BETWEEN ? AND ?",
        (token, _utc(now - CLAIM_TIMEOUT), _utc(now + CLAIM_TIMEOUT)),
    )
    return row is not None


async def _can_take(db: aiosqlite.Connection, run: aiosqlite.Row, now: datetime) -> bool:
    if run["status"] == "running":
        return not await _is_live(db, run["claimed_by"], now)
    if run["status"] == "retry":
        return run["retry_at"] is None or run["retry_at"] <= _utc(now)
    return False


async def _free_held_notice(
    db: aiosqlite.Connection, notice_id: int, now: datetime
) -> aiosqlite.Row | None:
    """The notice, if it is held and nobody is announcing it."""
    row = await _one(db, "SELECT * FROM notices WHERE id = ? AND status = 'held'", (notice_id,))
    if row is None or (row["claimed_by"] and await _is_live(db, row["claimed_by"], now)):
        return None
    return row


async def _close_notice(
    db: aiosqlite.Connection, notice_id: int, now: datetime, status: NoticeStatus, allowed: str
) -> bool:
    cursor = await db.execute(
        "UPDATE notices SET status = ?, claimed_by = NULL, "
        f"closed = CASE WHEN day_only THEN ? ELSE ? END WHERE id = ? AND {allowed}",
        (status, _stamp(now, True), _stamp(now, False), notice_id),
    )
    return cursor.rowcount == 1


async def _add_notice(
    db: aiosqlite.Connection, run: aiosqlite.Row, notice: NewNotice, stamp: str
) -> None:
    if notice.kind == "due_soon":
        # To the minute, so a date-only deadline and the same one sent
        # later as 11:59 PM are one deadline.
        subject = f"{notice.source_id}@{_utc(notice.due_at)[:16]}"
    elif notice.kind == "briefing":
        subject = run["run_key"]
    else:
        subject = notice.source
    # Not ``INSERT OR IGNORE``, which would also hide a failed CHECK.
    await db.execute(
        "INSERT INTO notices (job_id, kind, subject, day_only, created, title, course, "
        "source_id, due_at, due_date_only, source, code) "
        "VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?) ON CONFLICT DO NOTHING",
        (
            run["job_id"],
            notice.kind,
            subject,
            run["day_only"],
            stamp,
            notice.title,
            notice.course,
            notice.source_id,
            None if notice.due_at is None else _utc(notice.due_at),
            int(notice.due_date_only),
            notice.source,
            notice.code,
        ),
    )


def _time(value: str | None) -> datetime | None:
    if value is None:
        return None
    try:
        return datetime.fromisoformat(value)
    except (TypeError, ValueError) as exc:
        raise JobStoreUnavailableError("it is damaged") from exc


def _to_job(row: aiosqlite.Row) -> Job:
    return Job(
        job_id=row["job_id"],
        day_only=bool(row["day_only"]),
        next_run=_time(row["next_run"]),
        last_run=row["last_run"],
        last_outcome=row["last_outcome"],
        failures=row["failures"],
    )


def _to_notice(row: aiosqlite.Row) -> Notice:
    return Notice(
        id=row["id"],
        job_id=row["job_id"],
        kind=row["kind"],
        status=row["status"],
        title=row["title"],
        course=row["course"],
        source_id=row["source_id"],
        due_at=_time(row["due_at"]),
        due_date_only=bool(row["due_date_only"]),
        source=row["source"],
        code=row["code"],
        recovered=bool(row["recovered"]),
        created=row["created"],
        announced=row["announced"],
        closed=row["closed"],
    )


# -- Command line ----------------------------------------------------------


async def open_existing_job_store(path: Path | None = None) -> JobStore | None:
    """Open the store for one command, or return None if there isn't one yet.

    Unlike :func:`open_job_store` it creates no file, removes no old rows,
    prints nothing and raises :class:`JobStoreError`. It doesn't beat, so
    the store can list, dismiss and restore, but can't claim anything.
    """
    path = path or default_job_db_path()
    try:
        # Not exists(): from Python 3.14 it also returns False without access.
        path.stat()
    except FileNotFoundError:
        return None
    await _bootstrap(path)
    return JobStore(path, secrets.token_hex(8))
