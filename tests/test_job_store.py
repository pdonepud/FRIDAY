"""Tests for :mod:`agent.job_store` (#165). No test waits in real time."""

import asyncio
import os
import re
import sqlite3
import subprocess
import sys
import textwrap
from datetime import UTC, date, datetime, timedelta
from pathlib import Path
from zoneinfo import ZoneInfo

import pytest

from agent import job_store
from agent.job_store import (
    JobStore,
    JobStoreBusyError,
    JobStoreUnavailableError,
    NewNotice,
    open_job_store,
)

REPO = Path(__file__).resolve().parents[1]
PACIFIC = ZoneInfo("America/Los_Angeles")
T0 = datetime(2030, 1, 8, 18, 0, tzinfo=UTC)
DUE = datetime(2030, 1, 8, 22, 0, tzinfo=UTC)
MINUTE = timedelta(minutes=1)
DAY = timedelta(days=1)


@pytest.fixture
def path(tmp_path):
    return tmp_path / "jobs.db"


@pytest.fixture
async def store(path):
    opened = await open_job_store(now=T0, path=path)
    await opened.register_job("due_soon")
    await opened.register_job("briefing", day_only=True)
    return opened


async def second_store(path, now=T0):
    return await open_job_store(now=now, path=path)


def query(path, sql, *params):
    db = sqlite3.connect(path, isolation_level=None)
    try:
        return db.execute(sql, params).fetchall()
    finally:
        db.close()


def reminder(source_id="event-assignment-1", due=DUE, title="Essay"):
    return NewNotice.due_soon(title=title, course="TEST 1", source_id=source_id, due=due)


async def add(store, *notices, job="due_soon", now=T0):
    """Store notices through a run, as a job would. Returns all held ones."""
    await store.beat(now)
    count = query(store._path, "SELECT count(*) FROM runs")[0][0]
    run = await store.claim_run(job, now + count * MINUTE, now)
    assert await store.finish_run(run, "ok", now, notices=notices)
    return await store.list_notices()


# -- Two processes, crashes ------------------------------------------------


def child(path, body):
    """Start a real second process. ``step()`` waits for the parent."""
    script = f"""
import asyncio, sys
from datetime import datetime, timedelta
sys.path.insert(0, {str(REPO)!r})
from pathlib import Path
from agent.job_store import open_job_store
T0 = datetime.fromisoformat({T0.isoformat()!r})
def step():
    if not sys.stdin.readline():
        sys.exit(3)
async def main():
    store = await open_job_store(now=T0, path=Path({str(path)!r}))
{textwrap.indent(textwrap.dedent(body), "    ")}
asyncio.run(main())
"""
    return subprocess.Popen(
        [sys.executable, "-I", "-u", "-c", script],
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
    )


def stop(*processes):
    for process in processes:
        process.kill()
        process.communicate(timeout=30)


async def test_two_processes_never_share_a_run(store, path):
    """Lined up before every run: left alone, one process gets them all."""
    rounds = 50
    body = f"""
    print("ready")
    for n in range({rounds}):
        step()
        won = await store.claim_run("due_soon", T0 + timedelta(minutes=n), T0)
        print(int(won is not None))
    """
    pair = [child(path, body), child(path, body)]
    try:
        assert [p.stdout.readline().strip() for p in pair] == ["ready", "ready"]
        for n in range(rounds):
            for process in pair:
                process.stdin.write("\n")
                process.stdin.flush()
            won = [p.stdout.readline().strip() for p in pair]
            assert sorted(won) == ["0", "1"], f"run {n}: {won}"
    finally:
        stop(*pair)
    assert query(path, "SELECT count(*), sum(attempts) FROM runs") == [(rounds, rounds)]


async def test_a_crashed_claim_expires_and_its_owner_is_shut_out(store, path):
    process = child(
        path,
        """
        print(await store.claim_run("due_soon", T0, T0), store._token)
        step()
        """,
    )
    try:
        run_id, token = process.stdout.readline().split()
    finally:
        stop(process)

    later = T0 + 2 * MINUTE
    await store.beat(later)
    assert await store.claim_run("due_soon", T0, later) is None

    later = T0 + 4 * MINUTE
    await store.beat(later)
    assert await store.claim_run("due_soon", T0, later) == int(run_id)

    # The first owner wakes up, having only been asleep.
    old = JobStore(path, token)
    await old.beat(later)
    assert not await old.finish_run(int(run_id), "ok", later, notices=[reminder()])
    assert await store.list_notices() == []
    assert await store.finish_run(int(run_id), "ok", later, notices=[reminder()])
    assert len(await store.list_notices()) == 1
    assert query(path, "SELECT attempts, status FROM runs") == [(2, "ok")]


async def test_a_crash_between_announcing_and_marking_repeats_the_notice(store, path):
    [notice] = await add(store, reminder())
    process = child(
        path,
        f"""
        if await store.claim_notice({notice.id}, T0):
            print("announced aloud")
        step()
        await store.mark_announced({notice.id}, T0)
        """,
    )
    try:
        assert process.stdout.readline().strip() == "announced aloud"
        # While it is speaking, nobody else may.
        assert not await store.claim_notice(notice.id, T0)
    finally:
        stop(process)

    assert [n.id for n in await store.list_notices()] == [notice.id]
    later = T0 + 4 * MINUTE
    await store.beat(later)
    assert await store.claim_notice(notice.id, later)
    assert await store.mark_announced(notice.id, later)
    assert await store.list_notices() == []


async def test_a_claim_needs_a_recent_beat(store, path):
    later = T0 + 10 * MINUTE
    assert await store.claim_run("due_soon", T0, later) is None
    [notice] = await add(store, reminder())
    assert not await store.claim_notice(notice.id, later)
    await store.beat(later)
    assert await store.claim_run("due_soon", T0 + DAY, later)


async def test_a_clock_moved_back_does_not_hold_a_claim(store, path):
    other = await second_store(path, T0 + DAY)
    assert await other.claim_run("due_soon", T0, T0 + DAY)
    await store.beat(T0)
    assert await store.claim_run("due_soon", T0, T0)


async def test_release_frees_claims_at_once(store, path):
    other = await second_store(path)
    assert await other.claim_run("due_soon", T0, T0)
    assert await store.claim_run("due_soon", T0, T0) is None
    await other.release()
    assert await store.claim_run("due_soon", T0, T0)


# -- Missing, damaged, newer -----------------------------------------------


def _zero_a_page(path):
    """The header and version stay readable; only quick_check notices."""
    query(
        path,
        "WITH RECURSIVE n(i) AS (SELECT 1 UNION ALL SELECT i + 1 FROM n WHERE i < 2000) "
        "INSERT INTO instances SELECT 'filler-' || i, '2030-01-08T18:00:00+00:00' FROM n",
    )
    data = bytearray(path.read_bytes())
    middle = len(data) // 2 // 4096 * 4096
    data[middle : middle + 8192] = bytes(8192)
    path.write_bytes(data)
    assert query(path, "SELECT version FROM schema_version") == [(1,)]


def _truncate(path):
    path.write_bytes(path.read_bytes()[:6000])


def _run_sql(sql):
    return lambda path: query(path, sql)


DAMAGE = {
    "garbage": (lambda path: path.write_bytes(b"not a database" * 500), "damaged"),
    "truncated": (_truncate, "damaged"),
    "bad page": (_zero_a_page, "damaged"),
    "no jobs table": (_run_sql("DROP TABLE jobs"), "damaged"),
    "no notices table": (_run_sql("DROP TABLE notices"), "damaged"),
    "no unique rule": (_run_sql("DROP INDEX notices_once"), "damaged"),
    "missing column": (_run_sql("ALTER TABLE runs DROP COLUMN item_count"), "damaged"),
    "newer": (_run_sql("UPDATE schema_version SET version = 99"), "newer version"),
    "no version": (_run_sql("DROP TABLE schema_version"), "isn't a FRIDAY"),
    "two versions": (_run_sql("INSERT INTO schema_version VALUES (1)"), "isn't a FRIDAY"),
    "bad version": (_run_sql("UPDATE schema_version SET version = 'x'"), "isn't a FRIDAY"),
}


@pytest.mark.parametrize("case", DAMAGE)
async def test_an_unusable_file_is_reported_and_left_alone(store, path, capsys, case):
    damage, reason = DAMAGE[case]
    damage(path)
    before = path.read_bytes()

    assert await open_job_store(now=T0, path=path) is None

    out = capsys.readouterr().out
    assert out.count("\n") == 1
    assert out.startswith("[jobs] Can't use") and str(path) in out and reason in out
    assert path.read_bytes() == before


async def test_a_folder_in_its_place_is_reported(path, capsys):
    path.mkdir()
    assert await open_job_store(now=T0, path=path) is None
    assert "missing or damaged" in capsys.readouterr().out


async def test_an_unusable_data_dir_is_reported(monkeypatch, tmp_path, capsys):
    blocker = tmp_path / "file"
    blocker.write_text("x")
    monkeypatch.setattr(job_store, "get_data_dir", lambda: blocker)
    assert await open_job_store(now=T0) is None
    assert capsys.readouterr().out.startswith("[jobs] Can't use")


async def test_missing_or_empty_starts_fresh(tmp_path, capsys):
    odd = tmp_path / "a #b %20 é"
    odd.mkdir()
    for name in ("missing.db", "empty.db"):
        path = odd / name
        if name == "empty.db":
            path.touch()
        opened = await open_job_store(now=T0, path=path)
        await opened.register_job("due_soon")
        assert query(path, "SELECT version FROM schema_version") == [(1,)]
    assert capsys.readouterr().out == ""


async def test_deleted_while_running_is_not_recreated(store, path):
    path.unlink()
    with pytest.raises(JobStoreUnavailableError):
        await store.beat(T0)
    assert not path.exists()


async def test_damaged_while_running(store, path):
    path.write_bytes(b"not a database" * 500)
    with pytest.raises(JobStoreUnavailableError):
        await store.list_notices()


async def test_an_unreadable_stored_time_counts_as_damage(store, path):
    query(path, "UPDATE jobs SET next_run = 'soon'")
    with pytest.raises(JobStoreUnavailableError):
        await store.get_job("due_soon")


async def test_a_locked_database_is_only_busy(store, path, monkeypatch, capsys):
    monkeypatch.setattr(job_store, "_BUSY_TIMEOUT_S", 0.05)
    holder = sqlite3.connect(path, isolation_level=None)
    try:
        holder.execute("BEGIN IMMEDIATE")
        with pytest.raises(JobStoreBusyError):
            await store.beat(T0)
        assert await open_job_store(now=T0, path=path) is None
        assert "busy" in capsys.readouterr().out
    finally:
        holder.close()
    await store.beat(T0)


@pytest.mark.parametrize("lock", ["BEGIN IMMEDIATE", "BEGIN"])
async def test_a_short_lock_is_waited_out(store, path, monkeypatch, lock):
    """A writer holds up the start of a transaction, a reader its end."""
    monkeypatch.setattr(job_store, "_LOCK_STEP_S", 0.01)
    holder = sqlite3.connect(path, isolation_level=None)
    holder.execute(lock)
    holder.execute("SELECT * FROM jobs").fetchall()
    beat = asyncio.create_task(store.beat(T0 + DAY))
    await asyncio.sleep(0.1)  # several steps
    assert not beat.done()
    holder.close()
    await beat
    assert query(path, "SELECT beat_at FROM instances") == [((T0 + DAY).isoformat(),)]


def test_conversation_and_memory_work_with_a_damaged_job_store(tmp_path):
    """A real ``run()`` in text mode. #168 repeats this with the heartbeat on."""
    script = textwrap.dedent(
        f"""
        import asyncio, io, os, sys
        from datetime import UTC, datetime
        sys.path.insert(0, {str(REPO)!r})
        from tests.network_guard import install_in_child
        install_in_child()
        import agent.loop, agent.memory
        from agent.events import TextDelta, TurnEnd
        from agent.job_store import default_job_db_path, open_job_store

        async def no_classifier(*args, **kwargs):
            return None
        agent.memory.classify_turn_for_memory = no_classifier
        async def turn(messages, system, registry=None):
            yield TextDelta("still talking")
            yield TurnEnd("end_turn")
        agent.loop.stream_turn = turn
        os.environ["ANTHROPIC_API_KEY"] = "test-key"
        sys.stdin = io.StringIO("remember that the sky is blue\\n")
        sys.argv = ["agent", "--text"]

        default_job_db_path().write_bytes(b"not a database" * 500)
        async def main():
            assert await open_job_store(now=datetime.now(UTC)) is None
            return await agent.loop.run()
        code = asyncio.run(main())
        assert default_job_db_path().read_bytes() == b"not a database" * 500
        sys.exit(code)
        """
    )
    base = tmp_path / "home"
    base.mkdir()
    env = os.environ | {"APPDATA": str(base), "XDG_DATA_HOME": str(base), "HOME": str(base)}
    result = subprocess.run(
        [sys.executable, "-I", "-X", "utf8", "-c", script],
        capture_output=True,
        text=True,
        encoding="utf-8",
        timeout=60,
        env=env,
    )
    assert result.returncode == 0, result.stdout + result.stderr
    assert result.stdout.count("[jobs] Can't use") == 1
    assert "still talking" in result.stdout
    [memory_db] = base.rglob("memory.db")
    assert query(memory_db, "SELECT content FROM memories") == [("the sky is blue",)]


# -- Creating and migrating ------------------------------------------------


@pytest.mark.skipif(sys.platform == "win32", reason="POSIX mode bits")
async def test_the_file_is_private(path):
    old = os.umask(0)
    try:
        await open_job_store(now=T0, path=path)
    finally:
        os.umask(old)
    assert path.stat().st_mode & 0o777 == 0o600


async def test_a_failed_migration_changes_nothing(store, path, monkeypatch):
    before = query(path, "SELECT name, sql FROM sqlite_master ORDER BY name")
    broken = [
        *job_store._MIGRATIONS,
        (2, ["CREATE TABLE half_done (x)", "ALTER TABLE no_such_table ADD COLUMN y"]),
    ]
    with monkeypatch.context() as patch:
        patch.setattr(job_store, "_MIGRATIONS", broken)
        patch.setattr(job_store, "SCHEMA_VERSION", 2)
        assert await open_job_store(now=T0, path=path) is None
    assert query(path, "SELECT name, sql FROM sqlite_master ORDER BY name") == before
    assert query(path, "SELECT version FROM schema_version") == [(1,)]
    assert await open_job_store(now=T0, path=path)


async def test_an_upgrade_keeps_the_data(store, path, monkeypatch):
    await add(store, reminder())
    monkeypatch.setattr(
        job_store,
        "_MIGRATIONS",
        [*job_store._MIGRATIONS, (2, ["ALTER TABLE jobs ADD COLUMN extra TEXT"])],
    )
    monkeypatch.setattr(job_store, "SCHEMA_VERSION", 2)
    upgraded = await open_job_store(now=T0, path=path)
    assert len(await upgraded.list_notices()) == 1
    assert query(path, "SELECT version FROM schema_version") == [(2,)]


async def test_opening_twice_at_once(path):
    stores = await asyncio.gather(*(open_job_store(now=T0, path=path) for _ in range(4)))
    assert None not in stores
    assert query(path, "SELECT version FROM schema_version") == [(1,)]


# -- Runs ------------------------------------------------------------------


async def test_a_run_updates_its_job(store):
    run = await store.claim_run("due_soon", T0, T0)
    assert await store.finish_run(
        run, "failed", T0, next_run=T0 + DAY, item_count=0, error_class="TimeoutError"
    )
    job = await store.get_job("due_soon")
    assert (job.next_run, job.last_outcome, job.failures) == (T0 + DAY, "failed", 1)
    assert job.last_run == "2030-01-08T18:00:00+00:00"
    assert await store.claim_run("due_soon", T0, T0) is None, "a finished run ran again"

    run = await store.claim_run("due_soon", T0 + DAY, T0)
    await store.finish_run(run, "ok", T0)
    job = await store.get_job("due_soon")
    assert (job.failures, job.next_run) == (0, T0 + DAY)


async def test_a_retry_waits_for_its_time(store):
    run = await store.claim_run("due_soon", T0, T0)
    await store.finish_run(run, "retry", T0, retry_at=T0 + MINUTE)
    assert await store.claim_run("due_soon", T0, T0) is None
    assert await store.claim_run("due_soon", T0, T0 + MINUTE) == run


async def test_a_run_and_its_notices_are_stored_together(store, path):
    run = await store.claim_run("due_soon", T0, T0)
    bad = NewNotice("briefing")  # a briefing needs a day-only job
    with pytest.raises(sqlite3.IntegrityError):
        await store.finish_run(run, "ok", T0, notices=[reminder(), bad])
    assert query(path, "SELECT status FROM runs") == [("running",)]
    assert await store.list_notices() == []


async def test_missed_runs(store, path):
    assert await store.record_missed("due_soon", T0, T0, next_run=T0 + DAY)
    assert await store.claim_run("due_soon", T0, T0) is None
    assert not await store.record_missed("due_soon", T0, T0)
    job = await store.get_job("due_soon")
    assert (job.last_outcome, job.last_run, job.next_run) == ("missed", None, T0 + DAY)

    # A run in progress isn't missed; one waiting for a late retry is.
    run = await store.claim_run("due_soon", T0 + DAY, T0)
    assert not await store.record_missed("due_soon", T0 + DAY, T0)
    await store.finish_run(run, "retry", T0, retry_at=T0 + DAY)
    assert await store.record_missed("due_soon", T0 + DAY, T0)


async def test_a_missed_run_that_had_failed_can_leave_a_notice(store, path):
    source = {"failed_source": "canvas"}
    assert await store.record_missed("due_soon", T0, T0, **source) == "missed"
    for day in (1, 2):
        run = await store.claim_run("due_soon", T0 + day * DAY, T0)
        await store.finish_run(run, "retry", T0, error_class="Down")
    assert await store.record_missed("due_soon", T0 + DAY, T0) == "missed"
    assert await store.list_notices() == []
    assert await store.record_missed("due_soon", T0 + 2 * DAY, T0, **source) == "failed"
    # Closed already, so there is nothing more to say.
    assert await store.record_missed("due_soon", T0 + 2 * DAY, T0, **source) is None
    (notice,) = await store.list_notices()
    assert (notice.kind, notice.source, notice.code) == ("source_failed", "canvas", "Down")


async def test_jobs(store):
    await store.set_next_run("due_soon", T0)
    await store.register_job("due_soon")
    assert (await store.get_job("due_soon")).next_run == T0
    assert await store.get_job("nothing") is None
    with pytest.raises(ValueError, match="not registered"):
        await store.claim_run("nothing", T0, T0)


async def test_a_job_can_not_change_whether_it_is_day_only(store):
    """Its unfinished runs would then break the rules they were stored under."""
    run = await store.claim_run("due_soon", T0, T0)
    with pytest.raises(ValueError, match="day-only"):
        await store.register_job("due_soon", day_only=True)
    with pytest.raises(ValueError, match="day-only"):
        await store.register_job("briefing")
    assert await store.finish_run(run, "ok", T0)
    assert not (await store.get_job("due_soon")).day_only
    assert (await store.get_job("briefing")).day_only


# -- Notices ---------------------------------------------------------------


async def test_one_reminder_per_deadline(store):
    last_minute = datetime(2030, 1, 8, 23, 59, 59, tzinfo=PACIFIC)
    await add(store, reminder(due=date(2030, 1, 8)))
    await add(store, reminder(due=last_minute, title="Renamed"))
    [notice] = await store.list_notices()
    assert (notice.title, notice.due_date_only) == ("Essay", True)
    assert notice.due_at == datetime(2030, 1, 9, 7, 59, tzinfo=UTC)

    # Announced, dismissed or passed, it still counts.
    await store.dismiss_notice(notice.id, T0)
    assert await add(store, reminder(due=last_minute)) == []

    # A moved deadline and another assignment are both new.
    held = await add(store, reminder(due=last_minute + DAY), reminder("event-assignment-2"))
    assert len(held) == 2


async def test_a_passed_deadline_is_the_same_notice(store):
    [notice] = await add(store, reminder())
    assert await store.mark_passed_deadlines(DUE - MINUTE) == 0
    # Not while it is being announced.
    assert await store.claim_notice(notice.id, T0)
    await store.beat(DUE)
    assert await store.mark_passed_deadlines(DUE) == 0
    await store.release_notice(notice.id)
    assert await store.mark_passed_deadlines(DUE) == 1
    [passed] = await add(store, reminder())
    assert (passed.id, passed.kind, passed.status) == (notice.id, "deadline_passed", "held")


async def test_dismiss_restore_and_expire(store):
    first, second = await add(store, reminder("event-assignment-1"), reminder("event-assignment-2"))
    assert not await store.expire_notice(first.id, T0), "a held notice expired"
    assert await store.dismiss_notice(first.id, T0)
    assert not await store.dismiss_notice(first.id, T0)
    assert await store.restore_notice(first.id)
    assert [n.id for n in await store.list_notices()] == [first.id, second.id]

    assert not await store.mark_announced(second.id, T0), "marked without a claim"
    await store.claim_notice(second.id, T0)
    await store.mark_announced(second.id, T0)
    await store.dismiss_notice(second.id, T0)
    await store.restore_notice(second.id)
    [announced] = await store.list_notices(["announced"])
    assert (announced.id, announced.closed) == (second.id, None)
    assert await store.expire_notice(second.id, T0)
    assert not await store.restore_notice(second.id)


async def test_only_a_held_briefing_can_be_missed(store):
    [reminder_notice] = await add(store, reminder())
    assert not await store.mark_briefing_missed(reminder_notice.id, T0)
    briefing = (await add(store, NewNotice.briefing(), job="briefing"))[-1]
    assert await store.mark_briefing_missed(briefing.id, T0)
    assert [n.id for n in await store.list_notices(["missed"])] == [briefing.id]


async def test_one_notice_per_failing_source(store, path):
    failed = NewNotice.source_failed(source="canvas", code="unreachable")
    await add(store, failed)
    [notice] = await add(store, failed)
    assert (notice.source, notice.code, notice.recovered) == ("canvas", "unreachable", False)

    # Still failing a year on: it must not be announced again.
    await store.dismiss_notice(notice.id, T0)
    await store.cleanup(T0 + 365 * DAY)
    assert await add(store, failed) == []

    run = await store.claim_run("due_soon", T0 + DAY, T0)
    works = {"recovered_source": "canvas"}
    with pytest.raises(ValueError, match="worked"):
        await store.finish_run(run, "failed", T0, **works)
    # A result that is refused doesn't count as a success.
    with pytest.raises(sqlite3.IntegrityError):
        await store.finish_run(run, "ok", T0, notices=[NewNotice("briefing")], **works)
    assert await add(store, failed) == []
    assert await store.finish_run(run, "ok", T0, **works)
    assert len(await add(store, failed)) == 1


# -- What may be stored ----------------------------------------------------


@pytest.mark.parametrize(
    "value", ["", "two words", "api.example.com", "https://example.com/x", "x" * 65]
)
async def test_codes_can_not_carry_text_or_urls(store, value):
    run = await store.claim_run("due_soon", T0, T0)
    with pytest.raises(ValueError, match="identifier") as caught:
        await store.finish_run(run, "failed", T0, error_class=value)
    assert not value or value not in str(caught.value)
    with pytest.raises(ValueError, match="identifier"):
        NewNotice.source_failed(source="canvas", code=value)
    with pytest.raises(ValueError, match="identifier"):
        await store.register_job(value)


@pytest.mark.parametrize("source_id", ["", "https://example.com/feed.ics", "x" * 301])
def test_a_source_id_is_not_a_url(source_id):
    with pytest.raises(ValueError, match="source_id"):
        reminder(source_id)


def test_a_source_id_that_can_not_be_stored_is_refused():
    """Early, or it would undo the whole run. Replacing it could merge two."""
    with pytest.raises(ValueError, match="can't be stored"):
        reminder("event-assignment-\ud800")
    assert reminder("event-assignment-é").source_id == "event-assignment-é"


async def test_times_need_a_zone(store):
    with pytest.raises(ValueError, match="time zone"):
        await store.beat(datetime(2030, 1, 8))
    with pytest.raises(ValueError, match="time zone"):
        reminder(due=datetime(2030, 1, 8))


async def test_odd_titles_are_stored(store):
    notice = NewNotice.due_soon(title="\ud800é" + "x" * 500, course=None, source_id="a", due=DUE)
    [stored] = await add(store, notice)
    assert stored.title.startswith("?é") and len(stored.title) == 300


# -- Day-only jobs ---------------------------------------------------------

#: 7:43 AM Pacific. Nothing else in these tests happens at this time.
BRIEFING_AT = datetime(2030, 1, 8, 15, 43, 21, tzinfo=UTC)
CHECK_AT = datetime(2030, 1, 8, 13, 0, tzinfo=UTC)


async def test_a_briefing_leaves_only_its_date(path):
    """From the check to dismissal, no trace of when it went out."""
    store = await open_job_store(now=CHECK_AT, path=path)
    await store.register_job("briefing", day_only=True)
    run = await store.claim_run("briefing", CHECK_AT, CHECK_AT)
    await store.beat(BRIEFING_AT - 1 * MINUTE)

    def check_no_trace():
        for table in ("jobs", "runs", "notices", "instances"):
            for row in query(path, f"SELECT * FROM {table}"):
                assert not re.search(r"15:4[34]|07:4[34]", repr(row)), (table, row)
        assert b"15:43" not in path.read_bytes()

    failed = NewNotice.source_failed(source="canvas", code="unreachable")
    assert await store.finish_run(
        run,
        "ok",
        BRIEFING_AT,
        next_run=CHECK_AT + DAY,
        notices=[NewNotice.briefing(), failed],
    )
    check_no_trace()
    for notice in await store.list_notices():
        assert await store.claim_notice(notice.id, BRIEFING_AT)
        check_no_trace()
        assert await store.mark_announced(notice.id, BRIEFING_AT)
        assert await store.dismiss_notice(notice.id, BRIEFING_AT)
    check_no_trace()

    assert query(path, "SELECT run_key, finished FROM runs") == [("2030-01-08", "2030-01-08")]
    assert query(path, "SELECT DISTINCT created, announced, closed FROM notices") == [
        ("2030-01-08",) * 3
    ]
    assert (await store.get_job("briefing")).last_run == "2030-01-08"


async def test_a_briefing_date_is_pacific(store):
    evening = datetime(2030, 1, 8, 20, 0, tzinfo=PACIFIC)  # the 9th in UTC
    await store.beat(evening)
    run = await store.claim_run("briefing", evening, evening)
    await store.finish_run(run, "ok", evening)
    assert (await store.get_job("briefing")).last_run == "2030-01-08"


async def test_a_day_only_retry_time_is_refused(store):
    run = await store.claim_run("briefing", T0, T0)
    with pytest.raises(ValueError, match="retry_at"):
        await store.finish_run(run, "retry", T0, retry_at=T0)
    assert await store.finish_run(run, "retry", T0)
    assert await store.claim_run("briefing", T0, T0) == run


@pytest.mark.parametrize(
    ("table", "column"),
    [
        ("jobs", "last_run"),
        ("runs", "run_key"),
        ("runs", "retry_at"),
        ("runs", "finished"),
        ("notices", "created"),
        ("notices", "announced"),
        ("notices", "closed"),
    ],
)
async def test_the_database_refuses_a_time_in_a_day_only_row(store, path, table, column):
    await add(store, NewNotice.briefing(), job="briefing")
    status = ", status = 'dismissed'" if column == "closed" else ""
    sql = f"UPDATE {table} SET {column} = ?{status} WHERE day_only = 1"
    with pytest.raises(sqlite3.IntegrityError, match="CHECK"):
        query(path, sql, "2030-01-08T15:43:21+00:00")
    if column != "retry_at":
        query(path, sql, "2030-01-08")


async def test_the_database_refuses_a_briefing_with_times(store):
    with pytest.raises(sqlite3.IntegrityError, match="CHECK"):
        await add(store, NewNotice.briefing(), job="due_soon")


# -- Cleanup ---------------------------------------------------------------


@pytest.mark.parametrize("job", ["due_soon", "briefing"])
async def test_cleanup_keeps_held_notices_and_removes_closed_ones(store, path, job):
    notices = [reminder(f"event-assignment-{n}") for n in range(3)]
    held, closed, announced = await add(store, *notices, job=job)
    await store.claim_notice(announced.id, T0)
    await store.mark_announced(announced.id, T0)
    await store.dismiss_notice(closed.id, T0)

    await store.cleanup(T0 + 29 * DAY)
    assert query(path, "SELECT count(*) FROM notices") == [(3,)]
    assert query(path, "SELECT count(*) FROM runs") == [(1,)]
    await store.cleanup(T0 + 31 * DAY)
    assert query(path, "SELECT id FROM notices ORDER BY id") == [(held.id,), (announced.id,)]
    assert query(path, "SELECT count(*) FROM runs") == [(0,)]

    await store.cleanup(T0 + 365 * DAY)
    assert [n.id for n in await store.list_notices()] == [held.id]


async def test_a_missed_briefing_is_kept_30_days_from_being_missed(store):
    """Its days count from the return, not from the day it was for."""
    [notice] = await add(store, NewNotice.briefing(), job="briefing")
    back = T0 + 60 * DAY
    assert await store.mark_briefing_missed(notice.id, back)
    await store.cleanup(back + 29 * DAY)
    assert len(await store.list_notices(["missed"])) == 1
    await store.cleanup(back + 31 * DAY)
    assert await store.list_notices(["missed"]) == []


async def test_cleanup_keeps_unfinished_runs(store, path):
    await store.claim_run("due_soon", T0, T0)
    run = await store.claim_run("due_soon", T0 + DAY, T0)
    await store.finish_run(run, "retry", T0)
    await store.cleanup(T0 + 365 * DAY)
    assert query(path, "SELECT status FROM runs ORDER BY id") == [("running",), ("retry",)]
    assert query(path, "SELECT * FROM instances") == []


async def test_opening_cleans_up(store, path):
    [notice] = await add(store, reminder())
    await store.dismiss_notice(notice.id, T0)
    await second_store(path, T0 + 31 * DAY)
    assert query(path, "SELECT count(*) FROM notices") == [(0,)]
