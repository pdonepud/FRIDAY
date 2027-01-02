"""Tests for the typed commute reader (``agent/playbooks/commute.py``, #167).

``tests/test_commute.py`` covers the arithmetic through the tool's text. These
cover what jobs use: the record, the van day, the limits, and that nothing of
a route reaches the job store or the logs. January 2027: Tuesday is the 5th.
"""

from __future__ import annotations

import asyncio
import dataclasses
import logging
import sqlite3
from datetime import datetime, time, timedelta

import httpx
import pytest

from agent.job_store import NewNotice, open_job_store
from agent.playbooks import commute
from agent.playbooks.commute import CommuteReading, RouteFailure, Status, Van
from agent.tools import JobAccess, ToolInputError, ToolRefusedError
from tests.test_commute import (
    _PRIVATE,
    _SUNDAY,
    ARRIVES,
    CAMPUS,
    WORK,
    Geoapify,
    Stuck,
    bad_request,
    by,
    make_registry,
    pacific,
    reply,
)
from tests.test_places import Services, listed, spot

TODAY = {**CAMPUS, "today_only": True}
_LOCATIONS = (*_PRIVATE, "10.333333", "20.333333")
_VAN = Van(leaves=pacific(5, 8), arrives=pacific(5, 9), later=pacific(7, 8))


async def read(inp, transport=None, now=_SUNDAY, **env) -> CommuteReading:
    """Read as a job does."""
    registry = make_registry(transport or Geoapify(), now, **env)
    try:
        return await JobAccess(registry).read("commute_departure", inp)
    finally:
        await registry.aclose()


# --- the record ----------------------------------------------------------


async def test_reading_carries_everything_a_job_needs():
    reading = await read(CAMPUS, now=pacific(5, 6), FRIDAY_EBIKE_SPEED_FACTOR="1.6", **ARRIVES)
    assert (reading.status, reading.timing) == (Status.ON_TIME, "on_time")
    assert reading.leave_by == pacific(5, 7, 37)
    assert reading.arrival == pacific(5, 6, 13)
    assert reading.arrive_by == pacific(5, 8)
    assert (reading.uses_van, reading.van, reading.van_problem) == (True, _VAN, None)
    assert (reading.minutes, reading.buffer_min, reading.boarding_min) == (13, 5, 5)
    assert reading.miles == pytest.approx(5)
    assert (reading.origin, reading.destination, reading.mode) == ("home", "campus", "cycling")
    assert reading.retrieved_at == pacific(5, 6)
    assert (reading.complete, reading.gaps, reading.error) == (True, (), None)


@pytest.mark.parametrize(
    ("inp", "now", "status", "timing", "problem", "leave_by"),
    [
        (CAMPUS, pacific(5, 7, 30), "ON_TIME", "on_time", None, pacific(5, 7, 30)),
        (CAMPUS, pacific(5, 7, 30, second=1), "LEAVE_NOW", "leave_now", None, pacific(5, 7, 30)),
        (CAMPUS, pacific(5, 7, 40), "LEAVE_NOW", "leave_now", None, pacific(5, 7, 30)),
        (CAMPUS, pacific(5, 7, 40, second=1), "MISS_VAN", "too_late", None, pacific(5, 7, 30)),
        (
            {**WORK, "arrive_by": "09:00", "arrive_day": "today"},
            pacific(5, 8, 41),
            "TOO_LATE",
            "too_late",
            None,
            pacific(5, 8, 35),
        ),
        (WORK, _SUNDAY, "NO_ARRIVAL_TIME", None, None, None),
        (by("08:30"), _SUNDAY, "NO_VAN_IN_TIME", "on_time", "arrives_late", pacific(5, 7, 30)),
        (
            by("08:30"),
            pacific(5, 7, 35),
            "NO_VAN_IN_TIME",
            "leave_now",
            "arrives_late",
            pacific(5, 7, 30),
        ),
        (
            by("08:30"),
            pacific(5, 7, 50),
            "NO_VAN_IN_TIME",
            "too_late",
            "arrives_late",
            pacific(5, 7, 30),
        ),
        (by("10:00", "today"), pacific(5, 8), "NO_VAN_IN_TIME", None, "already_left", None),
    ],
)
async def test_every_status(inp, now, status, timing, problem, leave_by):
    """ "No van in time" combines with whether that van can still be caught."""
    reading = await read(inp, now=now, **ARRIVES)
    assert reading.status is Status[status]
    assert (reading.timing, reading.van_problem) == (timing, problem)
    assert reading.leave_by == leave_by
    assert bool(reading.van_problem_text) == (problem is not None)


async def test_time_before_the_van_does_not_use_it():
    reading = await read(by("07:30"), **ARRIVES)
    assert (reading.uses_van, reading.van, reading.boarding_min) == (False, None, 0)
    assert (reading.arrive_by, reading.santa_cruz_by) == (pacific(5, 7, 30), None)


@pytest.mark.parametrize(
    ("inp", "answer", "gap"),
    [
        (WORK, reply(moved=(3, 2400)), "work is 2400 m"),
        (WORK, reply(ferry=True), "uses a ferry"),
        (by("09:00"), reply(), "van arrival time not set"),
    ],
)
async def test_every_gap_makes_it_incomplete_and_keeps_the_rest(inp, answer, gap):
    reading = await read(inp, Geoapify(answer))
    assert not reading.complete
    assert gap in " ".join(reading.gaps)
    assert reading.minutes == 20
    assert reading.error is None


@pytest.mark.parametrize(
    ("inp", "expected"),
    [
        (WORK, ("ebike_estimate",)),
        ({**WORK, "mode": "driving"}, ("no_current_traffic",)),
        ({**CAMPUS, "mode": "driving"}, ("no_current_traffic", "van_not_live")),
    ],
)
async def test_assumptions(inp, expected):
    assert (await read(inp)).assumptions == expected


async def test_no_field_holds_a_location_or_an_address():
    for inp in (WORK, CAMPUS, by("08:30"), {"destination": "home", "origin": "work"}):
        reading = await read(inp, Geoapify(reply(moved=(900, 900))), **ARRIVES)
        everything = str(dataclasses.asdict(reading))
        assert not [value for value in _LOCATIONS if value in everything]


async def test_a_found_place_never_enters_the_reading(monkeypatch):
    """The tool keeps its address and coordinates to itself."""
    readings = []
    real = commute.CommuteRoutes.fetch

    async def _fetch(*args):
        readings.append(await real(*args))
        return readings[-1]

    monkeypatch.setattr(commute.CommuteRoutes, "fetch", _fetch)
    registry = make_registry(Services(spot("Target")))
    result = await registry.dispatch("commute_departure", {"destination": "Target"})
    await registry.aclose()
    assert "500 Oak Street" in result.content
    [reading] = readings
    assert reading.destination == "that place"
    everything = str(dataclasses.asdict(reading))
    assert not [x for x in ("Target", "Oak", "Springfield", "10.12") if x in everything]


async def test_repr_shows_no_route_result():
    """So a reading that is logged by accident gives nothing away."""
    short = await read(CAMPUS, Geoapify(reply(20, miles=5)), now=pacific(5, 6), **ARRIVES)
    long = await read(CAMPUS, Geoapify(reply(41, miles=9)), now=pacific(5, 6), **ARRIVES)
    assert short.leave_by != long.leave_by
    assert repr(short) == str(long) == "<CommuteReading on_time, complete=True>"
    assert "20" not in repr(commute.Route(1200.0, 20.0, (20.0, 20.0), False)).split(" at ")[0]


# --- the van day ---------------------------------------------------------


async def test_today_only_plans_for_todays_van():
    geoapify = Geoapify()
    reading = await read(TODAY, geoapify, now=pacific(5, 5), **ARRIVES)
    assert (reading.status, reading.leave_by) == (Status.ON_TIME, pacific(5, 7, 30))
    assert (reading.uses_van, reading.van) == (True, _VAN)
    assert len(geoapify.requests) == 1


@pytest.mark.parametrize(
    ("now", "van", "problem", "env"),
    [
        (_SUNDAY, None, None, ARRIVES),
        (pacific(5, 5), None, None, {"FRIDAY_CAMPUS_VAN": ""}),
        (pacific(16, 5, month=3), None, None, ARRIVES),  # after the last one
        (pacific(5, 8), _VAN, "already_left", ARRIVES),
    ],
    ids=["not_a_van_day", "no_schedule", "schedule_ended", "left"],
)
async def test_no_van_today_sends_nothing(now, van, problem, env):
    """And never plans for another day's van, which the tool would."""
    geoapify = Geoapify()
    reading = await read(TODAY, geoapify, now=now, **env)
    assert reading.status is Status.NO_VAN_TODAY
    assert (reading.van, reading.van_problem) == (van, problem)
    assert (reading.uses_van, reading.arrive_by, reading.leave_by) == (False, None, None)
    assert reading.error is None
    assert geoapify.requests == []


@pytest.mark.parametrize(
    ("env", "notes"),
    [
        ({"FRIDAY_CAMPUS_VAN": ""}, ("No van schedule set (FRIDAY_CAMPUS_VAN).",)),
        (ARRIVES, ()),
    ],
    ids=["no_schedule", "not_a_van_day"],
)
async def test_unset_schedule_has_a_note_and_is_still_complete(env, notes):
    """The van is optional, so a reading without one lacks nothing."""
    geoapify = Geoapify()
    reading = await read(TODAY, geoapify, now=_SUNDAY, **env)
    assert reading.notes == notes
    assert (reading.status, reading.complete) == (Status.NO_VAN_TODAY, True)
    assert geoapify.requests == []


async def test_today_is_the_pacific_day():
    late = pacific(4, 23)  # already Tuesday in UTC
    assert (await read(TODAY, now=late, **ARRIVES)).status is Status.NO_VAN_TODAY


async def test_without_today_only_the_next_van_counts():
    reading = await read(CAMPUS, **ARRIVES)
    assert (reading.status, reading.van) == (Status.ON_TIME, _VAN)


# --- failures ------------------------------------------------------------


@pytest.mark.parametrize(
    ("answer", "code", "needs_user"),
    [
        (httpx.ReadTimeout("LEAK"), "timed_out", False),
        (httpx.ConnectError("LEAK"), "no_connection", False),
        (httpx.Response(429), "rate_limited", False),
        (httpx.Response(401, text="LEAK"), "key_refused", True),
        (httpx.Response(403, text="LEAK"), "key_refused", True),
        (bad_request("No suitable edges near location"), "no_road", True),
        (bad_request("Locations are in unconnected regions"), "no_route", True),
        (httpx.Response(200, text="LEAK"), "unreadable_reply", False),
        (bad_request("LEAK"), "upstream_error", False),
        (httpx.Response(503, text="LEAK"), "upstream_error", False),
    ],
    ids=str,
)
async def test_a_failed_route_keeps_the_van(answer, code, needs_user):
    """ADR-0011: the briefing still comes before the van leaves."""
    reading = await read(TODAY, Geoapify(answer), now=pacific(5, 5), **ARRIVES)
    assert reading.error == RouteFailure(code, needs_user)
    assert (reading.status, reading.complete) == (Status.UNAVAILABLE, False)
    assert (reading.uses_van, reading.van, reading.arrive_by) == (True, _VAN, pacific(5, 8))
    assert (reading.leave_by, reading.arrival, reading.minutes, reading.timing) == (None,) * 4
    assert "LEAK" not in str(dataclasses.asdict(reading))
    NewNotice.source_failed(source="commute", code=code)  # the store accepts it


async def test_a_stuck_route_ends_before_the_tools_limit(monkeypatch):
    monkeypatch.setattr("agent.tools.commute._TOTAL_DEADLINE_S", 0.05)
    reading = await asyncio.wait_for(read(TODAY, Stuck(), now=pacific(5, 5), **ARRIVES), 5)
    assert (reading.error, reading.van) == (RouteFailure("timed_out"), _VAN)


async def test_a_crash_is_not_a_failed_route():
    """Only errors about the route end up in the reading."""
    with pytest.raises(RuntimeError):
        await read(WORK, Geoapify(RuntimeError()))


async def test_place_that_is_not_set():
    geoapify = Geoapify()
    reading = await read(TODAY, geoapify, now=pacific(5, 5), FRIDAY_CAMPUS_LOCATION="", **ARRIVES)
    assert reading.error == RouteFailure("place_not_set", needs_user=True)
    assert reading.van == _VAN
    assert geoapify.requests == []


# --- what a job may ask --------------------------------------------------


@pytest.mark.parametrize(
    ("inp", "message"),
    [
        ({"destination": "Zanzibar Bakery"}, "destination: must be one of: home, work, campus"),
        ({**WORK, "near": "home"}, "input: may only have: "),
        ({"destination": "work", "Zanzibar": 1}, "input: may only have: "),
        ({}, "destination: is required"),
        ({**WORK, "today_only": True}, "today_only: is only for campus"),
        ({**TODAY, "arrive_by": "00:00"}, "today_only: is only for campus"),
        ({**TODAY, "arrive_day": "today"}, "today_only: is only for campus"),
        ({**CAMPUS, "today_only": "yes"}, "today_only: must be true or false"),
    ],
)
async def test_other_input_is_refused_before_any_request(inp, message):
    services = Services(spot("Zanzibar Bakery"))
    with pytest.raises(ToolInputError) as caught:
        await read(inp, services)
    assert str(caught.value).startswith(message)
    assert "Zanzibar" not in str(caught.value)
    assert services.searches == services.routes == []


async def test_a_job_leaves_the_users_choices_alone():
    services = Services(spot("Target"), spot("Target", "9 Elm Street", north=0.02))
    registry = make_registry(services)
    asked = await registry.dispatch("commute_departure", {"destination": "Target"})
    first = listed(asked.content)[0].split('"')[1]
    job = JobAccess(registry)
    await job.read("commute_departure", WORK)
    with pytest.raises(ToolInputError):
        await job.read("commute_departure", {"destination": first})
    chosen = await registry.dispatch("commute_departure", {"destination": first})
    await registry.aclose()
    assert f'Place: "{first}"' in chosen.content
    assert len(services.searches) == 1


async def test_the_fourth_request_is_never_sent():
    """And a refusal isn't mistaken for a failed route."""
    geoapify = Geoapify()
    registry = make_registry(geoapify)
    job = JobAccess(registry)
    for _ in range(3):
        assert (await job.read("commute_departure", WORK)).error is None
    with pytest.raises(ToolRefusedError) as caught:
        await job.read("commute_departure", WORK)
    assert caught.value.code == "too_many_requests"
    assert len(geoapify.requests) == 3
    # A conversation using the same client has no such limit.
    for _ in range(4):
        assert not (await registry.dispatch("commute_departure", WORK)).is_error
    await registry.aclose()
    assert len(geoapify.requests) == 7


async def test_claude_is_not_offered_today_only():
    registry = make_registry(Geoapify())
    [spec] = registry.spec_for_claude()
    assert "today_only" not in str(spec)
    result = await registry.dispatch("commute_departure", TODAY)
    await registry.aclose()
    assert "Leave by Tue Jan 5" in result.content  # the next van, as before


def test_the_reader_cannot_reach_the_network_by_itself():
    """Its transport is always supplied, so the guard on the tool covers it."""
    assert not hasattr(commute, "AsyncHTTPTransport")
    with pytest.raises(TypeError, match="open_transport"):
        commute.CommuteRoutes(commute.Settings("", {}))


# --- the gate: nothing of a route is stored or logged --------------------

_CHECK = pacific(5, 5)


async def briefing_run(path, transport) -> CommuteReading:
    """Stand in for the briefing job (#173): read, then store the outcome."""
    registry = make_registry(transport, _CHECK, **ARRIVES)
    store = await open_job_store(now=_CHECK, path=path)
    await store.register_job("briefing", day_only=True)
    await store.beat(_CHECK)
    run_id = await store.claim_run("briefing", _CHECK, _CHECK)
    try:
        reading = await JobAccess(registry).read("commute_departure", TODAY)
    finally:
        await registry.aclose()
    logging.getLogger("agent.test").info("read %s", reading)
    failed = reading.error is not None
    assert await store.finish_run(
        run_id,
        "failed" if failed else "ok",
        _CHECK,
        next_run=_CHECK + timedelta(days=1),
        notices=[NewNotice.briefing()],
        item_count=0,
        error_class=reading.error.code if failed else None,
    )
    await store.release()
    return reading


def dump(path) -> list[str]:
    db = sqlite3.connect(path)
    try:
        return list(db.iterdump())
    finally:
        db.close()


def said(caplog) -> list[str]:
    """What FRIDAY and httpx logged. aiosqlite's own lines hold memory addresses."""
    return [r.getMessage() for r in caplog.records if r.name.startswith(("agent", "httpx"))]


async def test_stored_state_and_logs_are_the_same_for_any_route(tmp_path, caplog):
    """If they don't depend on the route, it can't be worked out from them."""
    caplog.set_level(logging.DEBUG)
    results = []
    for name, answer in (("a.db", reply(20, miles=5)), ("b.db", reply(41, miles=9))):
        caplog.clear()
        reading = await briefing_run(tmp_path / name, Geoapify(answer))
        results.append((reading.leave_by, dump(tmp_path / name), said(caplog)))
    (leave_a, stored_a, logged_a), (leave_b, stored_b, logged_b) = results
    assert (leave_a, leave_b) == (pacific(5, 7, 30), pacific(5, 7, 9))
    assert stored_a == stored_b
    assert any("INSERT INTO" in line and "briefing" in line for line in stored_a)
    assert logged_a == logged_b
    assert any("api.geoapify.com/[redacted]" in line for line in logged_a)


@pytest.mark.parametrize(
    "answer", [reply(20), httpx.ConnectError(str(_LOCATIONS)), httpx.Response(500)], ids=str
)
async def test_no_secret_location_or_leave_by_time_is_written(tmp_path, caplog, capsys, answer):
    caplog.set_level(logging.DEBUG)
    await briefing_run(tmp_path / "jobs.db", Geoapify(answer))
    files = b"".join(f.read_bytes() for f in tmp_path.iterdir()).decode("utf-8", "replace")
    output = capsys.readouterr()
    everything = "".join([files, caplog.text, output.out, output.err])
    # 7:30 AM Pacific is 15:30 UTC. The van's own time isn't there either.
    leave_by: datetime = pacific(5, 7, 30)
    times = ("7:30", "15:30", "8:00 AM", str(int(leave_by.timestamp())))
    assert not [value for value in (*_LOCATIONS, *times) if value in everything]


def test_schedule_van_on_matches_the_setting():
    schedule = commute.VanSchedule(
        frozenset({1, 3}), time(8), pacific(4, 0).date(), pacific(12, 0, month=3).date(), time(9)
    )
    assert schedule.van_on(pacific(5, 12).date()) == _VAN
    assert schedule.van_on(pacific(11, 12, month=3).date()).later is None
