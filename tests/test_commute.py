"""Tests for the commute tool (``agent/tools/commute.py``).

Every request goes to an ``httpx.MockTransport``. The token and the
locations are made up. January 2027: Tuesday is the 5th.
"""

from __future__ import annotations

import asyncio
import logging
from datetime import UTC, date, datetime
from zoneinfo import ZoneInfo

import httpx
import pytest

from agent.tools import ToolRegistry, commute
from agent.tools.commute import CommuteDeparture, commute_tools

TOKEN = "pk.FAKEsecret123"
ENV = {
    "MAPBOX_TOKEN": TOKEN,
    "FRIDAY_HOME_LOCATION": "10.111111, -20.111111",
    "FRIDAY_WORK_LOCATION": "10.222222,-20.222222",
    "FRIDAY_CAMPUS_LOCATION": "10.333333,-20.333333",
    "FRIDAY_CAMPUS_VAN": "Tue,Thu 08:00 2027-01-04..2027-03-12",
}
_PRIVATE = (TOKEN, "10.111111", "20.111111", "10.222222", "20.222222")
_VAN_LINE = "Assumption: van time is from your settings, not live."
_PACIFIC = ZoneInfo("America/Los_Angeles")


def pacific(day: int, hour: int, minute: int = 0, month: int = 1, second: int = 0) -> datetime:
    return datetime(2027, month, day, hour, minute, second, tzinfo=_PACIFIC).astimezone(UTC)


_SUNDAY = pacific(3, 12)


def reply(
    minutes: float = 20, typical: bool = False, snapped=(3, 4), miles: float = 5, **fields
) -> httpx.Response:
    """A Directions reply."""
    route = {"duration": minutes * 60, "distance": miles * 1609.344, "legs": [{"steps": []}]}
    if typical:
        route["duration_typical"] = route["legs"][0]["duration_typical"] = 60
    body = {"code": "Ok", "routes": [route], "waypoints": [{"distance": d} for d in snapped]}
    return httpx.Response(200, json=body | fields)


class Mapbox(httpx.MockTransport):
    """Sends ``replies`` in turn, repeating the last, and keeps the requests."""

    def __init__(self, *replies) -> None:
        self.requests: list[httpx.Request] = []
        self._replies = list(replies) or [reply()]
        super().__init__(self._answer)

    def _answer(self, request: httpx.Request) -> httpx.Response:
        self.requests.append(request)
        answer = self._replies.pop(0) if len(self._replies) > 1 else self._replies[0]
        if isinstance(answer, Exception):
            raise answer
        return answer


def make_registry(transport, now=_SUNDAY, **env) -> ToolRegistry:
    env = {**ENV, **env}
    [tool] = commute_tools(env)
    return ToolRegistry(
        [CommuteDeparture(tool._settings, transport=transport, now=lambda: now)], env
    )


async def ask(inp, transport=None, now=_SUNDAY, **env):
    """Go through ``dispatch``, as Claude does."""
    registry = make_registry(transport or Mapbox(), now, **env)
    try:
        return await registry.dispatch("commute_departure", inp)
    finally:
        await registry.aclose()


async def ask_ok(inp, transport=None, now=_SUNDAY, **env) -> str:
    result = await ask(inp, transport, now, **env)
    assert not result.is_error, result.content
    return result.content


CAMPUS = {"destination": "campus"}
WORK = {"destination": "work"}


# --- the campus van ------------------------------------------------------


async def test_van_on_a_later_day_renders_in_full():
    """Pins the whole result, so a wording change is a deliberate one."""
    assert await ask_ok(CAMPUS) == "\n".join(
        [
            "STATUS: ON TIME. Leave by Tue Jan 5, 7:30 AM PST.",
            "Today (Sun Jan 3) is not a van day.",
            "This is for the next van, Tue Jan 5, 8:00 AM PST.",
            "Van: Tue Jan 5, 8:00 AM PST van from Silicon Valley, van arrival time not set "
            "— from your settings, not live.",
            "Trip: home to the Silicon Valley van stop, 20 min, 5.0 mi, cycling. "
            "E-bike estimate, no traffic.",
            "Margin: 5 min cycling buffer + 5 min to board.",
            "Assumption: e-bike speed factor 1.",
            "Assumption: van time is from your settings, not live. "
            "Never say the van is confirmed to be running.",
            "Source: Mapbox. Retrieved Sun Jan 3, 12:00 PM PST. It goes out of date quickly.",
        ]
    )


@pytest.mark.parametrize(
    ("now", "status"),
    [
        (pacific(5, 7, 0), "ON TIME. Leave by Tue Jan 5, 7:30 AM PST."),
        (pacific(5, 7, 30), "ON TIME. Leave by Tue Jan 5, 7:30 AM PST."),
        (
            pacific(5, 7, 31),
            "LEAVE NOW. The safety margin is already being used. "
            "Leaving now arrives at the van stop about Tue Jan 5, 7:51 AM PST, 9 min before.",
        ),
        (
            pacific(5, 7, 40),
            "LEAVE NOW. The safety margin is already being used. "
            "Leaving now arrives at the van stop about Tue Jan 5, 8:00 AM PST, 0 min before.",
        ),
        (
            pacific(5, 7, 40, second=1),
            "YOU WILL MISS THE VAN. Leaving now arrives at the van stop "
            "about Tue Jan 5, 8:01 AM PST. "
            "The next van after it is Thu Jan 7, 8:00 AM PST.",
        ),
        (
            pacific(11, 7, 59, month=3),
            "YOU WILL MISS THE VAN. Leaving now arrives at the van stop "
            "about Thu Mar 11, 8:19 AM PST. "
            "There is no later van in the schedule.",
        ),
    ],
)
async def test_class_day_status(now, status):
    content = await ask_ok(CAMPUS, now=now)
    assert content.splitlines()[0] == f"STATUS: {status}"
    assert "is not a van day" not in content


@pytest.mark.parametrize(
    ("inp", "now", "arrives"),
    [
        ({**WORK, "arrive_by": "08:11"}, pacific(5, 8, 0, second=40), "about Tue Jan 5, 8:11"),
        (CAMPUS, pacific(5, 7, 49, second=40), "at the van stop about Tue Jan 5, 8:00"),
    ],
)
async def test_arrival_is_rounded_once(inp, now, arrives):
    """620 s from :40 is exactly on the minute, though it is "11 min"."""
    route = {"duration": 620, "distance": 1609.344}
    content = await ask_ok(inp, Mapbox(reply(routes=[route])), now=now)
    assert content.startswith(
        "STATUS: LEAVE NOW. The safety margin is already being used. "
        f"Leaving now arrives {arrives} AM PST, 0 min before."
    )
    assert "11 min, 1.0 mi" in content


async def test_arrival_uses_the_ebike_time():
    """1000 s at factor 1.6 is 625 s, so 12:00:35 becomes 12:11."""
    route = {"duration": 1000, "distance": 1609.344}
    now = pacific(3, 12, 0, second=35)
    content = await ask_ok(
        WORK, Mapbox(reply(routes=[route])), now=now, FRIDAY_EBIKE_SPEED_FACTOR="1.6"
    )
    assert "Leaving now arrives about Sun Jan 3, 12:11 PM PST." in content


@pytest.mark.parametrize("now", [pacific(5, 8, 0), pacific(5, 13)])
async def test_after_the_van_left_plans_for_the_next_one(now):
    content = await ask_ok(CAMPUS, now=now)
    assert "Leave by Thu Jan 7, 7:30 AM PST." in content
    assert "Today's 8:00 AM van has already left." in content
    assert "This is for the next van, Thu Jan 7, 8:00 AM PST." in content


@pytest.mark.parametrize(
    ("inp", "now", "env", "note"),
    [
        (CAMPUS, pacific(12, 9, month=3), {}, "has no later van. It ends Fri Mar 12."),
        (CAMPUS, _SUNDAY, {"FRIDAY_CAMPUS_VAN": ""}, "No van schedule set (FRIDAY_CAMPUS_VAN)."),
    ],
)
async def test_no_van_to_plan_for(inp, now, env, note):
    content = await ask_ok(inp, now=now, **env)
    assert content.startswith("STATUS: NO ARRIVAL TIME. Leaving now arrives at the van stop")
    assert note in content
    assert "Leave by" not in content


async def test_first_van_is_not_before_the_schedule_starts():
    content = await ask_ok(
        CAMPUS, now=pacific(3, 12), FRIDAY_CAMPUS_VAN="tue 08:00 2027-01-06..2027-02-01"
    )
    assert "Van: Tue Jan 12, 8:00 AM PST van" in content


# --- being in Santa Cruz by a time (#153) --------------------------------

ARRIVES = {"FRIDAY_CAMPUS_VAN": "Tue,Thu 08:00>09:00 2027-01-04..2027-03-12"}
_VAN_LEG = (
    "Van: Tue Jan 5, 8:00 AM PST van from Silicon Valley, "
    "arrives Santa Cruz about 9:00 AM — from your settings, not live."
)
_AT_STOP = "This is for arriving at the Silicon Valley van stop, not Santa Cruz."
_LATE = "STATUS: NO VAN IN TIME. The 8:00 AM van reaches Santa Cruz about 9:00 AM, after 8:30 AM."


def by(clock: str, day: str = "tuesday") -> dict[str, str]:
    return {**CAMPUS, "arrive_by": clock, "arrive_day": day}


async def test_nine_o_clock_class_on_a_van_day():
    """The case from #125's live check, which used to say 8:26."""
    content = await ask_ok(
        by("09:00"), Mapbox(reply(40)), FRIDAY_EBIKE_SPEED_FACTOR="1.4", **ARRIVES
    )
    assert content.splitlines()[:5] == [
        "STATUS: ON TIME. Leave by Tue Jan 5, 7:21 AM PST.",
        "Needed in Santa Cruz by: Tue Jan 5, 9:00 AM PST.",
        _VAN_LEG,
        "Trip: home to the Silicon Valley van stop, 29 min, 5.0 mi, cycling. "
        "E-bike estimate, no traffic.",
        "Margin: 5 min cycling buffer + 5 min to board.",
    ]


@pytest.mark.parametrize("clock", ["09:00", "09:01", "10:00"])
async def test_van_that_arrives_in_time(clock):
    content = await ask_ok(by(clock), **ARRIVES)
    assert content.startswith("STATUS: ON TIME. Leave by Tue Jan 5, 7:30 AM PST.")
    assert _VAN_LEG in content.splitlines()


@pytest.mark.parametrize(
    ("clock", "said"), [("08:00", "8:00"), ("08:30", "8:30"), ("08:59", "8:59")]
)
async def test_van_that_arrives_too_late(clock, said):
    content = await ask_ok(by(clock), **ARRIVES)
    assert content.splitlines()[:4] == [
        "STATUS: NO VAN IN TIME. The 8:00 AM van reaches Santa Cruz about 9:00 AM, "
        f"after {said} AM.",
        "IF THEY STILL WANT THIS VAN: leave by Tue Jan 5, 7:30 AM PST.",
        f"Needed in Santa Cruz by: Tue Jan 5, {said} AM PST.",
        _VAN_LEG,
    ]


@pytest.mark.parametrize(
    ("now", "advice"),
    [
        (
            pacific(5, 7, 35),
            "\nIF THEY STILL WANT THIS VAN: leave now. The safety margin is already being used. "
            "Leaving now arrives at the van stop about Tue Jan 5, 7:55 AM PST, 5 min before.",
        ),
        (
            pacific(5, 7, 50),
            " You will miss that van too. Leaving now arrives at the van stop about "
            "Tue Jan 5, 8:10 AM PST. The next van after it is Thu Jan 7, 8:00 AM PST.",
        ),
    ],
)
async def test_too_late_a_van_when_it_is_time_to_go(now, advice):
    content = await ask_ok(by("08:30"), now=now, **ARRIVES)
    assert content.startswith(f"{_LATE}{advice}\n")


@pytest.mark.parametrize("env", [{}, ARRIVES])
@pytest.mark.parametrize(("clock", "leave"), [("07:30", "7:05"), ("07:59", "7:34")])
async def test_time_before_the_van_leaves_means_the_stop(env, clock, leave):
    content = await ask_ok(by(clock), **env)
    said = clock.lstrip("0")
    assert content.splitlines()[:4] == [
        f"STATUS: ON TIME. Leave by Tue Jan 5, {leave} AM PST.",
        f"{said} AM is before the 8:00 AM van leaves.",
        _AT_STOP,
        f"Arrive at the van stop by: Tue Jan 5, {said} AM PST.",
    ]
    assert "to board" not in content


@pytest.mark.parametrize(("clock", "said"), [("08:00", "8:00"), ("10:00", "10:00")])
async def test_unknown_van_arrival_plans_for_the_van_and_says_so(clock, said):
    content = await ask_ok(by(clock))
    assert content.splitlines()[:3] == [
        "INCOMPLETE: van arrival time not set, so whether it reaches Santa Cruz "
        f"by {said} AM is unknown. Say so.",
        "STATUS: ON TIME. Leave by Tue Jan 5, 7:30 AM PST.",
        f"Needed in Santa Cruz by: Tue Jan 5, {said} AM PST.",
    ]


@pytest.mark.parametrize("env", [{}, ARRIVES])
@pytest.mark.parametrize(
    ("now", "later"),
    [
        (pacific(5, 8, 0), "The next van is Thu Jan 7, 8:00 AM PST."),
        (pacific(11, 8, 20, month=3), "The van schedule has no later van. It ends Fri Mar 12."),
    ],
)
async def test_van_that_already_left_is_not_swapped_for_another_day(env, now, later):
    content = await ask_ok(by("10:00", "today"), now=now, **env)
    day = "Tue Jan 5" if now.month == 1 else "Thu Mar 11"
    assert content.splitlines()[:2] == [
        f"STATUS: NO VAN IN TIME. The 8:00 AM van on {day} has already left. {later}",
        f"Needed in Santa Cruz by: {day}, 10:00 AM PST.",
    ]
    assert "eave by" not in content
    assert "STILL WANT" not in content


async def test_day_without_a_van_means_the_stop():
    content = await ask_ok(by("09:00", "wednesday"), **ARRIVES)
    assert content.splitlines()[:5] == [
        "STATUS: ON TIME. Leave by Wed Jan 6, 8:35 AM PST.",
        "Wed Jan 6 is not a van day.",
        "The next van is Thu Jan 7, 8:00 AM PST.",
        _AT_STOP,
        "Arrive at the van stop by: Wed Jan 6, 9:00 AM PST.",
    ]


async def test_no_schedule_means_the_stop():
    content = await ask_ok(by("09:00"), FRIDAY_CAMPUS_VAN="")
    assert content.splitlines()[:4] == [
        "STATUS: ON TIME. Leave by Tue Jan 5, 8:35 AM PST.",
        "No van schedule set (FRIDAY_CAMPUS_VAN).",
        _AT_STOP,
        "Arrive at the van stop by: Tue Jan 5, 9:00 AM PST.",
    ]


async def test_next_van_says_when_it_reaches_santa_cruz():
    content = await ask_ok(CAMPUS, **ARRIVES)
    assert content.startswith("STATUS: ON TIME. Leave by Tue Jan 5, 7:30 AM PST.")
    assert _VAN_LEG in content.splitlines()
    assert "Needed in Santa Cruz" not in content


def test_description_says_campus_is_santa_cruz():
    spec = CommuteDeparture.spec
    assert "campus is the trip to UCSC Santa Cruz" in spec.description
    assert "pass arrive_by 09:00 unchanged" in spec.description
    assert "Santa Cruz" in spec.input_schema["properties"]["arrive_by"]["description"]


def test_description_asks_for_both_halves_of_no_van_in_time():
    assert (
        "When STATUS is NO VAN IN TIME, tell the user both that no van arrives in time and, "
        "if the result gives one, the leave-by time for the van anyway."
    ) in CommuteDeparture.spec.description


@pytest.mark.parametrize(
    ("inp", "now", "env"),
    [
        ({}, pacific(5, 7), {}),
        ({}, pacific(5, 7, 35), {}),
        ({}, pacific(5, 7, 55), {}),
        ({}, pacific(5, 9), {}),
        ({}, _SUNDAY, {}),
        ({}, pacific(12, 9, month=3), {}),
        ({}, _SUNDAY, {"FRIDAY_CAMPUS_VAN": ""}),
        ({"arrive_by": "10:00"}, _SUNDAY, {}),
        ({"arrive_day": "thursday"}, _SUNDAY, {}),
        ({"mode": "driving"}, _SUNDAY, {}),
        ({"origin": "work"}, _SUNDAY, {}),
    ],
)
async def test_every_campus_answer_says_the_van_is_not_live(inp, now, env):
    assert _VAN_LINE in await ask_ok(CAMPUS | inp, now=now, **env)


async def test_other_answers_do_not_mention_the_van():
    assert "van" not in await ask_ok(WORK)


# --- naming a day --------------------------------------------------------


@pytest.mark.parametrize(
    ("now", "resolved", "note"),
    [
        (pacific(5, 9), "Tue Jan 5", "Tuesday was taken as today, Tue Jan 5."),
        (
            pacific(5, 17),
            "Tue Jan 12",
            "Tuesday was taken as next week, Tue Jan 12, because 5:00 PM today has passed.",
        ),
    ],
)
async def test_weekday_that_is_today(now, resolved, note):
    content = await ask_ok({**WORK, "arrive_by": "17:00", "arrive_day": "tuesday"}, now=now)
    assert f"Arrive by: {resolved}, 5:00 PM PST." in content
    assert f"Leave by {resolved}, 4:35 PM PST." in content
    assert note in content.splitlines()


@pytest.mark.parametrize(
    ("now", "resolved", "note"),
    [
        (pacific(5, 7), "Tue Jan 5", "Tuesday was taken as today, Tue Jan 5."),
        (
            pacific(5, 8),
            "Tue Jan 12",
            "Tuesday was taken as next week, Tue Jan 12, because 8:00 AM today has passed.",
        ),
    ],
)
async def test_weekday_that_is_today_for_the_van(now, resolved, note):
    content = await ask_ok({**CAMPUS, "arrive_day": "tuesday"}, now=now)
    assert f"Van: {resolved}, 8:00 AM PST van" in content
    assert note in content.splitlines()


async def test_naming_today_on_a_day_without_a_van_does_not_skip_tomorrow():
    content = await ask_ok({**CAMPUS, "arrive_day": "monday"}, now=pacific(4, 21))
    assert "Monday was taken as today, Mon Jan 4." in content
    assert "Van: Tue Jan 5, 8:00 AM PST van" in content


async def test_named_day_without_a_van():
    content = await ask_ok({**CAMPUS, "arrive_day": "wednesday"})
    assert "Wed Jan 6 is not a van day." in content
    assert "This is for the next van, Thu Jan 7, 8:00 AM PST." in content


@pytest.mark.parametrize(
    ("day", "resolved"),
    [("today", "Sun Jan 3"), ("tomorrow", "Mon Jan 4"), (" Saturday ", "Sat Jan 9")],
)
async def test_other_days(day, resolved):
    content = await ask_ok({**WORK, "arrive_by": "17:00", "arrive_day": day})
    assert f"Arrive by: {resolved}, 5:00 PM PST." in content
    assert "was taken as" not in content


async def test_time_without_a_day_is_the_next_one():
    content = await ask_ok({**WORK, "arrive_by": "17:00"})
    assert "Arrive by: Sun Jan 3, 5:00 PM PST." in content
    assert "has passed" not in content

    content = await ask_ok({**WORK, "arrive_by": "9:30"})
    assert "Arrive by: Mon Jan 4, 9:30 AM PST." in content
    assert "9:30 AM today has passed, so this is for tomorrow, Mon Jan 4." in content


async def test_time_that_passed_today_is_too_late():
    content = await ask_ok({**WORK, "arrive_by": "09:00", "arrive_day": "today"})
    assert content.startswith(
        "STATUS: TOO LATE. Leaving now arrives about Sun Jan 3, 12:20 PM PST."
    )


async def test_today_is_the_pacific_day():
    late = datetime(2027, 1, 6, 5, 0, tzinfo=UTC)  # still Tuesday evening here
    content = await ask_ok({**WORK, "arrive_by": "23:00", "arrive_day": "today"}, now=late)
    assert "Arrive by: Tue Jan 5, 11:00 PM PST." in content


async def test_clock_change_between_leaving_and_arriving():
    """2 AM becomes 3 AM on March 14, so 3:10 is 10 minutes after 1:59."""
    content = await ask_ok(
        {**WORK, "arrive_by": "03:10", "arrive_day": "sunday"}, now=pacific(13, 12, month=3)
    )
    assert "Leave by Sun Mar 14, 1:45 AM PST." in content
    assert "Arrive by: Sun Mar 14, 3:10 AM PDT." in content


async def test_time_skipped_by_the_clock_change_is_refused():
    result = await ask(
        {**WORK, "arrive_by": "02:30", "arrive_day": "sunday"}, now=pacific(13, 12, month=3)
    )
    assert result.is_error
    assert result.content == (
        "Bad input: arrive_by doesn't exist that day, because the clocks change"
    )


# --- places --------------------------------------------------------------


async def test_work_without_a_time_asks_for_one():
    content = await ask_ok(WORK)
    assert content.startswith(
        "STATUS: NO ARRIVAL TIME. Leaving now arrives about Sun Jan 3, 12:20 PM PST. Ask "
    )
    assert "Margin" not in content


@pytest.mark.parametrize("day", ["tomorrow", "friday"])
async def test_day_without_a_time_says_it_was_not_used(day):
    content = await ask_ok({**WORK, "arrive_day": day})
    assert content.startswith("STATUS: NO ARRIVAL TIME.")
    assert f"{day.capitalize()} wasn't used: a day needs an arrival time too." in content


async def test_no_day_and_no_time_has_no_note():
    assert "wasn't used" not in await ask_ok(WORK)


async def test_request_sends_longitude_first():
    mapbox = Mapbox()
    await ask_ok({"destination": "home", "origin": "work"}, mapbox)
    [request] = mapbox.requests
    assert request.url.path == (
        "/directions/v5/mapbox/cycling/-20.222222,10.222222;-20.111111,10.111111"
    )
    assert dict(request.url.params) == {"overview": "false", "access_token": TOKEN}


@pytest.mark.parametrize(
    ("inp", "message"),
    [
        ({}, "destination is required: home, work, campus"),
        ({"destination": "airport"}, "destination must be one of: home, work, campus"),
        ({"destination": 3}, "destination must be one of: home, work, campus"),
        (
            {"destination": "home"},
            "origin is required to go home. Ask the user where they are starting from",
        ),
        ({"destination": "work", "origin": "work"}, "origin must differ from destination"),
        ({**WORK, "arrive_by": "5 PM"}, "arrive_by must be a 24-hour time such as 17:00"),
        ({**WORK, "arrive_by": "24:00"}, "arrive_by must be a 24-hour time such as 17:00"),
        ({**WORK, "arrive_by": 17}, "arrive_by must be a 24-hour time such as 17:00"),
        ({**WORK, "mode": "walking"}, "mode must be one of: cycling, driving"),
    ],
)
async def test_bad_input_sends_nothing(inp, message):
    mapbox = Mapbox()
    result = await ask(inp, mapbox)
    assert result.is_error
    assert result.content == f"Bad input: {message}"
    assert mapbox.requests == []


async def test_bad_day_lists_the_choices():
    result = await ask({**WORK, "arrive_day": "someday"})
    assert result.content.startswith("Bad input: arrive_day must be one of: today, tomorrow, mon")


async def test_place_that_is_not_set():
    mapbox = Mapbox()
    result = await ask(WORK, mapbox, FRIDAY_WORK_LOCATION="")
    assert result.is_error
    assert result.content == (
        "The work location isn't set. The user needs to add FRIDAY_WORK_LOCATION to .env, "
        "then restart."
    )
    assert mapbox.requests == []


async def test_place_far_from_a_road_is_reported_first():
    content = await ask_ok(WORK, Mapbox(reply(snapped=(500, 2400))))
    assert content.startswith(
        "INCOMPLETE: work is 2400 m from the nearest road, so its location may be wrong. Say so."
    )
    assert "home is" not in content


# --- modes ---------------------------------------------------------------

BY_FIVE = {**WORK, "arrive_by": "17:00"}


@pytest.mark.parametrize(
    ("factor", "minutes", "leave"), [("1.6", 13, "4:42"), ("0.5", 40, "4:15"), ("", 20, "4:35")]
)
async def test_ebike_factor_divides_the_time_and_rounds_up(factor, minutes, leave):
    content = await ask_ok(BY_FIVE, FRIDAY_EBIKE_SPEED_FACTOR=factor)
    assert f"{minutes} min, 5.0 mi, cycling. E-bike estimate, no traffic." in content
    assert f"Leave by Sun Jan 3, {leave} PM PST." in content
    assert f"Assumption: e-bike speed factor {factor or 1}." in content


async def test_driving_asks_again_for_the_departure_time():
    mapbox = Mapbox(reply(30, typical=True), reply(45.5, typical=True, miles=8))
    content = await ask_ok({**BY_FIVE, "mode": "driving"}, mapbox, FRIDAY_EBIKE_SPEED_FACTOR="2")
    first, second = mapbox.requests
    assert "/mapbox/driving-traffic/" in first.url.path
    assert "depart_at" not in first.url.params
    # 5:00 PM less 30 min and the 10 min buffer, in UTC.
    assert second.url.params["depart_at"] == "2027-01-04T00:20:00Z"
    assert "Leave by Sun Jan 3, 4:04 PM PST." in content
    # Minutes and miles are both from the second route.
    assert (
        "46 min, 8.0 mi, driving. "
        "Traffic estimate for leaving at 4:20 PM; live coverage is not confirmed. "
        "Traffic at the earlier leave-by time wasn't checked. Say so."
    ) in content
    assert "Margin: 10 min driving buffer." in content
    assert "e-bike" not in content.lower()
    assert len(mapbox.requests) == 2


@pytest.mark.parametrize("later", [10, 30])
async def test_checked_departure_is_kept_when_it_is_fast_enough(later):
    """Leaving later than 4:20 might work too, but nobody checked."""
    mapbox = Mapbox(reply(30, typical=True), reply(later, typical=True))
    content = await ask_ok({**BY_FIVE, "mode": "driving"}, mapbox)
    assert content.startswith("STATUS: ON TIME. Leave by Sun Jan 3, 4:20 PM PST.")
    assert f"{later} min, 5.0 mi, driving. Traffic estimate for leaving at 4:20 PM;" in content
    assert "wasn't checked" not in content
    assert len(mapbox.requests) == 2


async def test_leaving_now_uses_the_travel_time_now():
    """30 min now but 70 later: the van can still be caught by leaving now."""
    mapbox = Mapbox(reply(30, typical=True), reply(70, typical=True, miles=8))
    content = await ask_ok({**CAMPUS, "mode": "driving"}, mapbox, now=pacific(5, 7, 5))
    assert content.startswith(
        "STATUS: LEAVE NOW. Traffic is estimated to be too slow later. "
        "Leaving now arrives at the van stop about Tue Jan 5, 7:35 AM PST, 25 min before."
    )
    assert "30 min, 5.0 mi, driving. Traffic estimate for leaving now; live" in content
    assert "wasn't checked" not in content


@pytest.mark.parametrize("inp", [WORK, BY_FIVE])
@pytest.mark.parametrize("typical", [True, False])
async def test_driving_never_claims_live_traffic(inp, typical):
    """``duration_typical`` is about typical conditions, so it proves nothing."""
    content = await ask_ok({**inp, "mode": "driving"}, Mapbox(reply(30, typical=typical)))
    assert "; live coverage is not confirmed." in content
    assert content.lower().count("live") == 1


def test_description_forbids_the_live_traffic_claim():
    assert "never say they include live traffic" in CommuteDeparture.spec.description


async def test_driving_with_no_time_asks_once_about_now():
    mapbox = Mapbox(reply(30, typical=True))
    content = await ask_ok({**WORK, "mode": "driving"}, mapbox)
    assert "30 min, 5.0 mi, driving. Traffic estimate for leaving now; live" in content
    assert len(mapbox.requests) == 1


async def test_driving_when_it_is_time_to_go_never_asks_about_the_past():
    mapbox = Mapbox(reply(30, typical=True))
    content = await ask_ok({**BY_FIVE, "mode": "driving"}, mapbox, now=pacific(3, 16, 25))
    assert content.startswith("STATUS: LEAVE NOW.")
    assert "estimate for leaving now" in content
    assert len(mapbox.requests) == 1


@pytest.mark.parametrize(
    ("first", "second", "warning"),
    [
        ((0, 0), (0, 2400), "work is 2400 m"),
        ((0, 2400), (0, 0), "work is 2400 m"),
        ((0, 800), (0, 2400), "work is 2400 m"),
        ((900, 0), (), "home is 900 m"),
    ],
)
async def test_either_route_can_show_a_wrong_location(first, second, warning):
    mapbox = Mapbox(reply(30, snapped=first), reply(30, snapped=second))
    content = await ask_ok({**BY_FIVE, "mode": "driving"}, mapbox)
    assert content.startswith(f"INCOMPLETE: {warning} from the nearest road, so its location")
    assert content.count("from the nearest road") == 1


_HUGE = [10**400, 1e308]


@pytest.mark.parametrize(
    "failure",
    [
        httpx.Response(422),
        httpx.Response(429),
        httpx.ReadTimeout("x"),
        httpx.Response(200, text="<html>"),
        *(reply(routes=[{"duration": huge, "distance": 1}]) for huge in _HUGE),
        *(reply(routes=[{"duration": 1, "distance": huge}]) for huge in _HUGE),
        *(reply(snapped=(0, huge)) for huge in _HUGE),
    ],
)
async def test_failed_second_request_keeps_the_first_answer(failure):
    mapbox = Mapbox(reply(30, typical=True), failure)
    content = await ask_ok({**BY_FIVE, "mode": "driving"}, mapbox)
    assert content.startswith("INCOMPLETE: traffic at departure time is unknown")
    assert "Leave by Sun Jan 3, 4:20 PM PST." in content
    assert "30 min, 5.0 mi, driving. Traffic estimate for leaving now; live" in content


async def test_mode_for_one_request_beats_the_setting():
    assert ", driving. " in await ask_ok(WORK, FRIDAY_COMMUTE_MODE=" Driving ")
    assert ", cycling. " in await ask_ok({**WORK, "mode": "cycling"}, FRIDAY_COMMUTE_MODE="driving")
    assert ", cycling. " in await ask_ok(WORK)


# --- failures ------------------------------------------------------------

_REFUSED = (
    "it refused the token. The user needs to check MAPBOX_TOKEN in .env: a public token "
    "with no URL restrictions. Then restart"
)


@pytest.mark.parametrize(
    ("answer", "content"),
    [
        (httpx.Response(401, json={"message": "LEAK"}), f"Mapbox returned 401: {_REFUSED}"),
        (httpx.Response(403, json={"message": "LEAK"}), f"Mapbox returned 403: {_REFUSED}"),
        (httpx.Response(404), "Mapbox returned 404: it didn't serve the route"),
        (
            httpx.Response(422, json={"message": "LEAK"}),
            "Mapbox returned 422: it didn't serve the route",
        ),
        (httpx.Response(429), "Mapbox rate-limited"),
        (httpx.Response(503, text="LEAK"), "Mapbox returned 503: it didn't serve the route"),
        (
            httpx.Response(302, headers={"location": "https://evil.example/"}),
            "Mapbox returned 302: it didn't serve the route",
        ),
        (httpx.ReadTimeout("LEAK"), "Mapbox took too long to answer."),
        (httpx.ConnectError("LEAK"), "Couldn't reach Mapbox"),
        (
            reply(code="NoRoute", routes=[]),
            "Mapbox found no route between those places for this mode.",
        ),
        (
            reply(code="NoSegment", routes=[]),
            "Mapbox found no road near one of the places. Its location in .env may be wrong.",
        ),
    ],
    ids=str,
)
async def test_failures_are_errors_with_fixed_text(answer, content):
    mapbox = Mapbox(answer)
    result = await ask(WORK, mapbox)
    assert result.is_error
    assert result.content == content
    assert len(mapbox.requests) == 1


@pytest.mark.parametrize(
    "answer",
    [
        httpx.Response(200, text="<html>"),
        httpx.Response(200, json=[]),
        httpx.Response(200, json={}),
        reply(routes=[]),
        reply(routes=[{"duration": "9", "distance": 1}]),
        reply(routes=[{"duration": True, "distance": 1}]),
        reply(routes=[{"duration": -1, "distance": 1}]),
        *(reply(routes=[{"duration": huge, "distance": 1}]) for huge in _HUGE),
        *(reply(routes=[{"duration": 1, "distance": huge}]) for huge in _HUGE),
        *(reply(snapped=(0, huge)) for huge in _HUGE),
        reply(minutes=24 * 60 + 1),
        reply(snapped=("near", 0)),
        reply(code="Odd"),
        httpx.Response(200, text='{"code":"Ok","routes":[{"duration":NaN,"distance":1}]}'),
    ],
)
async def test_unreadable_reply(answer):
    result = await ask(WORK, Mapbox(answer))
    assert result.is_error
    assert result.content == "Mapbox sent a reply that couldn't be read."


class Stuck(httpx.AsyncBaseTransport):
    """Never answers the first request; answers the others."""

    def __init__(self) -> None:
        self.waiting = asyncio.Event()
        self.closed = False

    async def handle_async_request(self, request):
        if not self.waiting.is_set():
            self.waiting.set()
            await asyncio.Event().wait()
        return reply()

    async def aclose(self) -> None:
        self.closed = True


async def test_total_deadline_ends_a_stuck_request(monkeypatch):
    monkeypatch.setattr(commute, "_TOTAL_DEADLINE_S", 0.05)
    result = await asyncio.wait_for(ask(WORK, Stuck()), 5)
    assert result.content == "Mapbox took too long to answer."


def test_deadlines_are_nested():
    assert commute._STEP_TIMEOUT_S < commute._TOTAL_DEADLINE_S < CommuteDeparture.spec.timeout_s


# --- the token and the locations stay private ----------------------------


@pytest.mark.parametrize(
    "outcome",
    [
        200,
        401,
        500,
        httpx.ConnectError(f"https://api.mapbox.com/{TOKEN}"),
        httpx.ReadTimeout(TOKEN),
    ],
    ids=str,
)
async def test_private_values_never_reach_logs_output_or_result(caplog, capsys, outcome):
    caplog.set_level(logging.DEBUG)
    answer = outcome
    if isinstance(outcome, int):
        answer = reply() if outcome == 200 else httpx.Response(outcome, text=TOKEN)
    mapbox = Mapbox(answer)
    result = await ask(WORK, mapbox)
    assert TOKEN in str(mapbox.requests[0].url)  # the real URL is still requested
    captured = capsys.readouterr()
    everything = "".join([caplog.text, captured.out, captured.err, result.content])
    assert not [value for value in _PRIVATE if value in everything]
    if isinstance(outcome, int):
        # httpx did log the request, so the filter had something to hide.
        [line] = [r.getMessage() for r in caplog.records if r.name == "httpx"]
        assert "https://api.mapbox.com/[redacted]" in line
        assert str(outcome) in line


@pytest.mark.parametrize(
    "url",
    [
        "https://API.MAPBOX.COM/directions/v5/1.5,2.5?ACCESS_TOKEN=pk.x",
        "https://api.mapbox.com:443/v5/1.5,2.5?Access_Token=pk.x",
        "https://api.mapbox.com/v5/1.5%2C2.5?access%5Ftoken=pk.x",
        "https://api.mapbox.com?access_token=pk.x",
    ],
)
async def test_every_spelling_of_the_url_is_redacted(caplog, url):
    caplog.set_level(logging.INFO)
    await CommuteDeparture(commute.Settings(TOKEN, {})).aclose()
    logging.getLogger("httpx").info("HTTP Request: %s %s", "GET", url)
    assert "pk.x" not in caplog.text
    assert "2.5" not in caplog.text
    assert "HTTP Request: GET https://api.mapbox.com/[redacted]" in caplog.text


def test_other_log_lines_are_left_alone(caplog):
    caplog.set_level(logging.INFO)
    CommuteDeparture(commute.Settings(TOKEN, {}))
    logging.getLogger("httpx").info("HTTP Request: GET %s", "https://example.com/a?b=c")
    assert "https://example.com/a?b=c" in caplog.text


def test_settings_repr_is_safe():
    [tool] = commute_tools(ENV)
    assert not [value for value in _PRIVATE if value in repr(tool._settings)]


# --- cancel and close ----------------------------------------------------


async def test_cancel_mid_request_leaves_the_client_usable():
    stuck = Stuck()
    registry = make_registry(stuck)
    before = asyncio.all_tasks()
    call = asyncio.create_task(registry.dispatch("commute_departure", WORK))
    await asyncio.wait_for(stuck.waiting.wait(), 5)
    call.cancel()
    done, _ = await asyncio.wait({call}, timeout=5)
    assert done
    assert call.cancelled()
    assert asyncio.all_tasks() == before
    assert not stuck.closed

    result = await registry.dispatch("commute_departure", WORK)
    assert "20 min" in result.content
    await registry.aclose()
    assert stuck.closed


async def test_one_client_per_session_closed_by_the_registry(monkeypatch):
    built = []
    real = httpx.AsyncClient

    def _client(**kwargs):
        built.append(real(**kwargs))
        return built[-1]

    monkeypatch.setattr(commute.httpx, "AsyncClient", _client)
    registry = make_registry(Mapbox())
    assert built == []
    await registry.dispatch("commute_departure", WORK)
    await registry.dispatch("commute_departure", WORK)
    [client] = built
    assert not client.is_closed
    await registry.aclose()
    assert client.is_closed
    await registry.aclose()  # a second close has nothing to do


# --- settings ------------------------------------------------------------


def test_minimal_settings_and_defaults(monkeypatch, capsys):
    for name in ("MAPBOX_TOKEN", "FRIDAY_HOME_LOCATION", "FRIDAY_WORK_LOCATION"):
        monkeypatch.setenv(name, ENV[name])  # and the default environment is used
    [tool] = commute_tools()
    settings = tool._settings
    assert (settings.mode, settings.ebike_factor, settings.van) == ("cycling", 1.0, None)
    assert settings.places["home"] == commute.Location(10.111111, -20.111111)
    assert ToolRegistry([tool]).names() == ["commute_departure"]
    assert capsys.readouterr().out == ""


def test_van_schedule_is_read():
    [tool] = commute_tools({**ENV, "FRIDAY_CAMPUS_VAN": " tue, THU 07:45 2027-01-04..2027-03-12 "})
    van = tool._settings.van
    assert (van.weekdays, f"{van.leaves:%H:%M}") == ({1, 3}, "07:45")
    assert (van.first, van.last) == (date(2027, 1, 4), date(2027, 3, 12))
    assert van.arrives is None
    assert van.runs_on(date(2027, 3, 11))
    assert not van.runs_on(date(2027, 3, 16))


@pytest.mark.parametrize("times", ["08:00>09:00", "08:00 > 09:00"])
def test_van_arrival_time_is_read(times):
    [tool] = commute_tools({**ENV, "FRIDAY_CAMPUS_VAN": f"Tue {times} 2027-01-04..2027-03-12"})
    van = tool._settings.van
    assert (f"{van.leaves:%H:%M}", f"{van.arrives:%H:%M}") == ("08:00", "09:00")
    assert (van.first, van.last) == (date(2027, 1, 4), date(2027, 3, 12))


@pytest.mark.parametrize("name", ["MAPBOX_TOKEN", "FRIDAY_HOME_LOCATION"])
def test_missing_required_setting(capsys, name):
    env = {**ENV, name: ""}
    assert ToolRegistry(commute_tools(env), env).names() == []
    assert capsys.readouterr().out == f"[tools] commute_departure is disabled — missing {name}\n"


def test_at_least_one_destination_is_needed(capsys):
    env = {**ENV, "FRIDAY_WORK_LOCATION": "", "FRIDAY_CAMPUS_LOCATION": " "}
    assert ToolRegistry(commute_tools(env), env).names() == []
    assert capsys.readouterr().out == (
        "[tools] commute_departure is disabled — "
        "set FRIDAY_WORK_LOCATION or FRIDAY_CAMPUS_LOCATION\n"
    )


@pytest.mark.parametrize(
    ("name", "value"),
    [
        ("MAPBOX_TOKEN", "sk.SECRETVALUE"),
        ("MAPBOX_TOKEN", "pk.SECRETVALUE "),
        ("MAPBOX_TOKEN", "pk.SECRETVALUE&x=1"),
        ("MAPBOX_TOKEN", "pk."),
        ("MAPBOX_TOKEN", "  "),
        ("FRIDAY_HOME_LOCATION", "  "),
        ("FRIDAY_HOME_LOCATION", "77 SECRETVALUE St"),
        ("FRIDAY_HOME_LOCATION", "77.1"),
        ("FRIDAY_HOME_LOCATION", "77.1,88.2,99.3"),
        ("FRIDAY_HOME_LOCATION", "nan,77.1"),
        ("FRIDAY_HOME_LOCATION", "90.1,77.1"),
        ("FRIDAY_HOME_LOCATION", "-121.77,37.77"),  # the wrong way round
        ("FRIDAY_WORK_LOCATION", "77.1,180.1"),
        ("FRIDAY_CAMPUS_LOCATION", "77.1;88.2"),
        ("FRIDAY_CAMPUS_VAN", "Tue,Thu 08:00"),
        ("FRIDAY_CAMPUS_VAN", "Tue,Foo 08:00 2027-01-04..2027-03-12"),
        ("FRIDAY_CAMPUS_VAN", "Tue 24:77 2027-01-04..2027-03-12"),
        ("FRIDAY_CAMPUS_VAN", "Tue 08:00 2027-02-30..2027-03-12"),
        ("FRIDAY_CAMPUS_VAN", "Tue 08:00 2027-03-12..2027-01-04"),
        ("FRIDAY_CAMPUS_VAN", "Tue 08:00>08:00 2027-01-04..2027-03-12"),
        ("FRIDAY_CAMPUS_VAN", "Tue 09:00>08:00 2027-01-04..2027-03-12"),
        ("FRIDAY_CAMPUS_VAN", "Tue 23:30>00:30 2027-01-04..2027-03-12"),
        ("FRIDAY_CAMPUS_VAN", "Tue 08:00> 2027-01-04..2027-03-12"),
        ("FRIDAY_CAMPUS_VAN", "Tue 08:00>24:77 2027-01-04..2027-03-12"),
        ("FRIDAY_COMMUTE_MODE", "SECRETVALUE"),
        ("FRIDAY_EBIKE_SPEED_FACTOR", "SECRETVALUE"),
        ("FRIDAY_EBIKE_SPEED_FACTOR", "0.49"),
        ("FRIDAY_EBIKE_SPEED_FACTOR", "2.01"),
        ("FRIDAY_EBIKE_SPEED_FACTOR", "nan"),
    ],
)
def test_wrong_setting_disables_the_tool_without_showing_it(capsys, name, value):
    env = {**ENV, name: value}
    assert ToolRegistry(commute_tools(env), env).names() == []
    out = capsys.readouterr().out
    assert out.startswith(f"[tools] commute_departure is disabled — {name} isn't ")
    assert out.count("\n") == 1
    shown = out.partition("isn't ")[2]
    assert not [part for part in ("SECRETVALUE", "77", "Foo", "0.49", "2.01") if part in shown]


@pytest.mark.parametrize(
    "times", ["01:00", "01:59", "02:00", "02:59", "00:30>01:00", "00:30>02:59"]
)
def test_van_time_in_the_clock_change_window_is_refused(capsys, times):
    env = {**ENV, "FRIDAY_CAMPUS_VAN": f"Tue,Thu {times} 2027-01-04..2027-03-12"}
    assert ToolRegistry(commute_tools(env), env).names() == []
    assert capsys.readouterr().out == (
        "[tools] commute_departure is disabled — van time in FRIDAY_CAMPUS_VAN falls in the "
        "daylight-saving change window (1:00 to 2:59 AM); pick another time\n"
    )


@pytest.mark.parametrize(
    ("name", "value"),
    [
        ("FRIDAY_CAMPUS_VAN", "Sun 00:59 2027-01-04..2027-03-14"),
        ("FRIDAY_CAMPUS_VAN", "Sun 03:00 2027-01-04..2027-03-14"),
        ("FRIDAY_CAMPUS_VAN", "Sun 13:30 2027-01-04..2027-03-14"),
        ("FRIDAY_HOME_LOCATION", " 90 , -180 "),
        ("FRIDAY_EBIKE_SPEED_FACTOR", "0.5"),
        ("FRIDAY_EBIKE_SPEED_FACTOR", "2"),
        ("FRIDAY_COMMUTE_MODE", " CYCLING "),
        ("FRIDAY_COMMUTE_MODE", "  "),
    ],
)
def test_accepted_spellings(name, value):
    assert len(commute_tools({**ENV, name: value})) == 1
