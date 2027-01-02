"""Typed leave-by times for home, work, the campus van or a found place (#125, #167).

One reading is one Geoapify routing request. The ``commute_departure`` tool
renders the result as text; scheduled jobs use the record itself (ADR-0011).
Code does all the time arithmetic and decides whether the user is on time.

## What Geoapify can and can't do

From its Routing documentation, and its replies for public landmarks:

* ``bicycle`` is a city bicycle. An e-bike is estimated by dividing its
  duration by ``FRIDAY_EBIKE_SPEED_FACTOR``.
* ``drive`` knows nothing about current traffic and takes no departure or
  arrival time. ``free_flow`` assumes clear roads. ``approximated`` isn't
  used: it gave 2.3 to 3.5 times as long, whatever the time of day. So every
  driving result says that current traffic isn't included, and the buffer
  grows with the drive.
* The reply doesn't say how far a place was moved to reach a road. That is
  measured from the first and last points of the route's shape.
* A route may use a ferry, whose timetable isn't checked.
* "No route" and "no road near here" are both sent with status 400. Only the
  message tells them apart, and its wording isn't documented.

## The campus van

The trip to campus is a ride to the UCSC Silicon Valley van stop, then the
van to Santa Cruz. Geoapify only plans the ride. On a van day, an arrival time
at or after the van's departure means Santa Cruz; an earlier one, or any on
a day without a van, means the stop. The timetable is a setting, not live
data, and every campus answer says so.

## What must not be stored or logged

The request's query holds the key and the coordinates. A filter removes
everything after the host from the line httpx logs at INFO. Exceptions are
logged by class name only, and Geoapify's own messages are never passed on.

A reading has no coordinates, address or route shape. Its times and distance
are still route results, which a job may never store (ADR-0011 Decision 9).
The job store has no field for them, but it can't tell what a number means:
a job must never pass minutes, miles or a time as ``item_count``.
"""

from __future__ import annotations

import asyncio
import logging
import math
import re
from collections.abc import Callable, Mapping
from dataclasses import dataclass, field, replace
from datetime import UTC, date, datetime, time, timedelta
from enum import StrEnum
from typing import Final, Literal
from zoneinfo import ZoneInfo

import httpx

from agent.tools._errors import (
    ToolError,
    ToolInputError,
    ToolRateLimitError,
    ToolTransportError,
    ToolUpstreamError,
)
from agent.tools._jobs import count_request
from agent.tools._places import KEY_ENV, Location, _meters, _number

__all__ = [
    "CommuteReading",
    "CommuteRoutes",
    "Question",
    "RouteFailure",
    "RouteUnusableError",
    "Settings",
    "Status",
    "Van",
    "VanSchedule",
    "plan_trip",
]

_log = logging.getLogger("agent.playbooks.commute")

HOME_ENV: Final[str] = "FRIDAY_HOME_LOCATION"
WORK_ENV: Final[str] = "FRIDAY_WORK_LOCATION"
CAMPUS_ENV: Final[str] = "FRIDAY_CAMPUS_LOCATION"
VAN_ENV: Final[str] = "FRIDAY_CAMPUS_VAN"
MODE_ENV: Final[str] = "FRIDAY_COMMUTE_MODE"
FACTOR_ENV: Final[str] = "FRIDAY_EBIKE_SPEED_FACTOR"
PLACE_ENV: Final[dict[str, str]] = {"home": HOME_ENV, "work": WORK_ENV, "campus": CAMPUS_ENV}

_SERVICE: Final[str] = "Geoapify"
_ROUTING_URL: Final[str] = "https://api.geoapify.com/v1/routing"
_PACIFIC: Final[ZoneInfo] = ZoneInfo("America/Los_Angeles")

#: Each must fire before the next: network step, whole reading.
STEP_TIMEOUT_S: Final[float] = 5.0
TOTAL_DEADLINE_S: Final[float] = 9.0

#: What to ask Geoapify for, by mode.
TRAVEL: Final[dict[str, dict[str, str]]] = {
    "cycling": {"mode": "bicycle"},
    "driving": {"mode": "drive", "traffic": "free_flow"},
}
#: The least safety buffer in minutes, by mode.
_BUFFER_MIN: Final[dict[str, int]] = {"cycling": 5, "driving": 10}
#: Driving also gets at least this share of the trip, for the traffic that
#: isn't counted. Untested: tune both against real drives.
_DRIVING_BUFFER_SHARE: Final[float] = 0.5
#: Added to the buffer when there is a van to board.
_BOARDING_MIN: Final[int] = 5

#: A place further than this from a road was probably typed wrong.
_MAX_SNAP_M: Final[float] = 500.0
#: Longer than any commute, and small enough for the time arithmetic.
_MAX_TRIP_S: Final[float] = 24 * 3600.0
#: Farther than any road trip.
_MAX_TRIP_M: Final[float] = 10_000_000.0
METERS_PER_MILE: Final[float] = 1609.344

WEEKDAYS: Final[tuple[str, ...]] = (
    "monday",
    "tuesday",
    "wednesday",
    "thursday",
    "friday",
    "saturday",
    "sunday",
)
VAN_STOP: Final[str] = "the Silicon Valley van stop"
#: How a looked-up destination is named in a reading.
THAT_PLACE: Final[str] = "that place"
_NOT_SERVED: Final[str] = "it didn't serve the route"
_NO_SCHEDULE: Final[str] = f"No van schedule set ({VAN_ENV})."

_PRIVATE_URL = re.compile(r"api\.geoapify\.com[^\s\"]*", re.IGNORECASE)

Timing = Literal["on_time", "leave_now", "too_late"]
VanProblem = Literal["arrives_late", "already_left"]


class Status(StrEnum):
    ON_TIME = "on_time"
    LEAVE_NOW = "leave_now"
    TOO_LATE = "too_late"
    MISS_VAN = "miss_van"
    NO_VAN_IN_TIME = "no_van_in_time"
    NO_ARRIVAL_TIME = "no_arrival_time"
    NO_VAN_TODAY = "no_van_today"
    #: The route couldn't be worked out: see ``error``.
    UNAVAILABLE = "unavailable"


@dataclass(frozen=True)
class Van:
    """One van. Times are UTC, from the user's settings and never live."""

    leaves: datetime
    #: In Santa Cruz. ``None`` if the setting leaves it out.
    arrives: datetime | None
    #: The departure after this one, which may be on another day.
    later: datetime | None


@dataclass(frozen=True)
class VanSchedule:
    """One departure on some weekdays, from ``first`` to ``last`` inclusive."""

    weekdays: frozenset[int]
    leaves: time
    first: date
    last: date
    #: In Santa Cruz, the same day. ``None`` if the setting leaves it out.
    arrives: time | None = None

    def runs_on(self, day: date) -> bool:
        return self.first <= day <= self.last and day.weekday() in self.weekdays

    def van_on(self, day: date) -> Van:
        """Return the van of ``day``, which must be a van day."""
        leaves = _instant(day, self.leaves)
        arrives = _instant(day, self.arrives) if self.arrives else None
        return Van(leaves, arrives, self.next_departure(day, leaves))

    def next_departure(self, day: date, after: datetime) -> datetime | None:
        """Return the first van on or after ``day`` that leaves after ``after``."""
        day = max(day, self.first)
        while day <= self.last:
            if self.runs_on(day) and (van := _instant(day, self.leaves)) > after:
                return van
            day += timedelta(days=1)
        return None

    def describe_next(self, day: date, after: datetime) -> str:
        van = self.next_departure(day, after)
        if van is None:
            return f"The van schedule has no later van. It ends {_day(self.last)}."
        return f"The next van is {moment(van)}."


@dataclass(frozen=True)
class Settings:
    """Everything read from the environment. ``places`` holds only what is set."""

    key: str = field(repr=False)
    places: Mapping[str, Location] = field(repr=False)
    van: VanSchedule | None = None
    mode: str = "cycling"
    ebike_factor: float = 1.0


@dataclass(frozen=True)
class Question:
    """A checked request. The places are names, never locations."""

    origin: str
    destination: str
    mode: str
    arrive_by: time | None = None
    arrive_day: str | None = None
    #: Only for campus: today's van or none, instead of the next one.
    today_only: bool = False


@dataclass(frozen=True)
class Goal:
    """When to be there, in UTC.

    For campus, "there" is the van stop. ``at`` is ``None`` if nobody said,
    or if the van has left.
    """

    at: datetime | None
    #: ``at`` is when ``van`` leaves.
    is_van: bool = False
    notes: tuple[str, ...] = ()
    van: Van | None = None
    #: When the user has to be in Santa Cruz.
    santa_cruz_by: datetime | None = None
    #: Why no van gets there by then, and the same in words.
    van_problem: VanProblem | None = None
    van_problem_text: str = ""
    gaps: tuple[str, ...] = ()


@dataclass(frozen=True)
class Plan:
    """A question with its goal worked out. No request has been made yet."""

    question: Question
    goal: Goal
    now: datetime


@dataclass(frozen=True, repr=False)
class Route:
    """What one routing reply said."""

    seconds: float
    meters: float
    #: How far the start and the end were moved to reach a road.
    snapped: tuple[float, float]
    ferry: bool


@dataclass(frozen=True)
class RouteFailure:
    """Why there is no route. ``code`` fits the job store's identifiers."""

    code: str
    #: Trying again won't help until the user changes a setting.
    needs_user: bool = False


@dataclass(frozen=True, repr=False)
class CommuteReading:
    """Everything one reading worked out. Times are UTC.

    Holds no coordinates, address or route shape, but its times and distance
    must not be stored or logged. ``repr`` leaves them out. See the module
    docstring for ``item_count``.
    """

    retrieved_at: datetime
    #: ``home``, ``work``, ``campus`` or ``that place``.
    origin: str
    destination: str
    mode: str
    ebike_factor: float
    #: When to be there: for campus, at the van stop.
    arrive_by: datetime | None
    #: When the user has to be in Santa Cruz, if they said.
    santa_cruz_by: datetime | None
    #: ``arrive_by`` is when ``van`` leaves.
    uses_van: bool
    #: Kept when the route fails, so that a job still knows when it leaves.
    van: Van | None
    #: Combines with any ``timing``: the van can still be caught or missed.
    van_problem: VanProblem | None
    van_problem_text: str
    #: Only today's van was asked about.
    today_only: bool
    #: Sentences for Claude. Jobs decide on the other fields.
    notes: tuple[str, ...]
    #: Why the answer may be wrong or lack something.
    gaps: tuple[str, ...]
    error: RouteFailure | None = None

    # The rest needs a route, and is ``None`` or 0 without one.
    #: Rounded up.
    minutes: int | None = None
    miles: float | None = None
    #: When someone leaving now gets there, rounded up to the minute.
    arrival: datetime | None = None
    #: ``None`` without ``arrive_by``. It can be in the past: see ``timing``.
    leave_by: datetime | None = None
    timing: Timing | None = None
    #: Spare minutes that ``leave_by`` includes.
    buffer_min: int = 0
    boarding_min: int = 0

    def __repr__(self) -> str:
        return f"<CommuteReading {self.status}, complete={self.complete}>"

    @property
    def complete(self) -> bool:
        return self.error is None and not self.gaps

    @property
    def status(self) -> Status:
        """The one-word answer. ``timing`` says more if there is a van problem."""
        if self.error is not None:
            return Status.UNAVAILABLE
        if self.today_only and self.arrive_by is None:
            return Status.NO_VAN_TODAY
        if self.van_problem is not None:
            return Status.NO_VAN_IN_TIME
        if self.timing is None:
            return Status.NO_ARRIVAL_TIME
        if self.timing == "too_late" and self.uses_van:
            return Status.MISS_VAN
        return Status(self.timing)

    @property
    def assumptions(self) -> tuple[str, ...]:
        """Codes for what the times take for granted."""
        travel = "no_current_traffic" if self.mode == "driving" else "ebike_estimate"
        return (travel, "van_not_live") if self.destination == "campus" else (travel,)


class RouteUnusableError(ToolError):
    """There is no route to use. ``str()`` is fixed text that is safe to show."""

    def __init__(self, code: str, message: str) -> None:
        super().__init__(message)
        self.code = code


def _redact_private_url(record: logging.LogRecord) -> bool:
    """Logging filter: hide a Geoapify path and query, keep the rest."""
    message = record.getMessage()
    redacted = _PRIVATE_URL.sub("api.geoapify.com/[redacted]", message)
    if redacted != message:
        record.msg, record.args = redacted, None
    return True


# --- times ---------------------------------------------------------------
#
# Instants are kept in UTC. Two datetimes in the same zone compare and
# subtract by wall clock, which is wrong on the days the clocks change.


def _instant(day: date, at: time) -> datetime:
    """Return a Pacific wall-clock time as UTC; the first one if it repeats."""
    return datetime.combine(day, at, _PACIFIC).astimezone(UTC)


def _day(day: date) -> str:
    return f"{day:%a %b} {day.day}"


def clock(at: datetime) -> str:
    at = at.astimezone(_PACIFIC)
    return f"{at.hour % 12 or 12}:{at.minute:02d} {'AM' if at.hour < 12 else 'PM'}"


def moment(at: datetime) -> str:
    at = at.astimezone(_PACIFIC)
    return f"{_day(at)}, {clock(at)} {at:%Z}"


def _pick_day(word: str, at: time, now: datetime) -> tuple[date, str | None]:
    """Turn ``arrive_day`` into a date, with a note if it names today.

    A weekday that is today means today until ``at`` has passed, then the
    same day next week.
    """
    today = now.astimezone(_PACIFIC).date()
    if word in ("today", "tomorrow"):
        return today + timedelta(days=word == "tomorrow"), None
    day = today + timedelta(days=(WEEKDAYS.index(word) - today.weekday()) % 7)
    if day != today:
        return day, None
    name = word.capitalize()
    if (at_today := _instant(today, at)) > now:
        return today, f"{name} was taken as today, {_day(today)}."
    day += timedelta(days=7)
    return day, (
        f"{name} was taken as next week, {_day(day)}, because {clock(at_today)} today has passed."
    )


def _goal_at(at: time, word: str | None, now: datetime) -> Goal:
    """The goal for a stated arrival time."""
    if word is not None:
        day, note = _pick_day(word, at, now)
    else:
        day, note = now.astimezone(_PACIFIC).date(), None
        if (at_today := _instant(day, at)) <= now:
            day += timedelta(days=1)
            note = f"{clock(at_today)} today has passed, so this is for tomorrow, {_day(day)}."
    goal = _instant(day, at)
    if goal.astimezone(_PACIFIC).time() != at:
        raise ToolInputError("arrive_by", "doesn't exist that day, because the clocks change")
    return Goal(goal, notes=(note,) if note else ())


def _goal_van(schedule: VanSchedule | None, word: str | None, now: datetime) -> Goal:
    """The goal for campus when no arrival time was given: the next van."""
    if schedule is None:
        return Goal(None, notes=(_NO_SCHEDULE,))
    today = now.astimezone(_PACIFIC).date()
    # On a day with no van there is none to miss, so its name means today.
    leaves_today = schedule.leaves if schedule.runs_on(today) else time.max
    day, note = _pick_day(word, leaves_today, now) if word else (today, None)
    notes = [note] if note else []
    if not schedule.runs_on(day):
        name = f"Today ({_day(day)})" if day == today else _day(day)
        notes.append(f"{name} is not a van day.")
    elif day == today and (left := _instant(day, schedule.leaves)) <= now:
        notes.append(f"Today's {clock(left)} van has already left.")
    leaves = schedule.next_departure(day, now)
    if leaves is None:
        notes.append(schedule.describe_next(day, now))
        return Goal(None, notes=tuple(notes))
    if (van_day := leaves.astimezone(_PACIFIC).date()) != day:
        notes.append(f"This is for the next van, {moment(leaves)}.")
    return Goal(leaves, is_van=True, notes=tuple(notes), van=schedule.van_on(van_day))


def _goal_today(schedule: VanSchedule | None, now: datetime) -> Goal:
    """The goal for today's van. Never plans for another day's."""
    if schedule is None:
        # A note, not a gap: the setting is optional, so nothing is missing.
        return Goal(None, notes=(_NO_SCHEDULE,))
    today = now.astimezone(_PACIFIC).date()
    if not schedule.runs_on(today):
        return Goal(None)
    van = schedule.van_on(today)
    if van.leaves <= now:
        return _van_left(Goal(None), schedule, van, today, now)
    return Goal(van.leaves, is_van=True, van=van)


def _van_left(goal: Goal, schedule: VanSchedule, van: Van, day: date, now: datetime) -> Goal:
    left = f"The {clock(van.leaves)} van on {_day(day)} has already left."
    return replace(
        goal,
        at=None,
        van=van,
        van_problem="already_left",
        van_problem_text=f"{left} {schedule.describe_next(day, now)}",
    )


def _goal_campus(schedule: VanSchedule | None, at: time, word: str | None, now: datetime) -> Goal:
    """The goal for campus with a stated arrival time.

    Only the van on the stated day counts: another day's is mentioned, but
    never planned for instead.
    """
    goal = _goal_at(at, word, now)
    at_stop = f"This is for arriving at {VAN_STOP}, not Santa Cruz."
    if schedule is None:
        return replace(goal, notes=(*goal.notes, _NO_SCHEDULE, at_stop))
    day = goal.at.astimezone(_PACIFIC).date()
    if not schedule.runs_on(day):
        notes = (f"{_day(day)} is not a van day.", schedule.describe_next(day, now), at_stop)
        return replace(goal, notes=(*goal.notes, *notes))
    van = schedule.van_on(day)
    if at < schedule.leaves:
        note = f"{clock(goal.at)} is before the {clock(van.leaves)} van leaves."
        return replace(goal, notes=(*goal.notes, note, at_stop))
    needed = replace(goal, santa_cruz_by=goal.at)
    if van.leaves <= now:
        return _van_left(needed, schedule, van, day, now)
    planned = replace(needed, at=van.leaves, is_van=True, van=van)
    if van.arrives is None:
        gap = (
            "van arrival time not set, so whether it reaches Santa Cruz "
            f"by {clock(goal.at)} is unknown"
        )
        return replace(planned, gaps=(gap,))
    if at >= schedule.arrives:
        return planned
    late = (
        f"The {clock(van.leaves)} van reaches Santa Cruz about {clock(van.arrives)}, "
        f"after {clock(goal.at)}."
    )
    return replace(planned, van_problem="arrives_late", van_problem_text=late)


def plan_trip(schedule: VanSchedule | None, question: Question, now: datetime) -> Plan:
    """Work out when to be there. ``now`` must be in UTC.

    Raises ``ToolInputError`` for a time that the clock change skips.
    """
    at, word = question.arrive_by, question.arrive_day
    if question.today_only:
        goal = _goal_today(schedule, now)
    elif at is not None and question.destination == "campus":
        goal = _goal_campus(schedule, at, word, now)
    elif at is not None:
        goal = _goal_at(at, word, now)
    elif question.destination == "campus":
        goal = _goal_van(schedule, word, now)
    elif word is not None:
        note = f"{word.capitalize()} wasn't used: a day needs an arrival time too."
        goal = Goal(None, notes=(note,))
    else:
        goal = Goal(None)
    return Plan(question, goal, now)


def _buffer(minutes: int, mode: str) -> int:
    """Spare minutes for a trip that takes ``minutes``."""
    least = _BUFFER_MIN[mode]
    if mode != "driving":
        return least
    return max(least, math.ceil(minutes * _DRIVING_BUFFER_SHARE))


def _arrival(now: datetime, seconds: float) -> datetime:
    at = now + timedelta(seconds=seconds)
    whole = at.replace(second=0, microsecond=0)
    return whole if whole == at else whole + timedelta(minutes=1)


# --- reading the reply ---------------------------------------------------


def _far_from_road(places: tuple[str, str], route: Route) -> list[str]:
    """Warn about each place that ``route`` had to move too far."""
    return [
        f"{place} is {meters:.0f} m from the nearest road, so its location may be wrong"
        for place, meters in zip(places, route.snapped, strict=True)
        if meters > _MAX_SNAP_M
    ]


def _refusal(response: httpx.Response) -> ToolError:
    """Turn a 400 into fixed text. Geoapify's own is only looked at."""
    try:
        message = str(response.json()["message"])
    except (ValueError, KeyError, TypeError):
        message = ""
    if "No suitable edges" in message:
        return RouteUnusableError(
            "no_road",
            "Geoapify found no road near one of the places. Its location in .env may be wrong.",
        )
    if "unconnected regions" in message:
        return RouteUnusableError(
            "no_route", "Geoapify found no route between those places for this mode."
        )
    return ToolUpstreamError(_SERVICE, response.status_code, _NOT_SERVED)


def _parse_route(response: httpx.Response, stops: tuple[Location, Location]) -> Route:
    """Read the reply for a route between ``stops``."""
    code = response.status_code
    if code == 429:
        raise ToolRateLimitError(_SERVICE)
    if code in (401, 403):
        raise ToolUpstreamError(
            _SERVICE,
            code,
            f"it refused the key. The user needs to check {KEY_ENV} in .env, then restart",
        )
    if code == 400:
        raise _refusal(response)
    if code != 200:
        raise ToolUpstreamError(_SERVICE, code, _NOT_SERVED)
    try:
        route = response.json()["results"][0]
        # One line of points for each leg.
        ends = route["geometry"][0][0], route["geometry"][-1][-1]
        start, end = (
            _meters(stop, Location(_number(at["lat"], -90, 90), _number(at["lon"], -180, 180)))
            for stop, at in zip(stops, ends, strict=True)
        )
        return Route(
            seconds=_number(route["time"], 0, _MAX_TRIP_S),
            meters=_number(route["distance"], 0, _MAX_TRIP_M),
            snapped=(start, end),
            ferry=route.get("ferry") is True,
        )
    except (ValueError, KeyError, IndexError, TypeError, AttributeError):
        raise RouteUnusableError(
            "unreadable_reply", "Geoapify sent a reply that couldn't be read."
        ) from None


def _failure(exc: ToolError) -> RouteFailure:
    if isinstance(exc, RouteUnusableError):
        return RouteFailure(exc.code, needs_user=exc.code in ("no_road", "no_route"))
    if isinstance(exc, ToolRateLimitError):
        return RouteFailure("rate_limited")
    if isinstance(exc, ToolTransportError):
        return RouteFailure("no_connection")
    if isinstance(exc, ToolUpstreamError) and exc.code in (401, 403):
        return RouteFailure("key_refused", needs_user=True)
    return RouteFailure("upstream_error")


# --- the reader ----------------------------------------------------------


class CommuteRoutes:
    """Fetches routes and turns them into readings.

    Owns one ``httpx.AsyncClient``, built on first use. The place lookup
    shares it through :meth:`client`. Cancelling a call drops its connection
    and leaves the client usable.
    """

    def __init__(
        self, settings: Settings, *, open_transport: Callable[[], httpx.AsyncBaseTransport]
    ) -> None:
        self._settings = settings
        self._open_transport = open_transport
        self._client: httpx.AsyncClient | None = None
        # httpx logs every request URL at INFO. Adding it twice is a no-op.
        logging.getLogger("httpx").addFilter(_redact_private_url)

    def client(self) -> httpx.AsyncClient:
        if self._client is None:
            self._client = httpx.AsyncClient(
                transport=self._open_transport(),
                timeout=STEP_TIMEOUT_S,
                follow_redirects=False,
                event_hooks={"request": [count_request]},
            )
        return self._client

    async def aclose(self) -> None:
        client, self._client = self._client, None
        if client is not None:
            await client.aclose()

    async def read(self, plan: Plan, deadline: float) -> CommuteReading:
        """Like :meth:`fetch`, for jobs: a failed route is part of the reading.

        So the van's time isn't lost with it. Sends nothing if only today's
        van was asked about and there is none left to catch.
        """
        question = plan.question
        if question.today_only and plan.goal.at is None:
            return self._reading(plan)
        if not {question.origin, question.destination} <= self._settings.places.keys():
            return self._reading(plan, error=RouteFailure("place_not_set", needs_user=True))
        try:
            return await self.fetch(plan, deadline)
        except ToolError as exc:
            return self._reading(plan, error=_failure(exc))

    async def fetch(
        self, plan: Plan, deadline: float, end: Location | None = None
    ) -> CommuteReading:
        """Get the route for ``plan`` before ``deadline`` on the loop's clock.

        ``end`` is where a looked-up destination is. The other places must be
        set. Raises :class:`RouteUnusableError` or another ``ToolError``.
        """
        question, goal, settings = plan.question, plan.goal, self._settings
        if end is None:
            end = settings.places[question.destination]
        mode = question.mode
        route = await self._route((settings.places[question.origin], end), mode, deadline)

        # The exact seconds are for the arrival, the minutes for saying aloud.
        seconds = route.seconds / (settings.ebike_factor if mode == "cycling" else 1)
        minutes = math.ceil(seconds / 60)
        arrival = _arrival(plan.now, seconds)
        buffer, boarding = _buffer(minutes, mode), _BOARDING_MIN if goal.is_van else 0
        leave_by: datetime | None = None
        timing: Timing | None = None
        if goal.at is not None:
            leave_by = goal.at - timedelta(minutes=minutes + buffer + boarding)
            if plan.now <= leave_by:
                timing = "on_time"
            else:
                timing = "leave_now" if arrival <= goal.at else "too_late"
        gaps = _far_from_road((question.origin, question.destination), route)
        if route.ferry:
            gaps.append("this route uses a ferry, and its timetable wasn't checked")
        return replace(
            self._reading(plan),
            gaps=(*goal.gaps, *gaps),
            minutes=minutes,
            miles=route.meters / METERS_PER_MILE,
            arrival=arrival,
            leave_by=leave_by,
            timing=timing,
            buffer_min=buffer,
            boarding_min=boarding,
        )

    def _reading(self, plan: Plan, error: RouteFailure | None = None) -> CommuteReading:
        """Return what is known without a route."""
        question, goal = plan.question, plan.goal
        return CommuteReading(
            retrieved_at=plan.now,
            origin=question.origin,
            destination=question.destination,
            mode=question.mode,
            ebike_factor=self._settings.ebike_factor,
            arrive_by=goal.at,
            santa_cruz_by=goal.santa_cruz_by,
            uses_van=goal.is_van,
            van=goal.van,
            van_problem=goal.van_problem,
            van_problem_text=goal.van_problem_text,
            today_only=question.today_only,
            notes=goal.notes,
            gaps=goal.gaps,
            error=error,
        )

    async def _route(self, stops: tuple[Location, Location], mode: str, deadline: float) -> Route:
        """GET one route."""
        params = {
            # Latitude first, unlike the bias of a place search.
            "waypoints": "|".join(f"{stop.lat:.6f},{stop.lon:.6f}" for stop in stops),
            **TRAVEL[mode],
            "units": "metric",
            "format": "json",
            "apiKey": self._settings.key,
        }
        try:
            async with asyncio.timeout_at(deadline):
                response = await self.client().get(_ROUTING_URL, params=params)
        except (TimeoutError, httpx.TimeoutException) as exc:
            _log.debug("geoapify routing timed out: %s", type(exc).__name__)
            raise RouteUnusableError("timed_out", "Geoapify took too long to answer.") from None
        except httpx.RequestError as exc:
            # The class name only: the message can quote the request.
            raise ToolTransportError(_SERVICE, type(exc).__name__) from None
        return _parse_route(response, stops)
