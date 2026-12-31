"""Typed Canvas deadlines from the private calendar feed (#123, #167).

UCSC has turned off personal access tokens, so this reads the iCalendar
feed behind Canvas -> Calendar -> "Calendar Feed" instead of the REST
API. One read is one GET. The ``canvas_due_soon`` tool renders the result
as text; scheduled jobs use the records themselves (ADR-0011).

## What the feed contains

From Canvas's public source (``CalendarEvent::IcalEvent``):

* The UID says what an entry is: ``event-assignment-<id>``,
  ``event-assignment-override-<id>`` (a personal or section due date),
  ``event-sub-assignment-<id>`` (a discussion checkpoint) or
  ``event-calendar-event-<id>``.
* The summary is ``<title> [<course code>]``.
* An assignment due at 11:59 PM is sent as a date with no time.
* The URL points at the calendar page and carries the course and
  assignment ids, from which the assignment link is built.
* There is no submission status, and no entry for undated work.
* Canvas never writes an ``RRULE``. One is reported, not expanded.
* Entries are sorted by time after each kind is limited to 1000. UCSC may
  run another version, so nothing here relies on the order.

## The feed URL is a secret

Anyone who has it can read the calendar. It is never put in a result, an
error or a log line. Exceptions are logged by class name only, and a
filter redacts the request line that httpx logs at INFO.
"""

from __future__ import annotations

import asyncio
import hashlib
import logging
import re
import unicodedata
from collections.abc import Callable, Iterator, Mapping
from dataclasses import dataclass
from datetime import UTC, date, datetime, time
from typing import Final
from zoneinfo import ZoneInfo

import httpx

from agent.tools._errors import ToolError, ToolRateLimitError, ToolUpstreamError
from agent.tools._jobs import count_request

__all__ = ["CanvasDeadline", "CanvasFeed", "CanvasReading", "CanvasUnreadableError"]

_log = logging.getLogger("agent.playbooks.canvas")

FEED_URL_ENV: Final[str] = "CANVAS_CALENDAR_FEED_URL"

_PACIFIC: Final[ZoneInfo] = ZoneInfo("America/Los_Angeles")

#: Each must fire before the next: network step, whole fetch.
STEP_TIMEOUT_S: Final[float] = 5.0
TOTAL_DEADLINE_S: Final[float] = 9.0

MAX_FEED_BYTES: Final[int] = 5_000_000
_PIECE_BYTES: Final[int] = 65_536
_MAX_TITLE_CHARS: Final[int] = 120
_MAX_COURSE_CHARS: Final[int] = 40

#: The whole URL, so a login, port, query or stray character is refused
#: too. The dot before ``instructure.com`` keeps ``evilinstructure.com`` out.
#: ASCII, or IGNORECASE would let ``ſ`` stand for ``s``; httpx escapes that,
#: and the logged path would no longer match ``_FEED_PATH``.
FEED_URL: Final = re.compile(
    r"https://(?P<host>canvas\.ucsc\.edu|(?:[a-z0-9-]+\.)*instructure\.com)"
    r"/feeds/calendars/[a-z0-9_-]+\.ics",
    re.IGNORECASE | re.ASCII,
)
#: Must match every spelling ``FEED_URL`` accepts, hence IGNORECASE.
_FEED_PATH = re.compile(r"/feeds/calendars/[^\s\"']+", re.IGNORECASE)

_FOLD = re.compile(rb"\r?\n[ \t]")
#: The end of a line that the next one doesn't continue.
_LINE_END = re.compile(rb"\n(?![ \t])")
_PROPERTY = re.compile(r'([\w-]+)((?:;[^:;="]+=(?:"[^"]*"|[^":;]*))*):(.*)', re.DOTALL)
_WANTED = (b"UID", b"SUMMARY", b"DTSTART", b"URL", b"RRULE", b"RDATE")
_COURSE_SUFFIX = re.compile(r"(.*)\s\[([^\[\]]+)\]\s*", re.DOTALL)
_COURSE_ID = re.compile(r"[?&]include_contexts=course_([0-9]+)(?:[&#]|$)")
_ASSIGNMENT_ID = re.compile(r"#assignment_([0-9]+)$")

_ASSIGNMENT_UIDS = ("event-assignment-", "event-sub-assignment-")
_CALENDAR_EVENT_UID = "event-calendar-event-"
_UID = re.compile(r"event-(?:assignment|assignment-override|sub-assignment)-[0-9]{1,30}")


class CanvasUnreadableError(ToolError):
    """Nothing usable arrived. The message is fixed text, safe to show."""


@dataclass(frozen=True)
class CanvasDeadline:
    """One assignment. ``due`` is Pacific; a bare date means no time given."""

    title: str
    course: str | None
    due: datetime | date
    url: str | None
    #: The UID. It stays the same when the title or the date is edited, but
    #: Canvas uses another one once a personal or section due date applies.
    source_id: str
    #: The feed has no submission data. A REST version could fill this in.
    status: str = "unknown"

    @property
    def date_only(self) -> bool:
        return not isinstance(self.due, datetime)

    @property
    def due_date(self) -> date:
        return self.due.date() if isinstance(self.due, datetime) else self.due

    @property
    def due_at(self) -> datetime:
        """When it is due. Canvas sends 11:59 PM deadlines as a bare date."""
        if isinstance(self.due, datetime):
            return self.due
        return datetime.combine(self.due, time(23, 59), tzinfo=_PACIFIC)

    @property
    def deadline_id(self) -> str:
        """``<source_id>@<due time in UTC, to the minute>``.

        A deadline that moves gets a new one. A bare date and the same
        deadline sent later as 11:59 PM share one. The job store keys its
        one reminder per deadline on this exact format (#165).
        """
        return f"{self.source_id}@{self.due_at.astimezone(UTC).isoformat()[:16]}"


@dataclass(frozen=True)
class CanvasReading:
    """Everything one read learned.

    ``items`` holds every assignment that could be read, whatever
    ``complete`` says. If it is false, others may be missing: use the items
    and say so. No items then means "couldn't tell", never "nothing due".
    """

    retrieved_at: datetime
    items: tuple[CanvasDeadline, ...]
    #: Why something may be missing. Empty when the whole feed was read.
    gaps: tuple[str, ...] = ()
    unrecognised: int = 0
    repeating: int = 0

    @property
    def complete(self) -> bool:
        return not (self.gaps or self.unrecognised or self.repeating)


@dataclass(frozen=True)
class _Feed:
    items: tuple[CanvasDeadline, ...]
    entries: int
    unreadable: int
    unrecognised: int
    repeating: int
    #: ``END:VCALENDAR`` was reached.
    ended: bool


def _redact_feed_url(record: logging.LogRecord) -> bool:
    """Logging filter: hide a feed URL, keep the rest of the line."""
    message = record.getMessage()
    redacted = _FEED_PATH.sub("/feeds/calendars/[redacted]", message)
    if redacted != message:
        record.msg, record.args = redacted, None
    return True


# --- reading the feed ---------------------------------------------------


def _parse_feed(body: bytes, host: str) -> _Feed | None:
    """Parse the assignments out of ``body``; ``None`` if it isn't a calendar.

    Covers what Canvas writes, not all of RFC 5545. An entry with no
    ``END:VEVENT`` is dropped and counted as unreadable. Works on bytes
    until lines are unfolded, because a fold may split a UTF-8 character.
    """
    lines = _unfolded_lines(body.removeprefix(b"\xef\xbb\xbf"))
    if next(lines, b"").strip().upper() != b"BEGIN:VCALENDAR":
        return None

    items: list[CanvasDeadline] = []
    entries = unreadable = unrecognised = repeating = 0
    ended = False
    entry: dict[str, tuple[str, str]] | None = None
    nested = 0  # inside a component of the entry, such as VALARM
    for line in lines:
        marker = line.strip().upper()
        if marker == b"BEGIN:VEVENT":
            unreadable += entry is not None  # the last one never ended
            entry, nested = {}, 0
        elif marker == b"END:VCALENDAR":
            ended = True
        elif entry is None:
            continue
        elif marker == b"END:VEVENT":
            entries += 1
            uid = entry.get("UID", ("", ""))[1]
            if uid.startswith(_ASSIGNMENT_UIDS):
                item = _to_item(entry, host)
                if item is None:
                    unreadable += 1
                else:
                    items.append(item)
                    repeating += "RRULE" in entry or "RDATE" in entry
            elif not uid:
                unreadable += 1
            elif not uid.startswith(_CALENDAR_EVENT_UID):
                unrecognised += 1
            entry = None
        elif marker.startswith(b"BEGIN:"):
            nested += 1
        elif marker.startswith(b"END:"):
            nested -= 1
        elif not nested and marker.startswith(_WANTED):
            match = _PROPERTY.fullmatch(line.decode("utf-8", "replace"))
            if match:
                name, params, value = match.groups()
                entry[name.upper()] = (params.upper(), value)
    unreadable += entry is not None
    return _Feed(tuple(items), entries, unreadable, unrecognised, repeating, ended)


def _unfolded_lines(body: bytes) -> Iterator[bytes]:
    """Yield the logical lines of ``body``, one piece of it at a time.

    A regex or ``splitlines`` call holds the GIL until it returns, so one
    over a whole 5 MB feed stalls the event loop even from a thread. A
    piece ends after a newline that doesn't start a fold, so the lines are
    the same as from a single pass.
    """
    start = 0
    while start < len(body):
        match = _LINE_END.search(body, start + _PIECE_BYTES)
        end = match.end() if match else len(body)
        yield from _FOLD.sub(b"", body[start:end]).splitlines()
        start = end


def _to_item(entry: Mapping[str, tuple[str, str]], host: str) -> CanvasDeadline | None:
    """Build the record, or ``None`` if the title or date can't be used."""
    due = _parse_due(*entry.get("DTSTART", ("", "")))
    summary = _unescape(entry.get("SUMMARY", ("", ""))[1])
    match = _COURSE_SUFFIX.fullmatch(summary)
    title, course = match.groups() if match else (summary, None)
    title = _clean(title, _MAX_TITLE_CHARS)
    if due is None or not title:
        return None
    course = _clean(course, _MAX_COURSE_CHARS) if course else None
    item = CanvasDeadline(
        title, course or None, due, _assignment_url(entry, host), _source_id(entry["UID"][1])
    )
    try:
        item.due_at.astimezone(UTC)  # deadline_id needs it
    except OverflowError:  # 9999-12-31 at 11:59 PM Pacific is in year 10000
        return None
    return item


def _source_id(uid: str) -> str:
    """Return ``uid``, or its hash if it isn't one Canvas writes.

    IDs are stored with reminders, and arbitrary feed text must not be.
    """
    if _UID.fullmatch(uid):
        return uid
    return f"event-sha256-{hashlib.sha256(uid.encode()).hexdigest()}"


def _parse_due(params: str, value: str) -> datetime | date | None:
    """Read a ``DTSTART``: a date, or a UTC time converted to Pacific.

    Canvas writes nothing else. A floating time or another zone is
    treated as unreadable rather than guessed at.
    """
    try:
        if re.fullmatch(r"[0-9]{8}", value):
            return datetime.strptime(value, "%Y%m%d").date()
        if re.fullmatch(r"[0-9]{8}T[0-9]{6}Z?", value) and (
            value.endswith("Z") or ";TZID=UTC" in params
        ):
            utc = datetime.strptime(value.rstrip("Z"), "%Y%m%dT%H%M%S").replace(tzinfo=UTC)
            return utc.astimezone(_PACIFIC)
    except (ValueError, OverflowError):
        pass
    return None


def _assignment_url(entry: Mapping[str, tuple[str, str]], host: str) -> str | None:
    """Build the assignment link from ids, so no feed text ends up in it."""
    value = entry.get("URL", ("", ""))[1]
    course, assignment = _COURSE_ID.search(value), _ASSIGNMENT_ID.search(value)
    if course is None or assignment is None:
        return None
    return f"https://{host}/courses/{course[1]}/assignments/{assignment[1]}"


def _unescape(value: str) -> str:
    """Undo iCalendar TEXT escaping."""
    return re.sub(r"\\([\\;,nN])", lambda m: " " if m[1] in "nN" else m[1], value)


def _clean(text: str, limit: int) -> str:
    """Put untrusted text on one line, without control characters, clipped."""
    spaced = "".join(" " if unicodedata.category(c)[0] in "CZ" else c for c in text)
    text = " ".join(spaced.split())
    return text if len(text) <= limit else text[: limit - 1].rstrip() + "…"


class CanvasFeed:
    """Reads the feed at ``url``, which must match :data:`FEED_URL`.

    Owns one ``httpx.AsyncClient``, built on first use. Cancelling a read
    drops its connection and leaves the client usable. Parsing runs in a
    thread that can't be stopped, so a cancelled read may leave one running
    for a few seconds; it holds nothing but the bytes it was given.
    """

    def __init__(
        self,
        url: str,
        *,
        open_transport: Callable[[], httpx.AsyncBaseTransport],
        now: Callable[[], datetime],
    ) -> None:
        self._url = url
        self._open_transport = open_transport
        self._now = now
        self._client: httpx.AsyncClient | None = None
        # httpx logs every request URL at INFO. Adding it twice is a no-op.
        logging.getLogger("httpx").addFilter(_redact_feed_url)

    def _get_client(self) -> httpx.AsyncClient:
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

    async def read(
        self, *, max_bytes: int = MAX_FEED_BYTES, total_s: float = TOTAL_DEADLINE_S
    ) -> CanvasReading:
        """Fetch and parse the feed once.

        Raises :class:`CanvasUnreadableError`, ``ToolRateLimitError`` or
        ``ToolUpstreamError`` if there is nothing to return.
        """
        body, cut = await self._fetch(max_bytes, total_s)
        match = FEED_URL.fullmatch(self._url)
        assert match is not None  # canvas_tools checked it
        feed = await asyncio.to_thread(_parse_feed, body, match["host"].lower())
        if feed is None and cut is None:
            raise CanvasUnreadableError("Canvas didn't return a calendar.")
        if cut is None and feed is not None and not feed.ended:
            cut = "the feed ended early"
        if cut is not None and (feed is None or not feed.entries):
            raise CanvasUnreadableError(f"Couldn't read the Canvas calendar feed: {cut}.")
        assert feed is not None

        gaps = [cut] if cut else []
        if feed.unreadable:
            gaps.append(f"{feed.unreadable} feed entries couldn't be read")
        return CanvasReading(
            retrieved_at=self._now().astimezone(_PACIFIC),
            items=feed.items,
            gaps=tuple(gaps),
            unrecognised=feed.unrecognised,
            repeating=feed.repeating,
        )

    async def _fetch(self, max_bytes: int, total_s: float) -> tuple[bytes, str | None]:
        """GET the feed. Returns what arrived and, if cut short, why.

        Keeps a partial body so the caller can use the entries in it.
        """
        body = bytearray()
        try:
            async with asyncio.timeout(total_s):
                async with self._get_client().stream("GET", self._url) as response:
                    await _check_status(response)
                    async for chunk in response.aiter_bytes():
                        body += chunk
                        if len(body) > max_bytes:
                            del body[max_bytes:]
                            return bytes(body), "the feed is too large"
        except (TimeoutError, httpx.TimeoutException) as exc:
            _log.debug("canvas feed timed out: %s", type(exc).__name__)
            return bytes(body), "Canvas took too long"
        except httpx.RequestError as exc:
            # The class name only: the message can quote the request.
            _log.debug("canvas feed request failed: %s", type(exc).__name__)
            return bytes(body), "the connection failed"
        return bytes(body), None


async def _check_status(response: httpx.Response) -> None:
    """Raise the matching tool error unless the feed was served.

    Canvas answers a dead feed link with 400, and by default throttles
    with a 403 whose body says "Rate Limit Exceeded" rather than a 429.
    """
    code = response.status_code
    if code == 200:
        return
    if code == 429 or (code == 403 and await _says_rate_limited(response)):
        raise ToolRateLimitError("Canvas")
    if code in (400, 401, 403, 404):
        raise ToolUpstreamError(
            "Canvas",
            code,
            "the calendar feed link no longer works. The user needs to copy it again from "
            f"Canvas (Calendar, then Calendar Feed) into {FEED_URL_ENV} in .env, then restart",
        )
    raise ToolUpstreamError("Canvas", code, "it didn't serve the calendar feed")


async def _says_rate_limited(response: httpx.Response) -> bool:
    head = b""
    async for chunk in response.aiter_bytes():
        head += chunk
        if len(head) >= 1000:
            break
    return b"rate limit exceeded" in head[:1000].lower()
