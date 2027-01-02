"""Reading and changing notices, for the tool and the command line (#169).

Fixed wording (ADR-0011 Decision 7) and the "mute for now" switch. Titles
and courses were written by other people, so they are cleaned and quoted
wherever they are shown.
"""

from __future__ import annotations

import json
import unicodedata
from collections.abc import Iterable
from dataclasses import dataclass
from datetime import datetime
from typing import Final, Literal, get_args
from zoneinfo import ZoneInfo

from agent.job_store import JobStore, Notice, NoticeStatus

__all__ = [
    "ALL",
    "CURRENT",
    "Change",
    "Mute",
    "change_notices",
    "clean",
    "notice_line",
    "notice_text",
]

#: What "my notices" means. A missed briefing stays listed until the store's
#: 30-day cleanup, because it can't be dismissed.
CURRENT: Final[tuple[NoticeStatus, ...]] = ("held", "announced", "missed")
ALL: Final[tuple[NoticeStatus, ...]] = get_args(NoticeStatus)

_PACIFIC: Final[ZoneInfo] = ZoneInfo("America/Los_Angeles")
_MAX_QUOTED: Final[int] = 100
_MAX_ID: Final[int] = 2**63 - 1  # SQLite's largest integer

#: Characters that reorder the text around them, so that it reads as
#: something else.
_DIRECTION: Final[frozenset[str]] = frozenset(
    {"LRE", "RLE", "LRO", "RLO", "PDF", "LRI", "RLI", "FSI", "PDI"}
)

_STATUS: Final[dict[NoticeStatus, str]] = {
    "held": "not announced yet",
    "announced": "announced",
    "dismissed": "dismissed",
    "expired": "expired",
    "missed": "missed",
}


class Mute:
    """Whether spoken notices are off. Not saved: a restart clears "for now".

    ``always`` is the user's permanent setting, which unmuting can't change.
    """

    def __init__(self, *, always: bool = False) -> None:
        self.always = always
        self.for_now = False

    @property
    def on(self) -> bool:
        return self.always or self.for_now


def clean(text: str) -> str:
    """Replace what could move the cursor, break the line or reorder text."""
    return "".join(
        "?"
        if unicodedata.category(ch) in ("Cc", "Zl", "Zp")
        or unicodedata.bidirectional(ch) in _DIRECTION
        else ch
        for ch in text
    )


def _quote(text: str) -> str:
    if len(text) > _MAX_QUOTED:
        text = text[: _MAX_QUOTED - 1] + "…"
    return json.dumps(clean(text), ensure_ascii=False)


def _when(at: datetime) -> str:
    at = at.astimezone(_PACIFIC)
    clock = f"{at.hour % 12 or 12}:{at.minute:02d} {'AM' if at.hour < 12 else 'PM'} {at:%Z}"
    return f"{at:%a %b} {at.day}, {clock}"


def notice_text(notice: Notice) -> str:
    """What a notice says, on one line, whatever its title contains."""
    if notice.kind == "briefing":
        return f"Morning briefing for {notice.created}"
    if notice.kind == "source_failed":
        state = "It works again now" if notice.recovered else "It hasn't worked since"
        return f"FRIDAY couldn't check {notice.source} ({notice.code}). {state}"
    course = "course unknown" if notice.course is None else _quote(notice.course)
    label = "Deadline passed" if notice.kind == "deadline_passed" else "Due"
    return f"{label} {_when(notice.due_at)} | {_quote(notice.title)} | {course}"


def notice_line(notice: Notice) -> str:
    """One notice in a list, with its number and status."""
    return f"#{notice.id} | {_STATUS[notice.status]} | {notice_text(notice)}"


@dataclass(frozen=True)
class Change:
    """What happened to one notice."""

    id: int
    #: True if the notice is now as the user asked, even if it already was.
    ok: bool
    text: str


async def change_notices(
    store: JobStore, action: Literal["dismiss", "restore"], ids: Iterable[int], now: datetime
) -> list[Change]:
    """Dismiss or restore each notice, then report what the store holds.

    Each notice is its own transaction. If the store fails partway, the
    earlier changes stay, and repeating the call is safe.
    """
    ids = list(dict.fromkeys(ids))
    changed = set()
    for notice_id in ids:
        if not 0 < notice_id <= _MAX_ID:
            continue
        if action == "dismiss":
            done = await store.dismiss_notice(notice_id, now)
        else:
            done = await store.restore_notice(notice_id)
        if done:
            changed.add(notice_id)
    found = {notice.id: notice for notice in await store.list_notices(ALL)}
    return [_report(action, i, found.get(i), i in changed) for i in ids]


def _report(action: str, notice_id: int, notice: Notice | None, changed: bool) -> Change:
    if notice is None:
        return Change(notice_id, False, f"There is no notice #{notice_id}.")
    line = notice_line(notice)
    if action == "dismiss" and notice.status == "dismissed":
        text = f"{'Dismissed' if changed else 'Already dismissed'}: {line}."
        if notice.kind in ("due_soon", "deadline_passed"):
            text += " There will be no more reminders for this deadline."
        return Change(notice_id, True, text)
    if action == "restore" and notice.status in ("held", "announced"):
        text = f"{'Restored' if changed else 'Not dismissed, so nothing to restore'}: {line}."
        if changed and notice.status == "held":
            text += " It will still be announced."
        elif changed:
            text += " It was announced before, so it is only listed again."
        return Change(notice_id, True, text)
    status = _STATUS[notice.status]
    return Change(notice_id, False, f"Can't {action} notice #{notice_id}: it is {status}.")
