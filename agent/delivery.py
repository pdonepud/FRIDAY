"""Prints notices in text mode (ADR-0011 Decisions 4 and 5, #170).

Urgent reminders are printed at once, everything else before the next
prompt. Each notice is claimed, printed and only then marked as announced,
so a crash can repeat one but never lose it.

Nothing here calls :meth:`~agent.job_store.JobStore.beat`. That would store
the time of delivery, and for the briefing that gives the leave-by time
away. If the last beat is old, for example after a sleep, a claim is refused
and the notice waits for the heartbeat.

Quiet hours and away come with #171.
"""

from __future__ import annotations

import asyncio
import logging
from collections.abc import Awaitable, Callable
from datetime import UTC, datetime, timedelta
from typing import Final

from agent.job_store import JobStore, Notice
from agent.notices import notice_text

_log = logging.getLogger("agent.delivery")

#: How long before a deadline its reminder is due (Decision 11).
_REMIND_BEFORE: Final[timedelta] = timedelta(hours=4)

#: Longest time that notices may hold up the prompt.
_BEFORE_PROMPT_S: Final[float] = 1.0

#: Longest time between two looks at the store while the prompt is open. A
#: held reminder can become urgent without a signal.
_CHECK_S: Final[float] = 60.0

#: Prints the text, and calls the function right after.
Show = Callable[[str, Callable[[], None]], Awaitable[None]]


def reminder_time(due_at: datetime) -> datetime:
    """When the reminder for a deadline is due. #171 adds quiet hours."""
    return due_at - _REMIND_BEFORE


def is_urgent(notice: Notice, now: datetime) -> bool:
    """Whether ``notice`` may be announced without waiting for the user.

    Only code decides this, at the moment of delivery (Decision 4).
    """
    return (
        notice.kind == "due_soon"
        and notice.due_at is not None
        and reminder_time(notice.due_at) <= now < notice.due_at
    )


def _line(notice: Notice) -> str:
    text = f"[notice] #{notice.id}: {notice_text(notice)}"
    if notice.kind in ("due_soon", "deadline_passed"):
        text += " | FRIDAY can't see whether it was handed in"
    return text


async def _print(text: str, printed: Callable[[], None]) -> None:
    print(text, flush=True)
    printed()


class TextDelivery:
    """Delivers the notices in ``store``. One pass at a time."""

    def __init__(
        self, store: JobStore, now: Callable[[], datetime] = lambda: datetime.now(UTC)
    ) -> None:
        self._store = store
        self._now = now
        self._new = asyncio.Event()
        #: Printed in this session. One that is still held couldn't be marked.
        self._printed: set[int] = set()

    def signal(self) -> None:
        """Look at the store now: there may be new notices."""
        self._new.set()

    async def before_prompt(self) -> None:
        """Print everything that is held. The rest waits if this takes long."""
        try:
            async with asyncio.timeout(_BEFORE_PROMPT_S):
                await self._deliver(_print, urgent_only=False)
        except TimeoutError:
            _log.info("notices took too long and wait for the next prompt")

    async def while_waiting(self, show: Show) -> None:
        """Print urgent reminders while the prompt is open, until cancelled."""
        while True:
            self._new.clear()
            await self._deliver(show, urgent_only=True)
            try:
                # Not wait_for(), which can swallow a cancel in Python 3.11.
                async with asyncio.timeout(_CHECK_S):
                    await self._new.wait()
            except TimeoutError:
                pass

    async def _deliver(self, show: Show, *, urgent_only: bool) -> None:
        """One pass. A failure leaves the rest for the next one."""
        try:
            await self._store.mark_passed_deadlines(self._now())
            for notice in await self._store.list_notices():
                if notice.id in self._printed:
                    await self._mark_again(notice.id)
                elif notice.kind == "briefing":
                    pass  # its text isn't stored, so #173 has to deliver it
                elif not urgent_only or is_urgent(notice, self._now()):
                    await self._announce(notice, show)
        except Exception as exc:
            # If the database is gone, the heartbeat stops and says so.
            _log.info("can't deliver notices: %s", type(exc).__name__)

    async def _announce(self, notice: Notice, show: Show) -> None:
        # A pass that was cut off may have left our own claim, and the store
        # would refuse a second one.
        await self._store.release_notice(notice.id)
        if not await self._store.claim_notice(notice.id, self._now()):
            return
        if notice.kind == "due_soon" and notice.due_at <= self._now():
            # It passed just now. The next pass says that instead.
            await self._store.release_notice(notice.id)
            return
        await show(_line(notice), lambda: self._printed.add(notice.id))
        await self._store.mark_announced(notice.id, self._now())

    async def _mark_again(self, notice_id: int) -> None:
        """Mark a notice that was printed, without printing it again."""
        if await self._store.mark_announced(notice_id, self._now()):
            return
        if await self._store.claim_notice(notice_id, self._now()):
            await self._store.mark_announced(notice_id, self._now())
