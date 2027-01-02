"""Starts and stops the heartbeat with FRIDAY (ADR-0011 Decisions 1 and 10).

``run()`` in :mod:`agent.loop` calls this. It is off unless
``FRIDAY_HEARTBEAT_ENABLED`` turns it on, and then nothing that goes wrong
here reaches the conversation: it prints one ``[jobs]`` line instead.
"""

from __future__ import annotations

import asyncio
import os
from collections.abc import Callable, Mapping, Sequence
from datetime import UTC, datetime
from typing import Final

from agent.heartbeat import Heartbeat, Job, SystemClock
from agent.job_store import JobStore, open_job_store
from agent.tools import ToolRegistry

ENABLED_ENV: Final[str] = "FRIDAY_HEARTBEAT_ENABLED"
_ON: Final[frozenset[str]] = frozenset({"1", "true", "yes", "on"})

#: Longest wait for another process's lock on ``jobs.db`` at startup.
_OPEN_LOCK_WAIT_S: Final[float] = 1.0

#: Longest wait for the heartbeat to stop. Closing the tools may need the
#: rest of the time that Ctrl+C is held.
_STOP_S: Final[float] = 1.0

_OFF: Final[str] = "Reminders and the briefing are off for now. Everything else works."


async def open_jobs(env: Mapping[str, str] | None = None) -> JobStore | None:
    """Open ``jobs.db`` if the setting is on. None means no heartbeat.

    With the setting off, no file is opened or created.
    """
    value = ((os.environ if env is None else env).get(ENABLED_ENV) or "").strip().lower()
    if not value:
        return None
    if value not in _ON:
        print(f"[jobs] {ENABLED_ENV} isn't 1, true, yes or on. {_OFF}")
        return None
    try:
        return await open_job_store(now=datetime.now(UTC), lock_wait_s=_OPEN_LOCK_WAIT_S)
    except Exception as exc:
        print(f"[jobs] Can't open the job database: {type(exc).__name__}. {_OFF}")
        return None


def scheduled_jobs(registry: ToolRegistry) -> Sequence[Job]:
    """The jobs to run. None yet: #172 and #173 add them."""
    return ()


def start_heartbeat(
    store: JobStore, registry: ToolRegistry, on_notices: Callable[[], None]
) -> asyncio.Task[None] | None:
    """Run the heartbeat beside the conversation. None if it can't start.

    ``on_notices`` is called after notices were stored.
    """
    try:
        heartbeat = Heartbeat(store, SystemClock(), scheduled_jobs(registry), on_notices)
    except Exception as exc:
        print(f"[jobs] Can't start: {type(exc).__name__}. {_OFF}")
        return None
    return asyncio.create_task(_run(heartbeat), name="heartbeat")


async def _run(heartbeat: Heartbeat) -> None:
    """Returns only if the heartbeat gave up."""
    try:
        reason = await heartbeat.run()
    except Exception as exc:
        reason = f"unexpected {type(exc).__name__}"
    print(f"[jobs] Stopped: {reason}. {_OFF}")


async def stop_heartbeat(task: asyncio.Task[None] | None) -> bool:
    """Cancel the heartbeat and wait at most :data:`_STOP_S` for it to end.

    Returns whether a cancel of the caller was absorbed. After Ctrl+C at
    the text prompt one is still pending, and it would cut off this wait
    and the cleanup that comes after it (#182).
    """
    if task is None:
        return False
    # A second cancel would interrupt the release of the claims. The runner
    # has sent the first one already if Ctrl+C was pressed twice.
    if not task.cancelling():
        task.cancel()
    loop = asyncio.get_running_loop()
    give_up_at = loop.time() + _STOP_S
    absorbed = False
    try:
        # The wait below is skipped if the heartbeat has already stopped.
        await asyncio.sleep(0)
    except asyncio.CancelledError:
        absorbed = True
    while not task.done() and (left := give_up_at - loop.time()) > 0:
        try:
            await asyncio.wait({task}, timeout=left)
        except asyncio.CancelledError:
            absorbed = True
    return absorbed
