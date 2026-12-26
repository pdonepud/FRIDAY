"""Hold Ctrl+C while shutdown work finishes (#143).

``asyncio.Runner`` turns the first Ctrl+C into a cancel of the main task.
The next one raises ``KeyboardInterrupt`` out of the event loop, and the
runner then cancels every task, shielded ones included. So neither
``asyncio.shield`` nor a retry can protect an ``await`` during shutdown:
the signal itself has to wait.
"""

from __future__ import annotations

import contextlib
import signal
import threading
import time
from collections.abc import Callable, Iterator
from dataclasses import dataclass
from typing import Any, Final

#: Conventional exit code for a process ended by Ctrl+C (128 + SIGINT).
EXIT_INTERRUPTED: Final[int] = 130

#: Longest time a hold ignores Ctrl+C. Only a ceiling: a hold ends as
#: soon as the work inside it does.
SIGINT_HOLD_CEILING_S: Final[float] = 10.0


@dataclass
class SigintHold:
    """What happened during a :func:`hold_sigint` block."""

    #: Ctrl+C was pressed at least once.
    pressed: bool = False


@dataclass(eq=False)
class _ActiveHold:
    """A running hold: its handler, and the one from before any hold."""

    handler: Callable[..., Any]
    original: Callable[..., Any]


#: Holds that have not ended, oldest first. Main thread only.
_active: list[_ActiveHold] = []


@contextlib.contextmanager
def hold_sigint(ceiling_s: float = SIGINT_HOLD_CEILING_S) -> Iterator[SigintHold]:
    """Record Ctrl+C instead of acting on it while the block runs.

    After ``ceiling_s``, presses go to the original handler again, the
    one from before any hold, so work that is stuck can still be
    interrupted.

    Holds may overlap and end in any order. The newest one still running
    is installed. When it ends, the next newest takes over again, and
    after the last one the original handler is back. A hold that has ended
    is never put back, and a handler that something else has installed in
    the meantime is left alone.

    Does nothing off the main thread, where Python does not allow signal
    handlers, or when there is no Python handler to put back.
    """
    hold = SigintHold()
    installed = signal.getsignal(signal.SIGINT)
    if threading.current_thread() is not threading.main_thread() or not callable(installed):
        yield hold
        return

    original = next((h.original for h in _active if h.handler is installed), installed)
    ends_at = time.monotonic() + ceiling_s

    def _on_sigint(signum, frame) -> None:
        hold.pressed = True
        if time.monotonic() >= ends_at:
            original(signum, frame)

    entry = _ActiveHold(_on_sigint, original)
    _active.append(entry)
    try:
        signal.signal(signal.SIGINT, _on_sigint)
        yield hold
    finally:
        _active.remove(entry)
        # Not installed: a newer hold took over and is still running.
        # main()'s starts before run()'s ends if a stuck close outlasts it.
        if signal.getsignal(signal.SIGINT) is _on_sigint:
            # Same original: nothing else was installed in between.
            beneath = (h.handler for h in reversed(_active) if h.original is original)
            signal.signal(signal.SIGINT, next(beneath, original))
