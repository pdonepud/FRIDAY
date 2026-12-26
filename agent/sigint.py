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
from collections.abc import Iterator
from dataclasses import dataclass
from typing import Final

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


@contextlib.contextmanager
def hold_sigint(ceiling_s: float = SIGINT_HOLD_CEILING_S) -> Iterator[SigintHold]:
    """Record Ctrl+C instead of acting on it while the block runs.

    After ``ceiling_s``, presses go to the previous handler again, so
    work that is stuck can still be interrupted. The previous handler is
    put back on every exit, unless something else has replaced ours in
    the meantime.

    Does nothing off the main thread, where Python does not allow signal
    handlers, or when there is no Python handler to put back.
    """
    hold = SigintHold()
    previous = signal.getsignal(signal.SIGINT)
    if threading.current_thread() is not threading.main_thread() or not callable(previous):
        yield hold
        return

    ends_at = time.monotonic() + ceiling_s

    def _on_sigint(signum, frame) -> None:
        hold.pressed = True
        if time.monotonic() >= ends_at:
            previous(signum, frame)

    try:
        signal.signal(signal.SIGINT, _on_sigint)
        yield hold
    finally:
        # When a stuck close outlasts run()'s hold, main()'s hold starts
        # before run()'s ends. Restoring here would then undo main()'s.
        if signal.getsignal(signal.SIGINT) is _on_sigint:
            signal.signal(signal.SIGINT, previous)
