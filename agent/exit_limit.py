"""Ends the process when something won't let it exit (#168).

Python waits for every task and worker thread before it exits, and can't
stop one that ignores it. A scheduled job can be stuck like that, for
example in a DNS lookup. So when the heartbeat ran, the process is ended

* :data:`AFTER_RUN_S` after ``run()`` has finished, or
* :data:`TOTAL_S` after the Ctrl+C that ended the session, if that is
  sooner, whatever is still going on.

Before that, the session is saved if it wasn't, memory writes are waited
for and the output is flushed. None of these can hold up the exit past
:data:`TOTAL_S`.

There is one limit per process. Every function here does nothing until
:func:`begin` is called, so nothing changes with the heartbeat off.
"""

from __future__ import annotations

import os
import signal
import sys
import threading
from collections.abc import Callable
from time import monotonic
from typing import Any, Final

from agent.sigint import EXIT_INTERRUPTED, SigintHold

#: Longest time from Ctrl+C to the end of the process.
TOTAL_S: Final[float] = 10.0

#: Longest time from the end of ``run()`` to the end of the process.
AFTER_RUN_S: Final[float] = 3.0

#: Kept free before ``TOTAL_S`` for the last work, and of that for the flush.
_LAST_WORK_S: Final[float] = 1.0
_FLUSH_S: Final[float] = 0.3


class _ExitLimit:
    def __init__(self, save: Callable[[], bool], wait_for_writers: Callable[[float], object]):
        self._save = save
        self._wait_for_writers = wait_for_writers
        self._run_ended = threading.Event()
        self._ends_at: float | None = None
        self._previous: Callable[..., Any] | None = None
        self._writers_held: object = None
        self.pressed_at: float | None = None
        self.saved = False
        self.code = EXIT_INTERRUPTED
        self.code_is_final = False
        self.cleanup_hold: SigintHold | None = None

    # -- When Ctrl+C was pressed -------------------------------------------

    def watch_ctrl_c(self) -> None:
        """Note the time of a press, then do what the handler did before."""
        installed = signal.getsignal(signal.SIGINT)
        if threading.current_thread() is threading.main_thread() and callable(installed):
            self._previous = installed
            signal.signal(signal.SIGINT, self._on_sigint)

    def _on_sigint(self, signum: int, frame: Any) -> None:
        if self.pressed_at is None:
            self.pressed_at = monotonic()
        assert self._previous is not None
        self._previous(signum, frame)

    def unwatch_ctrl_c(self) -> None:
        """Call after ``Runner.run()``. Its own handler is no use any more."""
        if signal.getsignal(signal.SIGINT) == self._on_sigint:
            signal.signal(signal.SIGINT, signal.default_int_handler)

    # -- The limit ---------------------------------------------------------

    def arm(self) -> None:
        if self._ends_at is None:
            start = monotonic() if self.pressed_at is None else self.pressed_at
            self._ends_at = start + TOTAL_S
            # A daemon, so that it never delays the exit itself.
            threading.Thread(target=self._guard, name="exit-limit", daemon=True).start()

    def run_ended(self) -> None:
        self._run_ended.set()

    def _guard(self) -> None:
        assert self._ends_at is not None
        last_work_at = self._ends_at - _LAST_WORK_S
        if self._run_ended.wait(max(0.0, last_work_at - monotonic())):
            left = min(AFTER_RUN_S, last_work_at - monotonic())
            threading.Event().wait(max(0.0, left))
        # Each in a thread of its own, because each of them can block. So
        # can logging, if nothing reads stderr: don't log in this thread.
        _call_until(self._finish_writes, self._ends_at - _FLUSH_S)
        _call_until(_flush, self._ends_at)
        _end_process(self._exit_code())

    def _exit_code(self) -> int:
        hold = self.cleanup_hold
        if not self.code_is_final and hold is not None and hold.pressed:
            return EXIT_INTERRUPTED
        return self.code

    def _finish_writes(self) -> None:
        if not self.saved:
            self._save()
        assert self._ends_at is not None
        # Kept, because it stops new writes until the process is gone.
        self._writers_held = self._wait_for_writers(self._ends_at - _FLUSH_S - monotonic())


def _call_until(function: Callable[[], None], give_up_at: float) -> None:
    thread = threading.Thread(target=function, daemon=True)
    thread.start()
    thread.join(max(0.0, give_up_at - monotonic()))


def _flush() -> None:
    for stream in (sys.stdout, sys.stderr):
        try:
            stream.flush()
        except (AttributeError, OSError, ValueError):
            pass  # no such stream, or it is closed


def _end_process(code: int) -> None:
    os._exit(code)


_limit: _ExitLimit | None = None


def begin(save: Callable[[], bool], wait_for_writers: Callable[[float], object]) -> None:
    """Turn the limit on for this process, and watch for Ctrl+C.

    ``save`` saves the session. ``wait_for_writers`` gets the seconds it
    may take, and returns something to keep until the process ends.
    """
    global _limit
    _limit = _ExitLimit(save, wait_for_writers)
    _limit.watch_ctrl_c()


def session_goes_on() -> None:
    """An earlier Ctrl+C only stopped a turn, so forget when it was."""
    if _limit is not None:
        _limit.pressed_at = None


def session_ends(code: int = EXIT_INTERRUPTED) -> None:
    """Start the clock. ``code`` is the exit code as far as it is known."""
    if _limit is not None:
        if not _limit.code_is_final:
            _limit.code = code
        _limit.arm()


def cleanup_starts(hold: SigintHold) -> None:
    """Give the hold around ``run()``'s cleanup.

    A press during it makes the exit code 130. If the cleanup is stuck,
    ``run()`` can't return that itself.
    """
    if _limit is not None:
        _limit.cleanup_hold = hold


def session_saved() -> None:
    """Call when the save worked. Otherwise it is tried once more at the end."""
    if _limit is not None:
        _limit.saved = True


def run_ended() -> None:
    """Call when ``run()`` has finished all its cleanup."""
    if _limit is not None:
        _limit.run_ended()


def runner_returned(code: int) -> None:
    """Call in ``main()`` after ``Runner.run()``, before closing the runner."""
    if _limit is not None:
        _limit.unwatch_ctrl_c()
        session_ends(code)
        # After a second Ctrl+C, run() is still to clean up, and its own
        # code no longer counts.
        _limit.code_is_final = True
