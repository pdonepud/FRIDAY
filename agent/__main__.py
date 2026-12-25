"""Entry point for `python -m agent`."""

import asyncio
import sys

from agent.loop import run

#: Conventional exit code for a process ended by Ctrl+C (128 + SIGINT).
_EXIT_INTERRUPTED = 130


def main() -> int:
    """Run FRIDAY and return the process exit code.

    ``asyncio.run()`` raises ``KeyboardInterrupt`` when Ctrl+C ends the
    session. By then it has cancelled the loops and waited for their
    cleanup, and the session save still runs from ``atexit``, so there is
    nothing left to do but exit without a traceback (#137).
    """
    try:
        return asyncio.run(run())
    except KeyboardInterrupt:
        return _EXIT_INTERRUPTED


if __name__ == "__main__":
    sys.exit(main())
