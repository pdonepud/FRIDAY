"""Entry point for `python -m agent`."""

import asyncio
import sys

from agent.loop import run

#: Conventional exit code for a process ended by Ctrl+C (128 + SIGINT).
_EXIT_INTERRUPTED = 130


def main() -> int:
    """Run FRIDAY and return the process exit code.

    When Ctrl+C ends the session, ``asyncio.run()`` raises
    ``KeyboardInterrupt`` after cancelling the loops and waiting for their
    cleanup. A further Ctrl+C during that cleanup can interrupt
    ``registry.aclose()``; the registry holds no tools today, so that has
    no effect. The session save still runs from ``atexit`` (#137).
    """
    try:
        return asyncio.run(run())
    except KeyboardInterrupt:
        return _EXIT_INTERRUPTED


if __name__ == "__main__":
    sys.exit(main())
