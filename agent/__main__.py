"""Entry point for `python -m agent`."""

import asyncio
import sys

from agent.loop import run
from agent.sigint import EXIT_INTERRUPTED, hold_sigint


def main() -> int:
    """Run FRIDAY and return the process exit code.

    When Ctrl+C ends the session, ``runner.run()`` raises
    ``KeyboardInterrupt``. ``runner.close()`` then cancels the loops and
    waits for their cleanup, including ``registry.aclose()``. Further
    presses are held during that wait so they cannot cut it short (#143).
    The session save runs from ``atexit`` (#137).
    """
    try:
        with asyncio.Runner() as runner:
            try:
                return runner.run(run())
            except KeyboardInterrupt:
                with hold_sigint():
                    runner.close()
                return EXIT_INTERRUPTED
    except KeyboardInterrupt:
        # Pressed after the hold ran out, or while closing after a
        # normal exit.
        return EXIT_INTERRUPTED


if __name__ == "__main__":
    sys.exit(main())
