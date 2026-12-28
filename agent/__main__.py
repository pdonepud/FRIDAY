"""Entry point for `python -m agent`."""

import asyncio
import sys

from agent.loop import run
from agent.sigint import EXIT_INTERRUPTED, hold_sigint


def main() -> int:
    """Run FRIDAY and return the process exit code.

    The code is ``run()``'s own when it returns, and 130 when Ctrl+C ends
    the session (``runner.run()`` raises ``KeyboardInterrupt``).

    Either way ``runner.close()`` then cancels what is left and waits for
    its cleanup, which after a Ctrl+C includes ``registry.aclose()``.
    Presses are held during that wait, so they neither cut it short nor
    change the exit code (#143). ``run()`` saves the session before that
    cleanup (#149); ``atexit`` does it if that save failed.
    """
    code = EXIT_INTERRUPTED
    try:
        with asyncio.Runner() as runner:
            try:
                code = runner.run(run())
            finally:
                with hold_sigint():
                    runner.close()
    except KeyboardInterrupt:
        # Ctrl+C ended the session, or was pressed after the hold ran
        # out. ``code`` is already right for both.
        pass
    return code


if __name__ == "__main__":
    sys.exit(main())
