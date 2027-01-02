"""The text prompt used while the heartbeat is on (#170).

``input()`` blocks the event loop, so no scheduled check could run while it
waits, and the terminal owns a half-typed line, so nothing could be printed
without breaking it. ``prompt_toolkit`` solves both. This is the only module
that imports it, and only when a prompt is opened.

With the heartbeat off, or when FRIDAY isn't in a terminal, ``text_loop``
still uses ``input()``.
"""

from __future__ import annotations

import signal
import sys
from collections.abc import Callable
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from prompt_toolkit import PromptSession

_WINDOWS: bool = sys.platform == "win32"

#: What Ctrl+Z types on Windows. A line that starts with it ends the session.
_CTRL_Z = "\x1a"


def _in_terminal() -> bool:
    return all(stream is not None and stream.isatty() for stream in (sys.stdin, sys.stdout))


def open_prompt() -> Prompt | None:
    """The prompt, or None if this isn't a terminal that it can use."""
    if not _in_terminal():
        return None
    try:
        return Prompt()
    except Exception as exc:
        print(
            f"[input] Can't show notices while you type: {type(exc).__name__}. "
            "They come before the next prompt instead."
        )
        return None


class Prompt:
    def __init__(self) -> None:
        from prompt_toolkit import PromptSession
        from prompt_toolkit.key_binding import KeyBindings

        keys = KeyBindings()

        @keys.add("c-c")
        def _interrupt(_event: Any) -> None:
            # Here Ctrl+C is a key, not a signal. Made into one, it takes the
            # same way out as anywhere else (agent.exit_limit, asyncio.Runner).
            signal.raise_signal(signal.SIGINT)

        if _WINDOWS:

            @keys.add("c-z")
            def _end_of_input(event: Any) -> None:
                event.current_buffer.insert_text(_CTRL_Z)

        # The real one: ask() replaces sys.stdout while it waits.
        self._out = sys.stdout
        # Elsewhere Ctrl+Z suspends the process, as it does in input().
        self._session: PromptSession[str] = PromptSession(
            key_bindings=keys, enable_suspend=not _WINDOWS
        )

    async def ask(self, message: str) -> str:
        """Read one line, as ``input()`` does. Raises EOFError at its end."""
        from prompt_toolkit.patch_stdout import patch_stdout

        # Anything else that prints meanwhile goes above the prompt too.
        with patch_stdout():
            line = await self._session.prompt_async(message, handle_sigint=False)
        if _WINDOWS and line.startswith(_CTRL_Z):
            raise EOFError
        return line

    async def print_above(self, text: str, printed: Callable[[], None]) -> None:
        """Print ``text`` above the prompt and draw the typed text again.

        ``printed`` is called at once after the text is out, so the caller
        knows it even if it is cancelled while the prompt is redrawn.
        """
        from prompt_toolkit.application import run_in_terminal

        def write() -> None:
            print(text, file=self._out, flush=True)
            printed()

        await run_in_terminal(write)
