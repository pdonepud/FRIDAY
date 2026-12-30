"""Stop tests from reaching Anthropic, Deepgram, ElevenLabs, Canvas, Yahoo or Geoapify.

``tests/conftest.py`` applies the guard to every test in the pytest
process. Monkeypatches do not cross into a subprocess, so a child script
calls :func:`install_in_child` itself, before it runs agent code.

The guard replaces the names the seams use to reach a provider. A test
that patches the same name, or the seam's ``_get_client``, overrides it
as usual.
"""

from __future__ import annotations

import importlib
import os
import sys
from collections.abc import Callable
from types import ModuleType

#: Exit code of a child killed by the guard.
CHILD_EXIT_CODE = 97

#: Nothing listens on the discard port, so a stray client is refused locally.
DEAD_URL = "http://127.0.0.1:9"


class UnmockedNetworkError(RuntimeError):
    """A test tried to use a real provider client."""

    def __init__(self, provider: str) -> None:
        super().__init__(f"unmocked {provider} client in a test; patch the seam")


def voice_seams() -> list[tuple[ModuleType, str, str]]:
    """Return ``(module, attribute, provider)`` for the importable voice seams.

    ``agent.stt`` pulls in ``sounddevice``, which fails at import when
    PortAudio cannot load. The guard runs for every test, so it skips a
    seam that cannot be imported: nothing in that process can use it, and
    only the tests that need it should fail.

    Catches ``Exception`` because ``sounddevice`` raises ``OSError`` when
    the library is missing but ``PortAudioError``, a direct ``Exception``
    subclass, when it fails to initialize (the October 2026 CI image).
    """
    seams = []
    for name, attr, provider in (
        ("agent.stt", "AsyncDeepgramClient", "Deepgram"),
        ("agent.tts", "ws_connect", "ElevenLabs"),
    ):
        try:
            module = importlib.import_module(name)
        except Exception:
            continue
        seams.append((module, attr, provider))
    return seams


def targets() -> list[tuple[ModuleType | type, str, str]]:
    """Return ``(owner, attribute, provider)`` for each seam's way out.

    Yahoo is blocked in ``curl_cffi``, not in ``agent.tools.stocks``: every
    request yfinance makes ends up in ``Session.request``, including one
    made with a session of its own.
    """
    import curl_cffi.requests

    import agent.claude
    import agent.tools.canvas
    import agent.tools.commute

    return [
        (agent.claude, "AsyncAnthropic", "Anthropic"),
        (agent.tools.canvas, "AsyncHTTPTransport", "Canvas"),
        (agent.tools.commute, "AsyncHTTPTransport", "Geoapify"),
        (curl_cffi.requests.Session, "request", "Yahoo"),
        *voice_seams(),
    ]


def blocker(provider: str, on_attempt: Callable[[str], None]) -> Callable[..., None]:
    """Return a stand-in that calls ``on_attempt(provider)`` when used."""

    def _blocked(*_args: object, **_kwargs: object) -> None:
        on_attempt(provider)

    return _blocked


def install_in_child() -> None:
    """Make a real client kill this process with :data:`CHILD_EXIT_CODE`.

    Exits rather than raises: ``text_loop`` catches ``Exception``, so a
    raised error could end in a normal exit code.
    """

    def _die(provider: str) -> None:
        print(UnmockedNetworkError(provider), file=sys.stderr, flush=True)
        os._exit(CHILD_EXIT_CODE)

    for module, attr, provider in targets():
        setattr(module, attr, blocker(provider, _die))
