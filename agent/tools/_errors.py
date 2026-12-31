"""Typed exceptions raised by tools and translated by the registry.

Per ADR-0008 Decision 9, every tool failure is turned into a
``ToolResult(is_error=True, content=...)`` at the registry's dispatch
boundary so the model always sees a ``tool_result`` and role
alternation holds. These are the five exception types tools raise plus
one seam-side invariant class.

Each tool's :meth:`agent.tools.Tool.run` is responsible for catching
its concrete transport library's errors (``httpx.ConnectError``,
``requests.ConnectionError``, …) and re-raising as one of these
agent-owned types with the service name attached. That keeps
``agent/tools/_registry`` library-agnostic — it never imports httpx —
and mirrors the discipline that puts :class:`agent.claude.NetworkError`
around :class:`httpx2.TransportError`.

:class:`ToolRoundInvariantError` lives here even though only the LLM
seam raises it (ADR-0008 Decision 3): declaring it alongside the other
tool exceptions keeps the ``agent.tools.*`` import surface stable for
the seam PR (#121). This scaffolding never raises it.
"""

from __future__ import annotations

__all__ = [
    "ToolError",
    "ToolInputError",
    "ToolRateLimitError",
    "ToolRefusedError",
    "ToolRoundInvariantError",
    "ToolTimeLimitError",
    "ToolTransportError",
    "ToolUpstreamError",
]


class ToolError(Exception):
    """Base class for every tool-raised exception the registry handles."""


class ToolInputError(ToolError):
    """The model passed an invalid or missing field.

    Mapped by dispatch to ``"Bad input: <field> <reason>"`` with
    ``is_error=True``. The model typically self-corrects on the next
    round, so the message is phrased for the model, not the user.
    """

    def __init__(self, field: str, reason: str) -> None:
        super().__init__(f"{field}: {reason}")
        self.field = field
        self.reason = reason


class ToolTransportError(ToolError):
    """Connection failed, DNS failed, or the response stream dropped mid-read.

    Mapped by dispatch to ``"Couldn't reach <service>"``. The ``detail``
    is only emitted to DEBUG logs — the user-facing (model-facing)
    content stays short and generic.
    """

    def __init__(self, service: str, detail: str = "") -> None:
        super().__init__(f"{service}: {detail}" if detail else service)
        self.service = service
        self.detail = detail


class ToolUpstreamError(ToolError):
    """The upstream service answered with a 4xx/5xx status.

    Mapped by dispatch to ``"<service> returned <code>: <message>"``.
    """

    def __init__(self, service: str, code: int, message: str) -> None:
        super().__init__(f"{service} {code}: {message}")
        self.service = service
        self.code = code
        self.message = message


class ToolRateLimitError(ToolError):
    """The upstream service returned HTTP 429 (or an equivalent soft limit).

    Mapped by dispatch to ``"<service> rate-limited"``. Kept distinct
    from :class:`ToolUpstreamError` because the model should back off,
    not retry on different inputs.
    """

    def __init__(self, service: str) -> None:
        super().__init__(f"{service} rate-limited")
        self.service = service


class ToolTimeLimitError(ToolError):
    """The call ran past its ``ToolSpec.timeout_s``.

    Raised by the registry, not by tools. Mapped by dispatch to
    ``"Timed out after <N>s"``.
    """

    def __init__(self, seconds: float) -> None:
        super().__init__(f"timed out after {seconds:g}s")
        self.seconds = seconds


class ToolRefusedError(Exception):
    """The registry won't run this tool, or a job went over its limits.

    ``code`` is a fixed identifier: ``unavailable``, ``not_read_only``,
    ``needs_confirmation``, ``no_typed_read`` or ``too_many_requests``.

    Deliberately NOT a :class:`ToolError`, so that a reader which handles
    those doesn't treat a refusal as a failed source.
    """

    def __init__(self, tool: str, code: str) -> None:
        super().__init__(f"{tool}: {code}")
        self.tool = tool
        self.code = code


class ToolRoundInvariantError(Exception):
    """Reserved for the seam (ADR-0008 Decision 3 defensive guard).

    Raised only if the Anthropic response carries a ``tool_use`` block
    despite ``tool_choice={"type": "none"}`` on the request — a case the
    API spec says cannot happen. Declared in ``agent.tools._errors`` so
    the seam PR (#121) can import it alongside the dispatch types
    without reaching across modules. Never raised by dispatch itself.

    Deliberately NOT a :class:`ToolError` subclass: dispatch's generic
    exception handling must not catch it.
    """
