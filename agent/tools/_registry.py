"""Tool registry, dispatch, and the public tool-facing types (ADR-0008).

:class:`ToolSpec`, the :class:`Tool` Protocol, :class:`ToolResult`, and
:class:`ToolRegistry` live here. The seam PR (#121) will import
:meth:`ToolRegistry.dispatch` and :meth:`ToolRegistry.spec_for_claude`;
concrete tools (Canvas, stocks, traffic) will supply the
:class:`Tool`-shaped instances the registry wraps.

## Error mapping (ADR-0008 Decision 9)

Every call to :meth:`ToolRegistry.dispatch` returns a
:class:`ToolResult` — tool failures are translated at this boundary so
the LLM seam always has a ``tool_result`` block to send back and role
alternation holds across tool rounds. The mapping, in exception order:

* :class:`agent.tools.ToolTimeLimitError`, from :func:`within_time_limit` →
  ``"Timed out after Ns"``, ``is_error=True``.
* ``TimeoutError`` from the tool's own code → the
  "crash" row — ``"Tool crashed: TimeoutError"``, stack logged.
* :class:`agent.tools.ToolInputError` → ``"Bad input: <field> <reason>"``.
* :class:`agent.tools.ToolRateLimitError` → ``"<service> rate-limited"``.
* :class:`agent.tools.ToolUpstreamError` →
  ``"<service> returned <code>: <message>"``.
* :class:`agent.tools.ToolTransportError` →
  ``"Couldn't reach <service>"`` (``detail`` goes to DEBUG, not
  user-facing).
* Anything else `Exception`-rooted → ``"Tool crashed: <class>"`` with
  the full stack via :meth:`logging.Logger.exception`.
* :class:`asyncio.CancelledError` — **not caught at any level**.
  Propagates out of dispatch so the voice loop's cancel path tears
  cleanly (ADR-0008 Decision 7). ``CancelledError`` is a
  :class:`BaseException`, so dispatch's ``except Exception`` catches
  cannot swallow it even by accident.

A :class:`ToolResult` for an *unknown* tool name is constructed
directly (no exception raised) — the model may produce a hallucinated
tool name under any round, including the forced-no-tools final round,
and translating it to a normal error result lets the response pipeline
finish without a seam-side branch.

## Result cap (ADR-0008 Decision 4)

Every :class:`ToolResult` leaving dispatch — success *and* error — is
capped at :data:`_TOOL_RESULT_CAP_TOKENS` tokens. Over-cap content is
truncated on a codepoint boundary and the sentinel marker
``"\\n\\n[truncated]"`` is appended. Error paths matter here: a 4xx
response body can be an entire HTML error page.

## Env-var gating (ADR-0008 Decision 10)

Each tool declares the env vars it needs via
:attr:`ToolSpec.required_env`. :meth:`ToolRegistry.__init__` runs the
``not env.get(key)`` check verbatim from the voice-mode startup
check at ``agent/loop.py:1389`` — set-and-non-empty, no strip.
Tools whose required vars fail are **not registered** and one
``[tools] <name> is disabled — missing <VAR>`` line prints per tool.
"""

from __future__ import annotations

import asyncio
import copy
import logging
import os
from collections.abc import Awaitable, Iterable, Mapping
from dataclasses import dataclass
from types import MappingProxyType
from typing import Any, Final, Protocol, TypeVar

# Private import by design (option (a) from the approved plan).
# Consolidation of the token counter into a shared module is tracked
# in #115. Importing the private sidesteps a wider diff into
# agent/context.py that this issue does not scope.
from agent.context import _count_tokens
from agent.tools._errors import (
    ToolError,
    ToolInputError,
    ToolRateLimitError,
    ToolRefusedError,
    ToolTimeLimitError,
    ToolTransportError,
    ToolUpstreamError,
)

__all__ = [
    "Tool",
    "ToolRegistry",
    "ToolResult",
    "ToolSpec",
]

_log = logging.getLogger("agent.tools")

_T = TypeVar("_T")

#: Per-tool result cap in tokens. ADR-0008 Decision 4. TODO(#120-tuning).
_TOOL_RESULT_CAP_TOKENS: Final[int] = 2000

#: Longest a tool's ``aclose`` may take during shutdown.
_TOOL_CLOSE_TIMEOUT_S: Final[float] = 3.0

#: Sentinel appended when a result is truncated to fit the cap.
_TRUNCATION_MARKER: Final[str] = "\n\n[truncated]"


@dataclass(frozen=True)
class ToolSpec:
    """Static metadata about a tool.

    Passed verbatim (``name``, ``description``, ``input_schema``) to
    Anthropic's ``tools=[...]`` array via
    :meth:`ToolRegistry.spec_for_claude`. The remaining fields govern
    dispatch and registration behavior.

    :attr:`input_schema` is deep-copied at construction so a caller's
    later mutation of their dict cannot change what the registry sends
    to the model. The copy is wrapped in :class:`types.MappingProxyType`
    at the top level so ``spec.input_schema["foo"] = 1`` raises
    :class:`TypeError`. (Nested dicts are themselves regular dicts; the
    deep-copy is what actually guarantees caller isolation.)

    :attr:`required_env` is the set of env-var names that must be
    present (set and non-empty) at registry-build time or the tool is
    disabled, per ADR-0008 Decision 10.

    :attr:`requires_confirmation` is declared here for Tier 7's
    confirmation gate (AGENT.md §Confirmation gate). Every Tier 5 tool
    ships with the default ``False``; Tier 7 will flip it on actions
    that mutate state.
    """

    name: str
    description: str
    input_schema: Mapping[str, Any]
    timeout_s: float
    read_only: bool
    required_env: tuple[str, ...] = ()
    requires_confirmation: bool = False

    def __post_init__(self) -> None:
        # frozen=True blocks ordinary setattr; use object.__setattr__
        # for the swap. Deep-copy first (caller-isolation), then wrap
        # the top level in MappingProxyType (lies-to-frozen defense).
        schema_copy = copy.deepcopy(dict(self.input_schema))
        object.__setattr__(self, "input_schema", MappingProxyType(schema_copy))


@dataclass(frozen=True)
class ToolResult:
    """What a tool returns, or what dispatch synthesizes on an error.

    ``content`` is the string Anthropic receives as ``tool_result.content``;
    ``is_error`` maps to ``tool_result.is_error``. The result cap (ADR-0008
    Decision 4) is applied by :meth:`ToolRegistry.dispatch`, not by
    individual tools, so this dataclass carries whatever the tool
    produced.
    """

    content: str
    is_error: bool = False


class Tool(Protocol):
    """Shape every concrete tool implements.

    :attr:`spec` is read at registry-build time and on every
    :meth:`ToolRegistry.spec_for_claude` call. :meth:`run` is awaited
    by dispatch inside a per-call timeout.

    Tools that own session-lifetime resources (an HTTP client, a
    cached OAuth token) MAY also define::

        async def aclose(self) -> None: ...

    :meth:`ToolRegistry.aclose` picks that up by ``hasattr`` rather
    than demanding every tool define a no-op — keeps the Protocol
    minimal.

    A tool that scheduled jobs may use also defines::

        async def read(self, inp: Mapping[str, Any]) -> <typed records>: ...

    Its HTTP client must have :func:`agent.tools._jobs.count_request` as a
    request hook, or a job's requests go uncounted.

    ``run`` must propagate :class:`asyncio.CancelledError`
    unconditionally; any cleanup belongs in ``aclose``.
    """

    spec: ToolSpec

    async def run(self, inp: Mapping[str, Any]) -> ToolResult: ...


def _cap_content(text: str) -> str:
    """Truncate ``text`` to :data:`_TOOL_RESULT_CAP_TOKENS` on a codepoint boundary.

    If ``text`` is already within the cap, returns it unchanged.
    Otherwise binary-searches the longest ``text[:n]`` such that the
    *full* ``text[:n] + marker`` string stays within
    :data:`_TOOL_RESULT_CAP_TOKENS`, and appends
    :data:`_TRUNCATION_MARKER`.

    Why count the concatenation rather than ``prefix`` and ``marker``
    separately: ``_count_tokens(a) + _count_tokens(b)`` is *not* equal
    to ``_count_tokens(a + b)`` under either token counter — tiktoken
    can merge characters across a boundary into a single BPE token,
    and the char/4 fallback uses integer division so two counts can
    together lose up to 6 tokens of headroom via floor rounding. The
    first version of this function subtracted ``marker_cost`` from the
    cap and searched on the prefix alone, which drifted over-cap in
    the fallback case (CodeRabbit round 1 on PR #127).

    Python ``str`` slices by codepoint, so no partial multi-byte
    sequence can be produced — the "UTF-8-safe boundary" phrasing in
    ADR-0008 Decision 4 is about not splitting a sequence, which
    ``str[:n]`` cannot do.
    """
    if _count_tokens(text) <= _TOOL_RESULT_CAP_TOKENS:
        return text
    if _count_tokens(_TRUNCATION_MARKER) > _TOOL_RESULT_CAP_TOKENS:
        # Pathological cap/marker combination (would only happen with
        # a tuning change). Even an empty prefix + marker exceeds the
        # cap; return just the marker.
        return _TRUNCATION_MARKER
    lo, hi = 0, len(text)
    while lo < hi:
        mid = (lo + hi + 1) // 2
        if _count_tokens(text[:mid] + _TRUNCATION_MARKER) <= _TOOL_RESULT_CAP_TOKENS:
            lo = mid
        else:
            hi = mid - 1
    return text[:lo] + _TRUNCATION_MARKER


def _cap_result(result: ToolResult) -> ToolResult:
    """Return ``result`` with ``content`` capped to the per-tool token limit.

    Applied to every ToolResult leaving dispatch — success *and*
    error. An upstream 4xx/5xx body can be an entire HTML error page;
    the cap is the only defense.
    """
    capped = _cap_content(result.content)
    if capped is result.content:
        return result
    return ToolResult(content=capped, is_error=result.is_error)


async def within_time_limit(spec: ToolSpec, call: Awaitable[_T]) -> _T:
    """Await ``call`` for at most ``spec.timeout_s``, for dispatch and jobs.

    Raises :class:`ToolTimeLimitError` when the limit is hit. A
    ``TimeoutError`` of the tool's own passes through unchanged.
    """
    # asyncio.timeout over asyncio.wait_for: 3.11's wait_for has a
    # known race where a cancel is swallowed when the inner task
    # completes at the same moment, and ADR-0008 Decision 7 /
    # #113's cancel path needs clean propagation. cm.expired()
    # tells us whether we own the TimeoutError or the tool does.
    try:
        async with asyncio.timeout(spec.timeout_s) as cm:
            return await call
    except TimeoutError:
        if cm.expired():
            raise ToolTimeLimitError(spec.timeout_s) from None
        raise


class ToolRegistry:
    """Holds the registered tools and owns dispatch.

    Construction runs in two passes, in this order:

    1. **Duplicate check over the full input list.** Two tools with
       the same ``spec.name`` raise :class:`ValueError` naming the
       duplicate — a programming error, not a user error. The check
       runs before env-var filtering so the result does not depend on
       which env vars happen to be set: if a duplicate exists, it
       trips every time, not only once an env var is provided.
    2. **Env-var filter.** A tool whose ``required_env`` has any
       unset-or-empty var is **not registered**, and
       ``[tools] <name> is disabled — missing <VAR>`` prints once
       per disabled tool (first missing var only), per ADR-0008
       Decision 10. :attr:`_by_name` holds only the enabled tools.

    The ``env`` parameter is injectable; omitted, it reads from
    :data:`os.environ`. Tests pass a plain dict or use
    :meth:`monkeypatch.setenv` on the real environment.
    """

    def __init__(
        self,
        tools: Iterable[Tool],
        env: Mapping[str, str] | None = None,
    ) -> None:
        env = os.environ if env is None else env
        # Materialize so we can pass twice (dup check → env filter).
        tool_list = list(tools)

        # Pass 1: duplicate names across the full input, env-independent.
        # Catches collisions even when one side would later be disabled.
        seen: set[str] = set()
        for tool in tool_list:
            name = tool.spec.name
            if name in seen:
                raise ValueError(f"duplicate tool name: {name!r}")
            seen.add(name)

        # Pass 2: env-var filter. Only survivors go into _by_name.
        self._by_name: dict[str, Tool] = {}
        for tool in tool_list:
            name = tool.spec.name
            missing = _first_missing_env(tool.spec.required_env, env)
            if missing is not None:
                # ADR-0008 Decision 10: one line per disabled tool,
                # named env var. Em-dash matches the ADR wording.
                print(f"[tools] {name} is disabled — missing {missing}")
                continue
            self._by_name[name] = tool

    def spec_for_claude(self) -> list[dict[str, Any]]:
        """Return the list Anthropic expects on ``messages.create(tools=...)``.

        One plain ``dict`` per registered tool with ``{"name",
        "description", "input_schema"}``. The ``input_schema`` is a
        deep copy — callers can mutate the returned structure freely
        without affecting the stored :class:`ToolSpec`.

        JSON-serializable: ``json.dumps(registry.spec_for_claude())``
        succeeds for any valid JSON-Schema-shaped ``input_schema``.
        """
        return [
            {
                "name": t.spec.name,
                "description": t.spec.description,
                "input_schema": copy.deepcopy(dict(t.spec.input_schema)),
            }
            for t in self._by_name.values()
        ]

    def names(self) -> list[str]:
        """Names of registered tools, in insertion order."""
        return list(self._by_name.keys())

    def __contains__(self, name: object) -> bool:
        return isinstance(name, str) and name in self._by_name

    def admit(self, name: str, *, for_job: bool = False) -> Tool:
        """Return the tool, or raise :class:`ToolRefusedError`.

        The one place that decides what may run, for :meth:`dispatch` and
        for jobs (ADR-0011 Decision 8). A tool whose source isn't set up was
        never registered. With nobody there to ask, a job also can't use a
        tool that writes, needs confirmation or has no typed ``read``.
        """
        tool = self._by_name.get(name)
        if tool is None:
            raise ToolRefusedError(name, "unavailable")
        if for_job:
            if not tool.spec.read_only:
                raise ToolRefusedError(name, "not_read_only")
            if tool.spec.requires_confirmation:
                raise ToolRefusedError(name, "needs_confirmation")
            if not callable(getattr(tool, "read", None)):
                raise ToolRefusedError(name, "no_typed_read")
        return tool

    async def dispatch(
        self,
        name: str,
        inp: Mapping[str, Any],
    ) -> ToolResult:
        """Call ``tools[name].run(inp)`` with per-call timeout + error mapping.

        See module docstring §"Error mapping" for the full table. The
        returned :class:`ToolResult` is capped to
        :data:`_TOOL_RESULT_CAP_TOKENS` on both success and error
        paths.

        :class:`asyncio.CancelledError` is not caught here and will
        propagate out of this coroutine.
        """
        try:
            tool = self.admit(name)
        except ToolRefusedError:
            return _cap_result(ToolResult(is_error=True, content=f"Unknown tool: {name}"))

        try:
            result = await within_time_limit(tool.spec, tool.run(inp))
        except ToolTimeLimitError as exc:
            content = f"Timed out after {exc.seconds:g}s"
            return _cap_result(ToolResult(is_error=True, content=content))
        except TimeoutError:
            # Tool raised TimeoutError on its own (not a deadline hit).
            # Treat as a crash so the model sees a clear signal rather
            # than a confusing "timed out" when nothing actually timed
            # out at the dispatch layer.
            _log.exception("tool %s crashed", name)
            return _cap_result(ToolResult(is_error=True, content="Tool crashed: TimeoutError"))
        except ToolInputError as exc:
            return _cap_result(
                ToolResult(is_error=True, content=f"Bad input: {exc.field} {exc.reason}")
            )
        except ToolRateLimitError as exc:
            return _cap_result(ToolResult(is_error=True, content=f"{exc.service} rate-limited"))
        except ToolUpstreamError as exc:
            return _cap_result(
                ToolResult(
                    is_error=True,
                    content=f"{exc.service} returned {exc.code}: {exc.message}",
                )
            )
        except ToolTransportError as exc:
            _log.debug("tool %s transport error: %s", name, exc.detail)
            return _cap_result(ToolResult(is_error=True, content=f"Couldn't reach {exc.service}"))
        except ToolError as exc:
            # Future ToolError subclass that doesn't match a branch
            # above. Treat as a crash — the base class should not be
            # raised directly, and an unmatched subclass is a
            # programming error inside a tool.
            _log.exception("tool %s raised unmapped ToolError", name)
            return _cap_result(
                ToolResult(is_error=True, content=f"Tool crashed: {type(exc).__name__}")
            )
        # Decision 9: no tool failure crashes the agent. Everything
        # unhandled above maps to the crash row of the error table.
        except Exception as exc:
            _log.exception("tool %s crashed", name)
            return _cap_result(
                ToolResult(is_error=True, content=f"Tool crashed: {type(exc).__name__}")
            )

        return _cap_result(result)

    async def aclose(self) -> None:
        """Release session-lifetime resources held by registered tools.

        Awaits ``tool.aclose()`` on every registered tool that defines
        one (checked via ``hasattr``). Per-tool failures log a WARNING
        and the loop continues — one tool's bad close must not block
        another's. :class:`asyncio.CancelledError` during close
        propagates (same rule as :meth:`dispatch`).

        Each tool gets :data:`_TOOL_CLOSE_TIMEOUT_S`, after which its
        close is cancelled. The limit is per tool so that a stuck one
        cannot use up the others' time. It cannot stop a close that
        swallows the cancel or blocks the event loop.
        """
        for name, tool in self._by_name.items():
            close = getattr(tool, "aclose", None)
            if close is None:
                continue
            cm = asyncio.timeout(_TOOL_CLOSE_TIMEOUT_S)
            try:
                async with cm:
                    await close()
            # One tool's bad close must not block another's — swallow
            # and log so every remaining aclose still runs.
            except Exception as exc:
                reason = f"timed out after {_TOOL_CLOSE_TIMEOUT_S:g}s" if cm.expired() else exc
                _log.warning("tool %s aclose failed: %s", name, reason)


def _first_missing_env(
    required: tuple[str, ...],
    env: Mapping[str, str],
) -> str | None:
    """Return the first env-var name in ``required`` that is unset or empty.

    Mirrors the voice-mode startup check at ``agent/loop.py:1389``
    (``not os.environ.get(key)``) verbatim: both unset and empty-string
    values count as missing; whitespace-only values do *not* (see
    ADR-0008 Decision 10). Returns ``None`` when every required var is
    present.
    """
    for key in required:
        if not env.get(key):
            return key
    return None
