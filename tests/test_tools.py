"""Tests for the ``agent/tools/`` scaffolding (ADR-0008 Implementation Notes item 2).

Covers the ``ToolSpec`` / ``ToolResult`` shape, the registry's
env-var gating, dispatch's full error-mapping table, the 2000-token
result cap on both success and error paths, and ``CancelledError``
propagation.
"""

from __future__ import annotations

import asyncio
import json
import logging
from collections.abc import Awaitable, Callable, Mapping
from typing import Any

import pytest

from agent.context import _count_tokens
from agent.tools import (
    Tool,
    ToolError,
    ToolInputError,
    ToolRateLimitError,
    ToolRegistry,
    ToolResult,
    ToolRoundInvariantError,
    ToolSpec,
    ToolTransportError,
    ToolUpstreamError,
)
from agent.tools._registry import (
    _TOOL_RESULT_CAP_TOKENS,
    _TRUNCATION_MARKER,
)

# --------------------------------------------------------------------- helpers

RunImpl = Callable[[Mapping[str, Any]], Awaitable[ToolResult]]


class _FakeTool:
    """Minimal :class:`Tool`-shaped stub taking a run-callable."""

    def __init__(self, spec: ToolSpec, impl: RunImpl) -> None:
        self.spec = spec
        self._impl = impl

    async def run(self, inp: Mapping[str, Any]) -> ToolResult:
        return await self._impl(inp)


def _spec(
    name: str = "fake",
    *,
    required_env: tuple[str, ...] = (),
    timeout_s: float = 1.0,
    input_schema: Mapping[str, Any] | None = None,
) -> ToolSpec:
    return ToolSpec(
        name=name,
        description=f"fake tool {name}",
        input_schema=input_schema or {"type": "object", "properties": {}},
        timeout_s=timeout_s,
        read_only=True,
        required_env=required_env,
    )


def _make_tool(
    name: str = "fake",
    *,
    required_env: tuple[str, ...] = (),
    timeout_s: float = 1.0,
    impl: RunImpl | None = None,
) -> _FakeTool:
    async def _default(_inp: Mapping[str, Any]) -> ToolResult:
        return ToolResult(content="ok")

    return _FakeTool(_spec(name, required_env=required_env, timeout_s=timeout_s), impl or _default)


def _prose_over_tokens(target_tokens: int) -> str:
    """Build varied English prose until ``_count_tokens`` reports over target.

    cl100k_base compresses repeated-character runs to ~0.12 tokens/char
    (see ADR-0007 §Token counting and decision #41), so synthetic
    ``"x" * N`` fixtures badly under-count. Realistic prose with
    normal word boundaries lands near the published ~0.75 tokens/word
    estimate, so a few hundred words reliably crosses 2000 tokens.
    """
    sentences = [
        "The quick brown fox jumped over the lazy dog on a warm autumn afternoon.",
        "She considered the question carefully before offering a measured response.",
        "Neither the storm nor the long drive discouraged him from making the trip.",
        "He asked whether the plan accounted for the seasonal variation in demand.",
        "The researchers compared the two methods under identical lab conditions.",
        "A quiet hum filled the room while the machines completed their calibration.",
        "By the time the meeting ended, every proposal on the table had been revised.",
        "Her notebook was crowded with annotations, arrows, and cross-references.",
        "No single answer satisfied everyone, so they agreed to meet again later.",
        "The library held books on topics ranging from astronomy to zoology.",
    ]
    buf: list[str] = []
    i = 0
    while _count_tokens(" ".join(buf)) <= target_tokens:
        buf.append(sentences[i % len(sentences)])
        i += 1
    return " ".join(buf)


# ------------------------------------------------------------- ToolSpec shape


def test_toolspec_is_frozen() -> None:
    spec = _spec()
    with pytest.raises((AttributeError, TypeError)):
        spec.name = "renamed"  # type: ignore[misc]


def test_toolspec_input_schema_is_deep_copied() -> None:
    original: dict[str, Any] = {"type": "object", "properties": {"x": {"type": "string"}}}
    spec = ToolSpec(
        name="t",
        description="t",
        input_schema=original,
        timeout_s=1.0,
        read_only=True,
    )
    # Mutating the caller's original must not change the stored schema.
    original["properties"]["x"]["type"] = "integer"
    original["type"] = "mutated"
    assert spec.input_schema["type"] == "object"
    assert spec.input_schema["properties"]["x"]["type"] == "string"


def test_toolspec_input_schema_top_level_is_read_only() -> None:
    spec = _spec()
    with pytest.raises(TypeError):
        spec.input_schema["evil"] = True  # type: ignore[index]


# ------------------------------------------------------------- registry build


def test_registry_rejects_duplicate_tool_names() -> None:
    with pytest.raises(ValueError, match="duplicate tool name"):
        ToolRegistry([_make_tool("x"), _make_tool("x")], env={})


def test_registry_duplicate_check_fires_even_when_one_tool_is_disabled() -> None:
    """A duplicate name must raise regardless of which side's env var
    is set. CodeRabbit round 2 flagged that env filtering ran before
    the dup check, so two tools with the same name silently
    co-existed if one of them was disabled — and the construction
    only raised once an operator later set the missing env var. The
    check runs first now; this test locks that order in with one of
    the two tools missing its env var.
    """
    tools = [
        _make_tool("dup", required_env=("MAYBE_KEY",)),
        _make_tool("dup"),
    ]
    with pytest.raises(ValueError, match="duplicate tool name: 'dup'"):
        ToolRegistry(tools, env={})


def test_registry_duplicate_check_is_env_independent() -> None:
    """Same input as the test above but with the env var now set.
    The ValueError must still fire — construction's outcome cannot
    depend on which env vars happen to be present.
    """
    tools = [
        _make_tool("dup", required_env=("MAYBE_KEY",)),
        _make_tool("dup"),
    ]
    with pytest.raises(ValueError, match="duplicate tool name: 'dup'"):
        ToolRegistry(tools, env={"MAYBE_KEY": "set"})


def test_registry_registers_tool_when_env_present(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("FAKE_KEY", "value")
    reg = ToolRegistry([_make_tool(required_env=("FAKE_KEY",))])
    assert reg.names() == ["fake"]


def test_registry_disables_tool_when_env_missing(capsys: pytest.CaptureFixture[str]) -> None:
    reg = ToolRegistry([_make_tool(required_env=("FAKE_KEY",))], env={})
    assert reg.names() == []
    out = capsys.readouterr().out
    assert out.strip() == "[tools] fake is disabled — missing FAKE_KEY"


def test_registry_disables_tool_when_env_empty(capsys: pytest.CaptureFixture[str]) -> None:
    reg = ToolRegistry(
        [_make_tool(required_env=("FAKE_KEY",))],
        env={"FAKE_KEY": ""},
    )
    assert reg.names() == []
    out = capsys.readouterr().out
    assert "disabled" in out
    assert "FAKE_KEY" in out


def test_registry_whitespace_env_var_treated_as_present() -> None:
    """Mirrors ``agent/loop.py:1389``'s ``if not os.environ.get(KEY)``.

    This is a *mirror of existing semantics*, not asserted desired
    behaviour: whitespace-only values pass the check at both sites,
    because neither does ``.strip()``. Changing this needs to flip
    both the voice-mode startup check and this registry together, so
    the test locks the current parity. See ADR-0008 Decision 10.
    """
    reg = ToolRegistry(
        [_make_tool(required_env=("FAKE_KEY",))],
        env={"FAKE_KEY": "   "},
    )
    assert reg.names() == ["fake"]


def test_registry_disabled_message_names_first_missing_var(
    capsys: pytest.CaptureFixture[str],
) -> None:
    reg = ToolRegistry(
        [_make_tool(required_env=("A_KEY", "B_KEY"))],
        env={},
    )
    assert reg.names() == []
    out = capsys.readouterr().out
    assert "missing A_KEY" in out
    # Only one line per disabled tool.
    assert out.count("disabled") == 1


# ------------------------------------------------------------- spec_for_claude


def test_spec_for_claude_shape_and_is_json_serializable() -> None:
    reg = ToolRegistry([_make_tool()], env={})
    specs = reg.spec_for_claude()
    assert specs == [
        {
            "name": "fake",
            "description": "fake tool fake",
            "input_schema": {"type": "object", "properties": {}},
        }
    ]
    # Must be JSON-serializable — Anthropic's tools=[...] payload goes
    # over the wire as JSON.
    json.dumps(specs)


def test_spec_for_claude_schema_is_caller_isolated() -> None:
    reg = ToolRegistry([_make_tool()], env={})
    specs = reg.spec_for_claude()
    specs[0]["input_schema"]["new_field"] = 123
    # Second call must not carry the mutation from the first caller.
    fresh = reg.spec_for_claude()
    assert fresh[0]["input_schema"] == {"type": "object", "properties": {}}


def test_registry_contains_check() -> None:
    reg = ToolRegistry([_make_tool("alpha")], env={})
    assert "alpha" in reg
    assert "missing" not in reg
    assert 123 not in reg  # non-string input rejected by __contains__


# ------------------------------------------------------------------- dispatch


@pytest.mark.asyncio
async def test_dispatch_unknown_tool_returns_error_result() -> None:
    reg = ToolRegistry([_make_tool("real")], env={})
    r = await reg.dispatch("missing", {})
    assert r.is_error is True
    assert r.content == "Unknown tool: missing"


@pytest.mark.asyncio
async def test_dispatch_success_passes_content_through() -> None:
    async def impl(_inp: Mapping[str, Any]) -> ToolResult:
        return ToolResult(content="hello world")

    reg = ToolRegistry([_make_tool(impl=impl)], env={})
    r = await reg.dispatch("fake", {})
    assert r.is_error is False
    assert r.content == "hello world"


@pytest.mark.asyncio
async def test_dispatch_timeout_maps_to_timed_out_message() -> None:
    async def impl(_inp: Mapping[str, Any]) -> ToolResult:
        await asyncio.sleep(10)
        return ToolResult(content="unreachable")

    reg = ToolRegistry([_make_tool(timeout_s=0.05, impl=impl)], env={})
    r = await reg.dispatch("fake", {})
    assert r.is_error is True
    assert r.content == "Timed out after 0.05s"


@pytest.mark.asyncio
async def test_dispatch_tool_raised_timeout_is_treated_as_crash(
    caplog: pytest.LogCaptureFixture,
) -> None:
    """A tool raising TimeoutError on its own (not a dispatch-deadline
    expiry) maps to the crash row, per the approved plan change A.
    """

    async def impl(_inp: Mapping[str, Any]) -> ToolResult:
        raise TimeoutError("something inside the tool timed out")

    reg = ToolRegistry([_make_tool(timeout_s=5.0, impl=impl)], env={})
    with caplog.at_level(logging.ERROR, logger="agent.tools"):
        r = await reg.dispatch("fake", {})
    assert r.is_error is True
    assert r.content == "Tool crashed: TimeoutError"
    assert any("fake crashed" in rec.message for rec in caplog.records)


@pytest.mark.asyncio
async def test_dispatch_transport_error_maps_to_couldnt_reach() -> None:
    async def impl(_inp: Mapping[str, Any]) -> ToolResult:
        raise ToolTransportError("Canvas", "connection reset")

    reg = ToolRegistry([_make_tool(impl=impl)], env={})
    r = await reg.dispatch("fake", {})
    assert r.is_error is True
    assert r.content == "Couldn't reach Canvas"


@pytest.mark.asyncio
async def test_dispatch_upstream_4xx_includes_code_and_message() -> None:
    async def impl(_inp: Mapping[str, Any]) -> ToolResult:
        raise ToolUpstreamError("Canvas", 404, "assignment not found")

    reg = ToolRegistry([_make_tool(impl=impl)], env={})
    r = await reg.dispatch("fake", {})
    assert r.is_error is True
    assert r.content == "Canvas returned 404: assignment not found"


@pytest.mark.asyncio
async def test_dispatch_upstream_5xx_includes_code_and_message() -> None:
    async def impl(_inp: Mapping[str, Any]) -> ToolResult:
        raise ToolUpstreamError("Geoapify", 502, "upstream failure")

    reg = ToolRegistry([_make_tool(impl=impl)], env={})
    r = await reg.dispatch("fake", {})
    assert r.is_error is True
    assert r.content == "Geoapify returned 502: upstream failure"


@pytest.mark.asyncio
async def test_dispatch_rate_limit_maps_to_rate_limited() -> None:
    async def impl(_inp: Mapping[str, Any]) -> ToolResult:
        raise ToolRateLimitError("Canvas")

    reg = ToolRegistry([_make_tool(impl=impl)], env={})
    r = await reg.dispatch("fake", {})
    assert r.is_error is True
    assert r.content == "Canvas rate-limited"


@pytest.mark.asyncio
async def test_dispatch_bad_input_maps_to_bad_input() -> None:
    async def impl(_inp: Mapping[str, Any]) -> ToolResult:
        raise ToolInputError("ticker", "must be alpha")

    reg = ToolRegistry([_make_tool(impl=impl)], env={})
    r = await reg.dispatch("fake", {})
    assert r.is_error is True
    assert r.content == "Bad input: ticker must be alpha"


@pytest.mark.asyncio
async def test_dispatch_unexpected_exception_logs_stack_and_returns_crash(
    caplog: pytest.LogCaptureFixture,
) -> None:
    async def impl(_inp: Mapping[str, Any]) -> ToolResult:
        raise ValueError("boom")

    reg = ToolRegistry([_make_tool(impl=impl)], env={})
    with caplog.at_level(logging.ERROR, logger="agent.tools"):
        r = await reg.dispatch("fake", {})
    assert r.is_error is True
    assert r.content == "Tool crashed: ValueError"
    # exception() logs with stack info — ensure the traceback was
    # emitted, not just a bare message.
    rec = next(rec for rec in caplog.records if "fake crashed" in rec.message)
    assert rec.exc_info is not None


@pytest.mark.asyncio
async def test_dispatch_unmapped_toolerror_subclass_is_treated_as_crash(
    caplog: pytest.LogCaptureFixture,
) -> None:
    class _NovelToolError(ToolError):
        pass

    async def impl(_inp: Mapping[str, Any]) -> ToolResult:
        raise _NovelToolError("something new")

    reg = ToolRegistry([_make_tool(impl=impl)], env={})
    with caplog.at_level(logging.ERROR, logger="agent.tools"):
        r = await reg.dispatch("fake", {})
    assert r.is_error is True
    assert r.content == "Tool crashed: _NovelToolError"
    assert any("unmapped ToolError" in rec.message for rec in caplog.records)


@pytest.mark.asyncio
async def test_dispatch_propagates_cancelled_error() -> None:
    """``CancelledError`` must escape dispatch so the voice loop's
    cancel path tears cleanly (ADR-0008 Decision 7). It is a
    :class:`BaseException`, so dispatch's generic ``except Exception``
    cannot catch it — this test locks that in.
    """
    seen_cancel = asyncio.Event()

    async def impl(_inp: Mapping[str, Any]) -> ToolResult:
        try:
            await asyncio.sleep(10)
        except asyncio.CancelledError:
            seen_cancel.set()
            raise
        return ToolResult(content="unreachable")

    reg = ToolRegistry([_make_tool(timeout_s=5.0, impl=impl)], env={})
    task = asyncio.create_task(reg.dispatch("fake", {}))
    # Let the tool begin.
    await asyncio.sleep(0.01)
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task
    assert seen_cancel.is_set()


# ------------------------------------------------------------------- cap


@pytest.mark.asyncio
async def test_result_below_cap_is_not_truncated() -> None:
    async def impl(_inp: Mapping[str, Any]) -> ToolResult:
        return ToolResult(content="short")

    reg = ToolRegistry([_make_tool(impl=impl)], env={})
    r = await reg.dispatch("fake", {})
    assert r.content == "short"
    assert _TRUNCATION_MARKER not in r.content


@pytest.mark.asyncio
async def test_success_result_over_cap_is_truncated_with_marker() -> None:
    oversize = _prose_over_tokens(_TOOL_RESULT_CAP_TOKENS + 500)
    # Guard against flaky fixtures: assert the input is actually over
    # the cap, since cl100k_base can under-count repetitive text.
    assert _count_tokens(oversize) > _TOOL_RESULT_CAP_TOKENS

    async def impl(_inp: Mapping[str, Any]) -> ToolResult:
        return ToolResult(content=oversize)

    reg = ToolRegistry([_make_tool(impl=impl)], env={})
    r = await reg.dispatch("fake", {})
    assert r.content.endswith(_TRUNCATION_MARKER)
    # The *full* returned string — prefix plus marker — must fit the
    # cap. Counting the concatenation (not prefix + marker separately)
    # is the invariant round 1 of PR #127's review surfaced: naive
    # subtraction of the marker cost from the cap can drift over by
    # one token under the char/4 fallback counter.
    assert _count_tokens(r.content) <= _TOOL_RESULT_CAP_TOKENS


@pytest.mark.asyncio
async def test_truncation_under_fallback_counter_respects_cap(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """With tiktoken unavailable, :func:`agent.context._count_tokens`
    falls back to ``max(1, len(text) // 4)``. Integer-division token
    counts are not additive — the sum of two counts can under-estimate
    the count of their concatenation by up to 6 tokens. The first-cut
    binary search in :func:`_cap_content` subtracted the marker's
    token cost from the cap and searched on the prefix alone, which
    let the combined ``prefix + marker`` drift over-cap on exactly
    the ``"x" * 10_000`` fixture CodeRabbit flagged in round 1 of
    PR #127. Fixed by counting the concatenation directly; this test
    locks the invariant in.
    """
    import agent.context as context_mod

    # Force the fallback: _get_encoder() short-circuits to None when
    # _encoder_available is False, which flips _count_tokens to
    # len//4. Same seam agent/context tests use to exercise the
    # fallback path.
    monkeypatch.setattr(context_mod, "_encoder_available", False)
    monkeypatch.setattr(context_mod, "_encoder", None)

    # 10 000 chars under char/4 → 2500 tokens, comfortably over the
    # 2000-token cap. Repeated-character input is deliberate here —
    # it's the exact shape that exposed the off-by-one.
    oversize = "x" * 10_000
    assert _count_tokens(oversize) > _TOOL_RESULT_CAP_TOKENS

    async def impl(_inp: Mapping[str, Any]) -> ToolResult:
        return ToolResult(content=oversize)

    reg = ToolRegistry([_make_tool(impl=impl)], env={})
    r = await reg.dispatch("fake", {})
    assert r.content.endswith(_TRUNCATION_MARKER)
    # The full returned string — prefix plus marker — must fit the cap.
    assert _count_tokens(r.content) <= _TOOL_RESULT_CAP_TOKENS


@pytest.mark.asyncio
async def test_error_result_over_cap_is_also_truncated() -> None:
    """Approved plan change B: the 2000-token cap applies to error
    paths too, because an upstream 4xx/5xx body can be an entire HTML
    error page.
    """
    huge_error_body = _prose_over_tokens(_TOOL_RESULT_CAP_TOKENS + 500)
    assert _count_tokens(huge_error_body) > _TOOL_RESULT_CAP_TOKENS

    async def impl(_inp: Mapping[str, Any]) -> ToolResult:
        raise ToolUpstreamError("Canvas", 500, huge_error_body)

    reg = ToolRegistry([_make_tool(impl=impl)], env={})
    r = await reg.dispatch("fake", {})
    assert r.is_error is True
    assert r.content.endswith(_TRUNCATION_MARKER)
    assert _count_tokens(r.content) <= _TOOL_RESULT_CAP_TOKENS
    # The prefix still carries the error shape — the service name and
    # HTTP code should survive truncation even on a huge body.
    assert r.content.startswith("Canvas returned 500: ")


@pytest.mark.asyncio
async def test_truncation_with_pathological_cap_returns_marker_only(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Defensive branch: if a future tuning drops the cap below the
    truncation marker's own token cost, truncation collapses to just
    the marker. Monkeypatch the cap to force it.
    """
    from agent.tools import _registry as registry_mod

    monkeypatch.setattr(registry_mod, "_TOOL_RESULT_CAP_TOKENS", 1)

    async def impl(_inp: Mapping[str, Any]) -> ToolResult:
        return ToolResult(content="any content at all that exceeds a single token")

    reg = ToolRegistry([_make_tool(impl=impl)], env={})
    r = await reg.dispatch("fake", {})
    assert r.content == _TRUNCATION_MARKER


@pytest.mark.asyncio
async def test_truncation_preserves_multibyte_characters() -> None:
    """``str`` slicing is codepoint-safe, so there is no partial
    multi-byte sequence in the output. Stress with emoji + em-dash.
    """
    base = "Café façade résumé — naïve coöperate 🚀🌊🔥 "
    oversize = ""
    while _count_tokens(oversize) <= _TOOL_RESULT_CAP_TOKENS + 200:
        oversize += base
    assert _count_tokens(oversize) > _TOOL_RESULT_CAP_TOKENS

    async def impl(_inp: Mapping[str, Any]) -> ToolResult:
        return ToolResult(content=oversize)

    reg = ToolRegistry([_make_tool(impl=impl)], env={})
    r = await reg.dispatch("fake", {})
    # UTF-8 round-trip must succeed — a split surrogate would raise.
    r.content.encode("utf-8").decode("utf-8")
    assert r.content.endswith(_TRUNCATION_MARKER)


# ------------------------------------------------------------------- aclose


@pytest.mark.asyncio
async def test_aclose_awaits_tools_that_define_it() -> None:
    closed: list[str] = []

    class _Closeable(_FakeTool):
        async def aclose(self) -> None:
            closed.append(self.spec.name)

    reg = ToolRegistry(
        [
            _Closeable(_spec("alpha"), _default_impl()),
            _Closeable(_spec("beta"), _default_impl()),
        ],
        env={},
    )
    await reg.aclose()
    assert sorted(closed) == ["alpha", "beta"]


@pytest.mark.asyncio
async def test_aclose_skips_tools_without_aclose() -> None:
    reg = ToolRegistry([_make_tool("no_close")], env={})
    # No AttributeError; completes cleanly.
    await reg.aclose()


@pytest.mark.asyncio
async def test_aclose_isolates_per_tool_failures(
    caplog: pytest.LogCaptureFixture,
) -> None:
    closed: list[str] = []

    class _Bad(_FakeTool):
        async def aclose(self) -> None:
            raise RuntimeError("broken close")

    class _Good(_FakeTool):
        async def aclose(self) -> None:
            closed.append(self.spec.name)

    reg = ToolRegistry(
        [
            _Bad(_spec("bad"), _default_impl()),
            _Good(_spec("good"), _default_impl()),
        ],
        env={},
    )
    with caplog.at_level(logging.WARNING, logger="agent.tools"):
        await reg.aclose()
    # The good tool's close must still run after the bad one failed.
    assert closed == ["good"]
    assert any("bad aclose failed" in rec.message for rec in caplog.records)


@pytest.mark.asyncio
async def test_aclose_times_out_a_stuck_tool_and_closes_the_rest(
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    """#143. Only our limit is logged as a timeout, not a tool's own."""
    monkeypatch.setattr("agent.tools._registry._TOOL_CLOSE_TIMEOUT_S", 0.01)
    log: list[str] = []

    class _Stuck(_FakeTool):
        async def aclose(self) -> None:
            try:
                await asyncio.Event().wait()
            finally:
                log.append("stuck cancelled")

    class _OwnTimeout(_FakeTool):
        async def aclose(self) -> None:
            raise TimeoutError("upstream")

    class _Good(_FakeTool):
        async def aclose(self) -> None:
            log.append("good closed")

    reg = ToolRegistry(
        [
            _Stuck(_spec("stuck"), _default_impl()),
            _OwnTimeout(_spec("own"), _default_impl()),
            _Good(_spec("good"), _default_impl()),
        ],
        env={},
    )
    with caplog.at_level(logging.WARNING, logger="agent.tools"):
        closing = asyncio.create_task(reg.aclose())
        done, _ = await asyncio.wait({closing}, timeout=5.0)
        closing.cancel()
    assert done, "aclose hung on the stuck tool"
    assert log == ["stuck cancelled", "good closed"]
    assert [rec.message for rec in caplog.records] == [
        "tool stuck aclose failed: timed out after 0.01s",
        "tool own aclose failed: upstream",
    ]


# ----------------------------------------------- misc shape invariants


def test_error_classes_subclass_toolerror() -> None:
    assert issubclass(ToolInputError, ToolError)
    assert issubclass(ToolTransportError, ToolError)
    assert issubclass(ToolUpstreamError, ToolError)
    assert issubclass(ToolRateLimitError, ToolError)
    # ADR-0008 Decision 3: ToolRoundInvariantError is seam-only and
    # must NOT be a ToolError — dispatch's generic ToolError branch
    # must not catch it.
    assert not issubclass(ToolRoundInvariantError, ToolError)


def test_tool_protocol_structural_shape() -> None:
    tool = _make_tool()
    # Protocol check is structural; the concrete class just needs
    # ``spec`` and an ``async def run``.
    assert hasattr(tool, "spec") and isinstance(tool.spec, ToolSpec)
    assert asyncio.iscoroutinefunction(tool.run)
    # Satisfies the Protocol type declaration at import time.
    t: Tool = tool  # type: ignore[assignment]
    del t


# ----------------------------------------------- helpers used only by aclose tests


def _default_impl() -> RunImpl:
    async def _impl(_inp: Mapping[str, Any]) -> ToolResult:
        return ToolResult(content="ok")

    return _impl
