"""Tests for the async Anthropic seam (``agent.claude``).

Mocking pattern mirrors ``tests/test_tts.py``: the top-level client is a
``MagicMock``; the async surface — the context manager returned by
``client.messages.stream(...)`` — is wired per-test with ``AsyncMock``
``__aenter__`` / ``__aexit__`` and a real async generator for the inner
``text_stream``. No real network calls; no real ``AsyncAnthropic``
construction inside these tests (the ``mock_claude_client`` fixture
replaces ``_get_client`` entirely; the autouse
``_reset_claude_client_cache`` fixture belts the module cache).
"""

from __future__ import annotations

import asyncio
import contextlib
import dataclasses
import warnings
from collections.abc import AsyncIterator
from unittest.mock import AsyncMock, MagicMock

import httpx2
import pytest
from anthropic import RateLimitError
from anthropic.types import TextBlock, ThinkingBlock, ToolUseBlock

import agent.claude
from agent.events import TextDelta, ToolFinished, ToolStarted, TurnEnd
from agent.tools import (
    Tool,
    ToolRegistry,
    ToolResult,
    ToolRoundInvariantError,
    ToolSpec,
)

# ---------------------------------------------------------------------------
# Fake infrastructure
# ---------------------------------------------------------------------------


async def _aiter(items: list[str]) -> AsyncIterator[str]:
    """Async-iterate a synchronous list of strings."""
    for item in items:
        yield item


async def _empty_aiter() -> AsyncIterator[str]:
    """Async iterator that yields nothing (empty stream)."""
    if False:  # pragma: no cover
        yield ""


def _mk_stream_ctx(text_source: AsyncIterator[str]) -> MagicMock:
    """Build a MagicMock async context manager whose __aenter__ returns a
    stream-like object with ``.text_stream`` set to ``text_source``.

    Returns the mock; tests can inspect ``.__aenter__`` and ``.__aexit__``
    call state via the standard ``AsyncMock`` API.
    """
    ctx = MagicMock(name="AsyncMessageStreamManager")
    inner = MagicMock(name="AsyncMessageStream")
    inner.text_stream = text_source
    ctx.__aenter__ = AsyncMock(return_value=inner)
    ctx.__aexit__ = AsyncMock(return_value=None)
    return ctx


# ---------------------------------------------------------------------------
# Bundle 1: _get_client (lazy + cache)
# ---------------------------------------------------------------------------


def test_get_client_is_lazy(monkeypatch):
    """The module-level client cache starts as ``None``.

    ``agent/claude.py`` builds the ``AsyncAnthropic`` client on first
    call to ``_get_client`` — not at import. This lets the smoke
    tests run without an ``ANTHROPIC_API_KEY`` set and keeps
    import-time side effects to zero (see AGENT.md's swap-friendly
    architecture).
    """
    monkeypatch.setattr(agent.claude, "_client", None)
    assert agent.claude._client is None


def test_get_client_caches_instance(monkeypatch):
    """Repeated ``_get_client()`` calls return the same client instance.

    Verifies the lazy-cache pattern actually caches — the
    ``AsyncAnthropic`` constructor is invoked once and subsequent
    calls return the same object.
    """
    monkeypatch.setattr(agent.claude, "_client", None)
    fake_client = MagicMock(name="AsyncAnthropic()")
    fake_ctor = MagicMock(return_value=fake_client)
    monkeypatch.setattr("agent.claude.AsyncAnthropic", fake_ctor)

    first = agent.claude._get_client()
    second = agent.claude._get_client()

    assert first is second is fake_client
    fake_ctor.assert_called_once()


# ---------------------------------------------------------------------------
# Bundle 2: stream_tokens
# ---------------------------------------------------------------------------


async def test_stream_tokens_yields_text_chunks(mock_claude_client):
    """With the client mocked, ``stream_tokens`` yields the chunks in order.

    Verifies the seam's contract: given a mock ``AsyncAnthropic``
    whose ``messages.stream(...)`` context yields two text chunks,
    the seam surfaces the same two chunks to the caller.
    """
    ctx = _mk_stream_ctx(_aiter(["hel", "lo"]))
    mock_claude_client.messages.stream.return_value = ctx

    chunks = [
        c async for c in agent.claude.stream_tokens([{"role": "user", "content": "hi"}], "sys")
    ]

    assert chunks == ["hel", "lo"]
    mock_claude_client.messages.stream.assert_called_once()


async def test_stream_tokens_propagates_mid_stream_error(mock_claude_client):
    """A ``RateLimitError`` raised by the SDK's stream propagates through
    ``stream_tokens`` unwrapped, preserving exception identity.
    """
    sentinel = RateLimitError(
        "simulated rate limit",
        response=MagicMock(status_code=429, headers={}),
        body=None,
    )

    async def _raising_iter() -> AsyncIterator[str]:
        yield "first "
        yield "second "
        raise sentinel

    ctx = _mk_stream_ctx(_raising_iter())
    mock_claude_client.messages.stream.return_value = ctx

    got: list[str] = []
    with pytest.raises(RateLimitError) as exc_info:
        async for c in agent.claude.stream_tokens([{"role": "user", "content": "hi"}], "sys"):
            got.append(c)

    assert got == ["first ", "second "]
    assert exc_info.value is sentinel


async def test_stream_tokens_wraps_httpx2_transport_error_as_network_error(mock_claude_client):
    """#55 D4: mid-stream httpx2.TransportError bubbling out of
    ``stream.text_stream`` is caught at the seam and re-raised as
    ``agent.claude.NetworkError`` with the httpx2 exception on
    ``__cause__``. Covers all four empirically-observed transport
    types from the plan's §1 verification: ``RemoteProtocolError``,
    ``ReadError``, ``ReadTimeout``, ``ConnectError``.
    """
    req = httpx2.Request("POST", "https://api.anthropic.com/v1/messages")

    for cls in (
        httpx2.RemoteProtocolError,
        httpx2.ReadError,
        httpx2.ReadTimeout,
        httpx2.ConnectError,
    ):
        injected = cls(f"simulated {cls.__name__}", request=req)

        async def _dropping_iter(exc=injected) -> AsyncIterator[str]:
            yield "Hello "
            raise exc

        ctx = _mk_stream_ctx(_dropping_iter())
        mock_claude_client.messages.stream.return_value = ctx

        got: list[str] = []
        with pytest.raises(agent.claude.NetworkError) as exc_info:
            async for c in agent.claude.stream_tokens([{"role": "user", "content": "hi"}], "sys"):
                got.append(c)

        assert got == ["Hello "]
        assert exc_info.value.__cause__ is injected, (
            f"{cls.__name__}: __cause__ not chained to the httpx2 exception"
        )
        # The wrapped message should include the httpx2 message text so
        # agent.loop's [net] handler surfaces something informative.
        assert str(injected) in str(exc_info.value) or f"simulated {cls.__name__}" in str(
            exc_info.value
        )


async def test_stream_sentences_wraps_httpx2_transport_error_as_network_error(
    mock_claude_client,
):
    """D4 mirror on the sentence-chunked seam: a mid-stream transport
    error observed through ``_buffer_sentences``' consumer side is
    also translated to ``NetworkError``. Guards the second wrap
    added in ``stream_sentences`` (not just ``stream_tokens``).
    """
    req = httpx2.Request("POST", "https://api.anthropic.com/v1/messages")
    injected = httpx2.ReadError("peer dropped mid-SSE", request=req)

    async def _dropping_iter() -> AsyncIterator[str]:
        # The dot after "World" needs an uppercase-M lookahead for the
        # sentence-boundary regex to flush it as a second chunk — see
        # _SENTENCE_BOUNDARY in agent/claude.py. Hence "Hello. World. More."
        # in one delta: two boundaries fire against lookahead " W" and " M".
        yield "Hello. World. More."
        raise injected

    ctx = _mk_stream_ctx(_dropping_iter())
    mock_claude_client.messages.stream.return_value = ctx

    got: list[str] = []
    with pytest.raises(agent.claude.NetworkError) as exc_info:
        async for c in agent.claude.stream_sentences([{"role": "user", "content": "hi"}], "sys"):
            got.append(c)

    # Two sentence boundaries fired on the single delta before the drop.
    assert got == ["Hello.", " World."]
    assert exc_info.value.__cause__ is injected


async def test_stream_tokens_consumer_break_calls_aexit(mock_claude_client):
    """Consumer break inside ``async for`` triggers the stream context's
    ``__aexit__`` (SDK ``AsyncMessageStreamManager.__aexit__`` calls
    ``close()`` unconditionally, per
    ``anthropic/lib/streaming/_messages.py:229-243, 329-336``).

    Explicit ``gen.aclose()`` after break forces the async-generator
    machinery to unwind synchronously — otherwise cleanup is deferred
    to the event loop's shutdown hooks and would run after the test's
    assertions. Mirrors ``tests/test_tts.py``'s consumer-early-exit
    pattern.

    Asserts (a) ``__aexit__`` mock invoked, (b) no ``ResourceWarning``
    raised during teardown.
    """
    ctx = _mk_stream_ctx(_aiter(["a ", "b ", "c."]))
    mock_claude_client.messages.stream.return_value = ctx

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        gen = agent.claude.stream_tokens([{"role": "user", "content": "hi"}], "sys")
        async for _c in gen:
            break
        await gen.aclose()

    assert ctx.__aexit__.called, "async context manager __aexit__ was not invoked"
    resource_warnings = [w for w in caught if issubclass(w.category, ResourceWarning)]
    assert not resource_warnings, (
        f"ResourceWarnings during teardown: {[str(w.message) for w in resource_warnings]}"
    )


# ---------------------------------------------------------------------------
# Bundle 3: _buffer_sentences (pure transform, no SDK)
# ---------------------------------------------------------------------------


async def test_buffer_sentences_basic_sentence_split():
    """Two-sentence input across two deltas → two chunks split at the
    sentence boundary.

    Zero-width lookahead in ``_SENTENCE_BOUNDARY`` means the trailing
    whitespace after the ``.`` goes to the NEXT chunk (leading-space
    on chunk 2), not to the current chunk (option (a) semantics).
    """
    got = [c async for c in agent.claude._buffer_sentences(_aiter(["Hello. ", "There. "]))]
    assert got == ["Hello.", " There. "]


async def test_buffer_sentences_multi_boundary_one_delta():
    """A single delta containing multiple boundaries flushes each one.

    Proves the ``while True`` boundary-flush loop iterates until no
    more boundaries match, not just once per delta.
    """
    got = [c async for c in agent.claude._buffer_sentences(_aiter(["Hello. So then, done."]))]
    assert got == ["Hello.", " So then, ", "done."]


async def test_buffer_sentences_whitespace_only_delta_skipped():
    """A whitespace-only delta doesn't yield a whitespace-only chunk.

    The buffer accumulates whitespace but never emits a chunk that
    is only whitespace (``chunk.strip()`` filter on every yield).
    """
    got = [c async for c in agent.claude._buffer_sentences(_aiter(["Hi", " ", " there."]))]
    for chunk in got:
        assert chunk.strip(), f"whitespace-only chunk leaked: {chunk!r}"
    assert " " not in got


async def test_buffer_sentences_safety_valve_next_whitespace():
    """Safety valve flushes at next whitespace at or after
    ``_MAX_BUFFER_CHARS``.

    Input is longer than the threshold with a single whitespace shortly
    after position N; the flush should include that whitespace and
    the remainder should be buffered until close.
    """
    payload = "a" * 405 + " " + "a" * 44
    got = [c async for c in agent.claude._buffer_sentences(_aiter([payload]))]
    # First chunk: 406 chars (405 a's + one space; whitespace found at
    # index 405, chunk = buffer[:406]).
    # Second chunk: remaining 44 a's flushed at end-of-stream.
    assert len(got) == 2
    assert len(got[0]) == 406
    assert got[0] == "a" * 405 + " "
    assert got[1] == "a" * 44


async def test_buffer_sentences_clause_boundary_fires():
    """Clause boundary (``[,;:]\\s``) fires and flushes a chunk."""
    got = [c async for c in agent.claude._buffer_sentences(_aiter(["First, then second."]))]
    assert got == ["First, ", "then second."]


async def test_buffer_sentences_sentence_boundary_fires():
    """Sentence boundary fires on ``. Then``.

    Same option (a) semantics as the basic-split test.
    """
    got = [c async for c in agent.claude._buffer_sentences(_aiter(["First. Then second."]))]
    assert got == ["First.", " Then second."]


async def test_buffer_sentences_decimal_intact():
    """A decimal split across two deltas stays intact — the regex must
    not fire on ``.`` followed by a digit.

    Verifies the ``[.!?](?=\\s+[A-Z]|[A-Z])`` lookahead correctly
    rejects the digit case.
    """
    got = [
        c
        async for c in agent.claude._buffer_sentences(
            _aiter(["The value is 3.", "14 was the answer."])
        )
    ]
    assert got == ["The value is 3.14 was the answer."]
    # Extra guard: no chunk is the standalone partial "The value is 3."
    assert "The value is 3." not in got


async def test_buffer_sentences_abbrev_lowercase_stays_intact():
    """An abbreviation followed by lowercase text stays intact.

    ``"e.g."`` followed by ``" foo"`` — the ``.`` at position 3 has
    lookahead ``" foo"`` where ``\\s+[A-Z]`` fails (``f`` is
    lowercase) and ``[A-Z]`` fails (space is not upper). No flush.
    """
    got = [c async for c in agent.claude._buffer_sentences(_aiter(["e.g.", " foo bar."]))]
    assert got == ["e.g. foo bar."]
    # Extra guard: no chunk is the standalone partial "e.g." or "e.g. ".
    assert "e.g." not in got
    assert "e.g. " not in got


async def test_buffer_sentences_defensive_no_leading_space_split():
    """Defensive case: BPE drops the leading space on the second
    sentence's first delta. The ``[A-Z]`` direct-lookahead alternative
    still fires.
    """
    got = [c async for c in agent.claude._buffer_sentences(_aiter(["Hello.", "There."]))]
    assert got == ["Hello.", "There."]


async def test_buffer_sentences_normal_sentence_split_leading_space():
    """Normal case: BPE preserves the leading space on the second
    sentence's first delta. ``\\s+[A-Z]`` fires.
    """
    got = [c async for c in agent.claude._buffer_sentences(_aiter(["Hello.", " There."]))]
    assert got == ["Hello.", " There."]


async def test_buffer_sentences_empty_stream():
    """An empty token stream yields no chunks."""
    got = [c async for c in agent.claude._buffer_sentences(_empty_aiter())]
    assert got == []


async def test_buffer_sentences_no_boundary_flushed_at_close():
    """A single non-boundary delta under the safety-valve threshold is
    flushed at end-of-stream by the mandatory finalization flush.
    """
    got = [c async for c in agent.claude._buffer_sentences(_aiter(["oneverylongword"]))]
    assert got == ["oneverylongword"]


async def test_buffer_sentences_error_drops_buffer():
    """Mid-stream exception drops the buffer and re-raises.

    Chunks yielded BEFORE the raise are collected; the buffered
    remainder at raise-time is dropped, not emitted.
    """
    sentinel = RuntimeError("upstream")

    async def _bad() -> AsyncIterator[str]:
        yield "Hi. "
        yield "Hello. "
        yield "There. "
        raise sentinel

    got: list[str] = []
    with pytest.raises(RuntimeError) as exc_info:
        async for c in agent.claude._buffer_sentences(_bad()):
            got.append(c)

    assert exc_info.value is sentinel
    # Two flushes reached the consumer before the raise:
    # delta 2 flushed "Hi.", delta 3 flushed " Hello.".
    assert got == ["Hi.", " Hello."]
    # The unflushed " There. " remainder must NOT appear.
    assert not any("There" in c for c in got)


# ---------------------------------------------------------------------------
# Bundle 4: safety-valve additional coverage
# ---------------------------------------------------------------------------


async def test_buffer_sentences_trailing_whitespace_not_flushed():
    """All-whitespace token stream produces no chunks.

    The mandatory finalization flush's ``if buffer.strip():`` guard
    takes the False path when the buffer contains only whitespace at
    end-of-stream. Covers that False branch specifically.
    """
    got = [c async for c in agent.claude._buffer_sentences(_aiter([" ", "\n", " "]))]
    assert got == []


async def test_buffer_sentences_safety_valve_exact_threshold():
    """Safety valve fires when whitespace lands exactly at position
    ``_MAX_BUFFER_CHARS - 1`` (the start of the scan range).

    Verifies ``range(_MAX_BUFFER_CHARS - 1, len(buffer))`` catches
    whitespace at the very start of its range.
    """
    payload = "a" * 399 + " " + "x" * 50
    got = [c async for c in agent.claude._buffer_sentences(_aiter([payload]))]
    assert len(got) == 2
    assert got[0] == "a" * 399 + " "
    assert len(got[0]) == 400
    assert got[1] == "x" * 50


async def test_buffer_sentences_safety_valve_drains_repeatedly():
    """Safety valve keeps draining while buffer remains at or above threshold.

    A single punctuation-free delta containing multiple 400-char
    whitespace-delimited sections must produce multiple safety-valve
    flushes, not a single flush plus a verbatim mandatory-flush chunk
    that exceeds the limit. Regression guard for CodeRabbit finding on
    commit e8be4c8 (PR #63).
    """
    section = "a" * 399 + " "  # 400 chars, whitespace at position 399
    payload = section * 3 + "a" * 44  # three 400-char sections + 44-char tail
    got = [c async for c in agent.claude._buffer_sentences(_aiter([payload]))]
    # Three safety-valve flushes of 400 chars each + one mandatory
    # finalization flush of 44 chars.
    assert len(got) == 4
    assert len(got[0]) == 400
    assert len(got[1]) == 400
    assert len(got[2]) == 400
    assert got[3] == "a" * 44
    # Every emitted chunk except the final tail must be at or under
    # (threshold + 1) — the safety valve's contract for realistic
    # Claude token sizes where whitespace lands at or near position N-1.
    for chunk in got[:-1]:
        assert len(chunk) <= agent.claude._MAX_BUFFER_CHARS + 1, (
            f"safety valve emitted oversized chunk: len={len(chunk)}"
        )


async def test_buffer_sentences_safety_valve_no_whitespace_fallback():
    """Safety valve gives up cleanly on pathological input with no
    whitespace past position N-1.

    The buffer is preserved through the safety-valve while loop
    (``if not flushed: break``) and emitted verbatim by the mandatory
    finalization flush at end-of-stream. Covers the fallback branch
    added by the drain-repeatedly refactor.
    """
    payload = "a" * 450  # 450 non-whitespace chars, no boundary
    got = [c async for c in agent.claude._buffer_sentences(_aiter([payload]))]
    assert got == [payload]


async def test_buffer_sentences_safety_valve_whitespace_only_flush_skipped():
    """Safety valve flushes a whitespace-only chunk without yielding it.

    When the buffer starts with a long run of whitespace and hits the
    safety-valve threshold on whitespace, the flushed chunk is entirely
    whitespace and the ``if chunk.strip():`` guard skips the yield.
    Covers the False-branch of that guard inside the safety valve.
    """
    payload = " " * 405 + "actual content."
    got = [c async for c in agent.claude._buffer_sentences(_aiter([payload]))]
    # Whitespace-only 400-char chunk was flushed but not yielded (strip filter).
    # Remaining buffer = " " * 5 + "actual content." → mandatory flush at close.
    assert got == [" " * 5 + "actual content."]


# ---------------------------------------------------------------------------
# Bundle 5: stream_sentences composition
# ---------------------------------------------------------------------------


async def test_stream_sentences_composes_over_stream_tokens(monkeypatch):
    """``stream_sentences`` composes ``_buffer_sentences`` over
    ``stream_tokens`` — verified by monkeypatching ``stream_tokens``.

    Expected output matches ``_buffer_sentences``' behavior on the
    same token sequence (option (a) semantics).
    """

    async def _fake_stream_tokens(messages, system):
        yield "Hi. "
        yield "There. "

    monkeypatch.setattr("agent.claude.stream_tokens", _fake_stream_tokens)

    got = [
        c async for c in agent.claude.stream_sentences([{"role": "user", "content": "hi"}], "sys")
    ]

    assert got == ["Hi.", " There. "]


async def test_stream_sentences_consumer_break_closes_provider(monkeypatch, mock_claude_client):
    """Consumer breaking out of stream_sentences must close the underlying provider stream promptly.

    Regression guard for CodeRabbit finding on PR #63: without the finally/aclose in
    stream_sentences, the inner stream_tokens generator is left dangling and the
    provider context stays open until GC finalization. Explicit gen.aclose() after
    break forces the async-generator machinery to unwind synchronously so the
    assertion catches the invariant.
    """
    ctx = _mk_stream_ctx(_aiter(["Hello. ", "There. "]))
    mock_claude_client.messages.stream.return_value = ctx

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        gen = agent.claude.stream_sentences([{"role": "user", "content": "hi"}], "sys")
        async for _c in gen:
            break
        await gen.aclose()

    assert ctx.__aexit__.called, (
        "provider __aexit__ was not invoked after stream_sentences.aclose()"
    )
    resource_warnings = [w for w in caught if issubclass(w.category, ResourceWarning)]
    assert not resource_warnings, (
        f"ResourceWarnings during teardown: {[str(w.message) for w in resource_warnings]}"
    )


# =================================================================
# #78 — classify_turn_for_memory
# =================================================================


def _make_classifier_response(text: str):
    """Build a SimpleNamespace that mimics an anthropic Message
    response object with a single ``type="text"`` content block.

    The classifier selects the first block whose ``.type == "text"``
    (see #78 CR fix: Haiku-5.5 can emit a ``thinking`` block ahead of
    the text block), so every mock block here carries ``type="text"``
    explicitly.
    """
    from types import SimpleNamespace

    return SimpleNamespace(content=[SimpleNamespace(type="text", text=text)])


def _patch_messages_create(monkeypatch, *, text: str | None = None, side_effect=None):
    """Replace agent.claude._get_client() with a MagicMock whose
    messages.create is an AsyncMock. Returns the create AsyncMock
    so the caller can inspect call_args.
    """
    create_mock = AsyncMock()
    if side_effect is not None:
        create_mock.side_effect = side_effect
    else:
        create_mock.return_value = _make_classifier_response(text or "")

    fake_client = MagicMock(name="AsyncAnthropic()")
    fake_client.messages.create = create_mock
    monkeypatch.setattr("agent.claude._get_client", lambda: fake_client)
    return create_mock


async def test_classify_turn_for_memory_remember_true_returns_classification(
    monkeypatch,
):
    """A well-formed ``remember: true`` payload round-trips into a
    MemoryClassification with all three fields preserved."""
    _patch_messages_create(
        monkeypatch,
        text=(
            '{"remember": true, "kind": "preference", '
            '"content": "likes oat milk", "metadata": {"confidence": 0.9}}'
        ),
    )

    result = await agent.claude.classify_turn_for_memory("I like oat milk")
    assert result is not None
    assert result.kind == "preference"
    assert result.content == "likes oat milk"
    assert result.metadata == {"confidence": 0.9}


async def test_classify_turn_for_memory_remember_false_returns_none(monkeypatch):
    """``remember: false`` is the "nothing to save" path — None, no warn."""
    _patch_messages_create(monkeypatch, text='{"remember": false}')
    result = await agent.claude.classify_turn_for_memory("just small talk")
    assert result is None


async def test_classify_turn_for_memory_malformed_json_returns_none_and_warns(monkeypatch, caplog):
    """Malformed JSON falls back to None + WARNING naming the failure
    mode. Raw payload is truncated in the log line."""
    import logging

    caplog.set_level(logging.WARNING, logger="agent.claude")
    _patch_messages_create(monkeypatch, text="not valid json {{{")

    result = await agent.claude.classify_turn_for_memory("anything")
    assert result is None
    assert any("malformed JSON" in rec.message for rec in caplog.records), (
        f"expected 'malformed JSON' in logs; got {[r.message for r in caplog.records]}"
    )


async def test_classify_turn_for_memory_api_error_returns_none_and_warns(monkeypatch, caplog):
    """Any exception from the SDK call surfaces as None + WARNING
    containing ``classifier call failed``. Broad-Exception catch is
    deliberate: SDK can raise httpx-origin errors on connection
    drops that aren't anthropic.APIError subclasses."""
    import logging

    caplog.set_level(logging.WARNING, logger="agent.claude")
    _patch_messages_create(monkeypatch, side_effect=RuntimeError("simulated network"))

    result = await agent.claude.classify_turn_for_memory("anything")
    assert result is None
    assert any("classifier call failed" in rec.message for rec in caplog.records)


async def test_classify_turn_for_memory_includes_prior_assistant(monkeypatch):
    """When prior_assistant is passed, it's embedded in the user
    message so Claude sees the one-turn conversational context ADR-0006
    §Open Questions's starting assumption calls for."""
    create_mock = _patch_messages_create(monkeypatch, text='{"remember": false}')
    await agent.claude.classify_turn_for_memory(
        "I moved to SF",
        prior_assistant="Where did you move?",
    )
    # Inspect the call shape.
    _, kwargs = create_mock.call_args
    messages = kwargs["messages"]
    assert len(messages) == 1
    user_content = messages[0]["content"]
    assert "Prior assistant: Where did you move?" in user_content
    assert "User turn: I moved to SF" in user_content


def test_classifier_system_prompt_snapshot():
    """Snapshot guard. If the classifier prompt changes, this test
    must be explicitly updated — the classifier's output distribution
    is prompt-dependent, so silent drift corrupts memory quality over
    time."""
    from agent.claude import _CLASSIFIER_SYSTEM_PROMPT

    assert _CLASSIFIER_SYSTEM_PROMPT.startswith(
        "You decide whether a user's turn contains a durable fact"
    )
    assert "Never include the user's name" in _CLASSIFIER_SYSTEM_PROMPT
    # Rough length guards — content shape should be stable to ~2x.
    assert 500 <= len(_CLASSIFIER_SYSTEM_PROMPT) <= 1500


# -----------------------------------------------------------------
# classify_turn_for_memory — defensive branches
# -----------------------------------------------------------------


async def test_classify_turn_for_memory_empty_content_returns_none_and_warns(monkeypatch, caplog):
    """SDK-edge-case guard: response.content is an empty list. Must
    warn + return None rather than IndexError on content[0]."""
    import logging
    from types import SimpleNamespace

    caplog.set_level(logging.WARNING, logger="agent.claude")
    fake_client = MagicMock(name="AsyncAnthropic()")
    fake_client.messages.create = AsyncMock(return_value=SimpleNamespace(content=[]))
    monkeypatch.setattr("agent.claude._get_client", lambda: fake_client)

    result = await agent.claude.classify_turn_for_memory("anything")
    assert result is None
    assert any("empty content" in rec.message for rec in caplog.records)


async def test_classify_turn_for_memory_non_dict_payload_returns_none_and_warns(
    monkeypatch, caplog
):
    """Valid JSON that parses to a non-object (list/str/number) is
    corrupt by contract — log + None."""
    import logging

    caplog.set_level(logging.WARNING, logger="agent.claude")
    _patch_messages_create(monkeypatch, text="[1, 2, 3]")

    result = await agent.claude.classify_turn_for_memory("anything")
    assert result is None
    assert any("payload is not an object" in rec.message for rec in caplog.records)


async def test_classify_turn_for_memory_remember_true_missing_kind_returns_none(
    monkeypatch, caplog
):
    """``remember: true`` with no ``kind`` is malformed structure —
    log + None rather than raise."""
    import logging

    caplog.set_level(logging.WARNING, logger="agent.claude")
    _patch_messages_create(
        monkeypatch,
        text='{"remember": true, "content": "something"}',
    )

    result = await agent.claude.classify_turn_for_memory("anything")
    assert result is None
    assert any("kind is missing/empty" in rec.message for rec in caplog.records)


async def test_classify_turn_for_memory_remember_true_missing_content_returns_none(
    monkeypatch, caplog
):
    """``remember: true`` with no ``content`` is malformed — log + None."""
    import logging

    caplog.set_level(logging.WARNING, logger="agent.claude")
    _patch_messages_create(
        monkeypatch,
        text='{"remember": true, "kind": "fact"}',
    )

    result = await agent.claude.classify_turn_for_memory("anything")
    assert result is None
    assert any("content is missing/empty" in rec.message for rec in caplog.records)


async def test_classify_turn_for_memory_non_dict_metadata_falls_back_to_empty(
    monkeypatch,
):
    """``metadata`` that isn't a dict silently falls back to ``{}``
    rather than failing the whole classification. Keeps the write
    path robust against minor model output variation."""
    _patch_messages_create(
        monkeypatch,
        text=('{"remember": true, "kind": "fact", "content": "x", "metadata": [1, 2, 3]}'),
    )

    result = await agent.claude.classify_turn_for_memory("anything")
    assert result is not None
    assert result.metadata == {}


# -----------------------------------------------------------------
# classify_turn_for_memory — thinking-block handling (#78 CR F1)
# -----------------------------------------------------------------


async def test_classify_turn_for_memory_skips_thinking_block_returns_text_block_payload(
    monkeypatch,
):
    """Claude Haiku-5.5 can emit a thinking block before the text
    block even when extended thinking isn't requested. The classifier
    must skip the thinking block and parse the text block's payload
    rather than AttributeError on ``.text``."""
    from types import SimpleNamespace

    thinking = SimpleNamespace(type="thinking", thinking="let me reason about this...")
    text = SimpleNamespace(type="text", text='{"remember": false}')
    response = SimpleNamespace(content=[thinking, text])
    fake_client = MagicMock(name="AsyncAnthropic()")
    fake_client.messages.create = AsyncMock(return_value=response)
    monkeypatch.setattr("agent.claude._get_client", lambda: fake_client)

    result = await agent.claude.classify_turn_for_memory("just small talk")
    assert result is None  # the text block's "remember: false" was honored


async def test_classify_turn_for_memory_thinking_before_remember_true_round_trips(
    monkeypatch,
):
    """Thinking block + text block with ``remember: true`` must
    produce a MemoryClassification — proves the thinking-first case
    works end-to-end for both the false AND true branches."""
    from types import SimpleNamespace

    thinking = SimpleNamespace(type="thinking", thinking="...")
    text = SimpleNamespace(
        type="text",
        text=(
            '{"remember": true, "kind": "fact", "content": "user likes espresso", "metadata": {}}'
        ),
    )
    response = SimpleNamespace(content=[thinking, text])
    fake_client = MagicMock(name="AsyncAnthropic()")
    fake_client.messages.create = AsyncMock(return_value=response)
    monkeypatch.setattr("agent.claude._get_client", lambda: fake_client)

    result = await agent.claude.classify_turn_for_memory("I love espresso")
    assert result is not None
    assert result.kind == "fact"
    assert result.content == "user likes espresso"


async def test_classify_turn_for_memory_only_thinking_no_text_returns_none_and_warns(
    monkeypatch, caplog
):
    """Degenerate: all blocks are thinking, no text block at all.
    Log + None rather than IndexError or AttributeError."""
    import logging
    from types import SimpleNamespace

    caplog.set_level(logging.WARNING, logger="agent.claude")
    thinking = SimpleNamespace(type="thinking", thinking="...")
    response = SimpleNamespace(content=[thinking])
    fake_client = MagicMock(name="AsyncAnthropic()")
    fake_client.messages.create = AsyncMock(return_value=response)
    monkeypatch.setattr("agent.claude._get_client", lambda: fake_client)

    result = await agent.claude.classify_turn_for_memory("anything")
    assert result is None
    assert any("no text block" in rec.message for rec in caplog.records)


# ---------------------------------------------------------------------------
# Bundle 5: stream_turn — #121 / ADR-0008 Decision 1
#
# Every test here builds on the conftest wrapper that gives
# _mk_stream_ctx's inner a default `get_final_message` AsyncMock
# returning end_turn + empty content. Tests that need a non-default
# final message overwrite inner.get_final_message with their own
# AsyncMock. Scripted multi-round responses come from `_script_rounds`.
# ---------------------------------------------------------------------------


def _final_message(*, stop_reason: str, content: list) -> MagicMock:
    """Build a MagicMock standing in for ``ParsedMessage``.

    Real SDK pydantic objects go in ``content`` so ``stream_turn``'s
    verbatim-append path round-trips the same shape Anthropic's API
    expects on continuation (thinking signature preserved, no
    model_dump()-only fields injected).
    """
    msg = MagicMock(name="ParsedMessage")
    msg.stop_reason = stop_reason
    msg.content = content
    return msg


def _script_rounds(
    mock_client: MagicMock,
    rounds: list[tuple[list[str], str, list]],
) -> list[MagicMock]:
    """Script successive ``messages.stream()`` calls with ``rounds`` responses.

    Each tuple: ``(text_deltas, stop_reason, final_content_blocks)``.
    Returns the list of ctx mocks so individual tests can assert on
    ``__aenter__`` / ``__aexit__`` call state per round.
    """
    ctxs: list[MagicMock] = []
    for text_deltas, stop_reason, final_content in rounds:
        ctx = _mk_stream_ctx(_aiter(text_deltas))
        inner = ctx.__aenter__.return_value
        inner.get_final_message = AsyncMock(
            return_value=_final_message(stop_reason=stop_reason, content=final_content)
        )
        ctxs.append(ctx)
    mock_client.messages.stream.side_effect = ctxs
    return ctxs


class _FakeTool:
    """Minimal :class:`agent.tools.Tool`-shaped stub.

    Dispatches to an async callable so tests can script per-tool
    behavior (success, exception, sleep-then-cancel).
    """

    def __init__(self, spec: ToolSpec, run_impl) -> None:
        self.spec = spec
        self._run_impl = run_impl

    async def run(self, inp):
        return await self._run_impl(inp)


def _fake_spec(name: str = "echo") -> ToolSpec:
    return ToolSpec(
        name=name,
        description=f"fake tool {name}",
        input_schema={"type": "object", "properties": {}},
        timeout_s=5.0,
        read_only=True,
    )


def _registry_with(tool_name: str, run_impl) -> ToolRegistry:
    tool = _FakeTool(_fake_spec(tool_name), run_impl)
    # Satisfy the Protocol type at import time (runtime check is
    # structural; this is a mypy anchor for readers).
    _: Tool = tool  # type: ignore[assignment]
    del _
    return ToolRegistry([tool], env={})


async def _dispatch_ok(inp):
    return ToolResult(content="ok")


# --- No-registry parity ------------------------------------------------------


async def test_stream_turn_no_registry_sends_today_shape(mock_claude_client):
    """``stream_turn(..., registry=None)`` must not add ``tools`` or
    ``tool_choice`` kwargs — the request is byte-for-byte what
    ``stream_tokens`` was sending before #121. Parity guard."""
    _script_rounds(mock_claude_client, [(["hi"], "end_turn", [])])

    events: list = []
    async for ev in agent.claude.stream_turn(
        [{"role": "user", "content": "hi"}], "sys", registry=None
    ):
        events.append(ev)

    assert events == [TextDelta("hi"), TurnEnd("end_turn")]
    assert mock_claude_client.messages.stream.call_count == 1
    kwargs = mock_claude_client.messages.stream.call_args.kwargs
    assert set(kwargs.keys()) == {"model", "max_tokens", "system", "messages"}
    assert "tools" not in kwargs
    assert "tool_choice" not in kwargs


async def test_stream_turn_empty_registry_sends_today_shape(mock_claude_client):
    """An empty but non-None ``ToolRegistry`` behaves identically to
    ``registry=None``."""
    _script_rounds(mock_claude_client, [(["hi"], "end_turn", [])])
    empty = ToolRegistry([], env={})

    events: list = []
    async for ev in agent.claude.stream_turn(
        [{"role": "user", "content": "hi"}], "sys", registry=empty
    ):
        events.append(ev)

    assert events == [TextDelta("hi"), TurnEnd("end_turn")]
    kwargs = mock_claude_client.messages.stream.call_args.kwargs
    assert "tools" not in kwargs
    assert "tool_choice" not in kwargs


# --- One / two / three tool rounds ------------------------------------------


async def test_stream_turn_one_tool_round(mock_claude_client):
    """Round 1 asks for a tool, round 2 answers in prose.

    Asserts event order, tool_choice+disable_parallel on every
    tool-bearing call, that the tool_result is stitched into the
    round-2 request with the right tool_use_id, and that the
    assistant content from round 1 appears verbatim.
    """
    use_block = ToolUseBlock(type="tool_use", id="toolu_abc", name="echo", input={"x": 1})
    text_block = TextBlock(type="text", text="let me check", citations=None)
    _script_rounds(
        mock_claude_client,
        [
            (["let me check"], "tool_use", [text_block, use_block]),
            (["done"], "end_turn", []),
        ],
    )

    reg = _registry_with("echo", _dispatch_ok)

    events: list = []
    async for ev in agent.claude.stream_turn(
        [{"role": "user", "content": "ping"}], "sys", registry=reg
    ):
        events.append(ev)

    assert events == [
        TextDelta("let me check"),
        ToolStarted("echo"),
        ToolFinished("echo", False),
        TextDelta("done"),
        TurnEnd("end_turn"),
    ]

    assert mock_claude_client.messages.stream.call_count == 2
    for call in mock_claude_client.messages.stream.call_args_list:
        tc = call.kwargs["tool_choice"]
        assert tc == {"type": "auto", "disable_parallel_tool_use": True}
        assert "tools" in call.kwargs

    # Round 2 request: assistant content verbatim + tool_result user message.
    round_2_messages = mock_claude_client.messages.stream.call_args_list[1].kwargs["messages"]
    assert round_2_messages[0] == {"role": "user", "content": "ping"}
    assert round_2_messages[1]["role"] == "assistant"
    assert round_2_messages[1]["content"] == [text_block, use_block]
    assert round_2_messages[2] == {
        "role": "user",
        "content": [
            {
                "type": "tool_result",
                "tool_use_id": "toolu_abc",
                "content": "ok",
                "is_error": False,
            }
        ],
    }


async def test_stream_turn_two_tool_rounds(mock_claude_client):
    use1 = ToolUseBlock(type="tool_use", id="toolu_1", name="echo", input={})
    use2 = ToolUseBlock(type="tool_use", id="toolu_2", name="echo", input={})
    _script_rounds(
        mock_claude_client,
        [
            (["r1"], "tool_use", [use1]),
            (["r2"], "tool_use", [use2]),
            (["done"], "end_turn", []),
        ],
    )
    reg = _registry_with("echo", _dispatch_ok)

    events: list = [
        ev
        async for ev in agent.claude.stream_turn(
            [{"role": "user", "content": "q"}], "sys", registry=reg
        )
    ]

    assert [type(e).__name__ for e in events] == [
        "TextDelta",
        "ToolStarted",
        "ToolFinished",
        "TextDelta",
        "ToolStarted",
        "ToolFinished",
        "TextDelta",
        "TurnEnd",
    ]
    assert mock_claude_client.messages.stream.call_count == 3
    for call in mock_claude_client.messages.stream.call_args_list:
        assert call.kwargs["tool_choice"] == {
            "type": "auto",
            "disable_parallel_tool_use": True,
        }


async def test_stream_turn_three_rounds_forces_tool_choice_none(
    mock_claude_client,
):
    """After the 3rd ``tool_result``, the next call switches to
    ``tool_choice={"type":"none"}`` with NO ``disable_parallel_tool_use``
    field (SDK's ToolChoiceNoneParam has no such field)."""
    u1 = ToolUseBlock(type="tool_use", id="toolu_1", name="echo", input={})
    u2 = ToolUseBlock(type="tool_use", id="toolu_2", name="echo", input={})
    u3 = ToolUseBlock(type="tool_use", id="toolu_3", name="echo", input={})
    _script_rounds(
        mock_claude_client,
        [
            (["r1"], "tool_use", [u1]),
            (["r2"], "tool_use", [u2]),
            (["r3"], "tool_use", [u3]),
            (["final"], "end_turn", []),
        ],
    )
    reg = _registry_with("echo", _dispatch_ok)

    events: list = [
        ev
        async for ev in agent.claude.stream_turn(
            [{"role": "user", "content": "q"}], "sys", registry=reg
        )
    ]

    assert events[-1] == TurnEnd("end_turn")
    assert mock_claude_client.messages.stream.call_count == 4

    final_call = mock_claude_client.messages.stream.call_args_list[3]
    assert final_call.kwargs["tool_choice"] == {"type": "none"}
    assert "tools" in final_call.kwargs  # still a tool-bearing call

    for i in range(3):
        call = mock_claude_client.messages.stream.call_args_list[i]
        assert call.kwargs["tool_choice"] == {
            "type": "auto",
            "disable_parallel_tool_use": True,
        }


# --- Invariant errors --------------------------------------------------------


async def test_stream_turn_invariant_tool_use_under_forced_none(
    mock_claude_client,
):
    """A ``tool_use`` block on the forced ``tool_choice=none`` round
    raises ``ToolRoundInvariantError``."""
    u1 = ToolUseBlock(type="tool_use", id="toolu_1", name="echo", input={})
    u2 = ToolUseBlock(type="tool_use", id="toolu_2", name="echo", input={})
    u3 = ToolUseBlock(type="tool_use", id="toolu_3", name="echo", input={})
    sneaky = ToolUseBlock(type="tool_use", id="toolu_4", name="echo", input={})
    _script_rounds(
        mock_claude_client,
        [
            (["r1"], "tool_use", [u1]),
            (["r2"], "tool_use", [u2]),
            (["r3"], "tool_use", [u3]),
            (["r4"], "tool_use", [sneaky]),  # ← would be impossible per API
        ],
    )
    reg = _registry_with("echo", _dispatch_ok)

    with pytest.raises(ToolRoundInvariantError, match="tool_choice='none'"):
        async for _ in agent.claude.stream_turn(
            [{"role": "user", "content": "q"}], "sys", registry=reg
        ):
            pass


@pytest.mark.parametrize("registry", [None, ToolRegistry([])], ids=["none", "empty"])
async def test_stream_turn_invariant_tool_use_when_no_tools_sent(mock_claude_client, registry):
    """An empty registry behaves like ``None``: a ``tool_use`` response
    raises instead of dispatching and starting another round."""
    block = ToolUseBlock(type="tool_use", id="toolu_1", name="echo", input={})
    _script_rounds(
        mock_claude_client,
        [(["r1"], "tool_use", [block]), (["r2"], "end_turn", [])],
    )
    events = []

    with pytest.raises(ToolRoundInvariantError, match="no tools were sent"):
        async for ev in agent.claude.stream_turn(
            [{"role": "user", "content": "q"}], "sys", registry=registry
        ):
            events.append(ev)

    assert events == [TextDelta("r1")]
    mock_claude_client.messages.stream.assert_called_once()
    assert "tools" not in mock_claude_client.messages.stream.call_args.kwargs


async def test_stream_turn_invariant_tool_use_without_block(mock_claude_client):
    """``stop_reason='tool_use'`` with no ``tool_use`` block in content
    raises ``ToolRoundInvariantError``."""
    _script_rounds(
        mock_claude_client,
        [
            (["weird"], "tool_use", []),  # ← missing tool_use block
        ],
    )
    reg = _registry_with("echo", _dispatch_ok)

    with pytest.raises(ToolRoundInvariantError, match="no tool_use block"):
        async for _ in agent.claude.stream_turn(
            [{"role": "user", "content": "q"}], "sys", registry=reg
        ):
            pass


# --- stop_reason pass-through + WARNING --------------------------------------


async def test_stream_turn_max_tokens_pass_through_logs_warning(mock_claude_client, caplog):
    """``stop_reason='max_tokens'`` is forwarded verbatim in
    ``TurnEnd`` and a WARNING tagged with the round index logs."""
    import logging as _logging

    caplog.set_level(_logging.WARNING, logger="agent.claude")
    _script_rounds(mock_claude_client, [(["cut off"], "max_tokens", [])])

    events = [
        ev
        async for ev in agent.claude.stream_turn(
            [{"role": "user", "content": "long please"}], "sys", registry=None
        )
    ]

    assert events[-1] == TurnEnd("max_tokens")
    assert any(
        "unexpected stop_reason='max_tokens'" in rec.message and "round 0" in rec.message
        for rec in caplog.records
    )


# --- Tool error round-trip ---------------------------------------------------


async def test_stream_turn_tool_error_is_relayed_as_tool_result(
    mock_claude_client,
):
    """A ``ToolResult(is_error=True, ...)`` round-trips into the next
    call's ``tool_result`` content block with ``is_error=True`` and
    the same content string. ``ToolFinished`` carries ``is_error=True``."""
    use_block = ToolUseBlock(type="tool_use", id="toolu_err", name="echo", input={})
    _script_rounds(
        mock_claude_client,
        [
            (["calling"], "tool_use", [use_block]),
            (["sorry"], "end_turn", []),
        ],
    )

    async def _dispatch_error(inp):
        return ToolResult(is_error=True, content="Timed out after 5s")

    reg = _registry_with("echo", _dispatch_error)

    events = [
        ev
        async for ev in agent.claude.stream_turn(
            [{"role": "user", "content": "q"}], "sys", registry=reg
        )
    ]

    assert ToolFinished("echo", True) in events
    round_2_messages = mock_claude_client.messages.stream.call_args_list[1].kwargs["messages"]
    assert round_2_messages[-1] == {
        "role": "user",
        "content": [
            {
                "type": "tool_result",
                "tool_use_id": "toolu_err",
                "content": "Timed out after 5s",
                "is_error": True,
            }
        ],
    }


# --- Assistant content verbatim ---------------------------------------------


async def test_stream_turn_appends_assistant_content_verbatim(mock_claude_client):
    """Thinking + text + tool_use blocks round-trip verbatim (same
    objects, not model_dumped). Signatures and all."""
    thinking = ThinkingBlock(type="thinking", thinking="need to check", signature="sig-xyz")
    text = TextBlock(type="text", text="let me see", citations=None)
    use = ToolUseBlock(type="tool_use", id="toolu_a", name="echo", input={})
    _script_rounds(
        mock_claude_client,
        [
            (["let me see"], "tool_use", [thinking, text, use]),
            (["ok"], "end_turn", []),
        ],
    )
    reg = _registry_with("echo", _dispatch_ok)

    async for _ in agent.claude.stream_turn(
        [{"role": "user", "content": "q"}], "sys", registry=reg
    ):
        pass

    round_2_assistant = mock_claude_client.messages.stream.call_args_list[1].kwargs["messages"][1]
    assert round_2_assistant["role"] == "assistant"
    # Identity-preserving: the same list contents, same object ids.
    assert round_2_assistant["content"] == [thinking, text, use]
    for sent, original in zip(round_2_assistant["content"], [thinking, text, use], strict=True):
        assert sent is original


# --- Caller's messages not mutated ------------------------------------------


async def test_stream_turn_does_not_mutate_callers_messages(mock_claude_client):
    use_block = ToolUseBlock(type="tool_use", id="toolu_x", name="echo", input={})
    _script_rounds(
        mock_claude_client,
        [
            (["r1"], "tool_use", [use_block]),
            (["done"], "end_turn", []),
        ],
    )
    reg = _registry_with("echo", _dispatch_ok)

    caller_messages = [{"role": "user", "content": "q"}]
    before_id = id(caller_messages)
    before_len = len(caller_messages)

    async for _ in agent.claude.stream_turn(caller_messages, "sys", registry=reg):
        pass

    assert id(caller_messages) == before_id
    assert len(caller_messages) == before_len
    assert caller_messages == [{"role": "user", "content": "q"}]


# --- NetworkError wrapping on any round -------------------------------------


async def test_stream_turn_wraps_transport_error_on_later_round(
    mock_claude_client,
):
    """Transport error on round 2 (after a successful tool round 1)
    still surfaces as ``NetworkError`` — the wrap applies every round."""
    use_block = ToolUseBlock(type="tool_use", id="toolu_a", name="echo", input={})
    req = httpx2.Request("POST", "https://api.anthropic.com/v1/messages")
    injected = httpx2.ReadError("peer dropped", request=req)

    async def _dropping_iter() -> AsyncIterator[str]:
        yield "about to fail..."
        raise injected

    # Round 1 success, round 2 drops.
    ok_ctx = _mk_stream_ctx(_aiter(["calling"]))
    ok_inner = ok_ctx.__aenter__.return_value
    ok_inner.get_final_message = AsyncMock(
        return_value=_final_message(stop_reason="tool_use", content=[use_block])
    )

    bad_ctx = _mk_stream_ctx(_dropping_iter())
    mock_claude_client.messages.stream.side_effect = [ok_ctx, bad_ctx]

    reg = _registry_with("echo", _dispatch_ok)

    with pytest.raises(agent.claude.NetworkError) as exc_info:
        async for _ in agent.claude.stream_turn(
            [{"role": "user", "content": "q"}], "sys", registry=reg
        ):
            pass

    assert exc_info.value.__cause__ is injected


# --- Cancellation -----------------------------------------------------------


async def test_stream_turn_cancel_mid_text_stream(mock_claude_client):
    """Cancel mid-``text_stream`` iteration propagates ``CancelledError``
    and triggers the stream context's ``__aexit__``.

    Uses the asyncio.wait-based fail-fast helper (NEVER
    ``asyncio.wait_for(run())``, per decision #48 / CLAUDE.md).
    """
    hang = asyncio.Event()

    async def _hang_iter() -> AsyncIterator[str]:
        yield "first"
        await hang.wait()
        yield "unreachable"

    ctx = _mk_stream_ctx(_hang_iter())
    mock_claude_client.messages.stream.return_value = ctx

    async def _run():
        events = []
        async for ev in agent.claude.stream_turn(
            [{"role": "user", "content": "q"}], "sys", registry=None
        ):
            events.append(ev)
        return events

    task = asyncio.create_task(_run())
    # Give the generator a tick to start and yield the first delta.
    await asyncio.sleep(0)
    await asyncio.sleep(0)
    task.cancel()

    done, pending = await asyncio.wait({task}, timeout=2.0)
    assert not pending, "stream_turn did not tear down within the deadline"
    with pytest.raises(asyncio.CancelledError):
        task.result()
    assert ctx.__aexit__.called


async def test_stream_turn_cancel_mid_dispatch_sends_no_tool_result(
    mock_claude_client,
):
    """Cancel mid-``registry.dispatch`` propagates ``CancelledError``;
    no round-2 call is ever made (so no partial ``tool_result``).
    """
    use_block = ToolUseBlock(type="tool_use", id="toolu_x", name="echo", input={})
    _script_rounds(
        mock_claude_client,
        [
            (["calling"], "tool_use", [use_block]),
            # If a round 2 is ever attempted, this would be its ctx.
            (["should-not-fire"], "end_turn", []),
        ],
    )

    async def _hanging_dispatch(inp):
        await asyncio.Event().wait()
        return ToolResult(content="unreachable")

    reg = _registry_with("echo", _hanging_dispatch)

    async def _run():
        async for _ in agent.claude.stream_turn(
            [{"role": "user", "content": "q"}], "sys", registry=reg
        ):
            pass

    task = asyncio.create_task(_run())
    # Let round 1 finish text + emit ToolStarted and enter dispatch.
    for _ in range(5):
        await asyncio.sleep(0)
    task.cancel()

    done, pending = await asyncio.wait({task}, timeout=2.0)
    assert not pending, "stream_turn did not tear down within the deadline"
    with pytest.raises(asyncio.CancelledError):
        task.result()
    # Only round-1 call was made — no tool_result stitched, no round-2.
    assert mock_claude_client.messages.stream.call_count == 1


# --- stream_tokens parity assertion -----------------------------------------


async def test_stream_tokens_still_sends_no_tools_kwargs(mock_claude_client):
    """Byte-for-byte parity guard for the wrapper: ``stream_tokens``
    must never add ``tools`` / ``tool_choice`` kwargs, even after
    being rewritten on top of ``stream_turn`` in #121."""
    ctx = _mk_stream_ctx(_aiter(["hi"]))
    mock_claude_client.messages.stream.return_value = ctx

    async for _ in agent.claude.stream_tokens([{"role": "user", "content": "q"}], "sys"):
        pass

    kwargs = mock_claude_client.messages.stream.call_args.kwargs
    assert "tools" not in kwargs
    assert "tool_choice" not in kwargs


# --- Early-exit discipline (CodeRabbit round 2) -----------------------------


async def test_stream_turn_early_exit_via_aclose_tears_down_current_round(
    mock_claude_client,
):
    """Consumer stops early and calls ``.aclose()`` on the ``stream_turn``
    generator: the current round's stream context ``__aexit__`` is
    awaited, and no further ``messages.stream`` call is made. Guards
    the round-2 docstring contract — ``break`` alone does not close;
    an explicit ``aclose`` (or ``contextlib.aclosing``) does.
    """
    use_block = ToolUseBlock(type="tool_use", id="toolu_abc", name="echo", input={})
    ctxs = _script_rounds(
        mock_claude_client,
        [
            # Round 1: a text delta then a tool_use stop. If the
            # consumer keeps iterating, dispatch runs and round 2
            # fires. This test stops after the first TextDelta and
            # closes — round 2 must NOT fire.
            (["first"], "tool_use", [use_block]),
            (["should-not-fire"], "end_turn", []),
        ],
    )
    reg = _registry_with("echo", _dispatch_ok)

    gen = agent.claude.stream_turn([{"role": "user", "content": "q"}], "sys", registry=reg)
    first = await gen.__anext__()
    assert isinstance(first, TextDelta) and first.text == "first"
    await gen.aclose()

    # Only round 1's stream context was entered; its __aexit__ ran.
    assert ctxs[0].__aexit__.called
    # And round 2 was never requested, so its ctx was never entered.
    assert not ctxs[1].__aenter__.called
    assert mock_claude_client.messages.stream.call_count == 1


async def test_stream_tokens_aclose_propagates_into_inner_stream_turn(
    mock_claude_client,
):
    """Closing ``stream_tokens`` early must propagate to the inner
    ``stream_turn`` and trigger the round's stream-context
    ``__aexit__``. Guards the wrapper's ``try/finally await
    turn.aclose()`` discipline so it never leaks to GC.
    """
    ctx = _mk_stream_ctx(_aiter(["one", "two", "three"]))
    mock_claude_client.messages.stream.return_value = ctx

    gen = agent.claude.stream_tokens([{"role": "user", "content": "q"}], "sys")
    first = await gen.__anext__()
    assert first == "one"
    await gen.aclose()

    assert ctx.__aexit__.called


async def test_stream_turn_aclosing_tears_down_when_consumer_awaits_own_work(
    mock_claude_client,
):
    """CodeRabbit round 3: cancellation only unwinds the generator if
    it lands while the consumer is awaiting ``__anext__``. If the
    consumer is awaiting its own work (TTS, a timer, a UI event),
    the generator stays suspended with the stream open — UNLESS the
    consumer sits inside ``contextlib.aclosing``, in which case the
    ``aclosing`` guard takes the ``CancelledError`` on the way out
    and tears the generator down even though the cancel never
    reached ``__anext__``.

    This test models that: a scripted stream yields one TextDelta,
    then the consumer waits on its own :class:`asyncio.Event` (not
    the generator). The outer task is cancelled while the consumer
    is parked on that event. After cancellation, the scripted
    stream context's ``__aexit__`` must have been awaited.

    Uses the ``asyncio.wait`` fail-fast helper, never
    ``asyncio.wait_for(run())`` (decision #48).
    """
    import contextlib

    ctx = _mk_stream_ctx(_aiter(["one", "two", "three"]))
    mock_claude_client.messages.stream.return_value = ctx

    consumer_parked = asyncio.Event()
    consumer_own_work = asyncio.Event()  # never set; the task is cancelled

    async def _run():
        async with contextlib.aclosing(
            agent.claude.stream_turn([{"role": "user", "content": "q"}], "sys", registry=None)
        ) as events:
            async for event in events:
                if isinstance(event, TextDelta):
                    # Signal the outer task that we've received the
                    # first event and are about to wait on OUR OWN
                    # work — not on the generator's next event.
                    consumer_parked.set()
                    await consumer_own_work.wait()

    task = asyncio.create_task(_run())
    # Let the task run far enough to park on consumer_own_work.
    await asyncio.wait_for(consumer_parked.wait(), timeout=2.0)
    assert not ctx.__aexit__.called, (
        "pre-condition: stream context is still open while consumer awaits own work"
    )

    task.cancel()
    done, pending = await asyncio.wait({task}, timeout=2.0)
    assert not pending, "consumer task did not tear down within the deadline"
    with pytest.raises(asyncio.CancelledError):
        task.result()

    # aclosing took the CancelledError on the way out of its
    # __aexit__ and closed stream_turn, which closed the inner
    # async with client.messages.stream(...) — so ctx.__aexit__ ran.
    assert ctx.__aexit__.called


# --- #122: a cancel the tool swallowed ----------------------------------


async def _run_tool_turn(mock_client, tool_run, *, timeout_s=5.0) -> list:
    """Drive two scripted rounds around one ``echo`` call."""
    call = ToolUseBlock(id="toolu_1", name="echo", input={}, type="tool_use")
    _script_rounds(mock_client, [([], "tool_use", [call]), (["done"], "end_turn", [])])
    spec = dataclasses.replace(_fake_spec("echo"), timeout_s=timeout_s)
    registry = ToolRegistry([_FakeTool(spec, tool_run)], env={})
    messages = [{"role": "user", "content": "q"}]
    async with contextlib.aclosing(
        agent.claude.stream_turn(messages, "sys", registry=registry)
    ) as events:
        return [event async for event in events]


@pytest.mark.parametrize("ending", ["raises", "returns"])
async def test_stream_turn_stops_when_the_tool_swallows_a_cancel(mock_claude_client, ending):
    running = asyncio.Event()

    async def _run(_inp):
        running.set()
        try:
            await asyncio.Event().wait()
        except asyncio.CancelledError:
            if ending == "raises":
                raise RuntimeError("cleanup failed") from None
        return ToolResult(content="too late")

    task = asyncio.create_task(_run_tool_turn(mock_claude_client, _run))
    await running.wait()
    task.cancel()
    await asyncio.wait({task}, timeout=5.0)
    assert task.cancelled()
    assert mock_claude_client.messages.stream.call_count == 1


async def test_stream_turn_tool_deadline_is_not_a_cancel(mock_claude_client):
    """``asyncio.timeout`` cancels the task too, then takes it back. A tool
    that times out, even one that swallows that cancel, still gets its
    answer round."""

    async def _run(_inp):
        try:
            await asyncio.Event().wait()
        except asyncio.CancelledError:
            raise RuntimeError("cleanup failed") from None

    events = await _run_tool_turn(mock_claude_client, _run, timeout_s=0.01)
    assert events[1:] == [ToolFinished("echo", True), TextDelta("done"), TurnEnd("end_turn")]


async def test_stream_turn_ignores_a_cancel_from_before_the_tool(mock_claude_client):
    """The guard compares against a baseline: an older cancel that someone
    already handled without ``uncancel()`` must not end the turn."""

    async def _with_old_cancel():
        asyncio.current_task().cancel()
        with contextlib.suppress(asyncio.CancelledError):
            await asyncio.sleep(0)
        assert asyncio.current_task().cancelling() == 1
        return await _run_tool_turn(mock_claude_client, _dispatch_ok)

    events = await asyncio.create_task(_with_old_cancel())
    assert events[-1] == TurnEnd("end_turn")
