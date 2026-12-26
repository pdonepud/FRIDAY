"""Thin seam over the Anthropic SDK — async surface.

Sole importer of ``anthropic`` per AGENT.md's swap-friendly
architecture: this is the ONLY module in the codebase that talks to
the SDK. All other modules consume ``stream_tokens`` (token-level,
used by text mode) or ``stream_sentences`` (sentence/clause-chunked,
used by the voice pipeline in #53), plus the re-exported exception
classes.

The client is constructed lazily on first use so importing this
module has no side effects and does not require ANTHROPIC_API_KEY to
be set — the smoke tests in ``tests/`` depend on that. See
``_get_client`` for the event-loop-binding caveat.

## Sentence chunker regex

Both the sentence-boundary and clause-boundary regexes are defensive
refinements of ADR-0003 §"Streaming end-to-end"'s spec (``[.!?]\\s+``
and ``[,;:]\\s+``).

The SDK's ``text_stream`` yields ``chunk.delta.text`` verbatim from
the Anthropic SSE stream (see
``anthropic/lib/streaming/_messages.py:296-299``); no whitespace
normalization is applied. Empirically, Claude's BPE tokens preserve
leading whitespace on word-initial tokens (`" There"`, not `"There"`)
in almost all observed cases, so the raw ADR regex would fire in
practice — but the invariant is not documented by Anthropic. The
refined regex handles both the leading-space case and the defensive
no-space case, and it does not over-fire on decimals (`3.14`) or
buffer-ends without a continuation (which are covered by the
mandatory finalization flush at generator close, not by the
boundary regex).
"""

import asyncio
import contextlib
import json
import logging
import re
from collections.abc import AsyncIterator
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any, Final

import httpx2
from anthropic import (
    APIConnectionError,
    AsyncAnthropic,
    AuthenticationError,
    RateLimitError,
)

from agent.events import TextDelta, ToolFinished, ToolStarted, TurnEnd
from agent.models import MODEL

# agent.tools would complete a circular import at module load:
#   agent.claude → agent.tools → agent.tools._registry → agent.context
#   → agent.memory → agent.claude (classify_turn_for_memory at top level).
# Imported lazily inside stream_turn and under TYPE_CHECKING for the
# annotation. Does not relax ADR-0002's seam rule — agent.tools still
# never imports from agent.claude.
if TYPE_CHECKING:
    from agent.tools import ToolRegistry, ToolResult

__all__ = [
    "APIConnectionError",
    "AuthenticationError",
    "MemoryClassification",
    "NetworkError",
    "RateLimitError",
    "classify_turn_for_memory",
    "stream_sentences",
    "stream_tokens",
    "stream_turn",
]

_log = logging.getLogger("agent.claude")


class NetworkError(Exception):
    """Transport-level failure during LLM streaming (#55).

    Wraps ``httpx2.TransportError`` so ``agent.loop`` can catch an
    ``agent.claude``-owned type without importing ``httpx2`` directly.
    Keeps ADR-0003's LLM seam intact: only ``agent.claude`` touches
    ``anthropic``/``httpx2``.

    Covers mid-stream SSE drops (``RemoteProtocolError``, ``ReadError``,
    ``ReadTimeout``, ``ConnectError``, and other ``TransportError``
    subclasses) that the SDK does NOT translate into
    ``anthropic.APIConnectionError`` — the SDK's wrapping lives at
    ``_base_client._request`` and runs at connect-time only, not mid-SSE.
    See #55 investigation §5 for the empirical trace.
    """


_MAX_TOKENS: int = 1024

# ADR-0008 Decision 3: at most 3 tool executions per user turn. The
# call made after the 3rd ``tool_result`` is received switches
# ``tool_choice`` to ``{"type": "none"}`` and is still a *tool-bearing*
# call (``tools=[...]`` is still sent — Claude needs to know what was
# around to answer honestly) but no ``tool_use`` block can appear in
# the response. TODO(#121-tuning): revisit after the first live tool
# ships; see ADR-0008 "Tuning constants".
_TOOL_ROUND_CAP: Final[int] = 3

# #78 memory writer — classifier knobs. Smallest capable Claude per
# ADR-0006 Implementation Notes (classifier model is deliberately
# not routed through agent/models.py; that constant stays the single
# source of truth for the main-conversation model per Tier 1 §15).
# TODO(#78-tuning): revisit if extraction quality is poor in practice.
_CLASSIFIER_MODEL: Final[str] = "claude-haiku-5-5"
_CLASSIFIER_MAX_TOKENS: Final[int] = 512
_CLASSIFIER_TIMEOUT_SECONDS: Final[float] = 10.0

# Frozen prompt. A snapshot test asserts it does not drift silently —
# the classifier's output distribution is prompt-dependent, so any
# rewrite should be a visible test change.
_CLASSIFIER_SYSTEM_PROMPT: Final[str] = (
    "You decide whether a user's turn contains a durable fact worth "
    "remembering long-term for a personal assistant named FRIDAY. "
    "Durable means: preferences, relationships, projects, facts the "
    "user has stated about themselves or their world — the kind of "
    "thing a close colleague would remember. Not durable: small talk, "
    "momentary feelings, questions, acknowledgements, requests for "
    "action.\n\n"
    "Respond with ONE JSON object and nothing else. On a durable fact:\n"
    '  {"remember": true, "kind": "<fact|preference|person|project>", '
    '"content": "<concise third-person statement>", "metadata": {}}\n'
    "On no durable fact:\n"
    '  {"remember": false}\n\n'
    'Keep "content" short (under 160 chars), third-person, declarative. '
    "Never include the user's name — the storage layer handles ownership."
)

# Safety valve for pathological output: prose walls without punctuation
# (code blocks, ASCII art, long URLs). Inference basis — typical Claude
# prose punctuates every ~75-125 chars per clause; three consecutive
# unpunctuated clauses ≈ 225 chars, so 400 sits comfortably above
# normal-flow max as a safety valve, not a soft cap on normal output.
#
# User-visible cost when the valve fires: the buffer holds silently
# until 400 chars accumulate, then flushes at the next whitespace
# (option b). At Claude Sonnet 4.6's typical output rate (~200-400
# chars/sec, not independently verified from Anthropic docs), the
# silence before the flush is roughly 1-2 seconds. Bumping this
# constant proportionally increases the worst-case silence — if you
# raise it, measure. Never lower it into the range where normal prose
# would trip it.
_MAX_BUFFER_CHARS: int = 400

# Sentence boundary: [.!?] followed by (a) whitespace + capital or
# (b) capital directly. See module docstring for the regex refinement
# rationale.
_SENTENCE_BOUNDARY = re.compile(r"[.!?](?=\s+[A-Z]|[A-Z])")

# Clause boundary: [,;:] followed by a single whitespace character.
# ADR-0003's original `\s+` collapsed here to `\s` — Claude's SSE
# deltas never emit multi-space runs between clauses.
_CLAUSE_BOUNDARY = re.compile(r"[,;:]\s")


_client: AsyncAnthropic | None = None


def _get_client() -> AsyncAnthropic:
    """Return the shared AsyncAnthropic client, constructing it on first use.

    Lazy so importing this module has no side effects and does not
    require ``ANTHROPIC_API_KEY`` at import time.

    IMPORTANT: The cached instance binds to whichever asyncio event
    loop it's first used in. Reusing an ``AsyncAnthropic`` across
    ``asyncio.run(...)`` calls (as pytest-asyncio auto-mode does by
    default — each test gets a fresh loop) will fail with a runtime
    error from the underlying httpx2 client's connection pool.

    Tests must either reset ``_client`` before each test or
    monkeypatch ``_get_client`` entirely. The autouse
    ``_reset_claude_client_cache`` fixture in ``tests/conftest.py``
    handles this belt-and-suspenders.
    """
    global _client
    if _client is None:
        _client = AsyncAnthropic()
    return _client


def _cancel_count() -> int:
    """Return the current task's ``cancelling()`` count."""
    task = asyncio.current_task()
    return task.cancelling() if task is not None else 0


def _unless_cancelled(result: "ToolResult", cancels_before: int) -> "ToolResult":
    """Return ``result``, unless a cancel landed while the tool ran.

    A tool can turn its cancel into a result or an ordinary error, which
    ``dispatch`` maps to "Tool crashed". The caller has given up on the
    turn, so another round must not start (#122). A dispatch timeout
    doesn't count: ``asyncio.timeout`` takes its own cancel back.
    """
    if _cancel_count() > cancels_before:
        raise asyncio.CancelledError
    return result


async def stream_turn(
    messages: list[dict],
    system: str,
    registry: "ToolRegistry | None" = None,
) -> AsyncIterator[TextDelta | ToolStarted | ToolFinished | TurnEnd]:
    """Async event stream for one FRIDAY turn, with optional tool loop.

    Owns the entire Anthropic tool-use control flow (ADR-0008
    Decision 1). When Claude emits a ``tool_use`` block, this
    coroutine calls ``registry.dispatch(name, input)`` itself,
    stitches the result into the next ``client.messages.create`` call
    as a ``tool_result`` block, and surfaces events to the caller as
    notifications only.

    Yielded events (in order per round):

    * :class:`~agent.events.TextDelta` — for each ``text_delta`` SSE
      event, in arrival order. Forwarded verbatim from the SDK's
      ``stream.text_stream`` iterator so this path is byte-identical
      to :func:`stream_tokens` under ``registry=None``.
    * :class:`~agent.events.ToolStarted` — right before
      ``registry.dispatch`` is awaited.
    * :class:`~agent.events.ToolFinished` — immediately after
      ``registry.dispatch`` returns.
    * :class:`~agent.events.TurnEnd` — terminal; carries the API's
      actual ``stop_reason`` for the final round, forwarded unchanged.

    Round-cap behavior (ADR-0008 Decision 3): at most
    :data:`_TOOL_ROUND_CAP` tool executions. Every tool-bearing call
    sends ``tool_choice={"type":"auto","disable_parallel_tool_use":true}``
    so at most one ``tool_use`` block arrives per response; the call
    made after the 3rd ``tool_result`` switches to
    ``tool_choice={"type":"none"}`` with no ``disable_parallel_tool_use``
    field (the SDK's ``ToolChoiceNoneParam`` has no such field; see
    ``site-packages/anthropic/types/tool_choice_none_param.py``).

    Caller's ``messages`` list is **never mutated** — the loop works
    on an internal copy.

    When ``registry`` is ``None`` or empty, no ``tools`` /
    ``tool_choice`` kwargs are sent — the request is byte-for-byte
    identical to what :func:`stream_tokens` sent before Tier 5.
    :func:`stream_tokens` and :func:`stream_sentences` are now thin
    wrappers over this generator.

    ## Caller contract

    * **Consumers must drain events promptly.** This is an async
      generator: the seam advances only when the next event is
      requested, the same back-pressure contract :func:`stream_tokens`
      already uses for text deltas. A caller that pauses between
      :class:`~agent.events.ToolStarted` and the next
      ``__anext__`` delays the turn by exactly that pause — tool
      dispatch itself does not start until after
      :class:`~agent.events.ToolStarted` has been yielded *and* the
      caller has asked for the next event. There is no background
      task doing work behind the caller's back.
    * **Always consume via ``contextlib.aclosing``.** The one rule.
      Wrap every call like this —

      .. code-block:: python

          async with contextlib.aclosing(
              stream_turn(messages, system, registry)
          ) as events:
              async for event in events:
                  ...

      — or an equivalent ``try/finally`` that awaits ``.aclose()``
      on the generator in the ``finally`` block. The ``aclosing``
      guard then owns tear-down on every exit path: normal
      completion, ``break``, an exception raised by the consumer,
      and :class:`asyncio.CancelledError` at any point — including
      cancellation that lands while the consumer is awaiting its
      own work (TTS, UI, a timer) rather than the next event.
      Teardown closes the current round's
      ``async with client.messages.stream(...)`` and **discards any
      pending** :class:`agent.tools.ToolResult` **by design**
      (ADR-0008 Decision 7): nothing stitches a partial
      ``tool_result`` back to the model, no round is retried, no
      state is recovered. The whole turn ends.

      Without this guard the generator can stay suspended with the
      stream still open — a bare ``break`` never closes it, and a
      cancellation that lands while the consumer is awaiting its
      own work only reaches the generator if the consumer happens
      to be inside ``__anext__`` at that instant; otherwise cleanup
      is deferred to garbage collection, which can run on another
      event loop or not promptly at all. No other automatic-cleanup
      promise is made.

      :func:`stream_tokens` and :func:`stream_sentences` consume
      :func:`stream_turn` inside ``contextlib.aclosing`` themselves,
      so the voice- and text-loop call sites remain unchanged.
    * **Notification-only events.** :class:`~agent.events.ToolStarted`
      and :class:`~agent.events.ToolFinished` are strictly
      informational — for logging, metrics, and the loop-wiring
      SPEAKING → THINKING edge in #122. Callers cannot refuse,
      redirect, or substitute a result; the seam owns dispatch end
      to end.

    Args:
        messages: conversation so far, Anthropic message format. Not
            mutated.
        system: system prompt string.
        registry: optional :class:`agent.tools.ToolRegistry`. ``None``
            or an empty registry disables the tool loop entirely.

    Yields:
        :class:`~agent.events.TextDelta` / :class:`~agent.events.ToolStarted`
        / :class:`~agent.events.ToolFinished` / :class:`~agent.events.TurnEnd`.

    Raises:
        anthropic.AuthenticationError: bad or missing API key.
        anthropic.RateLimitError: quota exhausted.
        anthropic.APIConnectionError: network problem reaching the API.
        NetworkError: mid-stream ``httpx2.TransportError`` on any
            round (see :class:`NetworkError`).
        agent.tools.ToolRoundInvariantError: an impossible state —
            a ``tool_use`` block appeared under
            ``tool_choice={"type":"none"}``, ``stop_reason`` was
            ``"tool_use"`` without a ``tool_use`` block in content, or
            it was ``"tool_use"`` when no tools were sent.
        asyncio.CancelledError: propagated unconditionally. Never
            caught. The ``async with`` on the stream and dispatch's
            own cancel-safety handle teardown; no partial
            ``tool_result`` is ever stitched because the append
            happens after ``dispatch`` returns.
    """
    client = _get_client()
    rounds_messages: list[dict] = list(messages)
    tools_active = registry is not None and len(registry.names()) > 0
    tool_executions = 0
    round_index = 0

    while True:
        kwargs: dict[str, Any] = {
            "model": MODEL,
            "max_tokens": _MAX_TOKENS,
            "system": system,
            "messages": rounds_messages,
        }
        if tools_active:
            assert registry is not None  # narrow for the type checker
            kwargs["tools"] = registry.spec_for_claude()
            if tool_executions < _TOOL_ROUND_CAP:
                kwargs["tool_choice"] = {
                    "type": "auto",
                    "disable_parallel_tool_use": True,
                }
            else:
                # SDK's ToolChoiceNoneParam has only `type`; adding
                # disable_parallel_tool_use here would be a type error.
                kwargs["tool_choice"] = {"type": "none"}

        try:
            async with client.messages.stream(**kwargs) as stream:
                async for text in stream.text_stream:
                    yield TextDelta(text)
                final = await stream.get_final_message()
        except httpx2.TransportError as e:
            # #55 D4: mid-stream SSE drops bubble out as raw httpx2.*
            # types; the SDK's APIConnectionError wrap only runs at
            # connect-time. Translate at the seam on EVERY round so
            # agent.loop catches agent.claude.NetworkError regardless
            # of which round dropped.
            raise NetworkError(str(e)) from e

        stop_reason = final.stop_reason
        forced_no_tools = tools_active and tool_executions >= _TOOL_ROUND_CAP

        if stop_reason not in ("end_turn", "tool_use"):
            # Pass-through with a WARNING tagged by round number, on
            # every round (not just the forced final one). Covers
            # max_tokens, stop_sequence, and anything new.
            _log.warning(
                "unexpected stop_reason=%r on round %d; forwarding to caller",
                stop_reason,
                round_index,
            )

        if stop_reason != "tool_use":
            yield TurnEnd(stop_reason)
            return

        # stop_reason == "tool_use". Defensive guards.
        tool_block = next(
            (b for b in final.content if getattr(b, "type", None) == "tool_use"),
            None,
        )
        # Import lazily: agent.tools → agent.context → agent.memory
        # → agent.claude would be a top-level cycle.
        from agent.tools import ToolRoundInvariantError

        if not tools_active:
            # No tools were sent, so there is nothing to dispatch and no
            # round cap on the request. Same for None and an empty registry.
            raise ToolRoundInvariantError(
                f"stop_reason='tool_use' on round {round_index} but no tools were sent"
            )
        if tool_block is None:
            # The API spec says tool_use stop_reason implies a
            # tool_use block in content. Treat the absence as the
            # genuinely-impossible state ToolRoundInvariantError is
            # reserved for.
            raise ToolRoundInvariantError(
                f"stop_reason='tool_use' on round {round_index} but no tool_use block in content"
            )
        if forced_no_tools:
            # ADR-0008 Decision 3: the forced tool_choice=none round
            # cannot produce a tool_use block per the Anthropic spec.
            # If it does, raise rather than silently continue.
            raise ToolRoundInvariantError(
                f"tool_use block under tool_choice='none' on round {round_index}"
            )
        assert registry is not None  # narrow for the type checker

        yield ToolStarted(tool_block.name)
        # CancelledError here propagates through the generator
        # without stitching a tool_result — nothing has been appended
        # yet, so the loop tears cleanly and the whole turn ends.
        cancels_before = _cancel_count()
        result = _unless_cancelled(
            await registry.dispatch(tool_block.name, tool_block.input or {}),
            cancels_before,
        )
        yield ToolFinished(tool_block.name, result.is_error)

        # Append the assistant's content verbatim — includes any
        # thinking blocks (signature + content), the text blocks, and
        # the tool_use block. Anthropic's continuation API expects
        # the exact block list back. See the ToolUseBlock import at
        # site-packages/anthropic/lib/streaming/_messages.py:10.
        rounds_messages.append({"role": "assistant", "content": list(final.content)})
        rounds_messages.append(
            {
                "role": "user",
                "content": [
                    {
                        "type": "tool_result",
                        "tool_use_id": tool_block.id,
                        "content": result.content,
                        "is_error": result.is_error,
                    }
                ],
            }
        )

        tool_executions += 1
        round_index += 1


async def stream_tokens(messages: list[dict], system: str) -> AsyncIterator[str]:
    """Async token-level stream of Claude's reply.

    Thin wrapper over :func:`stream_turn` with ``registry=None``. Preserves
    the streaming-token-output contract that ADR-0003 §"Text mode preserved"
    locks in for ``--text`` mode. Chunk sizes vary with the server's
    tokenization — typically 1-30 chars each.

    Args:
        messages: full conversation so far in Anthropic message format
            (list of {"role": "user"|"assistant", "content": str}). Not
            mutated.
        system: system prompt string.

    Yields:
        Text chunks in arrival order. Concatenating every chunk gives
        the complete reply text.

    Raises:
        anthropic.AuthenticationError: bad or missing API key.
        anthropic.RateLimitError: quota exhausted.
        anthropic.APIConnectionError: network problem reaching the API.
        NetworkError: mid-stream ``httpx2.TransportError`` wrap.
        anthropic.APIError: other API-side failures.
    """
    # Follow the stream_turn caller contract: always consume inside
    # contextlib.aclosing so tear-down is owned on every exit path
    # (normal completion, break, exception, CancelledError — including
    # cancellation that lands while the consumer awaits its own work).
    async with contextlib.aclosing(stream_turn(messages, system, registry=None)) as events:
        async for event in events:
            if isinstance(event, TextDelta):
                yield event.text
            # ToolStarted/ToolFinished never fire with registry=None;
            # a stray TurnEnd is terminal and needs no caller action.


async def _buffer_sentences(tokens: AsyncIterator[str]) -> AsyncIterator[str]:
    """Buffer text deltas; flush at sentence/clause boundaries.

    Pure transform over any ``AsyncIterator[str]`` — no SDK dependency;
    tests can drive it with a plain async generator.

    Flush conditions (in check order):
      1. Sentence boundary: ``_SENTENCE_BOUNDARY`` matches (``[.!?]``
         followed by ``\\s+[A-Z]`` or ``[A-Z]``).
      2. Clause boundary: ``_CLAUSE_BOUNDARY`` matches (``[,;:]\\s``).
      3. Safety valve: buffer length ≥ ``_MAX_BUFFER_CHARS`` AND the
         buffer contains a whitespace character — flush up to and
         including the first whitespace at or after the threshold.
      4. Mandatory finalization: the token iterator has closed; any
         non-whitespace remainder is yielded verbatim.

    Whitespace-only chunks are never yielded downstream — the flush
    slice is ``.strip()``-checked before yielding.

    On mid-stream exception from ``tokens``: buffer contents are
    dropped and the exception propagates (no user-visible impact in
    this PR since voice isn't wired; see PR description for the
    #55/Tier-4 gap).
    """
    buffer = ""

    async for delta in tokens:
        buffer += delta

        # Flush all completed boundaries within the current buffer.
        # A single delta can contain multiple boundaries (e.g.
        # ". So then, ") — hence the while-loop, not a single check.
        while True:
            m_sentence = _SENTENCE_BOUNDARY.search(buffer)
            m_clause = _CLAUSE_BOUNDARY.search(buffer)
            # Pick the earliest boundary in the buffer.
            candidates = [m for m in (m_sentence, m_clause) if m is not None]
            if not candidates:
                break
            m = min(candidates, key=lambda match: match.end())
            chunk = buffer[: m.end()]
            buffer = buffer[m.end() :]
            if chunk.strip():
                yield chunk

        # Safety valve — buffer is past the threshold and no boundary
        # regex fired. Look for the next whitespace at or after position
        # N and flush there. Drain repeatedly to handle single deltas
        # that contain multiple threshold-crossing sections; without the
        # outer while, one flush per delta leaves oversized content for
        # the finalization flush to emit verbatim.
        while len(buffer) >= _MAX_BUFFER_CHARS:
            flushed = False
            for i in range(_MAX_BUFFER_CHARS - 1, len(buffer)):
                if buffer[i].isspace():
                    chunk = buffer[: i + 1]
                    buffer = buffer[i + 1 :]
                    if chunk.strip():
                        yield chunk
                    flushed = True
                    break
            if not flushed:
                # No whitespace beyond N-1; buffer stays and waits for
                # more (mandatory flush at end-of-stream handles the
                # pathological no-whitespace case).
                break

    # Mandatory finalization flush — the token iterator has closed;
    # emit any non-whitespace remainder.
    if buffer.strip():
        yield buffer


async def stream_sentences(messages: list[dict], system: str) -> AsyncIterator[str]:
    """Async sentence/clause-chunked stream of Claude's reply.

    Composes ``_buffer_sentences`` over ``stream_tokens``. Yields
    chunks at sentence and clause boundaries suitable for feeding to
    ElevenLabs' streaming TTS input.

    ## Why sentence/clause granularity for TTS

    Chunk granularity is tuned to the ElevenLabs configuration
    recorded in ADR-0004 (``agent/tts.py``:
    ``chunk_length_schedule=[50]`` at line 87, ``auto_mode`` not sent,
    ``try_trigger_generation=True`` per frame at line 259). With
    ``auto_mode`` off and a chunk-schedule of 50 characters, feeding
    token-level input (5-10 chars per chunk) causes the model to
    stall waiting for the chunk-schedule minimum to be met, per the
    ElevenLabs latency-optimization docs
    (https://elevenlabs.io/docs/eleven-api/guides/how-to/best-practices/latency-optimization).
    Feeding sentence/clause chunks (typically 25+ chars, most
    exceeding 50) triggers generation on almost every chunk. This is
    why we flush on ``[.!?]`` and ``[,;:]`` boundaries here rather
    than passing tokens through unchanged.

    Args and Raises: identical to :func:`stream_tokens`.

    Yields:
        Sentence and clause chunks in order. Concatenating every
        chunk gives the complete reply text.
    """
    # Follow the stream_turn caller contract: always consume inside
    # contextlib.aclosing. The inner stream_tokens is itself an async
    # generator wrapping stream_turn under aclosing, so a tear-down
    # here chains cleanly through both layers down to the HTTP stream.
    async with contextlib.aclosing(stream_tokens(messages, system)) as tokens:
        try:
            async for chunk in _buffer_sentences(tokens):
                yield chunk
        except httpx2.TransportError as e:
            # #55 D4: mirror stream_tokens' translation here so a
            # drop that surfaces inside _buffer_sentences' iteration
            # (which drives tokens.__anext__) is caught at the seam.
            # stream_tokens / stream_turn already wrap their own
            # direct SSE iteration; this covers the case where the
            # drop is observed by the sentence buffer's consumer side.
            raise NetworkError(str(e)) from e


@dataclass(frozen=True)
class MemoryClassification:
    """Structured result from :func:`classify_turn_for_memory`.

    Returned when the classifier decides a turn contains a durable
    fact. Fields mirror :class:`agent.memory.Memory` so the writer
    scheduler can feed directly into :func:`agent.memory.add_memory`.
    """

    kind: str
    content: str
    metadata: dict[str, Any] = field(default_factory=dict)


async def classify_turn_for_memory(
    user_turn: str,
    prior_assistant: str | None = None,
) -> MemoryClassification | None:
    """Ask Claude whether ``user_turn`` contains a durable fact.

    Returns a :class:`MemoryClassification` on
    ``{"remember": true, ...}`` with a valid ``kind`` + ``content``,
    or ``None`` on ``{"remember": false}``, malformed JSON, invalid
    structure, empty response, or any API error. All failure modes
    log a WARNING under ``agent.claude`` and return ``None`` — callers
    do NOT need to catch exceptions. This matches ADR-0006 §Writer's
    "Failures log and do not surface to the user" directive at the
    actual failure site.

    ``prior_assistant``, when provided, is included in the user
    message as additional context (ADR-0006 open question: starting
    assumption is latest user turn + prior assistant turn).

    One-shot non-streaming call with a 10s request timeout and a 512
    max-tokens cap. Model: :data:`_CLASSIFIER_MODEL`.
    """
    if prior_assistant is not None:
        user_msg = f"Prior assistant: {prior_assistant}\nUser turn: {user_turn}"
    else:
        user_msg = f"User turn: {user_turn}"

    try:
        client = _get_client()
        response = await client.messages.create(
            model=_CLASSIFIER_MODEL,
            max_tokens=_CLASSIFIER_MAX_TOKENS,
            system=_CLASSIFIER_SYSTEM_PROMPT,
            messages=[{"role": "user", "content": user_msg}],
            timeout=_CLASSIFIER_TIMEOUT_SECONDS,
        )
    except Exception as exc:  # noqa: BLE001 — writer never surfaces to user
        # Broad Exception rather than anthropic.APIError specifically:
        # the SDK can also surface httpx errors on connection drops
        # (same shape as #55 D4 for mid-stream). Log + return None.
        _log.warning("classifier call failed: %s", exc)
        return None

    if not response.content:
        _log.warning("classifier returned empty content")
        return None

    # Select the first TEXT block. Claude Haiku-5.5 (and other 5.x
    # models) can emit a ``thinking`` block before the text block
    # even when extended thinking is NOT explicitly requested by the
    # caller. A ThinkingBlock exposes ``.thinking``, not ``.text``, so
    # blind ``content[0].text`` indexing would AttributeError, get
    # swallowed by the broad except Exception above the write task,
    # and silently drop the classification. ``getattr`` instead of
    # attribute access protects against future SDK shape drift and
    # matches the SimpleNamespace-based mocks our tests use.
    text_block = next(
        (b for b in response.content if getattr(b, "type", None) == "text"),
        None,
    )
    if text_block is None:
        block_types = [getattr(b, "type", None) for b in response.content]
        _log.warning(
            "classifier response has no text block; block types=%r",
            block_types,
        )
        return None

    raw = text_block.text.strip()
    try:
        payload = json.loads(raw)
    except json.JSONDecodeError as exc:
        truncated = raw if len(raw) <= 200 else raw[:200] + "…"
        _log.warning(
            "classifier returned malformed JSON (%s); raw=%r",
            exc,
            truncated,
        )
        return None

    if not isinstance(payload, dict):
        _log.warning(
            "classifier payload is not an object; got %s",
            type(payload).__name__,
        )
        return None

    if payload.get("remember") is not True:
        # Explicit false or missing — "nothing to save" is not a failure.
        return None

    kind = payload.get("kind")
    content = payload.get("content")
    if not isinstance(kind, str) or not kind:
        _log.warning(
            "classifier remember=true but kind is missing/empty; payload=%r",
            payload,
        )
        return None
    if not isinstance(content, str) or not content:
        _log.warning(
            "classifier remember=true but content is missing/empty; payload=%r",
            payload,
        )
        return None

    metadata = payload.get("metadata", {})
    if not isinstance(metadata, dict):
        metadata = {}

    return MemoryClassification(kind=kind, content=content, metadata=metadata)
