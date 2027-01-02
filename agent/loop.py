"""Tier 3 conversation loops — text REPL + voice pipeline over Claude.

Two async coroutines drive user interaction. ``text_loop()`` preserves
the Tier-2 keyboard REPL (opened by ``python -m agent --text``);
``voice_loop()`` is the Tier-3 default push-to-talk pipeline composing
``agent.audio``, ``agent.ptt``, ``agent.stt``, ``agent.claude``, and
``agent.tts``. ``run()`` is the single entry point ``agent/__main__.py``
calls — it parses ``sys.argv`` with argparse, does shared startup
(``load_dotenv`` + per-branch API-key check), and dispatches to one
loop or the other, returning its int exit code.

The three streaming SDKs (anthropic, deepgram, elevenlabs) each sit
behind a dedicated seam module per ADR-0003; this file consumes those
public surfaces unchanged. Both loops share ``agent/claude.py`` as the
single LLM seam per ADR-0002: ``stream_turn`` yields token-level text
plus tool events (ADR-0008). Text mode prints the tokens; voice mode
splits them into sentences for TTS, one segment per spoken tool round.

## Conversation state (#101)

Both loops consume a single :class:`agent.buffer.ConversationBuffer`
instance loaded once by :func:`run` via :func:`_init_session_state`.
The same instance flows to whichever loop takes control, including
the voice-to-text fallback on audio-device unavailability — so there
is no double-load of ``session.json``.

User and assistant turns are appended as :class:`agent.buffer.Turn`
objects; ``stream_turn`` consumes ``buffer.as_messages()`` at call
time. Every ``messages.pop()`` site
from #55's error-recovery scaffolding migrates to
``buffer.pop_last()``. ``text_loop`` has a single one, in a
``finally`` (#177).

## Writer wiring (#78 via #101)

After each user Turn is appended, both loops call
:func:`agent.memory.process_turn_for_memory` with the second-to-last
Turn's content as ``prior_assistant`` context. Classifier tasks are
registered in :data:`agent.memory._pending_tasks` (private attribute
imported directly here because this loop module is the sole shutdown-
drain owner; the alternative of a public accessor is scope creep).

## Shutdown ordering

On clean exit:

1. The loop's outer ``try/finally`` drains pending classifier tasks
   via :func:`_drain_classifier_tasks` with a
   :data:`_CLASSIFIER_DRAIN_TIMEOUT_S` budget. On timeout the
   stragglers are explicitly cancelled to avoid "Task was destroyed
   but it is pending!" asyncio warnings.
2. :func:`run` writes ``session.json``. This comes before the tool
   cleanup because a stuck tool worker can delay steps 4 and 5, and a
   force-stop during that wait must not lose the conversation (#149).
3. :func:`run` stops the heartbeat, if it is on, in at most a second
   (:mod:`agent.proactive`). Its jobs use the tools, so it goes first.
4. :func:`run` closes the tool registry. Ctrl+C is held during steps 2
   to 4 (:func:`agent.sigint.hold_sigint`).
5. Control returns to ``agent.__main__``, whose runner tears down.
6. If step 2 failed or never ran, the ``atexit`` callback registered by
   :func:`agent.session.register_shutdown_save` writes ``session.json``.

``session.json`` captures conversation Turn state only; classifier
writes target ``memory.db`` (a different store), so there is no race
between the two by design — the drain is best-effort for the
classifier's independent write path, not a correctness requirement
for session persistence.

If the heartbeat is on, :mod:`agent.exit_limit` ends the process within
10 seconds of the Ctrl+C that ended the session, even if a job is stuck.

## Ctrl+C in voice mode (#143)

The first press during a turn stops the turn. A press at idle, or a
second press anywhere, ends the session with one ``[goodbye]``.
:func:`_shutting_down` tells the two apart.
"""

from __future__ import annotations

import argparse
import asyncio
import contextlib
import functools
import logging
import os
import sys
from collections.abc import AsyncIterator
from dataclasses import dataclass, replace
from typing import Final

from dotenv import load_dotenv

from agent import audio, exit_limit, ptt, stt, tts
from agent.buffer import ConversationBuffer, Turn
from agent.claude import (
    APIConnectionError,
    AuthenticationError,
    NetworkError,
    RateLimitError,
    _buffer_sentences,
    stream_turn,
)
from agent.context import build_messages, warm_encoder
from agent.delivery import TextDelivery
from agent.events import BargeInEvent, TextDelta, ToolFinished, ToolStarted, TurnEnd

# ``_pending_tasks`` is a private module-level attribute of
# ``agent.memory`` (added in #78) — this loop module is the sole
# shutdown-drain owner, so importing it by name here is preferable to
# adding a public accessor just for us. Documented in the module
# docstring §Writer wiring.
from agent.memory import (
    _pending_tasks,
    bootstrap_db,
    default_memory_db_path,
    process_turn_for_memory,
    wait_for_writers,
)
from agent.memory_cli import build_memory_subparser, run_memory_cli
from agent.notices import Mute
from agent.notices_cli import build_notices_subparser, run_notices_cli
from agent.proactive import open_jobs, start_heartbeat, stop_heartbeat
from agent.prompt import Prompt, open_prompt
from agent.session import (
    default_session_path,
    load_session,
    register_shutdown_save,
    save_before_cleanup,
)
from agent.sigint import EXIT_INTERRUPTED, hold_sigint
from agent.system_prompt import build_system_prompt
from agent.tools import ToolRegistry
from agent.tools.canvas import canvas_tools
from agent.tools.commute import commute_tools
from agent.tools.notices import notice_tools
from agent.tools.stocks import stock_tools
from agent.turn_state import TurnState, TurnStateMachine

_log = logging.getLogger("agent.loop")

#: What ``stream_turn`` yields.
_TurnEvent = TextDelta | ToolStarted | ToolFinished | TurnEnd

#: Budget for :func:`_drain_classifier_tasks` on clean loop exit.
#: Short enough to not wedge Ctrl+C shutdown; long enough that a
#: typical Claude Haiku classifier call (p95 ~1-2 s) can finish.
_CLASSIFIER_DRAIN_TIMEOUT_S: Final[float] = 3.0

# --- Banners + stock messages -------------------------------------------
_BANNER: str = "FRIDAY — text mode. Type to talk. Ctrl+C to exit."
_VOICE_BANNER: str = "FRIDAY — voice mode. Hold Right Alt to talk. Ctrl+C to exit."
_MISSING_KEY: str = (
    "ANTHROPIC_API_KEY isn't set; see .env.example. Copy it to .env and add your key."
)
_GOODBYE: str = "\n[goodbye]"

# Env vars checked up front for the voice branch, in the order they're
# listed back to the user on a missing-key error. Order follows
# ``.env.example`` (alphabetical Anthropic → Deepgram → ElevenLabs).
_VOICE_REQUIRED_KEYS: tuple[str, ...] = (
    "ANTHROPIC_API_KEY",
    "DEEPGRAM_API_KEY",
    "ELEVENLABS_API_KEY",
)


def _voice_missing_keys_message(missing: list[str]) -> str:
    """Compose the voice-branch missing-keys message per A4 of the plan.

    One ``print()`` body: each missing var's own
    ``<VAR> isn't set; see .env.example.`` line followed by a single
    ``Copy .env.example to .env and add your keys.`` footer. Mirrors
    the shape of ``_MISSING_KEY`` so text-mode and voice-mode UX read
    consistently.
    """
    lines = [f"{var} isn't set; see .env.example." for var in missing]
    lines.append("Copy .env.example to .env and add your keys.")
    return "\n".join(lines)


class _TranscriptStore:
    """Minimal transcript-store observer (#72 commit 3).

    Full persistence (#76 SQLite) lands later. This stub records the
    last turn's outcome and elapsed text so tests can assert the
    sealing decision at each state transition — in particular, the
    SPEAKING -> BARGE_IN edge (commit 4 fires it) must mark the
    assistant turn as ``"interrupted"`` with the elapsed sentence
    text, not ``"spoken"``.

    Fields:

    * ``last_outcome``: ``"spoken"`` on clean SPEAKING -> LISTENING;
      ``"interrupted"`` on SPEAKING -> BARGE_IN. ``None`` before the
      first SPEAKING-origin transition.
    * ``last_elapsed_text``: the sentence text accumulated into the
      TTS stream so far. ``voice_loop`` sets this imperatively before
      firing the SPEAKING-origin transition (text is a per-turn
      local, not something the observer can read from state alone).
    """

    def __init__(self) -> None:
        self.last_outcome: str | None = None
        self.last_elapsed_text: str | None = None

    def observe(
        self,
        from_state: TurnState,
        to_state: TurnState,
        trigger: str,
        payload: object,
    ) -> None:
        if from_state != TurnState.SPEAKING:
            return
        if to_state == TurnState.LISTENING:
            self.last_outcome = "spoken"
        elif to_state == TurnState.BARGE_IN:
            self.last_outcome = "interrupted"


class _TurnMetrics:
    """Minimal metrics observer (#72 commit 3).

    Counts transitions per ``(from, to)`` edge for diagnostics. Real
    metrics plumbing (OpenTelemetry etc.) is explicitly out of scope.
    """

    def __init__(self) -> None:
        self.transitions_seen: int = 0
        self.by_edge: dict[tuple[TurnState, TurnState], int] = {}

    def observe(
        self,
        from_state: TurnState,
        to_state: TurnState,
        trigger: str,
        payload: object,
    ) -> None:
        self.transitions_seen += 1
        key = (from_state, to_state)
        self.by_edge[key] = self.by_edge.get(key, 0) + 1


def _recover_to_listening_from_phase5(machine: TurnStateMachine, trigger: str = "manual") -> None:
    """Transition the machine back to LISTENING from a Phase 5
    intermediate state (THINKING, SPEAKING, or BARGE_IN) after a
    recoverable error. No-op if we're not in any — the error fired
    before THINKING was entered, or we never left LISTENING.
    """
    current = machine.current()
    if current == TurnState.THINKING:
        machine.transition(TurnState.LISTENING, trigger=trigger)
    elif current == TurnState.SPEAKING:
        machine.transition(TurnState.LISTENING, trigger=trigger)
    elif current == TurnState.BARGE_IN:
        # CR #86 F4: mid-aclose or mid-cancel after SPEAKING ->
        # BARGE_IN has fired but before the Phase-5 barged_in branch's
        # own BARGE_IN -> LISTENING transition ran. Without this
        # branch the machine would stay in BARGE_IN; the next
        # PRESSED would attempt an illegal BARGE_IN -> THINKING,
        # get rejected with a WARNING, and the stale ``barge_in_event``
        # (which the TurnStateMachine clears only on SPEAKING entry)
        # would fire the barge-in path on the next turn — a silent
        # lost-turn UX cliff. Recover here. The event stays set
        # until the next SPEAKING entry clears it per the commit-1
        # contract.
        machine.transition(TurnState.LISTENING, trigger=trigger)


async def _tee(src: AsyncIterator[str], collect: list[str]) -> AsyncIterator[str]:
    """Pass sentence chunks through to TTS while collecting them.

    Lifted to module scope (not a closure) so a reused ``collect``
    list belongs to each turn's local scope in ``voice_loop`` without
    tripping Ruff's B023 or confusing the GC.

    One call per segment. The separator between tool rounds goes into
    ``collect`` only, so TTS gets the model's text unchanged.
    """
    first = True
    async for chunk in src:
        collect.append(_round_separator(collect, chunk) + chunk if first else chunk)
        first = False
        yield chunk


def _cancel_child(task: asyncio.Task) -> int:
    """Snapshot the current task's cancelling count, then cancel ``task``.

    #113 (post-review fix B): the inner finally in ``voice_loop``
    cancels ``barge_in_waiter_pre`` and ``press_watcher_task`` under
    the standard ``cancel() + await`` pattern. Wrapping that await
    in ``contextlib.suppress(asyncio.CancelledError)`` would also
    swallow a cancel aimed at ``voice_loop`` itself (SIGINT landing
    while we are blocked on the child), silently absorbing the first
    Ctrl+C so the user has to press it twice.

    The caller writes the ``await`` inline (rather than through an
    async helper) because awaiting through a helper coroutine while
    an exception is in flight through this finally makes
    ``coverage.py``'s tracer drop recording — the ``trace-changed``
    warning in the ``pytrace`` core, silent gaps in the C-tracer.
    Runtime behaviour is unaffected either way, but inlining the
    await keeps the Phase-5 typed-exception handlers recorded in
    coverage output.

    Returns the pre-cancel ``cancelling()`` count for
    :func:`_parent_cancel_landed` to compare against after the
    inline ``await``.
    """
    current = asyncio.current_task()
    before = current.cancelling() if current is not None else 0
    if not task.done():
        task.cancel()
    return before


def _parent_cancel_landed(before: int) -> bool:
    """Return True iff the parent task's cancelling count grew past ``before``.

    Companion to :func:`_cancel_child`. The caller runs the
    ``await child`` between the two calls; a CancelledError raised
    on that await is a child-only cancel (expected) and is caught
    by the caller's ``except asyncio.CancelledError: pass``. A
    growth in ``asyncio.current_task().cancelling()`` across the
    pair means a cancel was aimed at the parent while it awaited
    the child, so the caller ORs ``True`` into ``parent_cancelled``
    and re-raises ``CancelledError`` once at the end of the finally.

    Before raising by hand, ``await asyncio.sleep(0)`` (#143). A growth
    does not say whether the cancel was delivered. If a child absorbed
    it, only a manual raise can stop the turn. But the runner's SIGINT
    handler can also cancel this task while it is running, and then the
    cancel is pending until the next suspension. ``uncancel()`` lowers
    the count without clearing it on Python 3.11 and 3.12, so after a
    manual raise it would fire again at the idle wait, and one Ctrl+C
    would stop the turn and also end the session. The sleep is a
    checkpoint where a pending cancel is delivered as the real one.
    """
    current = asyncio.current_task()
    after = current.cancelling() if current is not None else 0
    return after > before


def _uncancel(times: int) -> None:
    """Take back ``times`` cancel requests from the current task."""
    task = asyncio.current_task()
    for _ in range(times):
        if task is not None:
            task.uncancel()


async def _forget_absorbed_cancels(baseline: int) -> None:
    """Lower ``cancelling()`` to ``baseline``, unless a cancel is pending.

    Cleanup can absorb a cancel and leave it counted (#134). In a later
    turn, ``uncancel()`` would then not reach zero, and a stop would look
    like a cancel from outside.

    The count alone cannot tell an absorbed cancel from one that is still
    to come, but the event loop can: it always delivers a pending cancel
    at the next suspension. So this suspends once. If that raises, the
    cancel is real and propagates. If not, every cancel counted before it
    was already absorbed. Only those are taken back: one that arrives
    after the suspension stays counted and pending.

    The suspension must come first. ``uncancel()`` leaves a pending cancel
    armed on Python 3.11 and 3.12, but discards it on 3.13.
    """
    task = asyncio.current_task()
    absorbed = task.cancelling() - baseline if task is not None else 0
    if absorbed > 0:
        await asyncio.sleep(0)
        _uncancel(absorbed)


def _shutting_down(pump_task: asyncio.Task[None]) -> bool:
    """Whether the whole session is ending, not just the current turn.

    ``voice_loop``'s own task cannot tell: a first Ctrl+C and a shutdown
    both reach it as a cancel. The PTT pump can. It lives as long as the
    session, and nothing cancels it for the sake of a turn.

    Relies on how ``asyncio.Runner`` handles Ctrl+C:

    - The first press cancels only the main task. The pump's
      ``cancelling()`` stays 0, so this is False and the turn and idle
      handlers treat the press as their own.
    - A second press raises ``KeyboardInterrupt`` out of the event loop.
      ``Runner.close()`` then cancels every task still running, the pump
      included, and only then runs the loop again. So this is True by
      the time ``voice_loop`` sees that cancel.

    The subprocess tests in ``tests/test_main.py`` guard this on Python
    3.11 and 3.12.

    A pump that died on its own was never cancelled, so a real PTT
    failure is not mistaken for a shutdown.
    """
    return pump_task.cancelling() > 0


async def _mark_first_chunk(
    src: AsyncIterator[bytes],
    first_chunk_event: asyncio.Event,
    playback_gate: asyncio.Event,
) -> AsyncIterator[bytes]:
    """Pass PCM chunks through, setting ``first_chunk_event`` on the first chunk.

    #87: ``voice_loop`` wraps ``synth_iter`` with this helper so the
    ``THINKING -> SPEAKING`` transition fires only when playback
    actually observes its first audio chunk — not when the lazy
    generator is merely wired up. Lifted to module scope (not a
    closure) to match ``_tee``'s pattern and avoid B023.

    #113 (post-review): on the first non-empty chunk, this generator
    SETS ``first_chunk_event`` and then AWAITS ``playback_gate``
    before yielding that chunk downstream. ``voice_loop`` opens the
    gate only after the SPEAKING-decision branch runs (no ``await``
    between the pre-roll ``is_set()`` check and the gate set), so on
    any THINKING-origin cancel path (pre-roll waiter wins, or the
    boundary ``is_set()`` branch) the gate stays shut, ``playback_task``
    is blocked here and cancelled by ``voice_loop``'s cleanup before
    PortAudio ever buffers PCM — a zero-audio guarantee. Later chunks
    are unaffected (the gate stays set for the rest of the turn).
    Worst-case normal-path latency: one event-loop iteration.
    """
    first = True
    async for chunk in src:
        # CR #92 F1: tts.synthesize may yield an empty frame as the
        # first chunk (base64-decode of an empty audio field). Setting
        # the event here would spuriously enter SPEAKING with no
        # audible output. Only mark on the first NON-EMPTY chunk.
        if first and chunk:
            first_chunk_event.set()
            first = False
            await playback_gate.wait()
        yield chunk


async def _ptt_pump(
    ptt_iter: AsyncIterator[ptt.PTTEvent],
    ptt_queue: asyncio.Queue[ptt.PTTEvent | None],
    pump_error: list[BaseException],
) -> None:
    """Drain ``ptt.events()`` into a queue consumed by Phase 1 + watcher.

    Lives for the whole ``voice_loop`` lifetime. The queue decouples
    the single shared async generator from its two per-turn consumers
    (Phase 1 idle wait, ``_watch_release``) so cancelling a consumer
    only cancels its ``queue.get()`` — the generator's ``finally``
    (which stops the pynput Listener) never fires mid-session.

    On any pump exit path (iterator exhausted, exception, cancellation)
    a ``None`` sentinel is enqueued so a consumer blocked on ``get()``
    wakes and sees pump termination. If the iterator raised, the
    exception is stashed in the ``pump_error`` out-param (CancelledError
    excluded — it re-raises so outer-finally teardown recognizes it) so
    Phase 1 can surface the original ``[ptt] <Type>: <msg>`` detail
    rather than the generic "event stream ended" line.
    """
    try:
        async for event in ptt_iter:
            await ptt_queue.put(event)
    except asyncio.CancelledError:
        raise
    except Exception as e:  # noqa: BLE001 — PTT death is fatal (A2)
        pump_error.append(e)
    finally:
        # Best-effort sentinel; swallow failure (queue full is
        # impossible with the single-consumer-at-a-time design here,
        # but defensive).
        with contextlib.suppress(Exception):
            ptt_queue.put_nowait(None)


async def _watch_release(
    ptt_queue: asyncio.Queue[ptt.PTTEvent | None],
    ptt_release: asyncio.Event,
) -> None:
    """Wait on the pumped queue for the next RELEASED (or pump death).

    Sets ``ptt_release`` as soon as RELEASED arrives so
    ``stt.transcribe`` can finalize via its ForceEndTurn path. On any
    exit path (RELEASED seen, pump sentinel ``None`` seen, exception
    propagated, task cancelled) the Event is set in the ``finally``
    block so a pending transcribe never hangs forever on PTT death —
    the next Phase 1 PRESSED-wait will detect the sentinel and return 2
    per the fatal-triage table.
    """
    try:
        while True:
            event = await ptt_queue.get()
            if event is None:
                # Pump sentinel: keep it in the queue so Phase 1's
                # next ``ptt_queue.get()`` sees it and returns 2 per
                # the fatal-triage table. ``_drain_ptt_queue`` has the
                # same preserve-sentinel contract (#108 C1).
                with contextlib.suppress(Exception):
                    ptt_queue.put_nowait(None)
                return
            if event == ptt.PTTEvent.RELEASED:
                return
            # Defensive: an unexpected PRESSED (orphaned pair, etc.)
            # while watching for RELEASED — ignore and keep listening.
    finally:
        ptt_release.set()


async def _watch_press_mid_turn(
    ptt_queue: asyncio.Queue[ptt.PTTEvent | None],
    barge_in_event: asyncio.Event,
    barge_in_source: list[str],
) -> None:
    """Fire a ``"force"`` barge-in on PRESSED seen during THINKING or SPEAKING (#108 C2 + #113).

    Lives for the duration of Phase 5 — spawned at THINKING entry so a
    PRESSED during the pre-audio pause cancels immediately (#113)
    rather than folding into a force barge-in at SPEAKING entry, and
    kept alive through SPEAKING as the sibling task that handles a
    PRESSED landing while Lily is speaking (#108). On the first
    ``PTTEvent.PRESSED`` it reads from ``ptt_queue``, writes
    ``"force"`` into ``barge_in_source[0]`` then sets ``barge_in_event``
    — reusing the Flux-path signal so the existing ``SPEAKING ->
    BARGE_IN`` race (and the pre-roll race added by #113) in
    ``voice_loop`` resolves identically regardless of which trigger
    fired.

    The source container is a one-slot mutable list (default
    ``["flux"]``); ``voice_loop`` reads the slot when constructing the
    ``BargeInEvent`` payload so the ADR-0005 Decision 3 metadata
    distinguishes PTT-press from Flux-detected barge-in without a
    second ``asyncio.Event`` allocation per turn.

    Pump sentinel (``None``) is left in the queue — Phase 1's next
    ``ptt_queue.get()`` returns 2 per the fatal-triage table. A
    RELEASED observed before any PRESSED is defensively dropped
    (orphan from a prior turn, or key-repeat edge after
    ``_drain_ptt_queue``).

    The caller cancels this coroutine when leaving Phase 5 via the
    inner ``finally`` (pre-roll teardown block or ``phase5_tasks``
    drain, whichever applies).
    """
    while True:
        event = await ptt_queue.get()
        if event is None:
            # Pump sentinel — keep it queued so Phase 1 returns 2.
            with contextlib.suppress(Exception):
                ptt_queue.put_nowait(None)
            return
        if event == ptt.PTTEvent.PRESSED:
            # CR R2 F4: first trigger wins. If ``detect_barge_in``
            # already set ``barge_in_event`` on this turn, leave the
            # source slot alone — the voice_loop will read it as
            # "flux" and the drain will run with ``held=False``, so
            # a Flux barge-in cannot be relabeled "force" and cannot
            # resume capture. Check-then-write has no ``await``
            # between it and the ``set()`` below, so it is atomic
            # under asyncio.
            if not barge_in_event.is_set():
                barge_in_source[0] = "force"
                barge_in_event.set()
            return
        # RELEASED without a prior PRESSED is defensive — drop + wait.


def _drain_ptt_queue(
    ptt_queue: asyncio.Queue[ptt.PTTEvent | None],
    held: bool,
) -> tuple[bool, bool]:
    """Drain every pending event from ``ptt_queue`` and return ``(held, pump_dead)``.

    Walks the queue via ``get_nowait()``, tracking the PTT key's
    logical state as it goes (PRESSED → held=True, RELEASED →
    held=False). Returns a ``(held, pump_dead)`` pair:

    * ``held`` is the final held state so ``voice_loop`` can decide
      whether to resume capture directly in the next iteration
      (``resume_capture``) under #108 C2 hold-to-talk — a quick tap
      leaves ``held=False`` so the next turn starts from Phase 1 as
      usual, a sustained hold leaves ``held=True`` so the next turn
      skips the Phase 1 PRESSED wait.
    * ``pump_dead`` is True iff the pump sentinel was observed in the
      queue. Callers MUST NOT set ``resume_capture`` when the pump is
      dead: Phase 1's sentinel-check is the only path to the
      ``return 2`` fatal exit, and ``resume_capture`` would skip it,
      starting a doomed capture (``ptt_release`` already set → empty
      transcript → ``[no speech]``) before the fatal exit runs.

    **Preserves the pump sentinel.** On ``None`` the sentinel is put
    back and the walk stops, so Phase 1's next ``ptt_queue.get()``
    still sees it and ``voice_loop`` still returns 2 per the
    fatal-triage table (#108 C1).

    Synchronous by design: ``get_nowait`` + ``put_nowait`` never
    await, so this is safe to call from any ``finally`` without
    affecting cancellation shape.
    """
    while True:
        try:
            event = ptt_queue.get_nowait()
        except asyncio.QueueEmpty:
            return (held, False)
        if event is None:
            # Preserve the pump sentinel for Phase 1 to observe.
            with contextlib.suppress(Exception):
                ptt_queue.put_nowait(None)
            return (held, True)
        if event == ptt.PTTEvent.PRESSED:
            held = True
        elif event == ptt.PTTEvent.RELEASED:
            held = False


def _init_session_state() -> ConversationBuffer:
    """Load the persisted session buffer and register the shutdown save.

    Called exactly once from :func:`run` before dispatching to a
    loop. Returns the buffer (empty on first run; populated from
    ``session.json`` otherwise). Also registers the ``atexit``
    callback so the buffer persists on clean process exit.

    Idempotent per #75's :func:`agent.session.register_shutdown_save`
    design — a hypothetical second call with the same ``(buffer,
    path)`` pair is a silent no-op.
    """
    path = default_session_path()
    buffer = load_session(path)
    register_shutdown_save(buffer, path)
    return buffer


async def _try_process_turn_for_memory(
    user_text: str,
    buffer: ConversationBuffer,
) -> None:
    """Call :func:`process_turn_for_memory` with writer-safety semantics.

    Catches all non-cancellation exceptions, logs them, and returns
    ``None`` so the loop can continue replying to the user. Memory
    failures never break the conversation per ADR-0006 §Writer
    ("Failures log and do not surface to the user"). The classifier
    task body already honors this; this wrapper extends the same
    posture to the synchronous call site, including the
    :func:`default_memory_db_path` / :func:`agent.paths.get_data_dir`
    resolution which can raise on disk or permission errors mid-session.

    :class:`asyncio.CancelledError` propagates so shutdown-cancel
    teardown still works cleanly.
    """
    try:
        await process_turn_for_memory(
            default_memory_db_path(),
            user_text,
            prior_assistant=_prior_assistant_text(buffer),
            task_registry=_pending_tasks,
        )
    except asyncio.CancelledError:
        raise
    except Exception as exc:  # noqa: BLE001 — writer never breaks conversation
        _log.warning("memory write path failed: %s", exc)


async def _init_memory_db() -> None:
    """Idempotently bootstrap the long-term memory DB at startup.

    Must run before any writer path (:func:`process_turn_for_memory`)
    fires. :func:`agent.memory.bootstrap_db` is idempotent per #76
    — a second call on an up-to-date DB is a no-op. Also surfaces
    FTS5-unavailability (:class:`agent.memory.FTS5UnavailableError`)
    at startup rather than mid-turn.
    """
    await bootstrap_db(default_memory_db_path())


def _prior_assistant_text(buffer: ConversationBuffer) -> str | None:
    """Return the prior assistant Turn's content, or None.

    Called after appending a user Turn — the second-to-last Turn
    is NORMALLY the previous assistant turn under role alternation
    within a session. Role alternation is NOT enforced by
    :meth:`ConversationBuffer.append` (it's a storage layer, not a
    validator), and it breaks across session boundaries: a session
    that returns early on auth failure or Ctrl+C without popping
    its just-appended user Turn persists that Turn via the atexit
    save, so the next session can load ``[user_old]`` and after
    appending ``user_new`` the second-to-last Turn is ``user_old``,
    NOT an assistant turn.

    This function defends against that exposure by returning
    ``None`` when the second-to-last Turn is not an assistant Turn.
    Classifier context is one-turn best-effort (ADR-0006 Open
    Question flagged "revisitable"); dropping it on role drift is
    strictly better than feeding a user turn as prior-assistant.

    Returns None if the buffer has fewer than 2 Turns OR the
    second-to-last Turn's role is not ``"assistant"``.
    """
    turns = list(buffer)
    if len(turns) < 2:
        return None
    prior = turns[-2]
    if prior.role != "assistant":
        return None
    return prior.content


async def _drain_classifier_tasks() -> None:
    """Best-effort drain of in-flight classifier tasks on clean exit.

    Wait up to :data:`_CLASSIFIER_DRAIN_TIMEOUT_S` for any pending
    :mod:`agent.memory` classifier tasks to finish; cancel any that
    overrun so Python's asyncio runtime doesn't emit "Task was
    destroyed but it is pending!" warnings on teardown.

    Called from both loops' outermost ``finally`` block, BEFORE any
    SDK-stream cleanup, so a long-running classifier can still write
    to ``memory.db`` without blocking the loop's own teardown by
    more than the budget.
    """
    pending = [t for t in _pending_tasks if not t.done()]
    if not pending:
        return
    try:
        await asyncio.wait_for(
            asyncio.gather(*pending, return_exceptions=True),
            timeout=_CLASSIFIER_DRAIN_TIMEOUT_S,
        )
    except TimeoutError:
        # Python 3.11+ aliases asyncio.TimeoutError → builtin
        # TimeoutError, so the builtin name is correct and ruff-clean.
        cancelled = 0
        for t in pending:
            if not t.done():
                t.cancel()
                cancelled += 1
        _log.warning(
            "drained %d classifier task(s) via cancel after %ss timeout",
            cancelled,
            _CLASSIFIER_DRAIN_TIMEOUT_S,
        )


def _round_separator(prior: list[str], text: str) -> str:
    """Return the separator to put before the first text of a tool round.

    Rounds are separate model responses, so a literal concatenation
    reads "Let me check.You've got two due". A single space goes in only
    when text came before and neither side already has whitespace.
    """
    joined = "".join(prior)
    if not joined or joined[-1].isspace() or text[:1].isspace():
        return ""
    return " "


async def _ask(delivery: TextDelivery, prompt: Prompt | None) -> str:
    """Read one line with the heartbeat on, and deliver notices around it.

    Without a ``prompt`` this blocks the event loop like ``input()`` always
    did, so notices come only before it.
    """
    await delivery.before_prompt()
    if prompt is None:
        return input("you > ")
    watcher = asyncio.create_task(delivery.while_waiting(prompt.print_above))
    try:
        return await prompt.ask("you > ")
    finally:
        # Wait for it, or it could still print while FRIDAY replies.
        watcher.cancel()
        await asyncio.wait({watcher})


async def text_loop(
    buffer: ConversationBuffer, registry: ToolRegistry, delivery: TextDelivery | None = None
) -> int:
    """Tier-2-preserved keyboard REPL. ``run()`` dispatches here on ``--text``.

    Exit codes:
        0 — Ctrl+C during a turn or at ``input()``, or EOF. ``run()`` makes
            it 130 for a press at ``input()``.
        2 — unrecoverable auth failure mid-session.
        130 — Ctrl+C at the prompt with ``delivery``.

    ``delivery`` is None with the heartbeat off. The prompt is then a plain
    ``input()``, as it was before #170.

    Assumes ``run()`` has already loaded ``.env`` and verified
    ``ANTHROPIC_API_KEY`` is present, and loaded ``buffer`` via
    :func:`_init_session_state`. ``run()`` also owns ``registry``'s
    lifecycle; this loop only reads it.
    """
    system_prompt = build_system_prompt(registry)
    print(_BANNER)
    prompt = None if delivery is None else open_prompt()
    try:
        while True:
            # --- prompt for a user turn ------------------------------
            try:
                if delivery is None:
                    # Nothing else runs, so this may block the event loop.
                    user = input("you > ").strip()
                else:
                    user = (await _ask(delivery, prompt)).strip()
            except asyncio.CancelledError:
                # Ctrl+C. This uses up the cancel that makes run() return
                # 130 after input(), so the code is given here.
                print(_GOODBYE)
                return EXIT_INTERRUPTED
            except (KeyboardInterrupt, EOFError):
                print(_GOODBYE)
                return 0
            if not user:
                continue

            # --- append user turn + fire writer ----------------------
            # #177: every way out of the try below drops the question
            # if it is still the last turn, i.e. it was not answered.
            # That is the only pop, so it cannot happen twice.
            question = Turn(role="user", content=user)
            login_failed = False
            buffer.append(question)
            try:
                # #78 writer paths fire after the Turn lands on the buffer
                # so ``_prior_assistant_text`` sees the previous assistant
                # Turn as context (or None on the first turn). #101 CR R2
                # F1: the call-site wrapper catches any non-cancel
                # exception so a disk / permission failure in
                # ``default_memory_db_path`` never breaks the conversation.
                await _try_process_turn_for_memory(user, buffer)

                # --- send it and stream the reply ------------------------
                # #79: context assembly builds the (system, messages) pair
                # per ADR-0007 — memories retrieved + budget-pruned, buffer
                # pruned chronologically, role-alternation defended at the
                # call boundary. Replaces the ad-hoc #101 CR R2
                # ``_as_user_first_messages`` strip.
                assembled_system, assembled_messages = await build_messages(
                    user, buffer, system_prompt, tool_schemas=registry.spec_for_claude()
                )
                print("friday > ", end="", flush=True)
                chunks: list[str] = []
                after_tool = False
                # stream_turn's caller contract: always consume inside
                # aclosing, so every exit path closes the HTTP stream
                # and cancels an in-flight tool.
                async with contextlib.aclosing(
                    stream_turn(assembled_messages, assembled_system, registry)
                ) as events:
                    async for event in events:
                        if isinstance(event, TextDelta):
                            text = event.text
                            if after_tool and text:
                                text = _round_separator(chunks, text) + text
                                after_tool = False
                            print(text, end="", flush=True)
                            chunks.append(text)
                        elif isinstance(event, ToolStarted):
                            _log.debug("tool started: %s", event.name)
                        elif isinstance(event, ToolFinished):
                            _log.debug("tool finished: %s is_error=%s", event.name, event.is_error)
                            after_tool = True
                reply = "".join(chunks)
                if reply.strip():
                    print()
                    buffer.append(Turn(role="assistant", content=reply))
                else:
                    # #139: an empty assistant turn is useless as
                    # context. Drop the pair, as voice_loop does.
                    print("[no reply]")
            except (KeyboardInterrupt, asyncio.CancelledError):
                # #55 D3 (R4): Ctrl+C before or during the reply. Under asyncio.run
                # (the only driver today) SIGINT delivers via main-
                # task cancellation → CancelledError at the next
                # await in the try. KeyboardInterrupt is
                # kept defensively for alternate drivers that don't
                # install Runner's SIGINT handler. Text REPL users
                # expect Ctrl+C to end the session (not interrupt
                # the current token stream); the "interrupt what
                # Friday is saying" UX lives in voice mode's Phase 5
                # handler.
                print(_GOODBYE)
                return 0
            except AuthenticationError:
                print("\n[auth] ANTHROPIC_API_KEY isn't working. Check your .env and restart.")
                login_failed = True
                return 2
            except RateLimitError:
                print("\n[rate] Hit the rate limit — give it a moment.")
            except (APIConnectionError, NetworkError):
                # NetworkError covers mid-stream httpx2.TransportError
                # drops the SDK does NOT translate into
                # APIConnectionError (see agent/claude.py; verified
                # empirically in #55 D4).
                print("\n[net] Can't reach Claude right now — check your connection.")
            except Exception as e:  # noqa: BLE001 — final safety net for text loop
                print(f"\n[err] {type(e).__name__}: {e}")
            finally:
                if not login_failed and list(buffer)[-1] is question:
                    buffer.pop_last()
    finally:
        exit_limit.session_ends()
        # #101: best-effort drain so classifier writes get a chance to
        # finish on clean exit. See module docstring §Shutdown ordering.
        await _drain_classifier_tasks()


@dataclass(frozen=True)
class _SegmentOutcome:
    """How a segment, or the whole turn, ended when it did not raise.

    ``no_reply`` means nothing was audible. All False is a clean
    playback end. The spoken text is not here:
    ``voice_loop`` owns the ``collect`` list, because its handlers need
    the partial text when the segment raises and returns nothing.
    """

    barged_in: bool
    force_barge_in: bool
    no_reply: bool


class _TurnSegments:
    """Split one ``stream_turn`` into the segments Lily speaks.

    A segment ends where a tool is about to run, if there is text to
    speak first, or at the end of the turn. A tool round without text
    stays inside the segment, so the turn just keeps THINKING.

    ``stream_turn`` runs a tool only when asked for the event after
    ``ToolStarted``. A segment stops at that event, so the tool starts
    when the next segment is first read (ADR-0008 Decision 7).

    The rule is: check for an interrupt before EVERY resume of
    ``stream_turn``, whatever the last event was. A resume can start a
    tool or a Claude request, and neither can be taken back. There is one
    resume point, in ``_segment_text``. From the check to the start of
    that call the reading task never suspends, so no other task can act
    in between.
    """

    def __init__(
        self,
        events: AsyncIterator[_TurnEvent],
        barge_in_event: asyncio.Event,
        turn_task: asyncio.Task | None,
        cancels_before: int,
    ) -> None:
        self._events = events
        self._barge_in_event = barge_in_event
        self._turn_task = turn_task
        self._cancels_before = cancels_before
        self._open: tuple[AsyncIterator[str], ...] = ()
        #: The current segment stopped before the end of the turn: in
        #: front of a tool, or because of an interrupt.
        self.tool_pending = False
        #: Some segment of this turn reached the speaker.
        self.audible = False

    def next_segment(self) -> AsyncIterator[str]:
        """Return the next segment as sentence and clause chunks."""
        self.tool_pending = False
        text = self._segment_text()
        sentences = _buffer_sentences(text)
        self._open = (sentences, text)
        return sentences

    def _interrupted(self) -> bool:
        """Whether a barge-in or a Ctrl+C has hit the turn.

        Reads ``voice_loop``'s own task: this runs in the playback task,
        which is only cancelled a few loop steps later.
        """
        task = self._turn_task
        return self._barge_in_event.is_set() or (
            task is not None and task.cancelling() > self._cancels_before
        )

    async def _segment_text(self) -> AsyncIterator[str]:
        has_text = False
        # Stopping on an interrupt only ends the segment. The waits in
        # ``_speak_segment`` then end the turn as usual.
        while not self._interrupted():
            try:
                event = await anext(self._events)
            except StopAsyncIteration:
                return
            if isinstance(event, TextDelta):
                has_text = has_text or bool(event.text.strip())
                yield event.text
            elif isinstance(event, ToolStarted):
                _log.debug("tool started: %s", event.name)
                if has_text:
                    break
            elif isinstance(event, ToolFinished):
                _log.debug("tool finished: %s is_error=%s", event.name, event.is_error)
        self.tool_pending = True

    async def aclose(self) -> None:
        """Close the stream, outermost generator first.

        #71: this closes the Anthropic HTTP stream now instead of at GC
        time. A close error must not replace the turn's own outcome.
        """
        for gen in (*self._open, self._events):
            with contextlib.suppress(Exception):
                await gen.aclose()


def _enter_barge_in(
    collect: list[str],
    machine: TurnStateMachine,
    transcript_store: _TranscriptStore,
    barge_in_source: list[str],
) -> bool:
    """Take the ``-> BARGE_IN`` edge. Return whether Right Alt caused it.

    #108 C2: the source slot tells a PTT press ("force") from a voice
    barge-in ("flux") in both the trigger and the observer payload.
    """
    src = barge_in_source[0]
    transcript_store.last_elapsed_text = "".join(collect)
    machine.transition(
        TurnState.BARGE_IN,
        trigger=src,
        payload=BargeInEvent(
            at=asyncio.get_running_loop().time(),
            source=src,
            confidence=None,
        ),
    )
    return src == "force"


async def _speak_turn(
    events: AsyncIterator[_TurnEvent],
    collect: list[str],
    machine: TurnStateMachine,
    transcript_store: _TranscriptStore,
    barge_in_source: list[str],
    press_watcher_task: asyncio.Task[None],
) -> _SegmentOutcome:
    """Speak a whole turn: one segment, plus one per spoken tool round.

    Owns the per-turn cleanup: on every exit path ``events`` is closed,
    then ``press_watcher_task`` is reaped. The watcher goes last because
    closing the Claude stream can take a while, and a press during it
    must still count towards hold-to-talk. ``voice_loop`` settles the
    buffer only after that.
    """
    current = asyncio.current_task()
    cancels_before = current.cancelling() if current is not None else 0
    outcome: _SegmentOutcome | None = None
    try:
        async with contextlib.aclosing(
            _TurnSegments(events, machine.barge_in_event, current, cancels_before)
        ) as segments:
            while outcome is None:
                spoken = await _speak_segment(
                    segments, collect, machine, transcript_store, barge_in_source
                )
                try:
                    outcome = _after_segment(
                        spoken,
                        segments,
                        collect,
                        machine,
                        transcript_store,
                        barge_in_source,
                        cancels_before,
                    )
                except asyncio.CancelledError:
                    # Raised by hand in there: it is synchronous, so the
                    # checkpoint (see _parent_cancel_landed) is here.
                    await asyncio.sleep(0)
                    raise
    finally:
        # Inline await, and the parent-cancel check, for the
        # reasons given in ``_cancel_child``.
        _before = _cancel_child(press_watcher_task)
        with contextlib.suppress(Exception):
            try:
                await press_watcher_task
            except asyncio.CancelledError:
                pass
        if _parent_cancel_landed(_before):
            await asyncio.sleep(0)  # checkpoint, see _parent_cancel_landed
            raise asyncio.CancelledError
    return outcome


def _after_segment(
    outcome: _SegmentOutcome,
    segments: _TurnSegments,
    collect: list[str],
    machine: TurnStateMachine,
    transcript_store: _TranscriptStore,
    barge_in_source: list[str],
    cancels_before: int,
) -> _SegmentOutcome | None:
    """Return the turn's outcome, or None if a tool round comes next.

    The round boundary. Playback has drained and the segment's tasks are
    reaped, but the tool has not started. Synchronous, and ``_speak_turn``
    goes from here to the next segment's barge-in waiter without
    suspending, so nothing can slip between the checks and that waiter.

    The press watcher is the only reader of the PTT queue until the
    turn ends, so this reads its result, ``barge_in_event``, and never
    the queue. A press the watcher has yet to pick up sets the event one
    loop step later, and ``_TurnSegments`` checks again before it resumes
    ``stream_turn``.
    """
    segments.audible = segments.audible or not outcome.no_reply
    if outcome.barged_in:
        return outcome
    if not segments.tool_pending:
        # A silent last round after a spoken one still has a reply.
        return replace(outcome, no_reply=not segments.audible)
    if _parent_cancel_landed(cancels_before):
        # A Ctrl+C that some cleanup swallowed (the drain in
        # ``tts.synthesize`` does). Stop before running the tool.
        raise asyncio.CancelledError
    if machine.barge_in_event.is_set():
        force = _enter_barge_in(collect, machine, transcript_store, barge_in_source)
        return _SegmentOutcome(barged_in=True, force_barge_in=force, no_reply=False)
    if machine.current() == TurnState.SPEAKING:
        machine.transition(TurnState.THINKING, trigger="loop")
    return None


async def _speak_segment(
    segments: _TurnSegments,
    collect: list[str],
    machine: TurnStateMachine,
    transcript_store: _TranscriptStore,
    barge_in_source: list[str],
) -> _SegmentOutcome:
    """Speak the next segment: TTS, playback and barge-in.

    Entered in THINKING. Returns in BARGE_IN when interrupted
    (``_finish_turn`` takes the edge out of it) and in LISTENING when the
    turn is over. When a tool comes next, it returns in SPEAKING, or in
    THINKING if nothing was audible, and ``_after_segment`` decides.

    The tool itself runs in here, inside ``playback_task``, before the
    segment's first chunk. A press or Ctrl+C in the pre-roll wait
    therefore cancels it. Errors propagate to ``voice_loop``'s Phase-5
    handlers after the cleanup has run. In the comments below, "inner
    finally" is the ``finally`` here.
    """
    sentence_iter = segments.next_segment()
    barged_in = False
    # #87: on the empty-stream path (LLM produced nothing
    # speakable) we take THINKING -> LISTENING directly,
    # pop the pending user turn, and print [no reply].
    # Flagged here, acted on after the inner finally so
    # the cleanup block runs on BOTH branches uniformly.
    no_reply = False
    # Pre-init so the widened inner finally can guard
    # cleanup with ``is not None`` — barge_in_mic +
    # detect_task + barge_in_waiter are only created on
    # the SPEAKING path, phase5_tasks stays () on the
    # empty-stream path (its drain loop is then a no-op).
    barge_in_mic = None
    detect_task: asyncio.Task | None = None
    barge_in_waiter: asyncio.Task | None = None
    # #113: pre-roll barge_in waiter (vs. the SPEAKING-era
    # ``barge_in_waiter`` created after turn_state clears
    # the event on SPEAKING entry). Races against
    # first_chunk_waiter + playback_task so a PRESSED
    # during THINKING fires THINKING -> BARGE_IN before
    # SPEAKING is even entered.
    barge_in_waiter_pre: asyncio.Task | None = None
    _force_barge_in_this_turn = False
    phase5_tasks: tuple[asyncio.Task, ...] = ()
    first_chunk_waiter: asyncio.Task | None = None
    # CR #92 F2: pre-declare so the inner finally can
    # cancel+await it on a SIGINT (or any exception)
    # during the pre-roll window — before it joins
    # phase5_tasks on the SPEAKING branch.
    playback_task: asyncio.Task | None = None
    # #71: pre-declared so the inner finally can close it.
    synth_iter: AsyncIterator[bytes] | None = None
    # #113 (post-review): playback gate. ``_mark_first_chunk``
    # awaits this before yielding the FIRST non-empty chunk
    # to ``audio.playback``. ``voice_loop`` sets it only on
    # the SPEAKING-decision branch (no ``await`` between the
    # pre-roll ``is_set()`` check and the gate set), so on
    # any THINKING-origin cancel path the chunk never
    # reaches playback — zero audio ever buffered by
    # PortAudio on a cancel.
    playback_gate = asyncio.Event()

    synth_iter = tts.synthesize(_tee(sentence_iter, collect))

    # #87: THINKING -> SPEAKING must fire only when
    # audio.playback consumes its first chunk — not
    # when the lazy generator chain is merely wired
    # up. If we transitioned here, the barge-in
    # detector + barge_in_waiter would already be
    # running during the LLM + TTS pre-roll (no
    # audio yet) and a Flux ``StartOfTurn`` from the
    # open mic could confirm and discard a turn the
    # user never actually heard. Addresses CR #86
    # F1 / ADR-0005's "barge-in detector must not
    # run during the pre-audio THINKING window"
    # invariant.
    first_chunk_event = asyncio.Event()
    wrapped_synth = _mark_first_chunk(synth_iter, first_chunk_event, playback_gate)
    playback_task = asyncio.create_task(
        audio.playback(wrapped_synth),
        name="voice-loop-playback",
    )
    first_chunk_waiter = asyncio.create_task(
        first_chunk_event.wait(),
        name="voice-loop-first-chunk-waiter",
    )
    # #113: pre-roll barge-in waiter. Races against
    # first_chunk_waiter + playback_task so a PRESSED
    # during THINKING (dequeued by press_watcher_task,
    # which set ``machine.barge_in_event``) resolves
    # the pre-roll with a THINKING-origin cancel
    # before SPEAKING is ever entered.
    barge_in_waiter_pre = asyncio.create_task(
        machine.barge_in_event.wait(),
        name="voice-loop-barge-in-waiter-pre",
    )
    try:
        pre_done, _pre_pending = await asyncio.wait(
            {first_chunk_waiter, playback_task, barge_in_waiter_pre},
            return_when=asyncio.FIRST_COMPLETED,
        )
        # #113 (post-review fix A): hoist the press
        # check so it runs FIRST for every ``pre_done``
        # shape. ``pre_done`` can contain only
        # ``playback_task`` (empty-stream path) while
        # ``barge_in_event`` is already set — the
        # press watcher woke from playback's
        # completion callback and set the event
        # BEFORE ``asyncio.wait`` resumed ``voice_loop``
        # — and the old ``elif first_chunk_waiter``-
        # only ``is_set()`` check would then fall
        # through to the empty-stream ``[no reply]``
        # branch, consuming the press and leaving
        # ``_force_barge_in_this_turn`` False. The
        # same reachable-boundary story the inner
        # branch used to document for ``first_chunk_waiter``
        # applies to ``playback_task`` too. One
        # synchronous check at the top of the
        # decision block avoids both. No ``await``
        # between the ``await asyncio.wait(...)``
        # above and this check.
        pressed = barge_in_waiter_pre in pre_done or machine.barge_in_event.is_set()
        if pressed:
            # #113 R3 F1: a fatal playback exception
            # that finished in the same ``asyncio.wait``
            # wake-up as the press must not be masked
            # by the press outcome. Surface it so the
            # Phase-5 typed-exception handlers below
            # (TTSAuthError / TTSError / AudioPlaybackError
            # / NetworkError) get to recover or abort.
            # Only raise on a cleanly-completed exception
            # — a cancelled playback_task (e.g. a prior
            # iteration cancelled it) must stay a press,
            # and a still-pending playback_task is the
            # common case that continues as a press.
            if (
                playback_task.done()
                and not playback_task.cancelled()
                and playback_task.exception() is not None
            ):
                raise playback_task.exception()
            # THINKING-origin cancel — the press
            # watcher set barge_in_event while we
            # were still in the pre-audio THINKING
            # window (no audio ever buffered thanks
            # to the first-chunk gate). Take
            # THINKING -> BARGE_IN directly; SPEAKING
            # is never entered. The inner finally
            # closes synth_iter and ``_speak_turn``
            # closes the Claude stream, so both tear
            # down before the turn ends (per ADR-0005
            # Decision 3).
            barged_in = True
            _force_barge_in_this_turn = _enter_barge_in(
                collect, machine, transcript_store, barge_in_source
            )
            if not playback_task.done():
                playback_task.cancel()
        elif first_chunk_waiter in pre_done:
            # First chunk observed WITHOUT a pending
            # press — Lily is actually about to make
            # sound. Transition for real and spawn
            # the mic + detector + fresh waiter.
            machine.transition(TurnState.SPEAKING, trigger="loop")
            # #113 (post-review): open the playback
            # gate here so ``_mark_first_chunk`` can
            # release the first chunk to
            # ``audio.playback``. The gate stays shut
            # on any THINKING-origin cancel path
            # above this point, so no PCM is ever
            # buffered by PortAudio before
            # ``voice_loop`` decides SPEAKING. No
            # ``await`` between the hoisted
            # ``pressed`` check and this set.
            playback_gate.set()
            # #113: cancel the pre-roll waiter AFTER
            # the SPEAKING transition fires.
            # turn_state's clear-on-SPEAKING has now
            # reset ``barge_in_event``, so
            # ``barge_in_waiter_pre`` will not
            # complete naturally (it was created
            # before the clear). A fresh
            # ``barge_in_waiter`` picks up any
            # post-SPEAKING ``set()``; leaving
            # ``barge_in_waiter_pre`` hanging would
            # spuriously fire on a later press and
            # double with the SPEAKING-era waiter.
            #
            # Post-review: we do NOT ``await`` the
            # cancelled task inside
            # ``contextlib.suppress(CancelledError)``
            # here — a cancel aimed at ``voice_loop``
            # itself (e.g. SIGINT) landing on that
            # ``await`` would be swallowed by the
            # suppress. The inner ``finally`` below
            # reaps the task via the inline
            # ``_cancel_child`` + ``await`` +
            # ``_parent_cancel_landed`` trio, which
            # re-raises a parent cancel after the
            # remaining cleanup has run.
            if not barge_in_waiter_pre.done():
                barge_in_waiter_pre.cancel()

            # Hoist the mic generator so we can
            # explicitly ``aclose()`` it in the
            # finally after cancelling the detector
            # task. ``async for`` inside ``_mic_pump``
            # does NOT call ``aclose()`` on
            # cancellation, so the ``RawInputStream``
            # held by ``audio.capture()`` would stay
            # open until the async generator's
            # finalization runs — unbounded delay on
            # Windows. Mirrors the ``ptt_iter.aclose()``
            # pattern in voice_loop's outer finally.
            barge_in_mic = audio.capture()
            detect_task = asyncio.create_task(
                stt.detect_barge_in(barge_in_mic, machine.barge_in_event),
                name="voice-loop-barge-in-detector",
            )
            barge_in_waiter = asyncio.create_task(
                machine.barge_in_event.wait(),
                name="voice-loop-barge-in-waiter",
            )
            phase5_tasks = (
                detect_task,
                playback_task,
                barge_in_waiter,
            )
            done, _pending = await asyncio.wait(
                {playback_task, barge_in_waiter},
                return_when=asyncio.FIRST_COMPLETED,
            )
            if barge_in_waiter in done:
                # Barge-in: fire SPEAKING -> BARGE_IN
                # with the BargeInEvent payload
                # observers need (metrics, transcript
                # store). #108 C2 reads the source
                # slot the press watcher may have
                # written so trigger/source
                # distinguish PTT-press force from
                # Flux-detected voice barge-in.
                barged_in = True
                _force_barge_in_this_turn = _enter_barge_in(
                    collect, machine, transcript_store, barge_in_source
                )
                # Destructive cancel per ADR-0005
                # Decision 3.
                if not playback_task.done():
                    playback_task.cancel()
            else:
                # Clean playback end — surface any
                # error the playback task raised
                # (would be a Phase-5-handled
                # exception type).
                if playback_task.exception() is not None:
                    raise playback_task.exception()
                transcript_store.last_elapsed_text = "".join(collect)
                if not segments.tool_pending:
                    machine.transition(TurnState.LISTENING, trigger="loop")
        else:
            # Empty-stream path: audio.playback
            # consumed the whole synth iterator
            # without observing a chunk, OR it
            # raised before any chunk arrived.
            # The inner finally reaps first_chunk_waiter.
            # If playback raised, surface it — the
            # outer Phase-5 typed-exception handlers
            # own the recovery (net / tts / etc).
            if playback_task.exception() is not None:
                raise playback_task.exception()
            # Genuine empty stream — "LLM produced
            # nothing speakable" per #87 + ADR-0005.
            # The (THINKING, LISTENING) edge is
            # already in ``_LEGAL_TRANSITIONS``
            # (agent/turn_state.py:132). Pop + continue
            # after the finally runs — role-alternation
            # parity with the SIGINT / net / tts
            # recoverable aborts below (L583-644 of
            # pre-#87 loop.py).
            # With a tool still to run, stay THINKING.
            no_reply = True
            if not segments.tool_pending:
                machine.transition(TurnState.LISTENING, trigger="loop")
    finally:
        # #113 (post-review fix B): a cancel aimed at
        # ``voice_loop`` itself can land while we are
        # awaiting one of the children this finally
        # reaps. At each site we snapshot
        # ``cancelling()`` via ``_cancel_child``,
        # await the child inline, and OR
        # ``_parent_cancel_landed`` into a flag.
        # All the remaining cleanup still runs; the
        # flag is re-raised as ``CancelledError`` at
        # the end of the finally.
        parent_cancelled = False
        # CR #92 F2: pre-roll playback_task cleanup —
        # on a SIGINT (or any exception) between
        # ``playback_task = create_task(...)`` and
        # phase5_tasks being assigned on the SPEAKING
        # branch, playback_task would otherwise leak
        # and keep consuming its synth stream across
        # turns. ``not in phase5_tasks`` guard skips
        # the double-cleanup on the SPEAKING path
        # where the drain loop below already handles
        # it.
        #
        # #113 (post-review finding 2): the
        # THINKING-origin cancel path now runs
        # through this reap too, so convert the old
        # ``suppress(CancelledError, Exception)`` to
        # the ``_cancel_child`` + inline-await +
        # ``_parent_cancel_landed`` pattern so a
        # parent cancel landing on this await is
        # preserved and re-raised at the end of the
        # finally. ``suppress(Exception)`` wrapping
        # the ``try/except CancelledError`` keeps
        # the pre-fix defensive swallow for a
        # playback coroutine that raises a non-
        # CancelledError exception during teardown.
        # The inline-await rationale (coverage
        # tracer "trace-changed" warning when
        # awaiting through an async helper inside
        # a finally with an exception in flight)
        # applies here too.
        if (
            playback_task is not None
            and not playback_task.done()
            and playback_task not in phase5_tasks
        ):
            _before = _cancel_child(playback_task)
            with contextlib.suppress(Exception):
                try:
                    await playback_task
                except asyncio.CancelledError:
                    pass
            if _parent_cancel_landed(_before):
                parent_cancelled = True
        # #87: first_chunk_waiter cleanup — guarded by
        # ``is not None`` so an exception before its
        # create_task doesn't trip, and ``not done()``
        # so the normal path (where it fired naturally)
        # avoids a double-cancel.
        #
        # #113 (post-review finding 2): parent-cancel
        # preservation — same pattern as playback_task
        # above; ``first_chunk_event.wait()`` cannot
        # raise a non-CancelledError exception so
        # there is no ``suppress(Exception)`` wrapper
        # here.
        if first_chunk_waiter is not None and not first_chunk_waiter.done():
            _before = _cancel_child(first_chunk_waiter)
            try:
                await first_chunk_waiter
            except asyncio.CancelledError:
                pass
            if _parent_cancel_landed(_before):
                parent_cancelled = True
        # #113: barge_in_waiter_pre cleanup. On the
        # SPEAKING-entry branch it was already
        # cancelled right after the SPEAKING
        # transition; on the pre-roll THINKING-origin
        # cancel branch and on the empty-stream path
        # it is still bound to the task. ``is not
        # None`` + ``not done()`` guard covers all
        # three paths. ``_parent_cancel_landed``
        # reports whether a cancel aimed at
        # ``voice_loop`` landed on the ``await``
        # below — fix B's parent-cancel preservation.
        #
        # The ``await`` is inline on purpose: awaiting
        # through an async helper (a short-lived
        # earlier ``_cancel_and_reap`` coroutine
        # that bundled the cancel + await + flag
        # computation) while an exception is in
        # flight through this finally makes
        # ``coverage.py``'s C-tracer drop
        # recording for the rest of the function
        # body (``trace-changed`` warning in the
        # ``pytrace`` core), so the Phase-5 typed-
        # exception handlers below silently show up
        # as missing in coverage reports. Keeping
        # the await inline avoids that. Runtime
        # behaviour is unaffected either way.
        if barge_in_waiter_pre is not None and not barge_in_waiter_pre.done():
            _before = _cancel_child(barge_in_waiter_pre)
            try:
                await barge_in_waiter_pre
            except asyncio.CancelledError:
                pass
            if _parent_cancel_landed(_before):
                parent_cancelled = True
        # Drain phase5_tasks on the SPEAKING path.
        # Empty-stream path leaves phase5_tasks as
        # () so this loop is a no-op there. detect_task
        # exceptions are swallowed with WARNING — a
        # dead Flux session during SPEAKING is
        # recoverable (user hears Lily, loses only
        # the barge-in capability for that turn).
        #
        # Cancel all of them before awaiting any. Each
        # is cancelled once only: a second cancel would
        # interrupt a playback that is closing its
        # PortAudio stream.
        _befores = [_cancel_child(t) for t in phase5_tasks]
        for t, _before in zip(phase5_tasks, _befores, strict=True):
            try:
                await t
            except asyncio.CancelledError:
                pass
            except Exception as e:  # noqa: BLE001 — defensive
                if t is detect_task:
                    print(f"[bargein] detector raised: {e!r}")
                # playback_task / barge_in_waiter
                # exceptions have already been
                # surfaced via the done-set check or
                # cancel propagation.
            if _parent_cancel_landed(_before):
                parent_cancelled = True
        # #71 / ADR-0005 Decision 3: close the TTS
        # WebSocket now, not when GC gets to it. A safe
        # no-op on the clean-end path. ``_speak_turn``
        # closes the Claude stream after this, the order
        # a natural end of stream would have taken.
        if synth_iter is not None:
            with contextlib.suppress(Exception):
                await synth_iter.aclose()
        # Explicit aclose so the RawInputStream inside
        # audio.capture() releases now, not at async-
        # generator finalization time (which can be
        # unbounded on Windows). CodeRabbit #86 F2.
        # Empty-stream path never calls audio.capture(),
        # so guard with ``is not None``.
        if barge_in_mic is not None:
            with contextlib.suppress(Exception):
                await barge_in_mic.aclose()
        # #113 (post-review fix B): re-raise a parent
        # cancel that landed during one of the
        # cleanup sites above, now that every other
        # finally step has completed. The outer
        # ``except asyncio.CancelledError`` handles
        # ``[stopped]`` + recovery as it would for a
        # SIGINT arriving earlier in Phase 5.
        if parent_cancelled:
            await asyncio.sleep(0)  # checkpoint, see _parent_cancel_landed
            raise asyncio.CancelledError
    return _SegmentOutcome(
        barged_in=barged_in,
        force_barge_in=_force_barge_in_this_turn,
        no_reply=no_reply,
    )


def _finish_turn(
    outcome: _SegmentOutcome,
    collect: list[str],
    machine: TurnStateMachine,
    buffer: ConversationBuffer,
    barge_in_source: list[str],
) -> bool:
    """Settle the buffer after :func:`_speak_turn` returned.

    Returns whether a forced barge-in happened this turn, for the
    per-turn drain in ``voice_loop``.

    A plain function rather than code after the ``await`` in
    ``voice_loop``: on Python 3.11, coverage.py stops recording the
    awaiting function when the awaited coroutine was last resumed by a
    cancelled child and then returns, which the turn's cleanup does.
    """
    _force_barge_in_this_turn = outcome.force_barge_in
    # #113 (post-review finding 1): the inner-finally
    # cleanup still ``await``s a handful of children
    # (``first_chunk_waiter``, ``barge_in_waiter_pre``,
    # ``phase5_tasks``, ``synth_iter.aclose``,
    # ``barge_in_mic.aclose``), and the Claude stream
    # closes, before ``_speak_turn`` reaps the watcher. A PRESSED delivered to
    # the pump during any of those awaits is consumed
    # by ``_watch_press_mid_turn`` before cancellation,
    # which writes ``"force"`` into ``barge_in_source``
    # and sets ``barge_in_event`` — but by then the
    # turn has already committed to no_reply or the
    # clean SPEAKING end above, so
    # ``_force_barge_in_this_turn`` stays False and
    # hold-to-talk can't resume. Honouring the press
    # here, AFTER the finally has drained every
    # ``await`` and the watcher is reaped, folds the
    # late press into the existing ``_drain_ptt_queue``
    # + ``resume_capture`` logic in the per-turn
    # finally below: no extra state transition and no
    # extra ``[barged in]`` print; just promote the
    # held state so the per-turn drain can observe it.
    # Guarded on ``not barged_in`` so the real BARGE_IN
    # path (which already set the flag inside the
    # inner try) is untouched, and on source=="force"
    # so a Flux-detected barge-in that happened to
    # also arm the event here doesn't get mis-tagged.
    if not outcome.barged_in and machine.barge_in_event.is_set() and barge_in_source[0] == "force":
        _force_barge_in_this_turn = True
    if outcome.no_reply:
        # #87: LLM produced nothing speakable. Drop
        # the pending Phase-4 user turn + continue
        # — role-alternation parity with the SIGINT,
        # net-error, and tts-error recoverable
        # abort paths further down this except
        # chain.
        print("[no reply]")
        buffer.pop_last()
        return _force_barge_in_this_turn
    if outcome.barged_in:
        # BARGE_IN -> LISTENING fires after the inner
        # finally drives the destructive cancel
        # (playback_task cancellation + synth_iter and
        # Claude stream close per ADR-0005 Decision 3).
        machine.transition(TurnState.LISTENING, trigger="loop")
        print("\n[barged in]")
        # Discard the pending user turn (option a).
        # Phase 6 has NOT run (we never reached the
        # clean path), so ``messages`` currently ends
        # with the Phase-4-appended user turn and no
        # assistant counterpart. Popping it matches
        # the SIGINT-stopped and other per-turn-abort
        # paths; the alternative — keep user, append
        # the partial assistant reply from ``collect``
        # — is a UX-nicer "preserve mid-utterance
        # context" design but belongs in a focused
        # follow-up PR with its own ADR consideration
        # (how to mark the partial, interaction with
        # ADR-0007's context-rot semantics). Leaving
        # user alive without a popped-or-appended
        # assistant would violate Anthropic's role-
        # alternation requirement on the next turn.
        buffer.pop_last()
        return _force_barge_in_this_turn

    # --- Phase 6: assistant turn append (clean path) ---
    buffer.append(Turn(role="assistant", content="".join(collect)))
    return _force_barge_in_this_turn


async def voice_loop(buffer: ConversationBuffer, registry: ToolRegistry) -> int:
    """Tier-3 push-to-talk pipeline. ``run()`` dispatches here by default.

    One turn: PRESSED → ``audio.capture`` → ``stt.transcribe`` →
    (empty? short-circuit) → ``claude.stream_turn`` →
    ``tts.synthesize`` → ``audio.playback`` → back to PRESSED wait.
    When Claude uses a tool, the last three repeat per spoken round.
    One ``ptt.events()`` iterator is held for the whole loop and
    drained by a long-lived ``_ptt_pump`` task into an
    ``asyncio.Queue``; a per-turn ``_watch_release`` task consumes
    the queue to catch RELEASED and is torn down at turn end. The
    pump sits between the generator and its consumers so that
    cancelling the per-turn watcher does not run the generator's
    ``finally`` (which would stop the pynput Listener mid-session).

    Exit codes:
        0 — Ctrl+C / cancellation at the idle wait between turns, or a
            shutdown during a turn (``agent.__main__`` then exits 130).
        2 — fatal auth across any provider, or the PTT event stream
            dies / exhausts (continuing would tight-loop into the
            same error on the next ``_next_press`` call).

    Assumes ``run()`` has already loaded ``.env`` and verified all
    three keys are present. ``run()`` also owns ``registry``'s
    lifecycle; this loop only reads it.
    """
    system_prompt = build_system_prompt(registry)
    print(_VOICE_BANNER)
    # #72 commit 3: voice_loop is the single owner of the state
    # machine. Observers (transcript store, metrics) register at
    # setup and never fire or hold state outside their own objects.
    # Commit 4 wires detect_barge_in to the machine's barge_in_event
    # and introduces the SPEAKING -> BARGE_IN transition; commit 3
    # keeps behaviour identical to the pre-refactor loop.
    machine = TurnStateMachine()
    transcript_store = _TranscriptStore()
    turn_metrics = _TurnMetrics()
    machine.on_change(transcript_store.observe)
    machine.on_change(turn_metrics.observe)
    ptt_iter = ptt.events()
    ptt_queue: asyncio.Queue[ptt.PTTEvent | None] = asyncio.Queue(
        maxsize=ptt.EVENT_QUEUE_MAX,
    )
    pump_error: list[BaseException] = []
    pump_task = asyncio.create_task(
        _ptt_pump(ptt_iter, ptt_queue, pump_error),
        name="voice-loop-ptt-pump",
    )
    # #108 C2 hold-to-talk: carries from the per-turn finally of a
    # force-barge-in turn into the next iteration's Phase-1 skip.
    # Only force barge-ins with the key still held at drain time set
    # this to True; every other exit path (clean, flux barge-in,
    # SIGINT-stopped, recoverable error) leaves it False.
    resume_capture: bool = False
    current = asyncio.current_task()
    session_cancels = current.cancelling() if current is not None else 0

    try:
        while True:
            try:
                await _forget_absorbed_cancels(session_cancels)
            except asyncio.CancelledError:
                # Ctrl+C between two turns: the same exit as at idle.
                print(_GOODBYE)
                return 0
            exit_limit.session_goes_on()
            # #108 C2: per-turn finally resets this; declared here so
            # the finally always sees a bound name even if the inner
            # try exits before the SPEAKING-barged_in branch runs.
            _force_barge_in_this_turn: bool = False
            # #113 (post-review finding 1b): pre-declared so the
            # per-turn finally can reap it on every exit path,
            # including an STT error before it is spawned.
            press_watcher_task: asyncio.Task[None] | None = None
            # Whether a stop has a user turn to drop (#143).
            user_turn_added = False
            # --- Phase 1: idle wait for PRESSED --------------------
            if resume_capture:
                # #108 C2 hold-to-talk: the previous turn's force
                # barge-in already observed a PRESSED, and the drain
                # confirmed the key is still held. Skip the Phase-1
                # wait entirely and fall through to spawn the per-turn
                # ``_watch_release``; it will wait on the pumped queue
                # for the (upcoming) RELEASED the user will eventually
                # emit, and Phase-2 capture records whatever they say
                # in the interim. First syllable may clip because
                # ``audio.capture`` opens a fresh RawInputStream here
                # (documented in ADR-0005 Negative Consequences).
                resume_capture = False
                _log.debug(
                    "voice_loop: #108 hold-to-talk — resuming capture; "
                    "key still held after force barge-in",
                )
            else:
                try:
                    while True:
                        event = await ptt_queue.get()
                        if event is None:
                            if _shutting_down(pump_task):
                                # Some cleanup swallowed our own cancel.
                                # Take the Ctrl+C exit below.
                                raise asyncio.CancelledError
                            # Pump sentinel: iterator exhausted or raised.
                            # NOTE: #55 may want structured PTT-health
                            # handling here; for now, PTT death is fatal
                            # (A2 in #53 plan).
                            if pump_error:
                                e = pump_error[0]
                                print(f"[ptt] {type(e).__name__}: {e}")
                            else:
                                print("[ptt] event stream ended at idle wait")
                            return 2
                        if event == ptt.PTTEvent.PRESSED:
                            break
                        # Orphan RELEASED at idle — defensive, keep listening.
                except (KeyboardInterrupt, asyncio.CancelledError):
                    # SIGINT at idle. On Python 3.11+, ``asyncio.run()``
                    # delivers SIGINT by cancelling the main task, so the
                    # Phase 1 ``await`` sees CancelledError, not KI. We
                    # treat both as clean idle exits. A cancel later in
                    # the turn goes to the per-turn handler below.
                    print(_GOODBYE)
                    return 0
                except Exception as e:  # noqa: BLE001 — PTT death is fatal (A2)
                    # NOTE: #55 may introduce structured PTT-health handling
                    # (restart listener? exit?) — right now any PTT iterator
                    # exception is terminal to avoid tight error loops.
                    print(f"[ptt] {type(e).__name__}: {e}")
                    return 2

            # #72 commit 3: first PRESSED of the session takes the
            # machine out of IDLE. Later turns stay in LISTENING
            # between press/release cycles (SPEAKING -> LISTENING at
            # Phase 5 clean end is the resting-state return path), so
            # the IDLE -> LISTENING transition fires exactly once per
            # voice_loop entry. The ``if current == IDLE`` guard
            # keeps subsequent PRESSEDs from attempting an illegal
            # self-transition.
            if machine.current() == TurnState.IDLE:
                machine.transition(TurnState.LISTENING, trigger="loop")

            # Spawn the per-turn RELEASED watcher. Watcher consumes the
            # pumped queue, so cancelling it mid-``get()`` only
            # cancels its own task — the shared ``ptt.events()``
            # generator stays alive for the next turn.
            ptt_release = asyncio.Event()
            watcher_task = asyncio.create_task(
                _watch_release(ptt_queue, ptt_release),
                name="voice-loop-ptt-watcher",
            )

            try:
                # --- Phase 2: transcribe ---------------------------
                cancels_before = current.cancelling() if current is not None else 0
                stt_error: stt.STTError | None = None
                try:
                    transcript = await stt.transcribe(audio.capture(), ptt_release)
                except stt.STTError as e:
                    stt_error = e

                # A Ctrl+C that lands while ``transcribe`` reaps its own
                # tasks is absorbed there, and it returns or fails as if
                # nothing happened. Take the stop path below, before an
                # error is reported, the turn is stored or the memory
                # writer runs.
                #
                # No ``await`` between ``transcribe`` and this check: an
                # ordinary turn must not give other tasks a step here.
                # The checkpoint (see ``_parent_cancel_landed``) only runs
                # once the turn is known to be stopping.
                if current is not None and current.cancelling() > cancels_before:
                    await asyncio.sleep(0)
                    raise asyncio.CancelledError

                if isinstance(stt_error, (stt.STTAuthError, stt.STTForceEndTurnUnsupported)):
                    print(f"\n[auth] {stt_error}")
                    return 2
                if isinstance(stt_error, stt.STTTimeout):
                    print("\n[stt timeout]")
                    continue
                if stt_error is not None:
                    print(f"\n[stt] {stt_error}")
                    continue

                # --- Phase 3: empty-transcript short-circuit -------
                if transcript == "":
                    print("[no speech]")
                    continue

                # --- Phase 4: user turn append ---------------------
                buffer.append(Turn(role="user", content=transcript))
                user_turn_added = True
                # #78 writer paths fire after the Turn lands on the
                # buffer so ``_prior_assistant_text`` sees the previous
                # assistant Turn as context (or None on the first
                # turn). #101 CR R2 F1: the call-site wrapper catches
                # any non-cancel exception so a disk / permission
                # failure in ``default_memory_db_path`` never breaks
                # the conversation.
                await _try_process_turn_for_memory(transcript, buffer)

                # --- Phase 5: Claude + TTS + playback --------------
                collect: list[str] = []
                press_watcher_task: asyncio.Task | None = None
                # #108 C2: one-slot mutable source container. The
                # Phase-5 press watcher writes "force" on a PTT PRESSED
                # during THINKING or SPEAKING before setting
                # ``machine.barge_in_event``; the flux-path detector
                # leaves the slot at its default "flux". voice_loop
                # reads the slot at race resolution so the
                # ``_ -> BARGE_IN`` transition and the ``BargeInEvent``
                # payload carry a trigger/source matching whichever
                # sibling fired the shared event.
                barge_in_source: list[str] = ["flux"]
                # #72 commit 3: LISTENING -> THINKING at Phase 5
                # entry (LLM call about to start). #72 commit 4
                # (ADR-0005 Decision 4): THINKING -> SPEAKING spawns
                # a sibling ``detect_barge_in`` task on the open mic;
                # ``asyncio.wait`` races playback completion against
                # the state-machine's ``barge_in_event``. SPEAKING ->
                # LISTENING fires on clean end; SPEAKING ->
                # BARGE_IN -> LISTENING on confirmed barge-in (TTS
                # cancel per ADR-0005 Decision 3 —
                # ``playback_task.cancel()`` tears down the PortAudio
                # stream (#55), then synth_iter and the Claude stream
                # are closed (#71)). SPEAKING -> THINKING fires between
                # tool rounds (ADR-0008 Decision 7). Error paths route back
                # to LISTENING via _recover_to_listening_from_phase5.
                #
                # #113: clear ``barge_in_event`` at per-turn start so a
                # stale set from the prior turn's BARGE_IN -> LISTENING
                # (no clear on that edge today) does not immediately
                # resolve the pre-roll race on this turn. The
                # SPEAKING-entry clear in ``turn_state.py:211`` stays
                # as an idempotent no-op.
                #
                # TODO(#72-echo): the barge-in detector currently
                # relies on commit 2's confirmation window as the
                # only echo-filter. Flux doesn't surface a per-event
                # confidence we can gate on. Real-world testing with
                # Lily's output into an open mic may show self-echo
                # confirming spuriously; if so, file a follow-up to
                # add a feature flag defaulting to the mic-closed
                # behaviour (current pre-#72-commit-4) and ship the
                # mic-open flip behind it when EC lands.
                machine.barge_in_event.clear()
                machine.transition(TurnState.THINKING, trigger="loop")
                try:
                    # #113: one press watcher per turn, spawned before
                    # context assembly. ``_speak_turn`` reaps it; the
                    # per-turn finally does if ``build_messages`` raises.
                    press_watcher_task = asyncio.create_task(
                        _watch_press_mid_turn(
                            ptt_queue,
                            machine.barge_in_event,
                            barge_in_source,
                        ),
                        name="voice-loop-press-watcher",
                    )
                    # #79: context assembly builds the (system,
                    # messages) pair per ADR-0007 — memories retrieved
                    # + budget-pruned, buffer pruned chronologically,
                    # role-alternation defended at the call boundary.
                    # Replaces the ad-hoc #101 CR R2
                    # ``_as_user_first_messages`` strip.
                    assembled_system, assembled_messages = await build_messages(
                        transcript, buffer, system_prompt, tool_schemas=registry.spec_for_claude()
                    )
                    _force_barge_in_this_turn = _finish_turn(
                        await _speak_turn(
                            stream_turn(assembled_messages, assembled_system, registry),
                            collect,
                            machine,
                            transcript_store,
                            barge_in_source,
                            press_watcher_task,
                        ),
                        collect,
                        machine,
                        buffer,
                        barge_in_source,
                    )
                except AuthenticationError:
                    # #55 D6: name the env var so the user knows which
                    # key to check in .env (parity with Deepgram/
                    # ElevenLabs messages below).
                    print("\n[auth] ANTHROPIC_API_KEY isn't working. Check your .env and restart.")
                    return 2  # A1: fatal, do NOT pop (match text_loop)
                except tts.TTSAuthError as e:
                    print(f"\n[auth] {e}")
                    return 2  # A1: fatal
                except RateLimitError:
                    print("\n[rate] Hit the rate limit — give it a moment.")
                    _recover_to_listening_from_phase5(machine)
                    buffer.pop_last()
                    continue
                except (APIConnectionError, NetworkError):
                    # #55 D4: NetworkError covers mid-stream
                    # httpx2.TransportError drops the Anthropic SDK
                    # does NOT translate (verified empirically — see
                    # agent/claude.py). APIConnectionError still fires
                    # at connect-time.
                    print("\n[net] Lost connection mid-response — try again.")
                    _recover_to_listening_from_phase5(machine)
                    buffer.pop_last()
                    continue
                except audio.AudioPlaybackError as e:
                    # #55 D1: output device failed mid-stream. The
                    # sentences the _tee collected so far ARE the
                    # text the TTS seam tried to speak — print them
                    # as a text fallback so the user still sees
                    # Claude's reply even without audio.
                    print(f"\n[audio] {e}")
                    _recover_to_listening_from_phase5(machine)
                    full_reply = "".join(collect).strip()
                    if full_reply:
                        # R5-locked: the user saw this text, so KEEP
                        # the assistant turn on messages. Popping
                        # here would desync the conversation ("why
                        # doesn't she remember what she just told me?")
                        # on the user's next turn. Comment must stay —
                        # explains intent for future refactors.
                        print(f"friday > {full_reply}")
                        buffer.append(Turn(role="assistant", content=full_reply))
                    else:
                        # No sentence emitted before the device died;
                        # drop the pending user turn and let them retry.
                        buffer.pop_last()
                    continue
                except tts.TTSError as e:
                    # #55 D2: TTS stream died. Don't retry (circular +
                    # burns credits). Text-only apology instead.
                    print(f"\n[tts] {e}")
                    print("[friday] Sorry, I lost my voice. Try again.")
                    _recover_to_listening_from_phase5(machine)
                    buffer.pop_last()
                    continue
                except Exception as e:  # noqa: BLE001 — final safety net for voice loop
                    print(f"\n[err] {type(e).__name__}: {e}")
                    _recover_to_listening_from_phase5(machine)
                    buffer.pop_last()
                    continue
            except asyncio.CancelledError:
                # #55 D3 / #143: Ctrl+C during the turn: recording, the
                # memory write or the reply. SIGINT arrives as a cancel of
                # this task, raised at the next await.
                #
                # Stopping does not undo a memory write (Phase 4).
                # aiosqlite runs its calls on a thread, so a COMMIT that
                # is already queued still happens, and a classifier task
                # already started keeps running. A memory can therefore be
                # stored for a turn that is dropped here. That is
                # accepted, and not rolled back.
                if _shutting_down(pump_task):
                    _recover_to_listening_from_phase5(machine)
                    if user_turn_added:
                        buffer.pop_last()
                    raise  # the outer handler says goodbye
                # uncancel() > 0 means some OTHER source (TaskGroup /
                # wait_for / direct task.cancel) still wants us cancelled,
                # so don't swallow it. Zero means it was just the first
                # Ctrl+C: stop the turn, stay in the loop.
                task = asyncio.current_task()
                remaining = task.uncancel() if task is not None else 1
                if remaining > 0:
                    raise
                print("\n[stopped]")
                _recover_to_listening_from_phase5(machine)
                if user_turn_added:
                    buffer.pop_last()
                # #113 R3 F2: a force barge-in may already have set
                # ``_force_barge_in_this_turn`` before the stop arrived.
                # Clear it so the per-turn drain does not turn a key that
                # is still held into ``resume_capture``: after Ctrl+C the
                # next turn starts from Phase 1.
                _force_barge_in_this_turn = False
                continue
            finally:
                # Tear down the per-turn watcher so it doesn't eat the
                # next PRESSED off the pumped queue. On RELEASED-seen
                # the watcher has already returned; this cancel is a
                # no-op in that case. On any mid-turn exit (recoverable
                # or fatal) the watcher may still be blocked on
                # ``ptt_queue.get()`` — cancel + await. Because the
                # watcher consumes the queue (not the shared
                # ``ptt.events()`` generator directly), cancellation
                # here does NOT close the generator, so the next turn's
                # Phase 1 still sees live PTT events.
                #
                # A Ctrl+C that lands on this await is absorbed (#134).
                # Raising it from here would end the session, so take its
                # count back instead, after a checkpoint (see
                # ``_parent_cancel_landed``) in case it is still pending.
                _before = _cancel_child(watcher_task)
                with contextlib.suppress(asyncio.CancelledError, Exception):
                    await watcher_task
                if _parent_cancel_landed(_before):
                    with contextlib.suppress(asyncio.CancelledError):
                        await asyncio.sleep(0)
                    _uncancel(asyncio.current_task().cancelling() - _before)
                # #113 (post-review finding 1b): ``_speak_turn`` reaps
                # ``press_watcher_task``, but never runs when
                # ``build_messages`` raises, so the watcher would stay
                # blocked on ``ptt_queue.get()``. A no-op when it is
                # already done. Same inline-await and parent-cancel
                # pattern as every other reap (see ``_cancel_child``).
                _per_turn_parent_cancelled = False
                if press_watcher_task is not None and not press_watcher_task.done():
                    _before = _cancel_child(press_watcher_task)
                    with contextlib.suppress(Exception):
                        try:
                            await press_watcher_task
                        except asyncio.CancelledError:
                            pass
                    if _parent_cancel_landed(_before):
                        _per_turn_parent_cancelled = True
                # #108 C1: single per-turn drain. One site covers
                # every exit path — clean Phase 6, force barge-in,
                # flux barge-in, SIGINT-stopped, no_reply, every
                # recoverable error. Walks any events the pump
                # enqueued during Phase 5 (THINKING + SPEAKING) and
                # preserves the pump sentinel so Phase 1 still
                # detects PTT death and returns 2. ``held=True`` is
                # passed only on force barge-ins because the press
                # watcher consumed the triggering PRESSED, so the
                # walk starts mid-hold; every other path starts from
                # released. #108 C2: ``resume_capture`` promotes to
                # the next iteration only when the force path's walk
                # ends with the key still held AND the pump is still
                # alive — Flux-path barge-ins, all other endings, and
                # any force-barge-in whose drain saw the pump sentinel
                # never resume capture. (A pump-dead resume would
                # bypass Phase 1's sentinel check, start a doomed
                # capture, and defer the fatal ``return 2``.)
                held_after_drain, pump_dead_after_drain = _drain_ptt_queue(
                    ptt_queue,
                    held=_force_barge_in_this_turn,
                )
                resume_capture = (
                    _force_barge_in_this_turn and held_after_drain and not pump_dead_after_drain
                )
                # #113 (post-review finding 1b): re-raise the
                # preserved parent cancel AFTER all per-turn cleanup
                # (press-watcher reap, release-watcher reap, drain,
                # resume_capture) has completed. Propagates through
                # the outer teardown finally at L1646 so pump + PTT
                # iterator still close cleanly, then surfaces to the
                # caller like any other cancel.
                if _per_turn_parent_cancelled:
                    await asyncio.sleep(0)  # checkpoint, see _parent_cancel_landed
                    raise asyncio.CancelledError()
    except asyncio.CancelledError:
        # #143: a shutdown that landed mid-turn. Idle has its own
        # handler, which returns, so [goodbye] prints once either way.
        if not _shutting_down(pump_task):
            raise
        print(_GOODBYE)
        return 0
    finally:
        exit_limit.session_ends()
        # #101: best-effort classifier drain FIRST so background
        # memory writes get a chance to finish before we tear down
        # the PTT pipeline. See module docstring §Shutdown ordering.
        await _drain_classifier_tasks()
        # Tear down the pump before closing the iterator so pynput's
        # Listener stops cleanly on any exit path. Cancellation on the
        # pump is safe here because ``_ptt_pump`` is the only task
        # still consuming the shared ``ptt.events()`` generator at
        # this point. ``agent.ptt.events`` closes idempotently via
        # its own finally.
        pump_task.cancel()
        with contextlib.suppress(asyncio.CancelledError, Exception):
            await pump_task
        with contextlib.suppress(Exception):
            await ptt_iter.aclose()


async def run() -> int:
    """Entry point for ``python -m agent``. Parses argv and dispatches.

    Flags:
        --text   Run the text REPL instead of the voice pipeline.

    Exit codes:
        0 — clean exit (Ctrl+C at prompt / idle, EOF).
        1 — startup failure (missing API key).
        2 — unrecoverable auth / fatal provider error mid-session.
        130 — Ctrl+C was pressed during the cleanup, or at the text prompt.
    """
    # Force UTF-8 on stdout so the em dash in both banners and any
    # non-ASCII in Claude's replies render correctly on Windows
    # consoles (which otherwise default to the system ANSI code page).
    try:
        sys.stdout.reconfigure(encoding="utf-8")  # type: ignore[attr-defined]
    except Exception:  # noqa: BLE001 — best-effort; a stdout without
        pass  # reconfigure (rare) still works for ASCII.

    parser = argparse.ArgumentParser(
        prog="python -m agent",
        description="FRIDAY — voice-first conversation loop.",
    )
    parser.add_argument(
        "--text",
        action="store_true",
        help="Run the keyboard REPL instead of the voice pipeline.",
    )
    # #108 C3: --debug enables DEBUG for FRIDAY's own ``agent.*``
    # loggers only. Third-party noise (httpx / websockets / deepgram /
    # anthropic) stays at whatever the defaults produce so the
    # console remains useful. Without the flag, logging is left
    # unconfigured (current behavior; no console output from any
    # ``_log.debug``/``_log.warning`` call that doesn't go through
    # ``basicConfig``).
    parser.add_argument(
        "--debug",
        action="store_true",
        help="Enable DEBUG-level logging for FRIDAY's own loggers.",
    )
    # #80: add the ``memory`` subcommand surface onto the existing
    # parser. ``required=False`` so ``python -m agent`` alone still
    # dispatches to the voice loop (``args.subcommand is None``) and
    # ``python -m agent --text`` still dispatches to the text REPL —
    # the subparsers group is purely additive here. Git-style layered
    # argparse. See ``agent/memory_cli.py`` for the sub-subparsers.
    subparsers = parser.add_subparsers(dest="subcommand", required=False)
    build_memory_subparser(subparsers)
    build_notices_subparser(subparsers)
    args = parser.parse_args()

    # #108 C3: configure logging BEFORE load_dotenv so nothing we
    # import early inside ``load_dotenv`` is at the wrong level.
    # basicConfig is a no-op if the root logger already has handlers,
    # so a test harness that pre-configured logging keeps control.
    if getattr(args, "debug", False):
        logging.basicConfig(
            level=logging.WARNING,
            format="%(asctime)s %(name)s %(levelname)s %(message)s",
        )
        logging.getLogger("agent").setLevel(logging.DEBUG)

    load_dotenv()

    # #80: memory CLI dispatch sits BEFORE the voice/text key checks
    # because the CLI never calls Claude, never opens an audio stream,
    # and does not need the conversation buffer. ``run_memory_cli``
    # bootstraps ``memory.db`` idempotently so a brand-new install's
    # first ``memory list`` prints the empty-result message instead
    # of ``FileNotFoundError``.
    if args.subcommand == "memory":
        return await run_memory_cli(args)
    # #169: offline too, for the same reason.
    if args.subcommand == "notices":
        return await run_notices_cli(args)

    if args.text:
        if not os.environ.get("ANTHROPIC_API_KEY"):
            print(_MISSING_KEY)
            return 1
        text_mode = True
    else:
        missing = [key for key in _VOICE_REQUIRED_KEYS if not os.environ.get(key)]
        if missing:
            print(_voice_missing_keys_message(missing))
            return 1

        # #55 D5: startup probes before the voice banner. On device
        # unavailability, fall back to text mode instead of trying to
        # open a stream that will tight-loop into [stt chunk source
        # failed] on every turn. ANTHROPIC_API_KEY is already present
        # from the voice key check above.
        text_mode = False
        try:
            audio.probe_input_device()
            audio.probe_output_device()
        except audio.AudioDeviceUnavailable as e:
            print(f"[audio] {e}; falling back to text mode.")
            text_mode = True

    # Before the tools, because the one for notices needs an open store
    # (#169). None: the heartbeat stays off, and that tool is left out.
    job_store = await open_jobs()
    # ADR-0008 Decision 2: one registry per process, closed on every
    # exit path. A tool whose settings are missing is left out, and an
    # empty registry sends no ``tools`` field.
    registry = ToolRegistry(
        [*canvas_tools(), *stock_tools(), *commute_tools(), *notice_tools(job_store, Mute())]
    )
    buffer: ConversationBuffer | None = None
    heartbeat: asyncio.Task[None] | None = None
    delivery: TextDelivery | None = None
    try:
        session_path = default_session_path()
        # #101: load the buffer ONCE — the same instance flows into
        # whichever loop takes control, including the voice→text
        # fallback, so there is no double-load of session.json.
        buffer = _init_session_state()
        await _init_memory_db()
        await warm_encoder()
        if job_store is not None:
            # Voice mode doesn't deliver yet (#171), so it ignores the signal.
            delivery = TextDelivery(job_store)
            heartbeat = start_heartbeat(job_store, registry, delivery.signal)
        if heartbeat is not None:
            exit_limit.begin(
                functools.partial(save_before_cleanup, buffer, session_path),
                functools.partial(wait_for_writers, default_memory_db_path()),
            )
        if text_mode and heartbeat is not None:
            code = await text_loop(buffer, registry, delivery)
        else:
            code = await (text_loop if text_mode else voice_loop)(buffer, registry)
        exit_limit.session_ends(code)
    finally:
        with hold_sigint() as hold:
            exit_limit.cleanup_starts(hold)
            # #149: save first, a stuck tool can delay everything below.
            # None: startup failed before the load, so there is nothing
            # to save and an existing file must stay as it is.
            if buffer is not None and save_before_cleanup(buffer, session_path):
                exit_limit.session_saved()
            # Jobs use the tools, so the heartbeat stops first.
            cancel_absorbed = await stop_heartbeat(heartbeat)
            if cancel_absorbed:
                exit_limit.session_ends(EXIT_INTERRUPTED)
            await registry.aclose()
        exit_limit.run_ended()
    # A held or absorbed press still ends the process the way Ctrl+C does.
    return EXIT_INTERRUPTED if hold.pressed or cancel_absorbed else code
