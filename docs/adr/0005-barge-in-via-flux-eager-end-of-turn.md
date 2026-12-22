# ADR 0005 — Barge-in via Flux StartOfTurn (with speculative EagerEndOfTurn / TurnResumed)

**Status:** Accepted
**Date:** 2026-10-05
**Amended:** 2026-11-30 (#108 — PTT-press barge-in with hold-to-talk, stale-PTT drain); 2026-12-22 (#113 — THINKING-origin PTT-press cancel-and-record)
**Supersedes / refines:** refines ADR-0003 (voice pipeline)

## Context

Tier 3 shipped a push-to-talk (PTT) voice loop: hold Right Alt, speak, release, hear Lily reply. STT finalization is forced on PTT release via Deepgram Flux's `ForceEndTurn` event. This design is correct for first-cut voice I/O but has a known UX ceiling — the user cannot interrupt FRIDAY mid-reply. The TTS stream plays to completion. Natural conversation requires barge-in.

ADR-0003 pre-committed us to the Flux `EagerEndOfTurn` / `TurnResumed` pattern as the barge-in path. This ADR locks the design.

Flux emits two events relevant here:

- `EagerEndOfTurn` — a speculative turn finalization fired while audio may still be arriving. Historically interpreted as "the user probably just stopped talking."
- `TurnResumed` — fired when the user keeps speaking after an eager event, invalidating the speculative finalization.

The question is not whether to migrate, but how the migration composes with the Tier 3 PTT gate, the ElevenLabs streaming TTS, the `AudioPlaybackError` + watchdog work from #55, and the mid-stream LLM cancellation work also from #55.

## Decision

**1. PTT frames turns that originate from IDLE; during SPEAKING, the mic stays open.**

*Prerequisite: Flux session configuration.* This decision depends on Flux emitting both `EagerEndOfTurn` (speculative) and natural `EndOfTurn` events at a cadence that matches real conversation. Two thresholds govern this; both landed in #70 (PR #84) at the values `agent/stt.py:101-106` currently holds:

- `EOT_THRESHOLD = 0.7` — lowered from ADR-0003's Tier 3 value of `1.0` toward Flux's natural default so confidence-based `EndOfTurn` fires on conversational-length pauses inside the `PTT_RELEASE_GRACE_MS` window.
- `EAGER_EOT_THRESHOLD = 0.5` — set below `EOT_THRESHOLD` to enable `EagerEndOfTurn` events and the `TurnResumed` retraction path.

Flux also requires `eager_eot_threshold <= eot_threshold`; a higher eager value is a configuration error at session open. The ordering invariant is enforced by an import-time check in `agent/stt.py:138-141` so a future edit that violates it fails loudly in development rather than silently regressing. (The check is an `assert`, which `python -O` would strip; FRIDAY is not run under `-O`.)

PTT is the explicit "I am starting a new turn" signal when FRIDAY is not already talking: PRESS opens the window, RELEASE closes it, and STT runs continuously inside that window. In this flow, `EagerEndOfTurn` finalizes the turn speculatively and a subsequent `TurnResumed` retracts the finalization and keeps the turn open.

On RELEASE, FRIDAY stops forwarding new audio to Flux but keeps the receive path open for a bounded grace period (`PTT_RELEASE_GRACE_MS`, default 500 ms, tunable). The grace lets Flux's natural turn-finalization events (`EagerEndOfTurn` → `EndOfTurn`, or an already-in-flight `TurnResumed` → `EndOfTurn`) complete without being cut short. If `EndOfTurn` arrives within the grace, the turn finalizes normally and no `ForceEndTurn` is sent. If the grace expires without `EndOfTurn`, FRIDAY sends `ForceEndTurn` as a bounded liveness fallback to prevent the receive path and `transcribe()`'s `done_future` from hanging indefinitely. Total receive wait from RELEASE is bounded by `PTT_RELEASE_GRACE_MS` plus Flux's `ForceEndTurn` ack time in the normal case, and by the client-side watchdog at `agent/stt.py:407-414` (`RECEIVE_TIMEOUT_S = 35` seconds, armed when `force_end_sent` fires at `agent/stt.py:343` — immediately after the local send completes, not after Flux acknowledges) if Flux sends no terminal event at all.

This differs from the current Tier 3 `ForceEndTurn`-on-release behavior, which fires immediately regardless of in-flight events. The new flow gives Flux a chance to close naturally — preserving the accuracy of speculative finalization and respecting `TurnResumed` retractions — while retaining `ForceEndTurn` strictly as a bounded liveness guarantee.

During SPEAKING, the mic stays open without PTT. Barge-in is not a new PTT press — it is the user speaking over Lily. PTT is NOT required to interrupt playback. The signal that triggers barge-in is covered in Decision 2.

*Flux's per-turn transcript model.* Flux emits one `EndOfTurn` per detected turn and resets its transcript buffer afterwards. During active PTT hold, a mid-utterance silence can be long enough for Flux to speculatively finalize with a native (model-triggered) `EndOfTurn`. Without special handling, each such event would be a fresh transcript boundary, and speech captured before the ignored boundary would not appear in the terminal `EndOfTurn`'s transcript. FRIDAY accumulates transcripts from ignored model-triggered EndOfTurns during active PTT and joins them (space-separated) with the terminal EndOfTurn's transcript when the turn finalizes (see `agent/stt.py` `_receive`: accumulator at line 422, append point at lines 448-449, join point at lines 466-476).

*`trigger="model"` vs `trigger="manual"` discrimination.* Flux's `EndOfTurn.trigger` field (per Deepgram's Flux reference) takes three values: `model` for native detection fired on confidence threshold, `manual` for the server's response to our `ForceEndTurn`, and `timeout` for `eot_timeout_ms` elapsing. FRIDAY's dispatch (`agent/stt.py:435-485`): `manual` is always terminal. `model` is terminal only when `ptt_release.is_set()` — i.e., we are inside the release-grace window; a `model` EOT received while PTT is still held is ignored (its transcript accumulated per the previous paragraph, log at DEBUG) and `_receive` keeps listening. `timeout` is terminal via `STTTimeout` (`_fail` branch; no log; `transcribe()` raises). Unknown triggers are terminal with a warning log and return the transcript. Design rationale: with `EOT_THRESHOLD=0.7` Flux will naturally emit `model` EndOfTurns on conversational pauses; during active PTT, the user's hold is the authoritative "still talking" signal, so FRIDAY defers to it; after release, the next natural `model` EOT is accepted and `ForceEndTurn` is skipped as described in the main Decision 1 narrative.

*`FORCE_END_TURN_NO_ACTIVE_TURN` and the accumulator.* One edge case: the user holds PTT, speaks, pauses long enough for a natural `model` EOT to fire (ignored, with its transcript accumulated per the per-turn-transcript model paragraph), stays silent through PTT release and the release-grace window, FRIDAY sends `ForceEndTurn`, and Flux responds with `Warning{code=FORCE_END_TURN_NO_ACTIVE_TURN}` because no active turn remained for the force-end to terminate. The Warning handler (`agent/stt.py:511-534`) returns the joined accumulated transcripts in this case rather than empty string, so speech captured before the natural EOT is not lost. A truly silent PTT (empty accumulator) still returns `""`.

**2. During SPEAKING, `StartOfTurn` is the barge-in trigger — confirmed before cancellation.**

This aligns with ADR-0003, which reserves `StartOfTurn` for the barge-in interrupt and `EagerEndOfTurn` for speculative LLM execution. The sequence is strictly:

1. Flux emits `StartOfTurn` while the state machine is in SPEAKING.
2. FRIDAY opens a short confirmation window (initial value: 150 ms, tunable via `BARGEIN_CONFIRM_MS`). Playback continues uninterrupted during this window.
3. If sustained speech is observed within the window, FRIDAY cancels TTS playback and transitions out of SPEAKING. The cancel path is the destructive cancel from Decision 3 — the ElevenLabs stream drains, PortAudio closes via the nested try/finally pattern from #55, and SPEAKING ends.
4. If no sustained speech is observed, the `StartOfTurn` is treated as a false trigger (throat clear, Lily's own voice bleeding through, brief room noise). No state transition occurs. No cancellation runs. Playback has already been playing throughout, so nothing resumes — nothing was paused.

This ordering means the user experiences a short lag (up to `BARGEIN_CONFIRM_MS` ms) between starting to speak and Lily stopping. This is accepted for v1 (see Negative Consequences). The alternative — pausing playback immediately on `StartOfTurn` and resuming on rejection — would require a non-destructive "paused" state in the playback pump that does not exist in the Tier 3 contract and is explicitly deferred to a follow-up ADR.

`EagerEndOfTurn` and `TurnResumed` continue to serve their Decision 1 role (speculative finalization and retraction during PTT-framed turns). They are not barge-in triggers.

*PTT-press as a second barge-in trigger (#108 amendment).* A Right Alt `PRESSED` observed during SPEAKING is also a barge-in trigger. It bypasses the 150 ms confirmation window entirely — an explicit key press is unambiguous user intent, while the window exists to filter Flux `StartOfTurn` false positives (throat clears, Lily's own voice bleeding into an open mic). The `SPEAKING → BARGE_IN` transition fires with trigger `"force"` and a `BargeInEvent(source="force", confidence=None)` payload. See Decision 6 for the hold-to-talk behavior layered on top of this trigger.

**3. Playback cancellation is cooperative, not forced.**

`BargeInEvent` is the signal `voice_loop` observes. During SPEAKING, `voice_loop` races `machine.barge_in_event.wait()` against `playback_task` via `asyncio.wait(FIRST_COMPLETED)` (`agent/loop.py:475-484`). When the waiter wins, `voice_loop` cancels `playback_task` directly (`agent/loop.py:504-505`). Cancellation unwinds through `audio.playback`'s task-group cleanup — the inner `_feed` task is cancelled and awaited, pending queued chunks are discarded (the pump exits without draining them), and the PortAudio stream closes through the nested `try`/`finally` pattern established in #55 (`agent/audio.py:422-453`). `voice_loop`, as the sole state owner per Decisions 4 and 5, fires the SPEAKING → BARGE_IN transition with its `BargeInEvent` payload before the cancel (`agent/loop.py:491-499`) and the BARGE_IN → LISTENING transition after the `finally` block drains the sibling tasks (`agent/loop.py:546`). The `AudioPlaybackError`/watchdog plumbing from #55 covers the hard-failure path; barge-in is the soft-cancel path.

**4. A single state machine owns voice-turn transitions.**

The current `voice_loop()` carries control flow in-line. Barge-in adds enough edges that a formal state machine is necessary:

Only the state owner mutates the state. Everything else observes.

**5. Mid-stream LLM cancellation on barge-in — v1 drops the current turn; preservation is deferred.**

Barge-in during SPEAKING cancels the in-flight LLM stream. v1 handles this as "option a": the pending user turn is dropped and the user re-speaks after being interrupted. Preserving the pending turn (option b) requires ADR-level consideration for Anthropic role-alternation semantics, capture of the barge-in-triggering utterance in `detect_barge_in`, and a stitching strategy for the partial assistant response collected before cancel; see Open Questions and the follow-up issue.

The pattern:

1. The LLM stream (`stream_sentences()`) and its downstream TTS feed are constructed inline in `voice_loop` as a lazy iterator chain: `sentence_iter = stream_sentences(messages, SYSTEM_PROMPT)` → `synth_iter = tts.synthesize(_tee(sentence_iter, collect))` → `playback_task = asyncio.create_task(audio.playback(synth_iter))`. Only `playback_task` is a dedicated subtask; the LLM stream and TTS feed are iterated lazily inside it. `audio.playback` further wraps `synth_iter` in a dedicated `_feed` task (`agent/audio.py:372-377`). Cancelling `playback_task` cancels `_feed`, which raises `CancelledError` at its `queue.put` backpressure point — inside the `async for` body, not inside the upstream iterator's `__anext__()`. Upstream iterators (`tts.synthesize`, `_tee`, `stream_sentences`) are not explicitly closed on this path; their `httpx` and SDK resources are released when CPython's refcount-based GC finalizes them, which happens promptly in practice but is not a composition guarantee. The hard-failure path from #55 (feed task raising a real exception) propagates differently and is unchanged by barge-in.
2. When `BARGE_IN` fires, only `playback_task` is cancelled via `playback_task.cancel()`, which tears down the whole LLM→TTS→playback chain by composition. The `voice_loop` task continues running — it awaits the subtask's cleanup and drives the transition to LISTENING.
3. The subtask's `CancelledError` is caught at the LLM seam and surfaced as a clean turn abort. The `httpx` cancel semantics exercised in #55 cover the actual stream close.
4. `voice_loop` distinguishes barge-in abort from error abort by the originating state (BARGE_IN), not by `task.uncancel()` return values. On barge-in abort, v1 drops both the pending user message (`messages.pop()` at `agent/loop.py:564`, with the inline comment explicitly naming the "option a" trade-off and the Anthropic role-alternation constraint behind it) and the barge-in-triggering utterance (`detect_barge_in` sets `machine.barge_in_event` and returns; it does not capture or forward the triggering utterance). Preservation (option b) is deferred — see Open Questions.
5. Error-caused cancellation (LLM-side network drop or provider failure during `stream_sentences`) continues to follow the #55 pattern unchanged. Per `agent/loop.py`'s existing error branch (`except (APIConnectionError, NetworkError):`): FRIDAY prints `[net] Lost connection mid-response — try again.` to the console, removes the pending user message, and returns to LISTENING. No voice apology is played on LLM-side errors. The `[friday] Sorry, I lost my voice. Try again.` line that fires on TTS-side errors in #55 is itself a plain stdout print, not a TTS synthesis, and is scoped to the `except tts.TTSError` branch only — it is not the LLM-error path. Whether LLM-side errors should also get a voice apology is a separate design question deferred to a follow-up (see Open Questions).

Barge-in — in the "interrupt playback" sense — applies to the SPEAKING state only in v1, matching Decision 4's state machine (`SPEAKING ↔ BARGE_IN → LISTENING`). Amended by #113 (2026-12-22): a PTT PRESSED during THINKING is also a cancel, but the user intent is distinct ("stop thinking about this and let me talk" rather than "stop speaking"). It uses the same BARGE_IN state — same destructive cancel, same `BargeInEvent(source="force")` payload, same hold-to-talk resume path — through a new `THINKING → BARGE_IN` legal edge; see Decision 6 for the full flow.

Dropped-turn / memory parity note (unchanged by #113): on any barge-in path the Phase-4 user Turn has already been appended to the buffer and `_try_process_turn_for_memory` has already fired — the explicit-cue synchronous write may have landed and a classifier fire-and-forget task may be in flight for a turn that `buffer.pop_last()` then discards. This is the pre-#113 SPEAKING-origin behaviour; the THINKING-origin cancel inherits it unchanged. Tracked at #91 (pending-turn preservation ADR) alongside the "preserve option b" work itself.

**6. PTT-press barge-in is hold-to-talk — a held press rolls straight into the next capture.**

Amended from #108 after manual E2E on 2026-11-13 surfaced that Flux-only barge-in was unreliable on laptop speakers (~15 s before confirmation) because Lily's own output bleeds into the open mic.

The sequence:

1. During SPEAKING, a Phase-5 press watcher (sibling to `playback_task`, `detect_task`, and `barge_in_waiter`) consumes the `ptt_queue`. The first `PRESSED` writes `"force"` into a one-slot source container and sets `machine.barge_in_event` — the same event the Flux-path detector sets, so the existing race in `voice_loop` resolves identically. Only `voice_loop`'s payload construction switches on the source slot.
2. On the force path, the triggering `PRESSED` is now gone from the queue. If the user keeps holding the key through the end of `voice_loop`'s per-turn cleanup, the single per-turn drain (see Implementation Notes) reports `held=True` and the loop sets a `resume_capture` flag.
3. The next iteration reads `resume_capture`, skips the Phase-1 `PRESSED` wait, and spawns `_watch_release` + `Phase 2 capture` directly. The watcher waits for the eventual `RELEASED`; the transcript is whatever the user says during that hold. A quick tap (press immediately followed by release) leaves the drain at `held=False`, `resume_capture` stays `False`, and the next turn comes back to Phase 1 as before.
4. Only `"force"` barge-ins may resume capture. Flux-path barge-ins, SIGINT-stopped turns, every recoverable error path, and the clean Phase-6 end all set `resume_capture = False` by construction — a non-force turn can never carry a held-key handoff.

Preserving the interrupted turn in conversation history (option b of Decision 5) remains deferred — the user's half-spoken reply still vanishes, the barge-in-triggering utterance is still dropped. #91 tracks that work; Decision 6 does not substitute for it. Hold-to-talk is purely the "don't make the user tap twice to say the thing they wanted to say" ergonomic layer.

Capture starts on the next iteration's `audio.capture()` call — a fresh `RawInputStream` opens after the SPEAKING mic closes, so the first ~100 ms the user utters inside the hold may be clipped. Acceptable in exchange for keeping the barge-in mic and the capture mic as distinct Flux sessions (one set up for StartOfTurn detection, the other for a normal PTT transcribe); see Negative Consequences.

*What happens when the press lands during THINKING (amended 2026-12-22 by #113).* A `PRESSED` the user emits during the pre-audio THINKING pause now fires a **THINKING-origin force barge-in** before SPEAKING is ever entered — no audio is played, the in-flight LLM stream and TTS pre-roll tear down synchronously, and the hold-to-talk resume path from Decision 6 runs identically to the SPEAKING-origin case. Concretely:

- `voice_loop` spawns one press watcher at THINKING entry (not SPEAKING entry) and keeps it alive through SPEAKING. On the first `PRESSED` it writes `"force"` into the one-slot source container and sets `machine.barge_in_event` with no `await` between the `is_set()` check and the `set()` call — "first trigger wins" stays intact.
- `voice_loop` clears `machine.barge_in_event` at the start of each turn so a stale set from the previous turn's `BARGE_IN → LISTENING` cannot pre-fire. `turn_state.py`'s SPEAKING-entry clear stays in place as an idempotent no-op.
- The pre-roll `asyncio.wait` adds a `barge_in_waiter_pre` sibling alongside `first_chunk_waiter` and `playback_task`. If the waiter wins, `voice_loop` fires `THINKING → BARGE_IN` (new legal edge) with a `BargeInEvent(source="force")` payload; the destructive cancel from Decision 3 tears down `playback_task`, the inner finally drives `aclose()` on `synth_iter` then `sentence_iter` via the stream_turn caller contract, and the user turn is popped (Decision 5 v1 drop).
- The boundary case is real, not defensive: the press watcher's `barge_in_event.set()` can run after `first_chunk_waiter` becomes done but before `asyncio.wait` resumes `voice_loop`, because `asyncio.wait`'s own internal awaits are scheduling points the press watcher can land on. When that happens `pre_done` is `{first_chunk_waiter}` with `barge_in_event` already set; the SPEAKING-entry clear in `turn_state.py:211` would then wipe it and the press would be silently lost. `voice_loop` guards this with a synchronous `machine.barge_in_event.is_set()` check immediately before `machine.transition(TurnState.SPEAKING, …)`, with no `await` between the check and the transition (or the THINKING-origin cancel branch that fires on `is_set() == True`). The `barge_in_waiter_pre` cancel + await happens **after** the transition, by design, so the check cannot be skipped by introducing an await above it.
- Hold-to-talk uses the same `_force_barge_in_this_turn` + `_drain_ptt_queue` + `resume_capture` path as the SPEAKING-origin force barge-in from #108. The next iteration skips Phase 1 if the key is still held when the drain finishes and the pump is still alive.
- Capture still starts at the next iteration's `audio.capture()` call — the ~100 ms first-syllable clip disclaimer from ¶3 above applies identically.

Forward compatibility: when #122 introduces the `SPEAKING → THINKING` edge for tool rounds, the press watcher's "one per turn, dies on first PRESSED" shape and the `voice_loop`-level `barge_in_event.clear()` at turn start continue to work unchanged — each pre-roll (initial or post-tool) races its own `barge_in_waiter_pre` against `first_chunk_waiter` and `playback_task`.

## Consequences

**Positive:**

- Natural conversation becomes possible: the user can cut in without waiting out a long reply.
- The state machine makes future voice features (filler audio, "one moment" during tool calls, confirmation prompts in Tier 7) tractable instead of ad-hoc.
- Reuses the error plumbing from #55 rather than inventing parallel machinery.

**Negative:**

- STT is now double-duplex with TTS. On devices without headphones or hardware echo cancellation, Lily's own voice may trigger `StartOfTurn` and cause spurious barge-in. The 150 ms confirmation window from Decision 2 is the first-line mitigation; the README must additionally recommend headphones. Deeper mitigation (output-aware STT gating or software AEC) is explicitly deferred.
- Up to 150 ms of perceived lag between the user starting to speak and Lily stopping. This is a direct consequence of the confirm-before-cancel ordering in Decision 2. Reducing the confirmation window reduces the lag but increases the false-positive rate; the right tradeoff is unknown until we use it. If tuning the window reveals that the lag is unacceptable at any defensible false-positive rate, a follow-up ADR will introduce a non-destructive "paused" playback state so cancellation can be delayed until confirmation without the user hearing continued speech. This is deliberately not v1.
- Decision 1's RELEASE-grace flow depends on Flux session configuration (`eot_threshold`, `eager_eot_threshold`). The current `EOT_THRESHOLD = 0.7` + `EAGER_EOT_THRESHOLD = 0.5` satisfies the invariants, and the import-time check at `agent/stt.py:138-141` prevents the ordering invariant from silently regressing. Documenting the misconfiguration modes for reference:
    - If `eager_eot_threshold` were unset, `EagerEndOfTurn` events would not arrive. Speculative finalization and the `TurnResumed` retraction path would stop functioning; ordinary `EndOfTurn` would still fire and could land inside the grace, so the receive wait would not be unbounded, but the turn-accuracy benefits of eager mode would be lost.
    - If `eot_threshold` were set to `1.0` (ADR-0003's Tier 3 posture), Flux would suppress confidence-based `EndOfTurn` detection entirely — the confidence threshold would never be reached. Flux's separate `eot_timeout_ms` safety net (currently `30,000 ms`, `agent/stt.py:111 EOT_TIMEOUT_MS = 30000`) would fire `EndOfTurn` after that timeout regardless of confidence, but 30 seconds is well outside any plausible `PTT_RELEASE_GRACE_MS`. Under this configuration, `ForceEndTurn` would be the only path capable of completing within the grace window — the `eot_timeout_ms` fallback would still eventually fire `EndOfTurn`, but the receive wait would be bounded by the client-side watchdog (`RECEIVE_TIMEOUT_S = 35` seconds) rather than by the 500 ms grace.
    - If `eager_eot_threshold > eot_threshold`, the import-time check at `agent/stt.py:138-141` fires and FRIDAY refuses to start — a hard dev-time error, not a silent degradation.
- The voice-turn state machine is new surface area; test coverage must be strict (legal transitions + rejected illegal transitions).
- Partial ElevenLabs generations still bill when playback is cancelled. Cost is bounded by typical reply length and user interruption rate; acceptable.
- Barge-in confirmation window (`BARGEIN_CONFIRM_MS = 150` ms, `agent/stt.py:126`) is a knob. Too short → false interruptions on breath pauses. Too long → feels unresponsive. Tuning expected after real-world use.
- Voice-based (Flux-path) barge-in can take several seconds to confirm on laptop speakers because Lily's output echoes back into the open mic as one continuous Flux "turn" — her playback keeps StartOfTurn from firing on the user's voice until her energy drops or she pauses. Right Alt is the reliable interrupt path on speakers; headphones make voice-barge work as intended. The #108 amendment keeps voice-barge on without a flag and documents the limit here and in the README.
- Hold-to-talk may clip the first ~100 ms of the user's utterance inside the hold. The force barge-in tears down the SPEAKING-era mic (barge_in_mic.aclose()) before the next iteration opens a fresh `RawInputStream` via `audio.capture()`, and PortAudio's open latency is non-zero on Windows. Mitigated in practice by Right Alt being a deliberate gesture — users naturally hold for a beat before speaking.

**Neutral:**

- No new third-party dependencies.
- No change to the Tier 3 LLM seam contract (`agent/claude.py` interface).

## Alternatives Considered

### A. Status quo (PTT-only, no barge-in)

Simplest. Rejected — explicit project goal is natural conversation and companion-level responsiveness. Blocks Tier 4 experience even if memory lands.

### B. Full always-on STT (no PTT gate)

Removes PTT entirely. Uses VAD (voice activity detection) to open and close turns. Rejected for now:

- Introduces hot-mic privacy posture; room noise and bystander speech become inputs.
- Requires solid VAD, which Deepgram Flux handles but still needs tuning and false-positive management.
- Loses the explicit intent signal that PTT provides — Lily can tell "user is addressing me" from "user is talking to someone else in the room."

PTT-with-barge-in is a strict improvement over status quo without taking on these costs. A future ADR may revisit always-on once the companion model justifies it.

### C. Double-tap PTT to interrupt

Keeps the Tier 3 design but adds a second gesture. Rejected — feels unnatural, defeats the point (natural conversation shouldn't require learning a gesture), and does nothing for the user who starts speaking without pressing anything.

### D. PTT required for every utterance, including barge-in

Would make PTT the gate for every turn, requiring the user to press PTT a second time to interrupt during playback. Rejected — users interrupt by speaking, not by pressing. Matching user expectation beats preserving a uniform PTT model. The hot-mic concern raised by Decision 1's SPEAKING-state mic-open window is real and is tracked in Negative Consequences (echo-cancellation false triggers on Lily's own voice); the 150 ms confirmation window from Decision 2 and the headphone recommendation together mitigate it. Playback does NOT mask ambient speech from Flux's input, since the mic stays open throughout SPEAKING.

## Implementation Notes

- Tier 4a issues #70, #71, #72 own the implementation of this ADR.
    - #70 (STT-side event migration: natural `EndOfTurn`, eager mode, PTT-release grace) landed as PR #84.
    - #72 (voice turn state machine + mic-stays-open during SPEAKING) landed as PR #86. The planned ordering had #72 landing last to absorb #70's and #71's changes; #71 was reordered after #72 because #72's `BargeInEvent` and SPEAKING ↔ BARGE_IN state machine are prerequisites for the destructive-cancel plumbing #71 adds.
    - #71 (TTS playback cancel on barge-in — the Decision 3 destructive cancel) is open; blocked on #87 (SPEAKING-transition-after-first-chunk, filed as a #86 follow-up).
- Barge-in confirmation window: `BARGEIN_CONFIRM_MS = 150` ms (`agent/stt.py:126`). Carries a `TODO(#72-tuning)` comment because the right value is unknown until real-world use.
- PTT release grace: `PTT_RELEASE_GRACE_MS = 500` ms (`agent/stt.py:116`). Governs the bounded wait for Flux to emit `EndOfTurn` naturally after RELEASE before `ForceEndTurn` fires as the liveness fallback (Decision 1). Carries a `TODO(#70-tuning)` comment.
- Flux session configuration: `EOT_THRESHOLD = 0.7` and `EAGER_EOT_THRESHOLD = 0.5` (`agent/stt.py:101-106`), both passed to the Flux session open at `agent/stt.py:653-654`. Values are `TODO(#70-tuning)` — expected to be revisited after real-world use.
- Flux constraint `EAGER_EOT_THRESHOLD <= EOT_THRESHOLD` must hold; a higher eager value is a session-open configuration error. Enforced by the import-time `assert` at `agent/stt.py:138-141` (dev-time guard; stripped under `python -O`, which FRIDAY does not use). Reference Deepgram's Flux eager-mode guidance for the ranges that behave sensibly together.
- Flux's EOT safety net (`eot_timeout_ms`, currently `30,000 ms` per `agent/stt.py:111 EOT_TIMEOUT_MS = 30000`) is distinct from `eot_threshold`. `eot_threshold` governs confidence-based detection; `eot_timeout_ms` is a hard fallback that fires `EndOfTurn` after a fixed silence duration regardless of confidence. #70 should consider whether to lower `eot_timeout_ms` alongside `eot_threshold` so the safety net is useful inside RELEASE grace in pathological cases (e.g., prolonged background noise preventing confidence from clearing the threshold).
- The subtask-cancellation path described in Decision 5 shipped with #72 (PR #86): `playback_task = asyncio.create_task(audio.playback(synth_iter))` is scoped to the SPEAKING state at `agent/loop.py:471-474`; `voice_loop` holds the task handle and is the only caller of `playback_task.cancel()` (`agent/loop.py:504-505`); the LLM stream and TTS feed are iterated lazily inside the subtask, with `audio.playback`'s inner `_feed` task (`agent/audio.py:372-377`) sitting between the subtask and `synth_iter`. Promoting upstream iterator cleanup from "promptly via GC" to an explicit `aclose()` chain is a candidate follow-up if real-world use shows leaked connections.
- README section on headphone recommendation added as part of #72 or a follow-up docs issue.
- #108 amendment — per-turn PTT-queue drain. `voice_loop` runs a synchronous `_drain_ptt_queue(ptt_queue, held)` helper in the per-turn `finally`, after `watcher_task` is torn down. It walks the queue via `get_nowait`, tracking PRESSED/RELEASED state, and preserves the pump sentinel: a dequeued `None` is `put_nowait` back and the walk stops, so the next Phase 1 still sees it and `voice_loop` still returns 2 on PTT death. The call is the single point that clears stale events enqueued while Phase 5 held no `ptt_queue` consumer other than `_watch_release` (which returns on the first RELEASED). It covers clean, force barge-in, flux barge-in, SIGINT-stopped, no-reply, and every recoverable error path uniformly — no per-branch drain calls.
- #108 + #113 amendment — Phase-5 press watcher. `_watch_press_mid_turn` (renamed from `_watch_press_during_speaking` by #113) is spawned at THINKING entry (not SPEAKING entry) and lives through SPEAKING. Pre-#113, spawning at SPEAKING entry meant a THINKING-era PRESSED had to sit in the queue until Lily started speaking, so capture of what the user said during the thinking pause was lost. Under #113 the watcher is alive during the pre-audio window; a PRESSED there fires `THINKING → BARGE_IN` via the pre-roll `barge_in_waiter_pre` sibling in `voice_loop`'s `asyncio.wait`, no audio is played, and hold-to-talk resume runs the same way as the SPEAKING-origin force barge-in. The zero-audio guarantee on any THINKING-origin cancel comes from a per-turn `playback_gate` (`asyncio.Event`) that `_mark_first_chunk` awaits before yielding the first non-empty chunk to `audio.playback`; `voice_loop` opens the gate only on the SPEAKING-decision branch (synchronously, no `await` between the pre-roll `is_set()` check and the gate set), so on every cancel path the chunk is blocked and `playback_task` is cancelled before PortAudio ever buffers PCM. The ~100 ms first-syllable clip disclaimer from Decision 6 ¶3 still applies — capture starts at the next iteration's `audio.capture()` call either way. On a `PRESSED` the watcher writes `"force"` into the source container and sets `machine.barge_in_event` **only if the event is not already set** — the first trigger wins, so a press that reaches the queue after `detect_barge_in` has already set the event neither relabels the Flux barge-in nor resumes capture. The check-then-write has no `await` between it and `set()`, so it is atomic under asyncio. On the pump sentinel, the watcher leaves the sentinel queued. On a stray `RELEASED`, it drops and keeps waiting. The watcher is included in `phase5_tasks` once SPEAKING is entered so the existing drain cancels + awaits it uniformly; on the THINKING-origin cancel path (SPEAKING never entered) the inner finally cancels + awaits it directly via a dedicated `not in phase5_tasks` branch. `voice_loop` also clears `machine.barge_in_event` at the start of each turn (before the LISTENING → THINKING transition) so a stale set from the prior turn's `BARGE_IN → LISTENING` cannot pre-fire the pre-roll race; the SPEAKING-entry clear in `turn_state.py` stays as an idempotent no-op.
- #108 amendment — `--debug` flag on `python -m agent`. Enables DEBUG for FRIDAY's own `agent.*` loggers only (via `logging.basicConfig` + an explicit `agent` logger set), surfacing the grace-expired DEBUG, the barge-in detector's three timing records (Flux connect, first StartOfTurn, confirmed), and the hold-to-talk resume breadcrumb. Without it, logging stays unconfigured — current behavior and quiet-console UX are preserved.

## Open Questions (Not Blocking)

- Should FRIDAY speak a short acknowledgment when barge-in fires ("oh, sorry") or just stop? Current decision: just stop. Revisit after use.
- If the 150 ms (or tuned-lower) confirm-before-cancel lag is perceptibly bad during #70 implementation, follow up with an ADR introducing a pause-and-resume playback state so the destructive cancel can be delayed until barge-in is confirmed. Track as a tuning issue separate from #70/#71.
- PTT-during-THINKING cancellation (**resolved by #113**, 2026-12-22): if the user presses PTT while FRIDAY is in THINKING, they want to cancel the pending turn and say something else. v1 scoped barge-in to SPEAKING only; #113 adds the `THINKING → BARGE_IN` legal edge and spawns the press watcher at THINKING entry so the cancel fires before SPEAKING is ever entered. See Decision 6 §"What happens when the press lands during THINKING" above for the shipped flow. The option (b) path in the original bullet is what landed; option (a) was rejected on the grounds that the user-visible outcome matches the SPEAKING-origin case (cancel, pop, hold-to-talk resume) and inventing a parallel state would have duplicated infrastructure for no gain.
- Should LLM-side network errors get a voice apology similar to the TTS-side apology from #55 ("Sorry, I lost my voice")? Current ADR follows the existing agent/loop.py behavior (console message, no TTS). If voice feedback for all failure classes is a UX goal, add it in a focused follow-up; the plumbing (apology-TTS path) already exists on the TTS side and can be extended to the LLM-error branch.
- **Preserve pending turn + barge-in-triggering utterance after barge-in (option b)?** Decision 5 v1 drops both. Preservation requires: (a) `detect_barge_in` capturing and returning the triggering utterance (currently just sets an event); (b) a role-alternation-safe way to append the partial `collect` as an assistant message when Claude got at least one sentence out before cancel, interacting with ADR-0007's context-rot semantics. Non-trivial; needs its own ADR consideration. Tracked as #91. (Decision 6's hold-to-talk is NOT option b — it only avoids a second key press; the interrupted assistant reply and the user turn that preceded it are still dropped from conversation history.)

## References

- Deepgram Flux docs — EagerEndOfTurn and TurnResumed events: <https://developers.deepgram.com/docs/flux>
- PR #55 — Graceful error handling for voice pipeline (introduces `AudioPlaybackError`, playback dual-watchdog, nested-finally stream teardown, and `httpx` mid-stream cancellation path that this ADR builds on).
- ADR-0003 — Voice architecture (the pre-commitment this ADR cashes in).
- ADR-0003 §Tier-4 migration path for STT — defines the Flux event vocabulary (StartOfTurn / EagerEndOfTurn / TurnResumed / EndOfTurn) and reserves StartOfTurn for the barge-in interrupt.
