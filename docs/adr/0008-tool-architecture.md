# ADR 0008 — Tool architecture

**Status:** Accepted
**Date:** 2026-12-01
**Supersedes / refines:** refines ADR-0002 (LLM seam); amends ADR-0005 (barge-in — adopts #113's THINKING-origin cancel-and-record); amends ADR-0007 (context budget — tool definitions are fixed cost; within-turn tool rounds exceed the pre-assembly budget by design); amends AGENT.md tier plan (adopts the 7-tier layout reflected in GitHub milestones #5–#11)

## Context

Tier 5 is the first tier that gives FRIDAY actual capabilities beyond conversation and memory. AGENT.md §Architecture direction commits to "direct tools on a single FRIDAY agent" — tools live in `agent/tools/`, FRIDAY routes to them herself, sub-agent architecture is a post-baseline concern. AGENT.md §First three capabilities names the first three: Canvas assignment lookup, stock research (read-only, harvesting the dormant `modules/stocks.py` and `modules/news.py`), and a commute departure tool (Mapbox cycling or driving-traffic).

The design question is not *whether* to add tools but *how* the pieces compose. The existing agent has four shapes that tools interact with:

1. **The LLM seam (ADR-0002).** `agent/claude.py` is the only file importing `anthropic`. Tool use is an Anthropic-specific control-flow pattern (`stop_reason="tool_use"`, `content` blocks of type `tool_use`, next-round `tool_result` blocks). Putting the tool loop outside the seam would duplicate Anthropic-shaped state in a sibling file and break the ADR-0002 rule.
2. **The voice state machine (ADR-0005).** A tool call can stretch THINKING from near-instant to several seconds. During a long THINKING the user may change their mind; Right Alt is the natural cancel gesture. #113 already captures that need and is in flight.
3. **The context budget (ADR-0007).** Tool schemas count as input tokens — ~1000 tokens for the three Tier 5 tools combined. Tool results count too, bounded only by whatever the upstream API returns. Both need explicit accounting against the 8000-token budget.
4. **The conversation buffer (ADR-0006).** Anthropic tool-use rounds produce structured `content` blocks; the buffer today stores flat strings. Tool rounds either need to migrate the buffer shape or stay local to one turn.

Tier 7 (confirmation gate) is deliberately out of scope here. All Tier 5 tools are read-only, but the shape of each tool should leave a hook for the gate so Tier 7 is a focused add, not a redesign.

AGENT.md and the project's GitHub milestones currently disagree on tier numbering. AGENT.md calls tools "Tier 2 tools" (its §First three capabilities heading) because the original plan placed tools immediately after the text baseline. The milestones have since been reorganized into a 7-tier layout — Tools slid to Tier 5, with the former Tier 5 (proactive behavior) and Tier 6 (confirmation gate) bumped to Tier 6 and Tier 7. Milestones #11 ("Tier 5 — Tools"), #8 ("Tier 6 — Proactive behavior") and #9 ("Tier 7 — Confirmation gate") reflect that layout. This ADR reconciles AGENT.md to match, so there is one tier-numbering source of truth.

## Decision

**1. The tool loop lives inside `agent/claude.py` as a new seam-level async generator. The seam dispatches tools itself — callers never hand results back.**

`agent/claude.py` gains `stream_turn(messages, system, registry)`, a new async generator that owns the entire tool loop. When Claude emits a `tool_use` block, the seam calls `registry.dispatch(name, input)` itself, stitches the `ToolResult` into the next `client.messages.create` call as a `tool_result` content block, and surfaces events to the caller as notifications only:

- `TextDelta(str)` — forwarded to TTS / stdout, unchanged from today.
- `ToolStarted(name)` — emitted right before the seam calls `registry.dispatch`. Notification only; the caller cannot refuse, redirect or substitute a result. Used by the loop for logging and for the state-machine transitions in Decision 7.
- `ToolFinished(name, is_error)` — emitted after `dispatch` returns. Notification only; the `ToolResult` itself stays inside the seam and goes straight into the next round as a `tool_result` block.
- `TurnEnd(stop_reason)` — terminal; the caller stops iterating. The `stop_reason` carries the API's actual value for the final round, forwarded unchanged on every round (including the forced-no-tools final round from Decision 3, which is not relabeled to `end_turn`). See Decision 3 for the WARNING-log + pass-through treatment of `max_tokens` and other non-`end_turn` reasons.

There is no `asend`, no two-way channel, no back-pressure from the caller into the loop. Callers consume events in order and act on `TextDelta` / `ToolStarted` / `ToolFinished` for their own reasons (speaking, state-machine edges, telemetry) without participating in control flow. This keeps the thin-seam contract from ADR-0002 intact: `agent/claude.py` stays the only module that knows the Anthropic tool-use wire shape (the `tool_use` stop reason, the `tool_result` message layout, the content-block schema) AND the only module that invokes `registry.dispatch`.

`stream_tokens` and `stream_sentences` are reimplemented as thin wrappers over `stream_turn` with `registry=None`. Their contracts and the call sites in `agent/loop.py` are unchanged until Decision 8's loop-wiring work swaps them for `stream_turn` directly.

**2. Tools live under `agent/tools/`. Each tool is one file. A `ToolRegistry` is assembled at `run()` startup and passed into the seam.**

Shape (sketch — final names land in the scaffolding issue, not this ADR):

- `ToolSpec` — a frozen dataclass with `name`, `description` (one sentence, passed verbatim to Claude's `tools=[...]` array), `input_schema` (JSON Schema matching Anthropic's `tool_use.input` shape), `timeout_s` (per-call wall clock), `read_only: bool` (`True` for every Tier 5 tool), and `requires_confirmation: bool = False` (reserved for Tier 7 — the field is declared here so the shape doesn't change later, but Tier 7 is where it becomes load-bearing).
- `Tool` — a Protocol with `spec: ToolSpec` and `async def run(inp: dict) -> ToolResult`.
- `ToolResult` — a frozen dataclass with `content: str` (passed as `tool_result.content`) and `is_error: bool = False` (passed as `tool_result.is_error`). The result cap from Decision 4 is enforced by the registry's dispatch wrapper, not by individual tools.
- `ToolRegistry` — construction takes a `list[Tool]`; exposes `spec_for_claude()` returning the schema list Anthropic expects, and `async dispatch(name, input) -> ToolResult` which applies the timeout, the result cap, and the error-to-`is_error`-shape translation.

`agent/tools/__init__.py` holds the registry and the typed exceptions. `agent/tools/<name>.py` holds one concrete tool each. `agent/tools/` must not import from `agent/claude.py` — the seam calls into the registry, never the other way, so a future refactor of the seam cannot pull tool implementations into Anthropic-specific shapes.

Tools' shared per-instance resources (an `httpx.AsyncClient`, a cached OAuth token) live on the `Tool` instance and are released via a registry-level `aclose()` called from `run()`'s outermost `finally`.

**3. Round cap: at most 3 tool executions per user turn. The call made after the 3rd `tool_result` uses `tool_choice={"type": "none"}`. Parallel tool use is disabled on every tool-bearing call.**

The seam counts tool executions. Every tool-bearing `messages.create` call sets `tool_choice={"type": "auto", "disable_parallel_tool_use": true}` so Claude emits at most one `tool_use` block per response. This makes the round-cap × result-cap arithmetic (3 × 2,000 = 6,000 tokens of `tool_result` content worst case) actually hold, and keeps `ToolStarted` / `ToolFinished` event ordering one-at-a-time so the state machine in Decision 7 only has to handle a single tool in flight at any moment.

After the third `tool_result` is received, the next call switches `tool_choice` to `{"type": "none"}` — Claude is forced to answer in prose with whatever it already has, and no `tool_use` block can appear in that response. The cap is enforced inside the seam; there is no user-facing "we hit the limit" error. Callers see a normal `TurnEnd` with whatever text Claude produced on the forced-no-tools round. `TurnEnd.stop_reason` is the API's actual value for that final round, forwarded unchanged — the seam does **not** relabel the forced-no-tools round to `end_turn`. If the final response stops with `max_tokens` (or any other non-`end_turn` reason), that is what `TurnEnd` carries, and the loop treats a `max_tokens` ending exactly as it treats a truncated non-tool reply today: the text already streamed to the user becomes the assistant turn — current `voice_loop` / `text_loop` do not inspect `stop_reason` and do no explicit recovery for truncation, and this ADR does not invent any. The seam logs a WARNING tagged with the round number for every non-`end_turn` stop reason, on every round (not only the forced final one). Any other unexpected `stop_reason` gets the same pass-through + WARNING treatment.

The cap, the result cap, and the parallel-off setting are all `TODO(#NN-tuning)` constants. 3 rounds is a hedge — the three Tier 5 tools each answer in one round, so even a composed answer ("what's due this week, and what's the market doing?") stays inside the cap. A fourth round would be a strong signal something has gone wrong (a tool returning ambiguous data, the model re-calling the same tool, a tool-choice feedback loop). Parallel tool use (flipping `disable_parallel_tool_use` to `false`, letting Claude emit multiple `tool_use` blocks in one response) is a later tuning option: it would roughly halve latency for compositional queries but needs its own per-call budget accounting, its own state-machine story (several `ToolStarted` events simultaneously in-flight), and its own telemetry before it's worth turning on. If `tool_choice={"type":"none"}` is served a response that still carries a `tool_use` block (shouldn't be possible per the Anthropic spec, but defensive), the seam raises a typed `ToolRoundInvariantError` — reserved only for genuinely impossible states, not for the ordinary round-cap case.

**4. Per-tool result cap: 2000 tokens with a `[truncated]` marker.**

Enforced by `ToolRegistry.dispatch` before returning `ToolResult` to the seam. Measured with the same tiktoken counter `agent/context.py` already uses (`_count_tokens`), so there is one encoder for the whole agent and one fallback shape. On overrun: truncate on a UTF-8-safe boundary and append `"\n\n[truncated]"`. The limit is a `TODO(#NN-tuning)` constant; 2000 is big enough for a full listing of this week's assignments or a page of headlines, small enough that three max-cap results on round 3 still leave room for the final response.

**5. The 8,000-token budget governs pre-request assembly only. Tool definitions count as fixed cost. Within a turn, tool rounds push a single request above the budget; a rough typical estimate for the final call is ~8,000 + ~6,500 input tokens, with only the `tool_result` side (3 × 2,000 = 6,000 tokens) actually bounded.**

ADR-0007's `_CONTEXT_BUDGET_TOKENS = 8000` does not move, but its scope is clarified. The budget governs **pre-request assembly** — the system prompt, memory section, buffer turns, and current user turn that `build_messages` produces — not the full `messages.create` payload once tool rounds grow the input within a single turn.

`build_messages` in `agent/context.py` learns to include the JSON-schema serialization of the active `ToolRegistry` in the fixed-cost accounting it already does for the base system prompt. The same tiktoken counter is used; the same 20% safety margin applies. Pruning memories and buffer turns stays bounded by the pre-assembly budget. The final verification count (the one that emits `budget_estimate_drift`) **also includes the active tool schemas**, so if schemas push assembly over budget the drift log fires on exactly the signal the remedy below was written for. ADR-0007 is amended in place with an Amendments entry pointing here.

Within a single user turn, tool rounds grow the request beyond the pre-assembly budget. A rough typical estimate of the final call:

- Pre-request payload at the pruning target: ~6,400 tokens (8,000 − 20% safety margin).
- Plus 3 × 2,000 = 6,000 tokens of `tool_result` content — this is the **only** line item with a hard bound, enforced by the 2,000-token per-tool result cap (Decision 4). Decision 3 keeps `disable_parallel_tool_use: true` so this arithmetic is truly ×3, not ×3-per-parallel-call.
- Plus a few hundred additional tokens across the three rounds for the assistant's `tool_use` blocks (model-generated JSON input, typically tens of tokens each) and any acknowledgement text from the `## Tool etiquette` prompt (short by design). **Neither is capped by this ADR**, so this ~500-token figure is a typical-case estimate, not an upper bound.
- Final call input: roughly 12,900 tokens as a typical estimate, up to ~14,500 if the pre-assembly payload runs closer to the full 8,000 target. These numbers are rough estimates, not bounds — the uncapped line items can run higher in principle.

That exceeds `_CONTEXT_BUDGET_TOKENS`, by design. 8,000 is FRIDAY's cost / latency *target* for the typical turn, not the model's context limit. The typical worst-case total sits far below the configured model's context window; the model is referenced via `agent/models.py` (today's choice has orders of magnitude of headroom), and ADR-0002 governs any future swap. Trading a ~60% larger request on tool-bearing turns for working tools is the right call.

The ~8,000 + ~6,500 estimate also assumes the assembled pre-request payload fits the target. ADR-0007 Decision 2 explicitly sends the current user turn in full even when the user turn alone exceeds the budget — the `user_turn_overflow` cause in `agent/context.py`'s pruning telemetry. In that scenario the pre-request payload is larger than 8,000 by the overflow, and the final-call total shifts up by the same amount. This is existing ADR-0007 behavior, unchanged by ADR-0008.

The buffer never sees `tool_use` or `tool_result` blocks (Decision 8), so cross-turn budget pressure from tools is zero. Tool-round growth stays scoped to the single turn that produced it.

Two separate cost levers answer two separate problems — don't mix them:

- **Pre-assembly drift.** If `event=budget_estimate_drift` starts firing because the tool schemas are tight against the 8,000 budget, the remedy is to tune the schemas themselves (they're the fixed-cost line item drift is measuring) or revisit the 20% safety margin. Shrinking the per-tool result cap cannot help — drift measures pre-request assembly only, and result content never counts against it.
- **Within-turn growth.** If the ~8,000 + ~6,500 within-turn estimate stops feeling acceptable in cost / latency terms, the remedy is to tighten the per-tool result cap (or the round cap). Schema tuning helps marginally here but the lever is the result cap.

In neither case is raising `_CONTEXT_BUDGET_TOKENS` the right move. Keeping the target where it is preserves the discipline ADR-0007 was written for.

**6. All tool rounds use `MODEL` from `agent/models.py`.**

No classifier model split. The main conversation, the tool-selection step, the post-tool response step all go through the same `messages.create` chain on the same model. Rationale:

- Tool selection is a judgment call. Degrading model quality for the step that decides *which* tool and *with what arguments* risks the bugs that are hardest to diagnose from logs.
- Splitting across two models means the tool-selection step sees different context than the response step. ADR-0007's assembly is tuned for one model; a split would need its own context strategy per step.
- Latency: each tool round pays the model's time-to-first-token (~0.5–1.5s) *and* the tool's own round trip (Canvas ~1s, Mapbox ~1–2s, yfinance ~0.5–2s depending on cache state). A faster but weaker tool-selection step would trim the model half; it would not touch the tool half, which is usually the larger of the two. The compound floor stays where it is.

The ADR deliberately references `agent/models.py` rather than naming the model string, so a future model swap is a one-line change in that file and does not require re-opening this ADR. ADR-0002's trigger conditions still govern any future routing decision.

**7. New legal edge SPEAKING → THINKING fires after that round's playback has fully drained. #113 keeps its original scope.**

The behavior from AGENT.md's `## Tool etiquette` section (mirrored in via Decision 13) means the assistant can speak a short acknowledgement, then stop speaking while the tool runs, then resume speaking on the next round's first chunk. That requires SPEAKING → THINKING, which is currently an illegal transition. `agent/turn_state.py`'s `_LEGAL_TRANSITIONS` table gains the edge.

Timing matters: the transition fires **after the acknowledgement's playback has fully drained** — i.e., after `audio.playback` finishes consuming the TTS stream for that round, not when the last text chunk is queued into TTS. Firing on queue time would stop the barge-in detector (a SPEAKING-only task per Decision 7 of ADR-0005) while Lily is still audible, opening a window where the user speaks over the acknowledgement and the barge-in path silently ignores them. Firing on drain time keeps the detector live for as long as the user can hear her.

The #87 invariant ("SPEAKING only on the first audible chunk") is preserved per round: the next round's text is wrapped in the existing `_mark_first_chunk` helper, so THINKING → SPEAKING fires again when that round's first non-empty audio chunk lands.

The SPEAKING → THINKING edge exists *only* because tool rounds introduced the in-turn stop-and-resume shape. It lands with the loop-wiring work (issue 5 in Implementation Notes), not under #113. #113 keeps its original scope unchanged: THINKING-origin PTT-press cancel-and-record (the hold-to-talk path from the #108 amendment to ADR-0005 — the key press cancels the current turn AND capture starts immediately, not after a second press), applying everywhere THINKING is live. This ADR depends on #113's cancel semantics but does not re-scope it.

Tool implementations must be `CancelledError`-safe end-to-end so the cancel path tears cleanly. Two rules, by tool kind:

- **Native-async tools** (Canvas and commute (Mapbox), which call REST APIs through `httpx.AsyncClient`): every outgoing HTTP call uses the async client and propagates `CancelledError` directly. **No `asyncio.wait_for` wrapping a sync call; no `shield()` over network I/O.** Per-tool `AsyncClient` instances live for the whole session and are closed only by `registry.aclose()` in `run()`'s outermost `finally`. Cancelling a tool cancels its in-flight request — httpx cleans up that one connection on its own; the client stays alive for the next call. `dispatch` does **not** close the client on cancel.
- **Sync-library tools** (narrow, explicit exception: stocks uses `yfinance`, which has no async surface and blocks inside `requests`): every sync call runs off the event loop via `asyncio.to_thread`, and the per-call timeout applies to the awaited result via `asyncio.wait_for(asyncio.to_thread(fn, …), timeout_s)` — same pattern as `warm_encoder` in `agent/context.py`. Honest limitation: a Python thread cannot be killed from outside, so a `CancelledError` or timeout only stops FRIDAY from *waiting* on the call — the HTTP request itself keeps running in the background. Each sync-library tool configures a short network timeout on the yfinance / `requests` session, but that timeout applies **per request**, not to the whole yfinance method: a single yfinance call can emit several sequential requests (cookie / crumb bootstrap, retry sleeps, internal lock waits — e.g. `get_earnings_dates` does a POST then an internal `_get_ticker_tz(timeout=30)`), so the orphaned thread can outlive FRIDAY's cancel by more than one request-timeout cycle. FRIDAY has stopped waiting, so the user is not blocked — but this ADR does not time-bound the background work. To stop orphans piling up across repeated cancels (open-mic noise triggering repeated barge-ins while a tool is churning), each sync-library tool serializes itself so that **at most one worker thread is in flight per tool instance at a time, and the serialization permit is held until that worker thread actually finishes — independent of whether the caller has been cancelled or has timed out.** Callers waiting to acquire the permit still respect their own `timeout_s` and get the ordinary timeout error if the serialization deadline is reached; they do not block another caller once their own wait expires. A plain `async with lock: await wait_for(to_thread(...))` does *not* satisfy this requirement — the `async with` releases on caller cancellation while the worker thread keeps running, so repeated cancels can still pile up concurrent workers. One acceptable mechanism: acquire the permit, run the `to_thread` call as its own task that releases the permit in a done-callback, and have the caller await that task via `wait_for(shield(task), remaining)` so the caller's cancel does not propagate into the task that owns the permit. This `shield` is the deliberate sync-library exception to the native-async rule above; it protects the permit bookkeeping, not cancellable network I/O, so it does not contradict the "no `shield()` over network I/O" discipline. Exact code lands in issue 7. Dispatch does not and cannot force an earlier teardown of a running orphaned thread.
- In either case: when a tool is cancelled mid-flight, the seam never sends its (nonexistent) `tool_result` — the whole turn is torn down. The mid-tool `CancelledError` test (see Implementation Notes, issue 2) applies to both paths: cancel returns promptly and leaks no `asyncio.Task`.

Flux-path (voice-detected) barge-in during THINKING is explicitly NOT added. No audio is playing during THINKING, so there is no self-echo pressure, and running the open-mic detector would just add Deepgram cost without matching any natural user intent. Barge-in via speech stays a SPEAKING-only phenomenon.

**8. Tool rounds are internal to one turn. The conversation buffer stores only `{user transcript, final assistant text}`.**

`ConversationBuffer` turns stay `{role, content: str}`. A single user turn can produce up to 3 tool rounds inside the seam, but only one `Turn(role="assistant", content=<joined text>)` lands on the buffer — the concatenation of every `TextDelta` emitted across all rounds of the turn. The buffer never sees `tool_use` or `tool_result` blocks.

Consequences, accepted:

- The model does not see prior turns' tool scaffolding across turn boundaries. If on turn N FRIDAY used Canvas to answer "what's due this week," on turn N+1 the model knows only the final speakable reply, not that a tool was called. In practice the final reply usually contains the facts the model would need. If this opacity bites, promote to a design where sanitized tool scaffolding is stored in the buffer (Open Questions).
- Role alternation (user, assistant, user, assistant...) holds by construction.
- The memory classifier sees only `transcript` + prior assistant text, exactly as today. No change to `classify_turn_for_memory`.
- `session.json` schema is unchanged. The memory CLI (`list | search | forget | export`) is unchanged.

**9. Error handling: every failure produces a `tool_result` with `is_error=true`. Missing API keys disable a tool at startup, never crash startup.**

Shape (taxonomy; the actual message strings are tuning knobs):

| Failure | Shape at the seam | Effect |
|---|---|---|
| Per-call timeout (exceeds `ToolSpec.timeout_s`) | `ToolResult(is_error=true, content="Timed out after Ns")` | Model paraphrases to user ("That took longer than I'd expect — want me to try?") |
| Transport failure (connection, DNS, read timeout mid-request) | `ToolResult(is_error=true, content="Couldn't reach <service>")` | Model paraphrases ("Can't reach Canvas right now.") |
| Upstream 4xx / 5xx with parseable body | `ToolResult(is_error=true, content="<service> returned <code>: <message>")` | Model paraphrases |
| Upstream 429 | `ToolResult(is_error=true, content="<service> rate-limited")` | Model paraphrases |
| Bad input (tool's `run()` raises `ToolInputError` on a missing or invalid field) | `ToolResult(is_error=true, content="Bad input: <field> <reason>")` | Model typically self-corrects on the next round |
| Unknown tool (model emits a `tool_use` for a name the registry doesn't carry — never registered, or disabled at startup for a missing key) | `ToolResult(is_error=true, content="Unknown tool: <name>")` | Model typically re-plans without the missing tool |
| Unexpected exception inside `run()` | `ToolResult(is_error=true, content="Tool crashed: <class>")`; full stack logged | Model paraphrases; log is the diagnostic |
| Missing API key at startup | Tool not registered | `[tools] <name> is disabled — missing <ENV_VAR>` printed once at startup; FRIDAY otherwise continues |

The posture mirrors #55's graceful-degradation discipline for the voice pipeline: a failure in a tool never crashes the agent, never fails startup, never surfaces as an untyped traceback. The model always sees a `tool_result` so role alternation holds; `is_error=true` is enough for Claude to shape a response.

**10. Secrets live in environment variables. `config.py` is never touched. Two separate lifecycle steps: registry-build-time key-presence check, then lazy client construction on first `run()`.**

Tools read keys from `os.environ` only. New required and optional env vars land in `.env.example` with acquisition URLs in comments (same pattern as the Tier-3 keys added in #54).

Two distinct steps, each doing one thing — stated explicitly so they don't read as contradictory:

- **At registry build time** — `ToolRegistry.__init__` inspects each tool's declared required env-var names and runs `not os.environ.get("<VAR>")` on each one, mirroring the existing startup checks at `agent/loop.py:1389` (`missing = [key for key in _VOICE_REQUIRED_KEYS if not os.environ.get(key)]`) and `agent/stt.py:724` (`if status is None and not os.environ.get("DEEPGRAM_API_KEY")`). That check treats both unset vars and empty-string vars as missing; it does not strip whitespace (so a value of `"   "` would count as present — same semantics as the two existing startup checks the ADR mirrors). A tool whose required vars fail the check is **not registered**, and `[tools] <name> is disabled — missing <ENV_VAR>` prints once at startup. The registry only exposes tools whose keys pass. The truthy check does read each value to test for emptiness, but no value is stored on the registry, logged, or passed anywhere at this step — no client is constructed.
- **On first `run()` call** — each tool reads its key value again (or from a closure captured at registration) and constructs its own `httpx.AsyncClient` (or equivalent). Same lazy pattern as `_get_client` in `agent/claude.py`, so importing a tool module has no side effects and the test suite stays runnable without any live key. The client instance lives for the whole session and is closed by `registry.aclose()` in `run()`'s outermost `finally` (per Decision 7).

Proposed env vars (final names land in each tool's PR):

- `CANVAS_API_TOKEN`, `CANVAS_BASE_URL` — Canvas access token + institution base URL. Base URL is explicit so the tool is not UCSC-specific at the code level.
- (stocks: no new keys — yfinance is keyless end to end; see Decision 12).
- `MAPBOX_TOKEN` — Mapbox Directions API token. Public (`pk.`) tokens only.
- `FRIDAY_COMMUTE_MODE` — optional, one of `"cycling"` or `"driving"` (whitespace-stripped and lowercased before validation; an empty value is treated as unset, matching Decision 10's "set and non-empty" rule). Unset means `cycling`. An invalid value prints a `[tools]` line and the tool is not registered (fail-closed, same spirit as Decision 10's key-presence rule).
- `FRIDAY_HOME_LOCATION`, `FRIDAY_WORK_LOCATION`, `FRIDAY_CAMPUS_LOCATION` — "lat,lon" pairs for the commute tool. Home and at least one other are required.
- `FRIDAY_CAMPUS_VAN`, `FRIDAY_EBIKE_SPEED_FACTOR` — optional; see the 2026-12-28 amendment. The tool is not Santa-Cruz-hardcoded; a future second user would just set different values.

**11. The system prompt follows the runtime registry. Tool claims appear only when the active `ToolRegistry` is non-empty at startup, and tool names are never hardcoded.**

Two sub-rules:

- The pre-Tier-5 sentence in `agent/system_prompt.py` ("Tier 1 context: this is a text-only terminal conversation. You do not have tools yet. ...") is factually wrong already (voice shipped, memory shipped) and will be more wrong once a tool lands. It gets rewritten in the Canvas PR — *not* in this ADR's PR. The rewritten prompt is **assembled at `run()` startup from the active `ToolRegistry`**: with a non-empty registry, the tool-etiquette block from AGENT.md's `## Tool etiquette` section is appended to the base prompt, verbatim; with an empty registry (e.g. a startup where `CANVAS_API_TOKEN` is unset and no other tool happens to be present), no tool claims appear and the prompt keeps a truthful "those capabilities aren't wired up yet" line. Both variants keep the "say it isn't wired up" guidance for actions FRIDAY doesn't have a tool for. This rule means the prompt is always truthful at any given runtime, not just at commit time — a user who disables the only registered tool by clearing its key sees the no-tools variant on the next launch without any code change.
- The rewritten prompt describes *behavior* ("acknowledge briefly before calling a tool", "say it isn't wired up yet for actions outside your tools"), never *inventory*. Claude learns which specific tools exist from the `tools=[...]` array the registry provides on every `messages.create` call. Hardcoding names like "Canvas" into the prompt couples the prose to one tool and drifts the moment a tool is added or removed.

The behavioral guidance appended when the registry is non-empty is sourced verbatim from AGENT.md's new `## Tool etiquette` section (Decision 13), extending the verbatim-mirroring discipline that already applies to the personality block.

**12. First-tool order: Canvas → Stocks → Commute.**

- **Canvas** is the simplest external surface (one provider, one personal-access token, no HUD-era code to harvest), the most daily-useful ("what's due this week?" is the single query most likely to actually get hit during real use), and the cheapest for Preetam to set up. Shipping Canvas first stress-tests the architecture (seam loop, registry, context accounting, #113 cancel path) rather than fighting a harvest rewrite in parallel.
- **Stock research** reuses the *shape* of `modules/stocks.py` + `modules/news.py` but is a fresh implementation under `agent/tools/`. News comes from `yfinance.Ticker.news` (keyless) — the pre-pivot `NEWSAPI_KEY` + `config.py` surface stays untouched. From `modules/news.py` only the title-normalization helpers (`_clean_for_speech`, the stopword set) are worth lifting; the NewsAPI HTTP code is not. **Sync-library wrap:** yfinance is synchronous — its HTTP session uses `requests` and blocks the caller — so **both** the quote fetch and the `Ticker.news` fetch run off the event loop via `asyncio.to_thread`, with the tool timeout applied to the awaited result through `asyncio.wait_for(asyncio.to_thread(fn, …), timeout_s)`. Same pattern as `warm_encoder` in `agent/context.py`. The tool configures a short network timeout (seconds, not minutes) on the yfinance / `requests` session, but that bounds each HTTP request, not the whole yfinance method — see Decision 7's sync-library discipline for the full treatment of orphan threads and the serialization lock that prevents them from piling up across repeated cancels. This ADR does not time-bound the background work when FRIDAY cancels.
- **Commute** (Mapbox Directions with two profiles — `mapbox/cycling` for a cycling route with no live traffic, `mapbox/driving-traffic` for a driving route with a traffic estimate — selected per-request from the optional `mode` enum, defaulting to `FRIDAY_COMMUTE_MODE`) is last because it carries the heaviest external-service setup (Mapbox signup, token management, three env-var-driven locations). It also benefits most from the architecture being proven first: the state-machine + cancel paths are rarely exercised on sub-second tools, and Mapbox calls can be slower on either profile. The tool result states which mode ran and whether the duration includes live traffic, so FRIDAY never implies traffic awareness on a cycling route.

**13. Reconcile AGENT.md to the 7-tier plan, and add a `## Tool etiquette` section.**

AGENT.md is amended in the same PR as this ADR:

- Tier numbering moves to the 7-tier layout already reflected in GitHub milestones #5 through #11 (Tools = Tier 5; Proactive = Tier 6; Confirmation gate = Tier 7). Milestone renames on GitHub are already done (2026-11-30); this edit brings AGENT.md itself into alignment with those milestones.
- A new `## Tool etiquette` section is added, between `## Personality` and `## First three capabilities`. It holds the "Let me check" guidance and whatever else belongs there about tool-use voice behavior. Verbatim-mirroring applies: `agent/system_prompt.py` quotes that section exactly, the way the personality block is already quoted.

## Consequences

**Positive:**

- The single-seam rule from ADR-0002 is preserved — `agent/claude.py` remains the only Anthropic importer, now extended to tool rounds.
- The thin-seam contract makes a future provider swap trivial on the LLM side (nothing in `agent/tools/` imports `agent/claude.py`); it also makes a future *framework* swap (LiteLLM, MCP) a seam-only concern, matching ADR-0002's trigger-condition discipline.
- Tier 7's confirmation gate hooks onto `ToolSpec.requires_confirmation` without reshaping anything.
- Memory, context assembly, and the memory CLI are unaffected. No migration of `session.json` or `memory.db` schema.
- Within-turn growth on the `tool_result` side is deterministically bounded (round cap × per-result cap = 6,000 tokens of `tool_result` content at most, with `disable_parallel_tool_use: true` keeping each round to one tool call). The assistant's `tool_use` blocks and the acknowledgement text each round add roughly a few hundred more tokens total — uncapped but typically small (~500 tokens as a typical-case estimate across three rounds, not a bound). A rough typical estimate of the final-call per-request size is ~8,000 + ~6,500 input tokens — above the pre-assembly budget by design. 8,000 is FRIDAY's cost / latency target; the typical total sits far below the configured model's context window. ADR-0007's pre-assembly budget stays stable; its scope is clarified in the amendment entry.
- Graceful degradation stays uniform with the rest of the agent: tool failures look like #55's audio/net/TTS failures from the loop's perspective.

**Negative:**

- The seam gains real complexity. `stream_turn` is a more involved coroutine than `stream_tokens` ever was; the reimplementation of `stream_tokens` and `stream_sentences` on top must preserve their contracts exactly so the existing voice-loop call sites are unchanged.
- The state machine grows a new legal edge (SPEAKING → THINKING). Test coverage must assert it and continue to reject the edges that remain illegal.
- The buffer design (Decision 8) means the model has no memory of its own tool calls across turns. For the three Tier 5 tools this is fine; future tools that build on prior tool state (e.g., "re-run the Canvas query I just did but filter to CSE classes") will need either a working-memory extension or buffer-level tool-scaffolding storage.
- Tool-cancel discipline is now part of every future tool implementer's checklist. The Protocol can't enforce it statically; a dedicated test exercising mid-tool `CancelledError` is the only practical guard. Mandatory in each tool's PR.
- New pinned runtime dependencies land in `agent/requirements.txt`:
    - `httpx` becomes a direct dep. Verified facts: `anthropic==1.1.0` depends on `httpx2`, not `httpx`; `httpx` is currently installed transitively via `deepgram-sdk` and `elevenlabs` (both list `httpx` in their `Requires` metadata). `agent/tools/` will import `httpx` directly for Canvas and Mapbox — the standard async HTTP client for Python, with the standard `httpx.MockTransport` surface for tests. FRIDAY's practice is to pin every direct dependency, so a future bump of `deepgram-sdk` or `elevenlabs` cannot silently move the `httpx` version `agent/tools/` depends on. `httpx2` is not pulled into the tools path — it is Anthropic's own fork and stays scoped to the LLM seam.
    - `yfinance` is new entirely (used only in the stocks tool; see Decision 12's sync-library wrap).
    - Mapbox is called via `httpx` with the Directions REST API — no Mapbox SDK pin needed.
- The `.env.example` surface grows by nine vars: `CANVAS_CALENDAR_FEED_URL`, `FRIDAY_STOCKS_ENABLED`, `MAPBOX_TOKEN`, `FRIDAY_HOME_LOCATION`, `FRIDAY_WORK_LOCATION`, `FRIDAY_CAMPUS_LOCATION`, `FRIDAY_CAMPUS_VAN`, `FRIDAY_COMMUTE_MODE`, `FRIDAY_EBIKE_SPEED_FACTOR`. README's Environment variables section needs a Tier-5 note in the Canvas / commute PRs.

**Neutral:**

- No change to the Anthropic SDK pin.
- No change to the ADR-0002 deferral of LiteLLM — tools don't by themselves create a provider-routing trigger.
- MCP (Model Context Protocol) remains deferred per ADR-0002 §Neutral. Tier 5 uses Anthropic's native `tools=[...]` surface; MCP is a composability path for *future* external-service integrations, not a Tier-5 prerequisite.
- Per-tool deps (future tools adding their own SDKs) are each tool's problem to add and pin.

## Alternatives Considered

### A. Tool loop outside the seam

Put the loop in `agent/loop.py` or a new `agent/tool_loop.py`, with `agent/claude.py` returning only one round's content, the caller calling `registry.dispatch` itself, and the result flowing back into the seam via `asend` or a second coroutine invocation.

Rejected. The loop would need to know the Anthropic `stop_reason="tool_use"` sentinel, the `content` block shape, and the `tool_result` message layout — all Anthropic-specific. That would smear SDK knowledge across two modules in violation of ADR-0002, and the day a provider swap or a LiteLLM evaluation actually happens, the surface to migrate doubles. Keeping dispatch inside the seam (Decision 1) also keeps the caller-facing event stream simple — `ToolStarted` / `ToolFinished` are notification-only, no two-way protocol.

### B. Adopt LiteLLM for provider portability as part of Tier 5

Reconsider ADR-0002's deferral while touching the seam anyway.

Rejected. ADR-0002's trigger conditions have not fired — there is no concrete FRIDAY task requiring a non-Anthropic model, no bulk workload where cost dominates, no multi-provider requirement. Tool use is itself a surface where LiteLLM's lowest-common-denominator shape bites hardest (every provider's tool-use flavor differs). The stronger path is to ship Tier 5 on the native surface and revisit LiteLLM only if a trigger actually materializes.

### C. Separate classifier model (Haiku) for the tool-selection step

Route the "which tool, with what args" decision through a smaller / cheaper model, keep the main conversational response on the primary model.

Rejected on reasoning quality. Tool-selection is a judgment call where weaker models produce harder-to-diagnose failures — argument shape errors, repeated tool calls on the same content, wrong-tool selection on ambiguous queries. The latency win is modest relative to the tools themselves, and splitting the step across models would require a separate context-assembly strategy per step.

### D. Store tool scaffolding in `ConversationBuffer`

Make `Turn.content` a union of `str | list[ContentBlock]` so a buffer can hold `tool_use` and `tool_result` blocks across turns.

Rejected for v1. Adds surface area (new `Turn` encoding, memory-CLI must learn the shape, `session.json` format bumps, memory classifier must skip the scaffolding), for a benefit that Tier-5's three tools do not need. Upgrade is possible as a focused follow-up if cross-turn tool opacity actually bites during use.

### E. Sub-agent architecture for Tier 5 (one specialist agent per tool domain)

Build the Finance / Canvas / Commute sub-agents AGENT.md describes as the post-baseline shape, and have FRIDAY-main delegate to them.

Rejected per AGENT.md §Architecture direction — sub-agents are architecturally identical to a single agent with narrower scope, and building the hand-off protocol against a moving target (before the main agent's tool interface is stable) means tearing it down later. Ship direct tools first, revisit sub-agents post-baseline as AGENT.md already commits to.

## Implementation Notes

- Tracking issue for this ADR: #118.
- Related work in flight: #113 (THINKING-origin PTT-press cancel-and-record). Decision 7 depends on #113; #113 is scoped broader than Tier 5 and is not re-scoped here.

**Issue breakdown (do NOT create these until this ADR merges; listed here for the record):**

1. **ADR-0008** (this issue, #118) — this ADR + AGENT.md tier amendment + AGENT.md `## Tool etiquette` section + `docs/adr/README.md` index refresh (0007 → Accepted; add 0008 Proposed) + ADR-0007 amendment entry. No code.
2. **`agent/tools/` scaffolding** — `Tool` protocol, `ToolSpec`, `ToolResult`, `ToolRegistry`, `dispatch()` timeout wrapper, per-result cap enforcement, registry-build-time env-var presence check with the missing-key-disables-tool path, typed exceptions (`ToolInputError`, `ToolRoundInvariantError`, and the dispatch-layer wrappers covering timeout / transport / unknown-tool / crash). Fake tool only; no live network. Tests cover the dispatch + error shapes end-to-end, including a missing-key test that asserts the tool is absent from the registry and a `ToolInputError` test that asserts the "Bad input" row.
3. **Seam: `stream_turn` + tool loop + round cap** — `agent/claude.py` surgery. New `TextDelta` / `ToolStarted` / `ToolFinished` / `TurnEnd` event union. Seam calls `registry.dispatch` directly (per Decision 1). Round counting + `tool_choice={"type":"auto","disable_parallel_tool_use":true}` on every tool-bearing call + final `tool_choice={"type":"none"}` after the 3rd result. `stream_tokens` and `stream_sentences` re-implemented as thin wrappers with `registry=None`; existing call sites unchanged.
4. **#113 (existing, out of scope here but tier-aligned)** — THINKING-origin PTT-press cancel-and-record (applies everywhere THINKING is live, not only during tool rounds). Mid-tool `CancelledError` cleanup discipline rides along since it uses the same cancel path. Independent of tool scaffolding.
5. **Loop wiring + SPEAKING → THINKING edge** — `text_loop` + `voice_loop` consume `stream_turn` directly instead of the wrappers from (3). `voice_loop` fires SPEAKING → THINKING **after each round's playback drains** (per Decision 7, so the barge-in detector stays live while Lily is still audible) and THINKING → SPEAKING again on the next round's first-chunk marker. `agent/turn_state.py` gains the new legal edge. `build_messages` counts the active `ToolRegistry`'s serialized schemas as fixed cost **and** includes them in the final verification count, so `budget_estimate_drift` fires when tool schemas push assembly over budget. ADR-0007 amendment lands here in behavior; the ADR text update already landed in (1).
6. **Canvas tool + `agent/system_prompt.py` rewrite** — first live tool, plus the prompt rewrite from Decision 11 (assembles the prompt from the active `ToolRegistry` at startup; verbatim-mirrors AGENT.md's `## Tool etiquette` section when the registry is non-empty, falls back to a truthful no-tools line when it's empty). New env vars added to `.env.example`. README gets the Tier-5 environment note. Dedicated tests: (a) empty-registry prompt contains no tool claims and keeps the no-tools fallback line; (b) one-tool-registry prompt contains the verbatim `## Tool etiquette` block and never names the tool explicitly.
7. **Stock research tool** — yfinance quote + yfinance Ticker news. Harvest only title normalization from `modules/news.py`. No new keys. Pin the `yfinance` version in `agent/requirements.txt`; the investigation step fixes the exact methods used (quote + news fetchers) and confirms whether their internal request chains — cookie / crumb bootstrap, retry sleeps, lock waits — are bounded by the request-level network timeout from Decision 7. Any step that isn't bounded is documented as a known orphan-thread window in the stocks tool's docstring. Implement the Decision 7 sync-library serialization so the permit is held until the worker finishes; test that repeated cancels never run two workers at once.
8. **Commute tool** — Mapbox Directions with two profiles (`mapbox/cycling` and `mapbox/driving-traffic`), selected by `FRIDAY_COMMUTE_MODE` (whitespace-stripped and lowercased before validation; empty treated as unset; unset means cycling; invalid values print a `[tools]` line and the tool is not registered). Tool input gains an optional `mode` enum that overrides the default for one request. Tool result states which mode ran and whether the duration includes live traffic. `MAPBOX_TOKEN`, three locations, the van schedule, the mode and the e-bike factor in `.env.example`. Per-mode departure-buffer tuning constants.
9. **Manual Windows E2E for Tier 5** — the counterpart of the 2026-11-13 run that caught the recall and barge-in gaps. Covers tool call during voice turn, THINKING-origin cancel (via #113), round-cap hit (all three forced to reach round 3 with `tool_choice=none`), missing-key disable path, each tool against its real API.

Issue 3 (seam) depends on issue 2 (registry types) — the seam constructs `ToolStarted` / `ToolFinished` events referencing registry types and calls `registry.dispatch` directly, so the two cannot land in parallel. Issue 4 (#113) can land anytime. Issue 5 depends on 2 + 3 + 4. Issue 6 (Canvas + `system_prompt.py` rewrite) depends on 5 and lands first among the tool PRs — the prompt rewrite that announces tools exist cannot ship until a tool is actually registered, which rules out shipping stocks or commute before Canvas. Issues 7 (stocks) and 8 (commute) depend on 6 and can land in parallel once Canvas is in. Issue 9 (E2E) depends on 6 + 7 + 8.

**Notes from the loop wiring (#122, 2026-12-25):**

- **Round boundary.** A tool starts only after the text before it has finished playing. `voice_loop` then closes that round's detector and mic and, without suspending, checks for a Ctrl+C that some cleanup swallowed and for a barge-in. Only then does SPEAKING → THINKING fire. A round with no text stays in THINKING.
- **Check before every resume.** Voice checks for a barge-in or a Ctrl+C immediately before every resume of `stream_turn`, not after particular event types. A resume can start a tool or a Claude request, and neither can be taken back. There is one resume point, and nothing can run between the check and the call.
- **Queue ownership.** One press watcher lives for the whole turn and is the only reader of the push-to-talk queue until the turn ends. It is reaped after the Claude stream has closed, so a press during the close still counts towards hold-to-talk. The boundary reads the watcher's signal, never the queue.
- **Cancel during tools.** The tool runs inside the next round's playback task, before any audio. The THINKING-origin cancel from #113 therefore covers it: a press or Ctrl+C cancels the tool, closes `stream_turn`, plays nothing further and drops the user turn, even if an acknowledgement was already spoken.
- **Tools that swallow a cancel.** `stream_turn` re-raises `CancelledError` when a cancel landed during `dispatch`, even if the tool turned it into a result or an ordinary error. Otherwise the next round would start for a turn nobody is waiting for. A dispatch timeout is not a cancel.
- **Joined text.** Rounds are stored as one assistant turn, with a single space between them when neither side has whitespace. The space is stored, not spoken.
- **No reply.** Voice prints `[no reply]` and drops the turn only when nothing was audible in the whole turn. A silent last round after a spoken one keeps the text.
- **Closing tools (#143).** `registry.aclose()` gives each tool 3 s, then cancels its close, logs a timeout and moves on to the next tool.

**Tuning constants (all `TODO(#NN-tuning)`):**

- `_TOOL_ROUND_CAP = 3` in the seam.
- `_TOOL_RESULT_CAP_TOKENS = 2000` in the registry's dispatch wrapper.
- Per-tool `timeout_s` on each `ToolSpec`.
- Canvas: lookback / lookahead window on the "upcoming" query.
- Mapbox: per-mode departure buffer minutes (cycling vs driving).

**Dependency pins (land with issue 2 or the first tool that needs them):**

- `httpx` becomes a direct pinned line in `agent/requirements.txt`. Verified: `anthropic==1.1.0` depends on `httpx2`, not `httpx`; `httpx` is already present transitively via `deepgram-sdk` and `elevenlabs`. The direct pin is a project-level commitment so a future bump of either of those SDKs does not silently move the version `agent/tools/` depends on. `httpx2` stays scoped to the LLM seam and is not used by any tool.
- `yfinance` is a new pinned line in `agent/requirements.txt`, added with issue 7.

## Amendments

**2026-12-20 — Commute mode (traffic → commute; cycling default) via #125:** the Tier 5 "traffic-aware departure" tool from §Context, Decision 10, Decision 12, Alternatives E, and Implementation Notes becomes a commute tool with two Mapbox Directions profiles — `mapbox/cycling` (no live traffic) and `mapbox/driving-traffic` (live traffic). A new optional `FRIDAY_COMMUTE_MODE` env var in `{cycling, driving}` picks the default; the value is whitespace-stripped and lowercased before validation, an empty value is treated as unset (matching Decision 10's "set and non-empty" rule), and unset means cycling. An invalid value logs a WARNING and the tool is not registered, matching Decision 10's fail-closed posture for missing keys. The tool input gains an optional `mode` enum that overrides the default for one request. The tool result states which mode ran and whether the duration includes live traffic, so FRIDAY never implies traffic awareness on a cycling route. The `.env.example` surface in §Consequences grows from five vars to six by adding `FRIDAY_COMMUTE_MODE`; the file in §Decision 12 is `agent/tools/commute.py` (nothing has shipped for #125). A per-mode departure-buffer tuning constant is added. The body above is edited where the old text would now be wrong.

Out of scope for this amendment: changing the commute default by voice (Tier 7 settings store), weather awareness on the route (future tool), and departure reminders (Tier 6 heartbeat).

**2026-12-26 — Canvas reads the calendar feed, not the REST API (#123):** UCSC has turned off personal access tokens, so the Canvas tool fetches the user's private iCalendar feed. `CANVAS_CALENDAR_FEED_URL` replaces `CANVAS_API_TOKEN` and `CANVAS_BASE_URL` wherever this ADR names them. The URL is itself a secret. The feed has no submission status, so every item is reported as unknown. A URL that isn't a Canvas feed link leaves the tool unregistered. `tzdata` becomes a pinned dependency, because Windows has no time zone database of its own. The REST API can replace the feed if UCSC grants a token.

**2026-12-27 — Stock tool switch and bounded workers (#124):** five points in Decisions 7, 10 and 12 are updated.

- **Switch.** yfinance needs no key, so there was nothing for Decision 10's check to look at. `FRIDAY_STOCKS_ENABLED` turns the tool on with `1`, `true`, `yes` or `on`, after whitespace is stripped and case is folded, so `YES` works too. Unset or empty means off, and any other value leaves the tool unregistered and says so. yfinance is imported only when the switch is on, on a background thread, because it takes seconds to load.
- **HTTP library.** yfinance now uses `curl_cffi`, not `requests`. `curl_cffi` is pinned because the tool imports it directly.
- **Background work is bounded.** Decision 7 assumed a cancelled worker's requests could not be limited in total. yfinance accepts a session, and a `curl_cffi` `Session` subclass sees every request, including cookies, retries and news pages. It limits each request to 4 s and all of them to 8 s, and refuses new ones once the caller has gone or under 50 ms remain. The import, yfinance's SQLite cache, parsing and a DNS lookup inside libcurl are still not bounded.
- **When the permit is released.** It is released when the task wrapping the worker thread ends. Caller cancels and timeouts can't reach that task, because the caller waits through `shield`, so the one-worker rule holds for them. A cancellation of every task on the loop does reach it while the thread may still be running. Two workers could then overlap only if the same tool were reused on a new loop, and FRIDAY never reuses the registry after shutdown.
- **Pinned internal.** The quote uses `yfinance.data.YfData`, which is not a public export, so `yfinance==1.9.0` is pinned and a test fails if an upgrade moves it.

**2026-12-28 — Commute destinations, van and e-bike (#125):** Decisions 10 and 12 and Implementation Note 8 are updated.

- **Places.** The tool covers home, work and campus, set by `FRIDAY_HOME_LOCATION`, `FRIDAY_WORK_LOCATION` and `FRIDAY_CAMPUS_LOCATION`. The token, home and at least one other place are required.
- **Campus van.** Campus means the van stop. Without an arrival time, the tool plans for the next departure in `FRIDAY_CAMPUS_VAN`, which holds days, time and a date range. Code decides whether the user is on time, must leave now or will miss it. The timetable is a setting, so every campus answer says it is not live.
- **Days.** Claude isn't told the date, so code turns "today", "tomorrow" or a weekday into one. A weekday that is today means today until that time has passed, then next week.
- **E-bike.** Mapbox has no e-bike profile, so cycling time is divided by `FRIDAY_EBIKE_SPEED_FACTOR` (default 1.0) and labelled as an estimate without traffic.
- **Driving.** `driving-traffic` accepts `depart_at` but not `arrive_by`, so driving to an arrival time uses two requests at most: travel time now, then a check of the departure that suggests. The checked departure is recommended if it is fast enough. If it is too slow, the leave-by time moves earlier and the result says its traffic was not checked.
- **No live-traffic claim.** Nothing in the reply shows that a driving time used live data: Mapbox falls back silently where it has none, and `duration_typical` describes typical conditions. Driving times are reported as traffic estimates with live coverage not confirmed. This replaces "whether the duration includes live traffic" in Decision 12, Implementation Note 8 and the 2026-12-20 entry.
- **Invalid settings.** Any invalid setting prints a `[tools]` line that never shows the value, and leaves the tool unregistered. That includes a van time from 01:00 to 02:59, which a clock change can skip or repeat. This replaces the WARNING in the 2026-12-20 entry.
- **Privacy.** The request path holds the user's coordinates, so everything after the Mapbox host is redacted from logs, not only the token.
- **Free-text places** are a separate change (#151). Mapbox's Geocoding API documentation limits its results to use with a Mapbox map, and it has no business names, so that change starts by checking the terms of the Search Box API.

**2026-12-29 — Campus means Santa Cruz (#153):** `FRIDAY_CAMPUS_VAN` may include the time the van reaches Santa Cruz, on the same day. On a van day, a campus arrival time at or after the van's departure means arrival in Santa Cruz, and code picks the van or says none arrives in time. Earlier times, and days without a van, mean the Silicon Valley stop. This replaces "Campus means the van stop" in the 2026-12-28 entry.

**2026-12-29 — Accepted after the Tier 5 Windows run ([#126](https://github.com/pdonepud/FRIDAY/issues/126)):** the run passed in text and voice mode, and the status moves from Proposed to Accepted.

- **Text mode.** All 12 checks passed, covering the three tools and requests outside them.
- **Voice.** Acknowledgement, quiet while the tool runs, then the answer, for all three tools. Barge-in, hold-to-talk, Ctrl+C and a Right Alt tap during a running tool all worked.
- **More than one tool.** One turn ran commute, then stocks, and answered both. A repeated identical question reused the earlier answer, and changed questions ran the tool again. That is acceptable.
- **Missing settings.** Each tool turned off on its own with a `[tools]` line that never showed the value.
- **Timing.** Release to acknowledgement took about 3.4 s and release to answer about 10 s. `tool started` to `tool finished` took 4.5–5.4 s, and about 10 s in one commute run. That span includes any acknowledgement audio still playing, because voice logs `tool started` before that audio ends.
- **Not covered.** The 3-round tool cap, the prompt with zero tools, and Canvas with real assignments (the feed was empty).
- **Follow-ups.** Long speech before a tool delays the lookup ([#156](https://github.com/pdonepud/FRIDAY/issues/156)). One option there, starting the tool while the acknowledgement plays, would change Decision 7. Small polish items are in [#157](https://github.com/pdonepud/FRIDAY/issues/157).

**2026-12-30 — Commute to a place by name (#151):** this is the free-text change that the 2026-12-28 entry left for later.

- **Provider.** Geoapify finds the place and Mapbox still gives the travel time. Mapbox's Product Terms §2.7.5 allow business results only "in conjunction with a Mapbox Map", and FRIDAY has none. The quotes and the alternatives are on #151.
- **Input.** `destination` also takes free text of up to 100 characters. `home`, `work` and `campus` always win and are never searched. `near` picks which of the three to search around, and home is the default. A phrase such as "near work" inside the text is refused.
- **Code decides the match.** A result needs `rank.confidence` of at least 0.95 and the right name, or the right house number and street. Only the result's whole city, its state and its ZIP may follow, in that order. A city after a comma is checked even if the result's name contains it. `match_type` is not used, because an invented house number came back as a full match at 0.5. Every place with the right name counts as a match, whatever its confidence, so a doubtful branch leads to a question. If a match is within 50 miles, farther ones are ignored. City, state and other area results, and any outside the US, are dropped.
- **Otherwise Claude asks.** Several matches, or a place it isn't sure of, give up to five candidates and no leave-by time. A real address in a different city from the one named is also only offered, because datasets disagree about city lines. An address that can't be confirmed gives an error and no candidates, also when it follows a name.
- **Choosing.** The last candidates can be used for ten minutes, or until the next search. They stay in memory and are never written to disk. Repeating one exactly selects it. This is needed because a correct place can score 0 every time. Code can't tell whether the user was really asked. Only the tool description covers that.
- **Setting.** `GEOAPIFY_API_KEY` is optional. A key that is missing or has the wrong format turns off only the lookup at startup, so the tool's description and input depend on it. A key with the right format that Geoapify rejects leaves the lookup on, and each search fails with an error.
- **Deadline.** The lookup gets at most 4 s of the 9 s that it shares with the routes.
- **Attribution.** Geoapify and OpenStreetMap both require credit, and speech can't carry a link. A startup line and the README have the links, and each result names both.

**2026-12-30 — Geoapify replaces Mapbox for routing (#161):** all commute travel times now come from Geoapify's Routing API. This updates Decisions 7, 10 and 12, Implementation Note 8, the tuning constants and the Consequences, wherever they name Mapbox.

- **Why.** This is a reading of the terms, not legal advice. Mapbox's Product Terms §2.10.1 say a customer "shall not export, download, cache or store results from any request to a Navigation API", and replies kept in `session.json` can contain a travel time. §1.4 requires its logo where users can easily see it, which a spoken answer can't do. Whether §1.5 allows a language model to explain the results is unclear. Geoapify's Routing API page says "you can store and redistribute your results"; its formal terms don't mention storage. The clauses and the rejected options are on [#161](https://github.com/pdonepud/FRIDAY/issues/161).
- **Profiles.** Cycling uses `bicycle`. Driving uses `drive` with `traffic=free_flow`, which assumes clear roads. The other traffic model, `approximated`, gave 2.3 to 3.5 times the clear-road time on seven public routes, whatever the time of day, so it isn't used.
- **No current traffic.** Every driving result says that it doesn't include current traffic, and gives arrival times "if the roads are clear". This replaces "No live-traffic claim" in the 2026-12-28 entry.
- **Driving buffer.** It is 10 minutes or half the drive, whichever is longer. It is untested and should be tuned against real drives. The cycling buffer and the boarding time don't change.
- **One request.** Geoapify takes no departure time, so the second driving request is gone, along with the status for traffic getting worse later. This replaces "Driving" in the 2026-12-28 entry.
- **E-bike.** `FRIDAY_EBIKE_SPEED_FACTOR` works as before, now on Geoapify's time. It should be retuned against real rides.
- **Settings.** `GEOAPIFY_API_KEY` is required and `MAPBOX_TOKEN` is gone. A missing or malformed key turns off the whole tool with a `[tools]` line, so place lookup is on whenever the tool is. This replaces "Setting" in the #151 entry.
- **Wrong locations.** Geoapify doesn't report how far it moved a place to reach a road, so that is measured to the ends of the route's shape. The 500 m limit doesn't change.
- **Ferries.** A route that uses a ferry says that its timetable wasn't checked.
- **Errors.** "No road nearby" and "no route" are both status 400, and only an undocumented message tells them apart. If its wording changes, the result is the general upstream error. The message itself is never shown or logged.
- **Attribution.** The `[places]` startup line prints whenever the tool is on, and every trip result credits Geoapify and OpenStreetMap.
- **Unchanged.** The van rules (#153), place matching (#151), the deadlines, and redacting everything after the host. The key and coordinates are now in the query, not the path.

**2026-12-30 — The first tool that writes (#169):** the `notices` tool lists, dismisses and restores FRIDAY's own notices, and mutes spoken ones (ADR-0011 Decisions 4 and 5). Muting has no effect until FRIDAY delivers notices (#170, #171).

- **Changed assumption.** "All tools being read-only" no longer holds as a protection in the open question on cross-tool steering. Hostile text in a notice, or in another tool's result, could prompt Claude to dismiss a notice the user wanted to keep.
- **What limits it.** The tool description tells Claude to dismiss, restore, mute or unmute only when the user asked for it in their own words in the current turn, never because of text inside a notice or another tool's result, and to tell the user which notices it dismissed. A test pins that wording. Claude must name the IDs, since there is no "dismiss all". Titles are quoted and marked as data. Code can't check that the user really asked, so this reduces the risk and doesn't remove it.
- **Why no confirmation.** Dismissing deletes nothing, and a dismissed notice can be restored until it is cleaned up after 30 days. A dismissed notice about a source that failed is kept for as long as that source hasn't recovered. `requires_confirmation` stays `False`.
- **Jobs can't use it.** It has `read_only=False`, so the shared check refuses it for a scheduled job.
- **Tier 7.** The permissions proposed in that open question should cover this tool first.

## Open Questions (Not Blocking)

- **Cross-turn tool opacity.** Decision 8 says the model never sees prior-turn tool scaffolding. If this bites during real use (model repeatedly re-fetches the same information, or asks the user something it just looked up), promote to a design where sanitized scaffolding is stored in the buffer. File a focused follow-up ADR at that point rather than lifting it inline.
- **Input validation strictness.** v1 does no registry-level schema validation — no `jsonschema` dependency. Each tool's `run()` checks its own required fields and raises `ToolInputError` on anything wrong, which `dispatch` maps to the "Bad input" row of the error table. If every tool ends up repeating the same validation boilerplate, lift a shared `jsonschema` dep + registry-level validator in a focused follow-up.
- **Cross-tool steering by untrusted tool output.** A tool result shares its turn with every other registered tool. Text in it that someone else wrote, such as a stock headline, could prompt Claude to call a tool the user didn't ask for, for example an unrequested Canvas read. `dispatch` checks only that the tool is registered. Today this is mitigated by quoting that text, the line saying it is data and not instructions, and all tools being read-only. Tool arguments are chosen by the model too, so a value from the conversation, from memory or from another tool's output could be sent to Yahoo as a symbol. That is limited to one ASCII symbol of at most 15 characters per call. Since #151, the commute tool can also send Geoapify up to 100 characters of free text per call, which is enough for a sentence. The limit and the tool description reduce this risk but don't remove it. Tier 7's permissions should cover both: which tool is called, for example only when the user's request names its domain, and what is sent out in its arguments.
- **MCP migration.** ADR-0002 §Neutral reserves MCP for external service integrations. When the MCP ecosystem has a pattern for self-hosted tools and the three Tier-5 tools are shipped, revisit whether `agent/tools/` should become MCP-backed. Not a Tier-5 concern.
- **Pre-tool-text prompt tuning.** The "Let me check" guidance will land as behavior in AGENT.md's `## Tool etiquette` and then verbatim in `system_prompt.py`. The guidance is likely to drift once we hear how Lily actually sounds pausing for a tool call — expect a follow-up edit to both files in the first week after Canvas ships. Verbatim-mirroring discipline ensures the edit stays a one-PR change.
- **Should tool-side latency tracking land in Tier 5 or wait for proactive behavior (Tier 6)?** Tier 6 will care about per-call cost, latency distributions, success rates; a thin metrics observer modeled on `_TurnMetrics` (in `agent/loop.py`) could plug into `ToolRegistry.dispatch` cheaply. v1 leaves this as a log-line-only path; the structured metrics observer is a Tier-6-adjacent follow-up.

## References

- AGENT.md §Architecture direction — "direct tools on a single FRIDAY agent" and the deferred sub-agent architecture.
- AGENT.md §First three capabilities — Canvas / stock research / commute ordering and read-only posture.
- AGENT.md §Confirmation gate — the shape Tier 7 will plug into `ToolSpec.requires_confirmation`.
- `agent/claude.py` — the LLM seam this ADR extends.
- `agent/context.py` — token counter + fixed-cost accounting this ADR extends (ADR-0007 amendment).
- `agent/turn_state.py` — the legal-transition table that gains SPEAKING → THINKING.
- `modules/stocks.py`, `modules/news.py` — harvest material for the stock-research tool (title normalization only from news).
- ADR-0002 — Model routing strategy (LLM seam preserved; LiteLLM still deferred).
- ADR-0005 — Barge-in via Flux StartOfTurn (amended via #113's THINKING-origin cancel).
- ADR-0006 — Memory architecture (unaffected).
- ADR-0007 — Context assembly and token budget (amended: tool-schema fixed cost; pre-assembly budget scope; drift remedy clarified; oversized-user-turn behavior carried through).
- Anthropic tool use reference: <https://docs.anthropic.com/en/docs/build-with-claude/tool-use>
- Anthropic `tool_choice` reference: <https://docs.anthropic.com/en/docs/build-with-claude/tool-use/implement-tool-use#forcing-tool-use>
- Mapbox Directions API (cycling and driving-traffic profiles): <https://docs.mapbox.com/api/navigation/directions/>
- Geoapify Routing API (replaced Mapbox, see the 2026-12-30 amendment for #161): <https://apidocs.geoapify.com/docs/routing/>
- `yfinance` package: <https://pypi.org/project/yfinance/>
- Issues #113 (THINKING-origin cancel), #118 (this ADR).
