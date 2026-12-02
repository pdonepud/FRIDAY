# ADR 0007 — Context assembly and token budget

**Status:** Accepted
**Date:** 2026-10-05
**Amended:** 2026-12-01 (ADR-0008 — tool definitions count as fixed cost alongside the base system prompt; overall 8,000-token budget unchanged)

## Context

ADR-0006 introduces a short-term conversation buffer and a long-term SQLite memory store. The LLM request for every turn is now assembled from four sources instead of two:

1. System prompt (persona, instructions, static)
2. Retrieved long-term memories (variable count, variable size)
3. Short-term buffer turns (variable count, variable size)
4. The user's current turn (always present)

Without discipline, the message list grows unboundedly. claude-sonnet-4-6's 1M-token context window (behind a beta header — see Anthropic's current model documentation) is generous but not free — cost scales with input tokens, and large contexts hurt latency and accuracy ("context rot" at the tail). We need a deterministic, measurable, tunable assembly rule.

## Decision

### Target budget

- **8,000 tokens of input context per turn.**
- Chosen as a conservative soft target: well under claude-sonnet-4-6's 1M-token context window (which requires a beta header; see Anthropic's current model documentation), keeps per-turn cost predictable, keeps latency acceptable for a voice-first UX. The budget is a target not an upper bound — see the exception in Decision item 2.
- The budget is a module-level constant (`_CONTEXT_BUDGET_TOKENS = 8000`) with a `TODO(#NN-tuning)` comment. Expected to move; the point is that one number controls it.

### Assembly order (highest priority first)

Each component is appended in order; whatever budget remains after a higher-priority component is what the next component has to work with.

1. **System prompt.** Fixed. Measured once at startup. Always present in full.
2. **User's current turn.** Always present in full. Never pruned. If a single user turn exceeds the remaining budget, assembly logs a warning and sends it anyway — truncating the user's words is worse than exceeding budget.
3. **Top-K retrieved long-term memories.** K defaults to 5. Memories are retrieved via `search_memories(current_turn_text, k=5)` from ADR-0006. Injected into the system prompt as a bulleted "Things I remember about Preetam:" section. Lower-ranked memories are dropped first if the group doesn't fit.
4. **Recent short-term buffer turns.** Serialized in chronological order (oldest to newest, as appended by `voice_loop` / `text_loop` per ADR-0006). Pruning is oldest-first: when the remaining budget runs out, the oldest buffer turns are dropped first, so the newest turns are the last to go. The order sent to Claude's `messages.create()` is always chronological regardless of pruning. Assembly also enforces ADR-0006's separate 4,000-token buffer soft cap: if the retained buffer turns would exceed 4,000 tokens (per `tiktoken` estimation with the same 20% safety margin — so pruning targets 3,200 tokens of buffer during selection), the oldest buffer turns are dropped until the cap is met, even if the overall 6,400-token pruning target has budget to spare. Buffer and overall budget are enforced independently; whichever limit binds first drives pruning.

### Token counting

- **Primary:** Anthropic's token-counting endpoint (`client.messages.count_tokens`). An estimate, not exact billing match, but close enough for budget decisions.
- **Fallback:** `tiktoken` with the `cl100k_base` encoding as a rougher approximation if the endpoint is unavailable. Logs a warning. Per Anthropic's guidance, `tiktoken` can undercount typical English text by ~15-20%, with larger error on code and non-English text. The fallback is for budget approximation, not precision; the pruning algorithm (see per-candidate accounting below) applies a safety margin to compensate.
- Pre-sized estimates (characters / 4) are not used — too lossy for a budget-critical path.

### Per-candidate token accounting (for deterministic pruning)

`count_tokens` returns one aggregate value for the whole request. It does not tell us the per-candidate cost of a memory or a buffer turn, which pruning decisions need. The accounting strategy is two-tiered:

1. **Per-candidate estimation (during pruning):** `tiktoken` is called locally for each candidate (each memory, each buffer turn) to estimate its individual token cost. These estimates are ordinal — used to compare candidates and decide which to drop — not to enforce the budget exactly. Because `tiktoken` can undercount by ~15-20%, pruning applies a **20% safety margin** to the budget: pruning targets `_CONTEXT_BUDGET_TOKENS * 0.80` (6,400 tokens for the default 8,000) during candidate selection, leaving headroom for the undercount.

2. **Final verification (once per assembly):** after candidate selection, `count_tokens` is called ONCE on the fully assembled message list. If the result exceeds `_CONTEXT_BUDGET_TOKENS`, the assembly logs a warning and sends anyway (consistent with Decision 2's never-prune-user-turn rule). If `count_tokens` is unavailable, `tiktoken` runs on the full assembled list and the result is treated as approximate — the budget stays a target either way. When final `count_tokens` finds the assembled list exceeds `_CONTEXT_BUDGET_TOKENS` (expected to be rare given the 20% per-candidate safety margin), the result is logged as a `budget_estimate_drift` telemetry line and the assembly is sent unchanged. The verification is diagnostic, not enforcement: re-pruning would require a second count-tokens round-trip and would compound the latency cost that the per-candidate estimation strategy was designed to avoid. If drift becomes frequent in practice, the response is to widen the per-candidate safety margin (currently 20%), not to add a re-prune cycle.

This replaces the earlier "count once per assembly, cached per-request" wording, which was correct for budget verification but didn't address per-candidate decisions.

### Pruning telemetry

When anything is cut:

One line, structured enough to grep, tuned to help us notice when the budget is wrong.

### Module location and purity

- `agent/context.py` owns assembly.
- Public surface: `async def build_messages(current_turn: str) -> tuple[str, list[dict]]` returning `(system_prompt, messages)`. The two values map directly onto Anthropic's `messages.create(system=..., messages=...)` parameter shape: the assembled system prompt (base system text + the "Things I remember about Preetam:" memory section from Decision item 3) is the first element; the chronologically-ordered buffer turns plus the current user turn are the second. Callers pass each to its own `messages.create()` parameter — the ADR deliberately does NOT fold system content into the `messages` list, because the Anthropic API treats `system` as a top-level parameter distinct from the conversation turns.
- Pure after retrieval — no I/O inside the budget loop. Memory retrieval runs **before** assembly, after STT finalization in the current `agent/loop.py` flow. Retrieval latency therefore adds to end-to-end turn time (one `search_memories` call per turn, bounded by SQLite + FTS5 performance; typically a few milliseconds on local disk). Overlapping retrieval with STT would require an earlier stable transcript input (ADR-0005's `EagerEndOfTurn` is a natural hook); deferred to a follow-up optimization if the added latency is perceptible in practice.
- No LLM call inside assembly. Assembly is deterministic, synchronous after retrieval, and testable with fixtures.

### What assembly does NOT do

- Does not call the model.
- Does not decide what to remember (that is the writer, ADR-0006).
- Does not rank memories (that is FTS5's job, ADR-0006).
- Does not maintain the buffer (that is `agent/buffer.py`'s job, ADR-0006).

Assembly is a reducer: inputs → one `(system_prompt, messages)` tuple ready to splat into `messages.create(system=..., messages=...)`.

## Amendments

### 2026-12-01 — Tool-definition fixed cost (ADR-0008)

Once ADR-0008 ships and `agent/tools/` is active, every `messages.create` call includes a `tools=[...]` array whose JSON-schema serialization consumes input tokens. The three Tier-5 tool schemas together estimate at ~1,000 tokens — large enough that treating them as "free" would silently eat most of ADR-0007's 20% safety margin.

Amendment:

- **Scope clarified.** `_CONTEXT_BUDGET_TOKENS = 8000` governs **pre-request assembly** — the system prompt, memory section, buffer turns, and current user turn that `build_messages` produces. It does *not* govern the full `messages.create` payload once tool rounds grow the input within a single turn.
- `build_messages` counts the active `ToolRegistry`'s serialized schemas via the existing tiktoken counter and adds the result to the fixed-cost total alongside `base_system` tokens and the current user turn's role overhead. The pruning budget for memories and buffer is `_PRUNE_TARGET - (fixed_cost + tool_defs_cost)`. The 20% safety margin absorbs the add at assembly time. The final verification count (the one that emits `budget_estimate_drift`) **also includes the active tool schemas**, so if schemas push the assembled request over `_CONTEXT_BUDGET_TOKENS` the drift log fires on that signal rather than silently going out of scope.
- **Within a single user turn**, tool-use / tool-result rounds accumulate. The 2,000-token per-tool result cap is the only hard bound: it caps the `tool_result` side at 3 × 2,000 = 6,000 tokens (`disable_parallel_tool_use: true` keeps each round to one tool call so the arithmetic holds). Each round also resends the assistant's `tool_use` block (model-generated JSON input, typically tens of tokens) and any acknowledgement text from the `## Tool etiquette` prompt. **Neither of those is capped by this ADR or ADR-0008**, so any figure put on them is a typical-case estimate, not a bound — call it ~500 additional tokens across three rounds. A rough typical estimate of the final-call per-request size is ~8,000 pre-request + ~6,500 of accumulated tool-round content ≈ 14,500 input tokens, with only the 6,000-token `tool_result` portion bounded. That exceeds `_CONTEXT_BUDGET_TOKENS`, by design: 8,000 is a cost / latency target, not the model's context limit. The typical total sits far below the configured model's context window; the model is referenced via `agent/models.py`, and ADR-0002 governs any future swap. The ~8,000 + ~6,500 estimate also assumes the assembled pre-request payload fits the target; the original Decision 2 of this ADR sends the current user turn in full even when it alone exceeds the budget (`user_turn_overflow` cause), and in that case the request is larger by the overflow. That behavior is unchanged by ADR-0008.
- The buffer never sees `tool_use` or `tool_result` blocks per ADR-0008 Decision 8, so tool-round growth stays scoped to the single turn that produced it — no cross-turn amplification.
- `event=budget_estimate_drift` telemetry continues to surface over-budget **assemblies** (pre-request), now with tool schemas included in the count as noted above. It does not and should not fire on tool-round growth within a turn — that growth is not bounded by this ADR's pre-request budget. If the drift log starts firing frequently because tool schemas are tight against the budget, the remedy is to tune the schemas themselves (they're the fixed-cost line item drift measures) or revisit the 20% safety margin — not to raise `_CONTEXT_BUDGET_TOKENS`. Shrinking the per-tool result cap cannot reduce pre-assembly drift; result content never counts against the pre-request budget. The result cap stays as the lever for within-turn growth being uncomfortable.

See ADR-0008 Decision 5 for the full reasoning and ADR-0008's Implementation Notes for the issue (loop-wiring) that lands the code change.

## Consequences

**Positive:**

- Every LLM request has a knowable soft budget on input size, with one documented exception (Decision 2's user-turn-is-always-sent rule). Final-verification telemetry logs any over-budget assembly so these events are visible.
- Pruning is deterministic and auditable. When we hit "wait, why did FRIDAY forget that," the telemetry says exactly what got dropped.
- Priority order codifies our values: never truncate the user's words, prefer explicit memory to older buffer turns.
- One constant (`_CONTEXT_BUDGET_TOKENS`) controls the whole system; easy to adjust once we have real usage data.

**Negative:**

- Budget is a knob and will need tuning. Starting at 8k is a guess — may be too tight for conversations referencing many memories, too loose if cost becomes a concern.
- Retrieval runs on every turn, even on "what time is it" where retrieval is pointless. Mitigation deferred: a cheap gate (user turn length, question-word detection) could skip retrieval for trivial turns. Not worth building until retrieval cost shows up as a real problem.
- Token counting adds one Anthropic API call per turn. Mitigation: fallback to `tiktoken` if latency hurts; the fallback is already in the design.
- The classifier call from ADR-0006 and the retrieval call from this ADR together add two extra round-trips per voice turn. Both are off the critical path for the user-perceived "time to first audio," but they do add to end-to-end.

**Neutral:**

- `tiktoken` becomes a runtime dependency (not dev-only), because the fallback path runs in production when Anthropic's token-counting endpoint is unavailable. Also used for per-candidate estimation during pruning (see Per-candidate token accounting). Distributed as prebuilt wheels for mainstream Python versions on common platforms; source builds require a Rust toolchain (uncommon case for the environments FRIDAY targets). Well-maintained upstream.
- The 8k budget means we are deliberately leaving the vast majority of claude-sonnet-4-6's 1M-token context capacity unused for most turns. That is fine — more context is not always better, and cost control is a real constraint for a solo project.

## Alternatives Considered

### A. No budget, send everything

Rejected:
- Cost scales linearly with conversation length.
- Latency grows with input size.
- Context rot degrades response quality on long contexts.

### B. Fixed slot sizes (e.g., 2k system, 2k memories, 3k buffer, 1k current turn)

Rejected:
- A long user turn would waste memory and buffer slots.
- A terse user turn would waste nothing but also under-use the budget.
- Priority-based allocation gets the behavior we actually want.

### C. LLM-driven summarization each turn

Idea: when the buffer gets too long, summarize older turns into a single "summary" turn. Rejected for v1:
- Adds a round-trip per turn (or every N turns), with latency and cost.
- Summarization loses fidelity exactly where we might want it (specific phrasing).
- The buffer is bounded by turn count already — if 20 turns don't fit in 8k, that's a signal to tune, not to summarize.
- Revisit in a follow-up ADR if buffer eviction visibly hurts conversation quality.

### D. Dynamic re-ranking per turn

Idea: after FTS5 returns top-k, re-rank with an LLM call to pick the best fit. Rejected:
- Another round-trip per turn.
- Keyword retrieval is already noisy; a small ranking boost does not justify the latency cost at this scale.
- Revisit if FTS5 retrieval quality is visibly poor.

### E. Separate system prompts for voice vs. text loops

Rejected — the voice loop and text loop share enough that two system prompts would drift. One prompt, maybe one or two conditional lines.

## Implementation Notes

- Issue #79 tracks implementation.
- Depends on #74 (buffer) and #77 (FTS5 retrieval).
- Pruning telemetry log line uses the project's standard logger — no new logging infrastructure.
- Token-counting function is factored so the Anthropic endpoint and the `tiktoken` fallback share a signature; swap is one line.
- Unit tests exercise:
  - Under-budget: nothing pruned, all components present.
  - Over-budget on memories: lowest-ranked memories dropped first.
  - Over-budget on buffer: oldest turns dropped first.
  - Catastrophic over-budget on user turn: warning logged, request sent anyway.
  - Empty memory results: assembly works with zero memories.
  - Empty buffer: assembly works with just system + current turn.

## Open Questions (Not Blocking)

- Is 8k the right starting number? Will know after a week of real use. Fine to tune.
- Should K (top memories retrieved) scale with available budget, or stay fixed at 5? Current decision: fixed. Revisit after real use.
- Should assembly tag which memories were included, so the memory CLI can show "last used" statistics? Nice-to-have, not required for v1.
- Retrieval-STT overlap: current design serializes STT then retrieval. If per-turn latency from the added retrieval call is perceptible during Tier 4 use, follow up with an ADR introducing an earlier transcript input (likely ADR-0005's `EagerEndOfTurn` as the hook) so retrieval can start before STT finalizes. Track as a tuning issue once memory is live.

## References

- Anthropic token-counting endpoint (`client.messages.count_tokens`): <https://docs.anthropic.com/en/api/messages-count-tokens>
- `tiktoken` repository: <https://github.com/openai/tiktoken>
- ADR-0002 — Model routing strategy (seam-pattern precedent).
- ADR-0006 — Memory architecture (buffer and FTS5 retrieval this ADR consumes).
