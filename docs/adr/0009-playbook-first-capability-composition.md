# ADR 0009 — Playbook-first capability composition

**Status:** Proposed
**Date:** 2026-12-25
**Supersedes / refines:** refines AGENT.md §Architecture direction (the non-finance part of the post-baseline specialist split only); refines ADR-0008 (defines bounded composition within its limits; no limit is changed)

## Context

AGENT.md's post-baseline target gave each domain its own specialist agent: Finance, Canvas and Commute, all reporting to FRIDAY-main. ADR-0008 kept Tier 5 on direct tools and left that target in place.

The non-finance workflows now planned are Canvas deadlines, commute departure times, the work schedule, and a weekly plan that combines them. Each is a short sequence of reads followed by date and time arithmetic. None needs its own conversation, and a second model session would add model calls and a hand-off protocol without adding a capability.

They do need composition. A weekly plan reads several sources, and ADR-0008 allows three serial model-visible tool executions per turn with a 2,000-token cap on each result. Without a defined way to compose reads, a plan either spends the whole turn's tool allowance on fetching, or hides unbounded work behind one tool call. The model would also be doing interval arithmetic over text that may have been truncated.

Finance is different. It has a real isolation requirement, and AGENT.md already commits to it as a hard-isolated specialist.

## Decision

**1. Lily stays the single conversational orchestrator for everything outside finance.**

The LLM seam, the voice and text loops, memory, the voice stack and the tool registry do not change. ADR-0001 through ADR-0007 are unaffected. ADR-0008's limits stand as written: at most three serial model-visible tool executions per turn, a 2,000-token cap per result, and no parallel tool use.

**2. Canvas, commute, work schedule and weekly planning become playbooks.**

A playbook is a plain Python module exposed to Claude as a normal registry tool, through the existing `Tool` protocol. It is a bounded, versioned sequence of read operations and deterministic transforms with a typed result. There is no YAML interpreter and no agent framework.

The typed result carries:

- the values, with source IDs and links
- `retrieved_at` for each source
- completeness: whether every source answered, and which did not
- errors
- assumptions, such as an estimated effort

Missing data is reported as missing. An unavailable shift source is not free time, and an unknown submission status is not "complete".

A playbook never:

- starts a second model session
- registers tools
- writes or sends anything
- reaches finance tools or credentials

**3. Internal reads are not model-visible executions, but they are bounded.**

One playbook call counts as one of the three executions in ADR-0008 Decision 3. Its internal reads call typed reader functions directly and never go through `registry.dispatch`, so a playbook cannot recurse into other tools. In exchange, each playbook declares and enforces:

- its own explicit call and page budget
- a timeout per step and a total deadline
- cancellation that follows ADR-0008 Decision 7
- the same 2,000-token result cap

The total deadline is shorter than the tool's `ToolSpec.timeout_s`. If `dispatch` times out first, it returns only an error and any partial result is lost. A playbook that reaches its own deadline can still return what it has, marked incomplete.

**4. Code computes and validates; the model explains.**

Schedules, conflicts, free time and departure times are computed in code from the typed records, never from rendered or truncated text. The model may supply inputs such as an effort estimate, and code validates them before use.

The typed result is rendered to text only at the end. Completeness and errors come first, because the registry's cap cuts from the end.

Text fetched from a source, such as an assignment title or a calendar description, is data and never an instruction.

**5. Finance is frozen.**

The Finance sub-agent wording in AGENT.md, the stock research tool (#124), the paper-trading backlog item (#130), MoneyFlow and every confirmation rule stay exactly as they are. For the boundary in Decision 2, the stock research tool counts as a finance tool: Lily can call it directly, and playbooks cannot.

**6. A future non-finance specialist needs its own ADR.**

That ADR must show evidence of independent work or a real isolation need. A new domain is not enough by itself.

**7. Tier 5 is unchanged, and `agent/playbooks/` waits until it is done.**

The order stays #123, then #124 and #125, then #126. The Canvas and commute tools ship as those issues already scope them. `agent/playbooks/`, which holds readers shared between playbooks, is added only after #126. Until then each tool owns its own logic.

**8. Savings are measured before more abstraction is added.**

Avoiding extra model sessions should save tokens and latency, but this ADR does not assume it. Playbooks are compared with the direct-tool baseline on the same inputs, counting tokens, model calls and latency. No further abstraction is added until those numbers exist.

## Consequences

**Positive:**

- One conversation, one memory and one voice. No hand-off protocol to design or test.
- Schedule and conflict logic can be tested with fixtures and no model in the loop.
- Tier 6's scheduled checks can reuse the same playbooks.
- A partial failure produces a partial, labeled answer.

**Negative:**

- Each new workflow is Python code, tests and a release. It cannot be added by editing a prompt.
- Internal reads are invisible to the seam's round counter. Reviews must check that each playbook enforces its own budget, because the registry cannot.
- One playbook call can take longer than a single-read tool, which lengthens THINKING.
- Logic will move from the Tier 5 tools into shared readers after #126, so some code is touched twice.

**Neutral:**

- Tier 7's confirmation gate is unaffected, since playbooks are read-only.
- Tier 8's knowledge service may write Inbox drafts or proposed diffs through the Tier 7 gate. Those writes belong to that service, not to a playbook.
- ADR-0008 Alternatives E stays as written. It records why Tier 5 did not start with sub-agents.

## Alternatives Considered

### A. One specialist agent per domain

Keep the original target, with Canvas and Commute agents reporting to FRIDAY-main.

Rejected. These workflows have no independent work and no isolation need. Each agent would add at least one model session per request, plus a hand-off to build and maintain.

### B. A YAML workflow interpreter or an agent framework

Rejected. A handful of workflows does not justify a new execution layer. Plain Python already has types, tests and cancellation.

### C. Leave composition to the model

Expose only single-read tools and let Lily combine their results.

Rejected for planning. A weekly plan could use all three executions on reads, and the model would do the interval arithmetic itself over results that may be truncated. Direct tools remain right for single-source questions.

### D. Raise the three-execution limit or allow parallel tool use

Rejected. It increases within-turn growth and complicates the voice state machine (ADR-0008 Decisions 3 and 5), and the model would still be doing the arithmetic.

## References

- AGENT.md §Architecture direction, §Confirmation gate and §Build discipline.
- ADR-0002 — Model routing strategy (LLM seam preserved).
- ADR-0007 — Context assembly and token budget (unaffected).
- ADR-0008 — Tool architecture (Decisions 3, 4, 5 and 7; Alternatives E).
- `agent/tools/_registry.py` — the `Tool` protocol, `dispatch` timeout and result cap that playbooks use.
- Issues #123, #124, #125 and #126 (Tier 5 order), #130 (paper-trading backlog).
- FRIDAY playbook-first architecture and implementation roadmap, 2026-12-22 (in Preetam's records).
