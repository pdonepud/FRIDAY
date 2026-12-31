# Architecture Decision Records

This directory holds Architecture Decision Records (ADRs) for FRIDAY. An ADR captures a significant architectural or design decision, the context that produced it, and the consequences that follow — so future contributors (including future-me) can understand *why* the code looks the way it does, not just what it does.

## Format

Each ADR follows a lightly-adapted Nygard structure:

- **Status** — Proposed / Accepted / Superseded (by which ADR) / Deprecated
- **Context** — The situation and forces at play when the decision was made
- **Decision** — What was decided
- **Consequences** — What follows (positive, negative, neutral); what becomes easier and what becomes harder

ADRs are numbered sequentially starting at 0001. Filenames follow `NNNN-kebab-case-title.md`. Once accepted, ADRs are immutable — a superseding decision goes in a new ADR that references the old one.

## Index

- [0001 — Voice-first pivot](./0001-voice-first-pivot.md) — Accepted
- [0002 — Model routing strategy](./0002-model-routing-strategy.md) — Accepted (deferred adoption)
- [0003 — Voice architecture](./0003-voice-architecture.md) — Accepted
- [0004 — TTS provider concrete choices](./0004-tts-provider-concrete-choices.md) — Accepted (refines 0003 §TTS)
- [0005 — Barge-in via Flux StartOfTurn (with speculative EagerEndOfTurn / TurnResumed)](./0005-barge-in-via-flux-eager-end-of-turn.md) — Accepted (refines 0003 §voice-pipeline; amended 2026-12-22 by #113 for THINKING-origin PTT-press cancel)
- [0006 — Memory architecture](./0006-memory-architecture.md) — Accepted
- [0007 — Context assembly and token budget](./0007-context-assembly.md) — Accepted (amended 2026-12-01 by ADR-0008 for tool-definition fixed cost)
- [0008 — Tool architecture](./0008-tool-architecture.md) — Accepted (amended 2026-12-20 for commute mode, 2026-12-26 for the Canvas calendar feed, 2026-12-28 for commute places and the van, 2026-12-29 for the van's Santa Cruz arrival and the Tier 5 Windows run, 2026-12-30 for places by name and Geoapify routing)
- [0009 — Playbook-first capability composition](./0009-playbook-first-capability-composition.md) — Proposed (refines 0008 and the non-finance part of AGENT.md §Architecture direction)
- 0010 — Reserved for Memory v2 (not written yet)
- [0011 — Proactive behaviour](./0011-proactive-behaviour.md) — Proposed (refines 0006 on SQL ownership; builds on 0008 and 0009)

## When to write an ADR

Any decision that:
- Affects the shape of the system in ways that would be hard to reverse later
- A future reader would ask "why did they do it this way?" about
- Involves choosing between multiple credible options with tradeoffs
- Deliberately *defers* another decision (documenting *why* deferring is the right call)

Small implementation choices don't need ADRs. Architectural direction changes always do.
