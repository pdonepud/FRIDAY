# ADR 0011 — Proactive behaviour

**Status:** Proposed
**Date:** 2026-12-30
**Supersedes / refines:** amends AGENT.md §Proactive behavior (quiet hours); refines AGENT.md §Runtime location; refines ADR-0006 (one SQL module per store, instead of one in total); builds on ADR-0008 and ADR-0009 without changing their limits

## Context

Until now FRIDAY only answers. Tier 6 lets her speak first, and AGENT.md sets the tone: quiet by default, quiet hours honoured, notices held until the user is back, everything dismissible.

The first two jobs are a morning briefing (Canvas deadlines, plus when to leave for the campus van) and reminders for Canvas work that is due soon.

The existing code shapes the design:

- **Text mode blocks the event loop.** It waits for typing in a synchronous `input()`, so nothing else runs while the prompt is open.
- **The turn state can't show that FRIDAY is idle.** After the first turn, `LISTENING` covers both resting and recording. Only the voice loop knows which it is.
- **Every spoken reply opens the microphone** for voice barge-in. That is fine after a question, but not for speech nobody asked for.
- **The tools return text.** Reminders need typed records with a stable ID.
- **Nobody is watching a scheduled job.** An error that the model would explain in a conversation has no one to explain it.
- **The laptop sleeps**, FRIDAY is restarted, and two copies of her can run at once.

## Decision

**1. The heartbeat runs inside FRIDAY's process, and can be moved out later.**

It runs beside the conversation loop. It is given its store, clock, jobs and notice signal, and doesn't depend on the loops, audio, push-to-talk or the LLM seam. An always-on host (#132) can then run it without a rewrite.

A failure in the heartbeat or in a job never ends or interrupts a conversation. The heartbeat is off unless a setting turns it on.

It beats only while FRIDAY is running. When she starts, she catches up (Decision 3).

**2. Job state is durable, and kept apart from memories.**

It lives in its own database, owned by one module. The state records, for each job, its last and next run, outcome and consecutive failures, and for each notice, its delivery status.

- Damage to this database turns the heartbeat off and nothing else. Memories and conversation are unaffected.
- A scheduled run is claimed before it starts, and at most one process holds the claim. A claim left by a crash expires and can be taken again.
- FRIDAY's own commands refuse to overwrite this database, as they do for her other data files.

**3. Schedules follow wall-clock time, and missed runs collapse.**

- Being due is decided by comparing the current time with the schedule. It never depends on a timer having run through a sleep.
- After a sleep or restart, a job runs at most once for everything it missed, and only while the result is still useful. Each job says until when that is. Runs that are too late are recorded as missed.
- The next run is worked out from the current time.
- Schedules use Pacific time, like the tools. A clock change or a clock that moves backwards never repeats or loses a daily run.

**4. Jobs produce notices, and only the active loop delivers them.**

A notice is delivered only when FRIDAY is idle: never while she is thinking or speaking, and never while the user is recording or holding Right Alt.

A notice is **urgent** only if both are true:

- it is a due-soon reminder for one Canvas deadline (Decision 11)
- the current time is at or after its reminder time, and before the deadline

Code checks this when the notice is delivered, not when it is created. A job can't declare itself urgent, and neither the model nor fetched text can. The briefing, failure notices and passed deadlines are never urgent.

Urgent means only that the notice may be announced without waiting for the user. It does not override anything else in this decision.

| | Voice mode | Text mode |
|---|---|---|
| Urgent reminder | spoken when idle | printed at once |
| Morning briefing | spoken when idle | printed before the next prompt |
| Everything else | spoken after the user's next turn | printed before the next prompt |

- **Quiet hours.** Nothing is announced, urgent or not. It waits until they end. They are 10 PM to 7 AM unless a setting changes them. There is one exception: the briefing on a van day, which has to come before the trip. It amends the quiet-hours rule in AGENT.md.
- **Away.** If the user doesn't seem to be at the laptop, notices wait until they are back. "Back" means activity at the laptop again, not a spoken turn. Waiting notices then follow the table, so only an urgent reminder or the briefing is spoken without a turn. If she can't tell, she treats the user as present.
- **Mute.** A setting turns spoken notices off for good. "Mute for now", through the notices tool, turns them off until the user unmutes or FRIDAY restarts, and is not saved. "Unmute" doesn't override the setting. While muted, notices are printed instead, at the times above. Jobs keep running.

**5. A notice is never silently lost, is announced once, and can be dismissed.**

- A notice is held, then announced, then dismissed or expired. It is marked as announced only after it has been spoken or printed. A crash before that may repeat it, which is better than losing it.
- An interrupted notice counts as announced. It stays listed until it is dismissed or expires.
- If a deadline passes before its reminder could be announced, the reminder becomes a notice that the deadline has passed. It is delivered like "Everything else" in Decision 4.
- A notice that has not been announced never expires and is never cleaned up. The one exception is a briefing that is no longer useful, which stays listed as missed.
- A deadline gets one due-soon reminder. A deadline that moves counts as a new one. This relies on an ID from the source, not on the title. Each day's briefing is announced once, and the same deadline can appear in more than one day's briefing.
- The user can list, dismiss and restore notices by asking, and from the command line. Dismissing hides a notice and deletes nothing, so it needs no confirmation under Tier 7. Dismissing a reminder silences that deadline.

**6. A notice never opens the microphone.**

Voice barge-in from ADR-0005 stays off while a notice is spoken. Right Alt interrupts it and starts recording, as it does for a reply. A notice by itself never sends microphone audio anywhere.

**7. Code decides what is worth saying.**

Fixed rules pick what becomes a notice, and fixed wording says it. Scheduled checks, notices and the briefing make no Claude calls. A check that finds nothing to report produces no notice.

The user can ask about a notice in an ordinary turn. Notices are not added to the conversation history, because titles written by other people would then look like FRIDAY's own words. The model reads them through the notices tool, marked as data.

**8. Jobs are read-only and pass the same checks as voice requests.**

- A job runs a playbook (ADR-0009). The checks that apply to a tool call also apply to a job: the source is set up, a time limit, and the 2,000-token cap on what it produces.
- A job can't use anything that writes or that needs confirmation. Code enforces this for jobs and for tool calls in one place.
- ADR-0008's limit of three tool executions counts model rounds, which a job doesn't have. A job instead makes at most three external requests per run.
- Job work must not delay speech, recording or typing.
- Failures are retried with growing delays. When a source keeps failing, or can't work until the user fixes something, FRIDAY says so in one notice until it works again. "I couldn't check" is never presented as "nothing is due".

**9. Stored state holds no secrets, locations or route results.**

- Runs keep outcome codes, counts and error class names. They never keep messages, URLs or fetched text.
- A Canvas notice keeps only what it needs: title, course, due time and source ID. It never keeps the feed URL.
- Travel times and leave-by times are not stored, and neither is a schedule from which one could be worked out. This holds whichever routing provider is used (#161). They are fetched again when needed.
- That covers the briefing's own times, because on a van day they would give the leave-by time away. For that day, job state holds only a fixed check time as the next run, and records the last run and the notice's times by date alone. The exact briefing time is kept in memory and worked out again after a restart.
- Coordinates, addresses, tokens and keys never appear in job state, notices or logs.
- Text from a source is cleaned of control characters before it is printed.
- Finished runs, and notices that were dismissed, expired or missed, are removed after 30 days. Notices still waiting to be announced are kept.

**10. Shutdown keeps its guarantees.**

- One Ctrl+C at idle ends the session, with a single `[goodbye]`, in both modes. During a spoken notice it stops the notice, as it does for a reply.
- The conversation is saved before the heartbeat is stopped, and the heartbeat is stopped before the tools are closed.
- Stopping the heartbeat fits inside the existing limit on how long Ctrl+C is held, even if a job is stuck.
- Nothing about a job needs saving at shutdown, because every change is stored when it happens.

**11. Tier 6 has two jobs.**

- **Due-soon reminder.** One per Canvas deadline, 4 hours before it. Canvas sends some deadlines as a date with no time. Those count as 11:59 PM Pacific on that date, for the reminder time, for urgency and for whether the deadline has passed. If Canvas later sends 11:59 PM itself, it is still the same deadline. If the reminder time falls in quiet hours, it moves to just before they start. The moved time is then the reminder time everywhere, including the urgency check. Many deadlines are at 11:59 PM, so a plain "24 hours before" would land in quiet hours nearly every time. The feed has no submission status, so every reminder says that FRIDAY can't see whether the work was handed in.
- **Morning briefing.** Canvas work due today and tomorrow. On a van day it also says when to leave, using the commute reader. FRIDAY doesn't know the user's work schedule, so other days have no departure time. It comes at a set time on ordinary days, and 60 minutes before the leave-by time on van days. If the leave-by time can't be worked out, the briefing still comes before the van leaves and says what is missing.

Not in Tier 6:

- anything that AGENT.md §Confirmation gate covers, such as sending, buying, deleting or changing settings
- finance jobs, alerts or briefing lines (ADR-0009 Decision 5)
- wording or decisions from a model, and jobs created by voice
- phone notifications, starting at login, always-on hosting, or an always-open microphone
- looking up places by name in a job

## Consequences

**Positive:**

- Cost is predictable: no Claude calls, however often the heartbeat checks.
- Schedules, restarts and missed notices can be tested with a controlled clock and no waiting.
- The heartbeat is ready to move to an always-on host.
- A failing source is reported instead of looking like a quiet week.

**Negative:**

- Nothing is checked while FRIDAY is closed.
- There is a second database to migrate, protect and clean up.
- Notices sound scripted.
- A crash at the wrong moment can repeat a notice.
- Text mode needs a different way to read input, which puts its Ctrl+C behaviour at risk until it is checked on Windows.
- With nobody speaking, FRIDAY can't tell whether speaking aloud is appropriate, for example in class. Mute is the only protection.

**Neutral:**

- ADR-0008's limits are unchanged.
- ADR-0006's rule of one SQL module becomes one per store. `agent/memory.py` stays the only one for memories.
- ADR-0009 stays Proposed. Its playbooks get their first use here, and both ADRs are accepted together after the Windows run.

## Alternatives Considered

### A. A separate process now

It would keep running when the conversation is closed. Rejected for now: it needs its own start-up, its own secrets and a way to reach the conversation, which is what #132 has to decide.

### B. Job state in `memory.db`

Rejected. Older versions of FRIDAY refuse a newer memory schema, so a change to job state could lock the user out of their memories. The two also have different lifetimes, and Memory v2 will change that file.

### C. A model decides what is noteworthy

Rejected. It would cost a call per check, give different answers to the same data, and let a title written by someone else influence what interrupts the user. Deadlines are arithmetic.

### D. Add notices to the conversation history

Follow-up questions would work without a tool call. Rejected because of the untrusted text described in Decision 7.

### E. Voice barge-in during notices

Rejected. It would send room audio to the speech provider without a key press.

## Implementation Notes

Build order. The issues are created after this ADR merges.

1. This ADR, the index and the milestone wording.
2. The job state store.
3. The heartbeat engine, with fake jobs and a controlled clock.
4. Typed readers and the shared checks from Decision 8. The Canvas part can start at once. **The commute part waits until #161 is decided**, because that may change the routing provider.
5. Starting and stopping in `run()`, off by default.
6. The notices tool and command line.
7. Text delivery.
8. Voice delivery, with quiet hours, away and mute.
9. Due-soon reminders, after #159 has checked Canvas with real assignments.
10. The morning briefing. Its departure time needs the commute part of item 4.
11. A Windows run. ADR-0009 and this ADR are accepted after it passes.

Tier 6 is done when the restart and missed-notice tests pass, and the Windows run covers a real sleep and a real restart.

## Open Questions (Not Blocking)

- **Detecting that the user is away.** Recent keyboard or mouse input is the likely signal on Windows. How long without any counts as away is settled in use.
- **One reminder per deadline.** If it proves too few, a second one the evening before is the next step.
- **Sharing job state with another host.** Left to #132.

## References

- AGENT.md §Proactive behavior, §Runtime location and §Confirmation gate.
- ADR-0005 — Barge-in (not used for notices).
- ADR-0006 — Memory architecture (SQL ownership).
- ADR-0008 — Tool architecture (Decisions 3, 4, 7 and 9).
- ADR-0009 — Playbook-first capability composition.
- Issues #132 (always-on hosting), #143 and #149 (shutdown), #159 (Canvas live check), #161 (routing provider).
- GitHub milestone #8, Tier 6 — Proactive behavior.
