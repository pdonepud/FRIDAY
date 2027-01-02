# FRIDAY

[![codecov](https://codecov.io/gh/pdonepud/FRIDAY/branch/main/graph/badge.svg)](https://codecov.io/gh/pdonepud/FRIDAY)

A voice assistant you can interrupt. Hold a key and ask a question. FRIDAY answers out loud, remembers what
matters between sessions, and stops when you talk over it.

It runs on a laptop in Python, using Deepgram for speech-to-text, Claude for the replies and ElevenLabs for the
voice, which is named Lily.

## What it does

- **Talks in real time.** Speech, Claude's reply and the voice are all streamed, so it starts speaking before the
  full answer is written.
- **Stops when interrupted.** Press the talk key or just speak, and it cuts off mid-sentence and listens.
- **Remembers.** A small Claude model picks out lasting facts from each turn. They go into a local SQLite database
  with full-text search, and you can list, search, export or delete them.
- **Looks things up.** Three optional tools:

| Ask | Where the answer comes from |
|---|---|
| "What's due this week?" | Your Canvas calendar feed |
| "What's happening with NVDA today?" | Yahoo Finance prices and headlines, read-only |
| "When should I leave for campus?" | Geoapify travel times and your campus van timetable |

- **Works without a microphone.** Text mode runs the same assistant in the terminal.

## How it works

```mermaid
flowchart LR
    Mic[Hold Right Alt and speak] --> STT[Deepgram Flux<br/>speech-to-text]
    STT --> Context[Context<br/>8,000-token budget]
    Memory[(SQLite memory)] --> Context
    Context --> Claude[Claude]
    Claude <--> Tools[Canvas, stocks, commute]
    Claude --> TTS[ElevenLabs<br/>text-to-speech]
    TTS --> Speaker[Spoken reply]
    Mic -. interrupts .-> TTS
```

- **One state machine owns each turn:** listening, thinking, speaking or interrupted. Every part of the voice loop
  follows it.
- **One module per service.** Only `agent/claude.py` talks to Anthropic, `agent/stt.py` to Deepgram and
  `agent/tts.py` to ElevenLabs, so any of them can be replaced on its own.
- **Audio queues are bounded,** so a slow network or speaker can't build up a growing backlog.
- **Code does the arithmetic.** The tools work out dates, times and deadlines. Claude explains the result.
- **A failed tool doesn't end the conversation.** Each call has a time limit, and Claude is told what went wrong.

The reasons behind these choices are in the [architecture decision records](docs/adr/README.md). The full spec is
in [AGENT.md](AGENT.md).

---

## Quick start

You need Python 3.11 or newer. FRIDAY is built for and used on Windows. An
[Anthropic API key](https://console.anthropic.com/settings/keys) is enough for text mode. Voice mode also needs
Deepgram and ElevenLabs keys.

```powershell
git clone https://github.com/pdonepud/FRIDAY.git
cd FRIDAY
python -m venv .venv
.venv\Scripts\activate
pip install -e .
Copy-Item .env.example .env    # then add your keys to .env

python -m agent --text         # type to it
python -m agent                # talk to it
```

| Command | What it does |
|---|---|
| `python -m agent` | Voice mode |
| `python -m agent --text` | Text mode |
| `python -m agent memory list` | Show what it remembers |
| `python -m agent memory search <words>` | Search its memory |
| `python -m agent memory forget <id>` | Delete one memory |
| `python -m agent memory export <file>` | Save all memories as JSONL |
| `python -m agent notices list` | Show reminders and other notices (`--all` includes dismissed ones) |
| `python -m agent notices dismiss <id>` | Hide a notice; nothing is deleted |
| `python -m agent notices restore <id>` | Undo a dismissal, for up to 30 days |

---

## Using voice mode

- Hold **Right Alt** to talk. Release to send the turn.
- To interrupt Lily, press Right Alt — tap it to just stop her, or keep
  holding to roll straight into your next turn (hold-to-talk). On the hold
  path, **recording only starts once Lily has stopped**; words you say while
  she is still finishing are not captured, so start speaking after she stops.
  Pressing during the pause before she starts speaking also interrupts, but
  recording still only starts after capture resumes — so speak after that,
  not during the pause. Talking over her without the key also works, best
  with headphones; on laptop speakers it can take several seconds because
  her voice echoes into the mic.
- Pass `--debug` to any invocation (`python -m agent --debug`,
  `python -m agent --debug --text`, `python -m agent --debug memory list`) to
  turn on DEBUG logging for FRIDAY's own loggers only — surfaces barge-in
  timing records and the hold-to-talk resume breadcrumb without flooding the
  console with third-party SDK chatter.

---

## Settings

FRIDAY's `agent/` package reads its keys from a local `.env`
file at the repository root. `.env.example` is the template.

| Env var | Purpose | Signup URL |
|---|---|---|
| `ANTHROPIC_API_KEY` | LLM (Claude via `agent/claude.py`, required for all tiers) | <https://console.anthropic.com/settings/keys> |
| `DEEPGRAM_API_KEY` | STT (Deepgram Flux via `agent/stt.py`, required for voice mode) | <https://console.deepgram.com/> |
| `ELEVENLABS_API_KEY` | TTS (ElevenLabs streaming via `agent/tts.py`, required for voice mode) | <https://elevenlabs.io/app/settings/api-keys> |
| `CANVAS_CALENDAR_FEED_URL` | Canvas deadlines via `agent/tools/canvas.py` (Tier 5, optional) | Canvas → Calendar → "Calendar Feed" |
| `FRIDAY_STOCKS_ENABLED` | Stock prices and headlines via `agent/tools/stocks.py` (Tier 5, optional) | None: set it to `1` |
| `GEOAPIFY_API_KEY` | Travel times and place search via `agent/tools/commute.py` (Tier 5, optional) | <https://myprojects.geoapify.com/> |
| `FRIDAY_HOME_LOCATION`, `FRIDAY_WORK_LOCATION`, `FRIDAY_CAMPUS_LOCATION` | Commute places as `lat,lon`. Home and one other are needed | Google Maps: right-click the spot, copy the coordinates |
| `FRIDAY_CAMPUS_VAN` | Campus van timetable (optional) | None: `Tue,Thu 08:00>09:00 2027-01-04..2027-03-12` (leaves > reaches Santa Cruz; `>09:00` is optional) |
| `FRIDAY_COMMUTE_MODE`, `FRIDAY_EBIKE_SPEED_FACTOR` | `cycling` or `driving`; 0.5 to 2 (optional, default `cycling` and 1) | None |
| `FRIDAY_HEARTBEAT_ENABLED` | Scheduled checks via `agent/proactive.py` (Tier 6, optional, off by default) | None: set it to `1` |

Setup:

1. Copy the template: `Copy-Item .env.example .env` on Windows
   PowerShell, or `cp .env.example .env` on macOS/Linux.
2. Open `.env` and replace each `<your-…-here>` placeholder with the
   real key from the provider.
3. Run the agent — text mode (`python -m agent --text`) needs
   `ANTHROPIC_API_KEY`; voice mode (default) needs all three keys.

Tools (Tier 5) are optional. One whose setting is missing or invalid is
turned off, and a `[tools] ... is disabled` line at startup says why.

- **Canvas** answers "what's due this week?" for today and the next six
  days (Pacific time). It reads your calendar feed, which has no submission
  status, so FRIDAY can't tell you what you've already handed in. The feed
  link is private: anyone who has it can read your calendar.
- **Stocks** answers "what's happening with NVDA today?" with a price, the
  time it is from and recent headlines, from Yahoo Finance. It can't trade
  or see any account, and it doesn't give advice. Its library loads in the
  background, so it may not be ready for the first few seconds.
- **Commute** answers "when should I leave for campus?" for home, work
  and campus. Cycling is an e-bike estimate without traffic. Tune
  `FRIDAY_EBIKE_SPEED_FACTOR` against a few real rides. Driving assumes clear
  roads and **doesn't include current traffic**, and every driving answer
  should say so. To allow for traffic it leaves a buffer of 10 minutes or
  half the drive, whichever is longer. That buffer is untested, so tune it
  against real drives (`_BUFFER_MIN` and `_DRIVING_BUFFER_SHARE` in
  `agent/tools/commute.py`). Campus means UCSC Santa Cruz: it plans the ride
  to the van stop for a van that gets you there in time, or for the next
  van. Van times come from your settings, not live information. Each question
  sends the start and end coordinates to Geoapify. They are kept out of logs
  and answers.
- **Commute to other places** works too. Name a place or give a street
  address in the US, not only a city: "when should I leave for Levi's
  Stadium by 5?" or "the Trader Joe's near work". FRIDAY repeats the name
  and address it matched. If several places fit, or it isn't sure, it asks
  which one before giving a time. An address it can't confirm is refused,
  with no choices offered. Each lookup sends the place text and the
  coordinates of home, work or campus to Geoapify. The choices it offers can
  be used for ten minutes, or until the next search, and that list is not
  saved. The conversation is, including any place names and addresses that
  you or FRIDAY say in it.

**Scheduled checks** (Tier 6) are off unless `FRIDAY_HEARTBEAT_ENABLED` is
`1`. They run only while FRIDAY is open. There are no checks yet, so for
now turning it on only lets you ask FRIDAY about her notices. In text mode,
an urgent reminder appears above the line you are typing, and other notices
before the next prompt. Outside a terminal, such as with piped input, all of
them wait for the next prompt. Voice mode doesn't announce them yet. Their
state is in `jobs.db` in FRIDAY's data folder. If that file is damaged, in use or from
a newer version, a `[jobs]` line says so and everything else works. With
checks on, FRIDAY exits at most 10 seconds after Ctrl+C, even if one is stuck.

Travel times and place search are
[Powered by Geoapify](https://www.geoapify.com/), with data
[© OpenStreetMap contributors](https://www.openstreetmap.org/copyright).

`.env` is gitignored via `.gitignore` — never commit it, never paste
keys into a chat or public log.

---

## Where FRIDAY stores data

FRIDAY keeps the recent conversation (`session.json`) and long-term
memory (`memory.db`) in a platform-appropriate directory, created on
first run (ADR-0006):

- **Linux:** ``$XDG_DATA_HOME/friday`` if set to an absolute
  path, otherwise ``~/.local/share/friday``. Per the XDG Base
  Directory Spec, a relative ``$XDG_DATA_HOME`` is ignored.
- **macOS:** ``~/Library/Application Support/friday``.
- **Windows:** ``%APPDATA%\friday`` if set to an absolute path,
  otherwise ``~/.friday``. Drive-relative values (e.g.
  ``\data``) are rejected.

On an unrecognized platform, FRIDAY falls back to ``~/.friday``.

On POSIX systems (Linux and macOS), FRIDAY creates the directory
with user-only permissions (``0o700``), applied via explicit
``chmod`` after creation so the result is independent of the
process umask. On Windows, FRIDAY does not set explicit ACLs —
the applied ACL depends on the Python version:

- **Python 3.11.0–3.11.9 and 3.12.0–3.12.3:** the new directory
  inherits the parent directory's ACL.
- **Python 3.11.10+ and 3.12.4+:** ``Path.mkdir`` applies an ACL
  granting access to the current user and administrators.

Mode bits passed to ``mkdir`` do not map to NTFS ACLs on any
Windows Python version.

Delete the directory to wipe FRIDAY's memory.

---

## Development

Setup for working on the `agent/` package, its tests and CI.

```bash
# 1. Install FRIDAY plus dev tooling in editable mode.
#    Runtime deps come from agent/requirements.txt via pyproject's
#    dynamic dependencies; the [dev] extra adds pytest, coverage, ruff, pre-commit.
pip install -e ".[dev]"

# 2. Install pre-commit hooks (once per clone). Ruff (check + format) and
#    trailing-whitespace / end-of-file fixes then run automatically on every commit.
pre-commit install

# 3. Run the test suite.
pytest

# 4. Run with coverage (mirrors CI; floor is 60%).
pytest --cov=agent --cov-report=term-missing
```

GitHub Actions runs the same `lint` (ruff check + format check) and `test` (pytest + coverage) jobs on every push and pull request against `main`.

---

## Progress

FRIDAY is built in tiers. Each one has to work on its own before the next starts.

| Tier | What it adds | Status |
|---|---|---|
| 1 | Text conversation with streaming | Done |
| 2 | Tests, CI and decision records | Done |
| 3 | Voice and push-to-talk | Done |
| 4a | Interrupting a reply | Working, one issue open |
| 4 | Long-term memory and context | Working, one issue open |
| 5 | Canvas, stocks and commute tools | Working, two issues open |
| 6 | Speaking up first, on a schedule | In progress |
| 7 | Asking before any action that matters | Planned |
| 8 | Playbooks for multi-step routines | Planned |
| 9 | Reading from [MoneyFlow](https://github.com/pdonepud/MoneyFlow) | Planned |
| 10 | A visual interface | Planned |

FRIDAY can only read and answer today. It can't send messages, trade, or change files.

The first version was a Gemini-powered desktop dashboard. Its code is still in `modules/`, `server/`, `ui/` and
`friday.py`, but it is no longer developed.

## License

[MIT](LICENSE)

Built by [Preetam Donepudi](https://github.com/pdonepud).
