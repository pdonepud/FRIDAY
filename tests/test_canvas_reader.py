"""Tests for the typed Canvas reader (``agent/playbooks/canvas.py``, #167).

``tests/test_canvas.py`` covers the feed format through the tool. These
cover what jobs use: IDs, completeness, and parsing off the event loop.
"""

from __future__ import annotations

import json
import os
import random
import subprocess
import sys
import textwrap
import threading
from datetime import UTC, date, datetime
from pathlib import Path

import pytest

from agent.playbooks import canvas
from agent.playbooks.canvas import CanvasUnreadableError
from agent.tools import ToolUpstreamError
from agent.tools.canvas import FEED_URL_ENV, CanvasDueSoon
from tests.network_guard import DEAD_URL
from tests.test_canvas import _NOW, _URL, ESSAY, LAB, ask_ok, calendar, event, serving

_REPO_ROOT = Path(__file__).resolve().parents[1]


async def read(*events: str, end: str = "END:VCALENDAR\r\n"):
    tool = CanvasDueSoon(_URL, transport=serving(calendar(*events, end=end)), now=lambda: _NOW)
    try:
        return await tool.read({})
    finally:
        await tool.aclose()


async def read_one(*args: str):
    [item] = (await read(event(*args))).items
    return item


# --- records and IDs -----------------------------------------------------


async def test_records_carry_everything_a_job_needs():
    reading = await read(LAB, ESSAY)
    assert reading.complete
    assert reading.retrieved_at == _NOW
    lab, essay = reading.items
    assert (lab.title, lab.course, lab.status) == ("Lab 4", "CSE 30-01", "unknown")
    assert lab.url == "https://canvas.ucsc.edu/courses/42/assignments/7"
    assert (lab.due, lab.date_only) == (date(2026, 12, 28), True)
    assert (essay.due, essay.date_only) == (datetime(2026, 12, 30, 1, 0, tzinfo=UTC), False)


async def test_same_deadline_keeps_its_ids_across_fetches():
    first = await read_one("assignment-7", "Lab 4 [CSE 30]", "20261230T010000Z")
    edited = await read_one("assignment-7", "Lab 4 (revised) [CSE 30]", "20261230T010000Z")
    assert first.title != edited.title
    assert first.source_id == edited.source_id == "event-assignment-7"
    assert first.deadline_id == edited.deadline_id


@pytest.mark.parametrize(
    ("start", "expected"),
    [
        # 11:59 PM Pacific is 07:59 UTC in winter and 06:59 in summer.
        ("20261228", "event-assignment-7@2026-12-29T07:59"),
        ("20260701", "event-assignment-7@2026-07-02T06:59"),
        ("20261230T010000Z", "event-assignment-7@2026-12-30T01:00"),
        ("20261230T010059Z", "event-assignment-7@2026-12-30T01:00"),
    ],
    ids=["date_pst", "date_pdt", "timed", "seconds_dropped"],
)
async def test_deadline_id_is_the_job_stores_reminder_key(start, expected):
    """The exact text: #165 keys its one reminder per deadline on it."""
    assert (await read_one("assignment-7", "Lab [A]", start)).deadline_id == expected


@pytest.mark.parametrize(
    ("day", "timed"),
    [("20261228", "20261229T075900Z"), ("20260701", "20260702T065900Z")],
    ids=["pst", "pdt"],
)
async def test_date_that_gains_its_time_is_the_same_deadline(day, timed):
    bare = await read_one("assignment-7", "Lab [A]", day)
    later = await read_one("assignment-7", "Lab [A]", timed)
    assert (bare.date_only, later.date_only) == (True, False)
    assert bare.due_at == later.due_at
    assert bare.deadline_id == later.deadline_id


async def test_moved_deadline_is_a_new_one_from_the_same_source():
    before = await read_one("assignment-7", "Lab [A]", "20261228")
    after = await read_one("assignment-7", "Lab [A]", "20261229")
    assert before.source_id == after.source_id
    assert before.deadline_id != after.deadline_id


@pytest.mark.parametrize(
    "uid", ["assignment-7", "assignment-override-12", "sub-assignment-3", "assignment-" + "9" * 30]
)
async def test_canvas_uids_are_kept(uid):
    assert (await read_one(uid, "Lab [A]", "20261228")).source_id == f"event-{uid}"


@pytest.mark.parametrize("tail", ["7 https://evil.example/x", "x" * 5000, "", "٧"])
async def test_other_uids_become_a_stable_hash(tail):
    """The job store refuses a URL or a long text as an ID."""
    first = await read_one(f"assignment-{tail}", "Lab [A]", "20261228")
    again = await read_one(f"assignment-{tail}", "Lab [A]", "20261228")
    other = await read_one(f"assignment-{tail}!", "Lab [A]", "20261228")
    assert first.source_id == again.source_id != other.source_id
    assert first.source_id.startswith("event-sha256-")
    assert len(first.source_id) == len("event-sha256-") + 64


# --- completeness --------------------------------------------------------


async def test_unrecognised_entry_does_not_hide_real_deadlines():
    """Incomplete means "there may be more", never "nothing is due"."""
    odd = event("quiz-5", "Something new [CSE 30]", "20261228")
    reading = await read(LAB, odd, ESSAY)
    assert not reading.complete
    assert (reading.unrecognised, reading.gaps) == (1, ())
    assert [item.title for item in reading.items] == ["Lab 4", "Essay draft"]

    content = await ask_ok(LAB, odd, ESSAY)
    assert '"Lab 4"' in content
    assert '"Essay draft"' in content
    assert "Nothing due" not in content


@pytest.mark.parametrize(
    ("events", "end"),
    [
        ((LAB, event("assignment-1", "Bad date [A]", "20269999")), "END:VCALENDAR\r\n"),
        ((LAB, ESSAY[:60]), ""),
        ((LAB.replace("END:VEVENT", "RRULE:FREQ=WEEKLY\r\nEND:VEVENT"),), "END:VCALENDAR\r\n"),
    ],
    ids=["unreadable", "cut", "repeating"],
)
async def test_every_gap_makes_it_incomplete_and_keeps_the_items(events, end):
    reading = await read(*events, end=end)
    assert not reading.complete
    assert [item.title for item in reading.items] == ["Lab 4"]


@pytest.mark.parametrize("start", ["99991231", "00010101T000000Z"], ids=["date", "timed"])
async def test_due_time_out_of_range_is_unreadable_and_keeps_the_others(start):
    """The date's 11:59 PM is past year 9999 in UTC; the time is before year 1 in Pacific."""
    reading = await read(event("assignment-9", "Far off [A]", start), LAB)
    assert not reading.complete
    assert reading.gaps == ("1 feed entries couldn't be read",)
    assert [item.deadline_id for item in reading.items] == ["event-assignment-7@2026-12-29T07:59"]


@pytest.mark.parametrize(
    ("start", "expected"),
    [
        ("99991230", "event-assignment-9@9999-12-31T07:59"),
        ("99991231T235959Z", "event-assignment-9@9999-12-31T23:59"),
    ],
    ids=["date", "timed"],
)
async def test_last_due_time_in_range_is_accepted(start, expected):
    reading = await read(event("assignment-9", "Far off [A]", start), LAB)
    assert reading.complete
    assert [item.deadline_id for item in reading.items] == [
        expected,
        "event-assignment-7@2026-12-29T07:59",
    ]


async def test_failures_are_typed():
    with pytest.raises(CanvasUnreadableError, match="didn't return a calendar"):
        await CanvasDueSoon(_URL, transport=serving(b"<html>")).read({})
    with pytest.raises(ToolUpstreamError) as caught:
        await CanvasDueSoon(_URL, transport=serving(status=404)).read({})
    assert caught.value.code == 404


# --- parsing off the event loop ------------------------------------------


async def test_parsing_runs_in_another_thread(monkeypatch):
    threads = []
    real = canvas._parse_feed

    def _parse(body, host):
        threads.append(threading.current_thread())
        return real(body, host)

    monkeypatch.setattr(canvas, "_parse_feed", _parse)
    assert (await read(LAB)).items
    [thread] = threads
    assert thread is not threading.current_thread()


def test_pieces_give_the_same_lines_as_one_pass(monkeypatch):
    rng = random.Random(167)
    parts = [b"\r", b"\n", b"\r\n", b" ", b"\t", b"a", b"\xc3", b"\xa9", b"\n ", b"\r\n\t"]
    for _ in range(5000):
        body = b"".join(rng.choices(parts, k=rng.randrange(30)))
        monkeypatch.setattr(canvas, "_PIECE_BYTES", rng.randrange(6))
        whole = canvas._FOLD.sub(b"", body).splitlines()
        assert list(canvas._unfolded_lines(body)) == whole, body


def test_a_large_feed_is_split_into_pieces():
    """One call over the whole body would hold the GIL throughout."""
    body = b"x" * 70 + b"\r\n"
    sizes = []

    class _Fold:
        def sub(self, _new, piece):
            sizes.append(len(piece))
            return piece

    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(canvas, "_FOLD", _Fold())
        assert len(list(canvas._unfolded_lines(body * 5000))) == 5000
    assert max(sizes) <= canvas._PIECE_BYTES + len(body)


# --- Ctrl+C while a large feed is parsed ---------------------------------

# Text mode, where one Ctrl+C during a reply ends the session. The real
# tool parses a real 5 MB feed; only its transport and Claude are replaced.
_CHILD = textwrap.dedent(
    """
    import asyncio
    import builtins
    import runpy
    import signal
    import sys
    import time
    from pathlib import Path

    repo_root, data_dir = sys.argv[1], Path(sys.argv[2])
    sys.path.insert(0, repo_root)

    from tests.network_guard import install_in_child

    install_in_child()

    import httpx

    import agent.context
    import agent.loop
    import agent.memory
    import agent.paths
    import agent.playbooks.canvas as reader
    import agent.session
    import agent.tools.canvas as tool
    from agent.events import TextDelta, TurnEnd
    from tests.test_canvas import calendar, event

    def _patch(owner, name, value):
        if not hasattr(owner, name):
            sys.exit(f"{owner!r} has no {name!r}; update the patch")
        setattr(owner, name, value)

    one = event("assignment-1000000", "Homework [CSE 30]", "20270115")
    feed = calendar(one * (4_900_000 // len(one)))
    assert 4_800_000 < len(feed) <= reader.MAX_FEED_BYTES

    pressed_at = 0.0

    def _press():
        global pressed_at
        pressed_at = time.monotonic()
        print("<press>", flush=True)
        signal.raise_signal(signal.SIGINT)

    async def _noop(*_args, **_kwargs):
        return None

    turn = 0

    async def _stream_turn(_messages, _system, registry):
        global turn
        turn += 1
        if turn == 2:
            loop = asyncio.get_running_loop()
            real = reader._parse_feed

            def _parse(body, host):
                loop.call_soon_threadsafe(_press)
                found = real(body, host)
                print(f"<parsed {len(found.items) > 10_000}>", flush=True)
                return found

            _patch(reader, "_parse_feed", _parse)
            await registry.dispatch("canvas_due_soon", {})
            print("<reply went on>", flush=True)
        yield TextDelta("Answer.")
        yield TurnEnd("end_turn")

    for module in (agent.paths, agent.memory, agent.session):
        _patch(module, "get_data_dir", lambda: data_dir)
    _patch(tool, "AsyncHTTPTransport", lambda: httpx.MockTransport(
        lambda _request: httpx.Response(200, content=feed)))
    _patch(agent.memory, "classify_turn_for_memory", _noop)
    _patch(agent.loop, "warm_encoder", _noop)
    _patch(agent.context, "_encoder_available", False)
    _patch(agent.loop, "stream_turn", _stream_turn)
    builtins.input = lambda *_args: "question"

    sys.argv = ["agent", "--text"]
    try:
        runpy.run_module("agent", run_name="__main__")
    finally:
        print(f"<exit after {time.monotonic() - pressed_at:.2f}>", flush=True)
    """
)


def test_one_ctrl_c_during_a_5_mb_parse_exits_cleanly(tmp_path):
    """Shutdown waits for the parse thread, well inside the 10 s hold."""
    env = {
        **os.environ,
        "ANTHROPIC_BASE_URL": DEAD_URL,
        "ANTHROPIC_API_KEY": "test-key",
        FEED_URL_ENV: _URL,
    }
    result = subprocess.run(
        [sys.executable, "-I", "-c", _CHILD, str(_REPO_ROOT), str(tmp_path)],
        capture_output=True,
        encoding="utf-8",
        env=env,
        timeout=100,
        check=False,
    )
    detail = f"stdout={result.stdout!r} stderr={result.stderr!r}"
    assert "Traceback" not in result.stderr, detail
    assert "KeyboardInterrupt" not in result.stderr, detail
    assert result.returncode == 0, detail

    out = result.stdout
    assert out.count("<press>") == out.count("[goodbye]") == out.count("<parsed True>") == 1, detail
    # The press got through while the parse was still running.
    assert out.index("<press>") < out.index("<parsed True>") < out.index("<exit after"), detail
    assert "<reply went on>" not in out, detail
    assert float(out.split("<exit after ")[1].split(">")[0]) < 10, detail

    session = json.loads((tmp_path / "session.json").read_text(encoding="utf-8"))
    assert [turn["content"] for turn in session["turns"]][:2] == ["question", "Answer."]


def test_the_reader_cannot_reach_the_network_by_itself():
    """Its transport is always supplied, so the guard on the tool covers it."""
    assert not hasattr(canvas, "AsyncHTTPTransport")
    with pytest.raises(TypeError, match="open_transport"):
        canvas.CanvasFeed(_URL, now=lambda: _NOW)
