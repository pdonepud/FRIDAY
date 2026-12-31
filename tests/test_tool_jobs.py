"""Tests for the limits on scheduled jobs (``agent/tools/_jobs.py``, #167)."""

from __future__ import annotations

import asyncio
import logging

import httpx
import pytest

from agent.context import _count_tokens
from agent.playbooks.canvas import CanvasReading
from agent.tools import (
    JobAccess,
    ToolError,
    ToolRefusedError,
    ToolRegistry,
    ToolResult,
    ToolSpec,
    ToolTimeLimitError,
    ToolTransportError,
)
from agent.tools._jobs import count_request
from agent.tools._registry import _TOOL_RESULT_CAP_TOKENS
from agent.tools.canvas import FEED_URL_ENV, CanvasDueSoon, canvas_tools
from agent.tools.commute import CommuteDeparture
from agent.tools.stocks import StockQuote
from tests.test_canvas import _ENV, _NOW, _SECRET, _URL, LAB, calendar


def spec(**changes) -> ToolSpec:
    fields = {"timeout_s": 5.0, "read_only": True, **changes}
    return ToolSpec("fake", "a fake", {"type": "object"}, **fields)


class _RunOnly:
    """A tool for Claude only."""

    def __init__(self, tool_spec: ToolSpec) -> None:
        self.spec = tool_spec
        self.calls: list[str] = []

    async def run(self, inp) -> ToolResult:
        self.calls.append("run")
        return ToolResult("ran")


class _Fake(_RunOnly):
    """One that jobs may read, if its spec allows. ``read`` calls ``impl``."""

    def __init__(self, impl=None, **changes) -> None:
        super().__init__(spec(**changes))
        self._impl = impl

    async def read(self, inp):
        self.calls.append("read")
        return await self._impl() if self._impl else "records"


class _Site:
    """A counted HTTP client, and the requests that reached its transport."""

    def __init__(self) -> None:
        self.sent = 0

        def _handle(_request):
            self.sent += 1
            return httpx.Response(200)

        self._client = httpx.AsyncClient(
            transport=httpx.MockTransport(_handle), event_hooks={"request": [count_request]}
        )

    async def get(self, times: int = 1) -> str:
        for _ in range(times):
            await self._client.get("https://source.example/")
        return "records"


def access(tool) -> JobAccess:
    return JobAccess(ToolRegistry([tool], {}))


async def refusal(call) -> str:
    with pytest.raises(ToolRefusedError) as caught:
        await call
    return caught.value.code


# --- which tools ---------------------------------------------------------


async def test_a_job_reads_typed_records():
    tool = _Fake()
    assert await access(tool).read("fake") == "records"
    assert tool.calls == ["read"]


@pytest.mark.parametrize(
    ("tool", "code"),
    [
        (_Fake(read_only=False), "not_read_only"),
        (_Fake(requires_confirmation=True), "needs_confirmation"),
        (_RunOnly(spec()), "no_typed_read"),
        (_Fake(required_env=("MISSING",)), "unavailable"),
    ],
    ids=["write", "confirmation", "no_typed_read", "not_set_up"],
)
async def test_other_tools_are_refused_without_being_called(tool, code):
    assert await refusal(access(tool).read("fake")) == code
    assert tool.calls == []


async def test_unregistered_tool_is_refused():
    assert await refusal(access(_Fake()).read("other")) == "unavailable"


@pytest.mark.parametrize("changes", [{"read_only": False}, {"requires_confirmation": True}])
async def test_dispatch_is_unchanged_by_the_job_rules(changes):
    """The confirmation gate for conversations is Tier 7."""
    tool = _RunOnly(spec(**changes))
    assert await ToolRegistry([tool], {}).dispatch("fake", {}) == ToolResult("ran")


@pytest.mark.parametrize("tool_type", [StockQuote, CommuteDeparture])
def test_tools_that_are_not_ready_for_jobs(tool_type):
    """Stocks is finance and doesn't use httpx. Commute gets its own PR."""
    assert not hasattr(tool_type, "read")


# --- three requests ------------------------------------------------------


async def test_three_requests_pass_and_the_fourth_is_never_sent():
    site = _Site()
    job = access(_Fake(lambda: site.get(3)))
    assert await job.read("fake") == "records"
    assert site.sent == 3
    assert await refusal(job.read("fake")) == "too_many_requests"
    assert site.sent == 3


async def test_requests_from_tasks_the_reader_starts_count_too():
    site = _Site()

    async def _fan_out():
        await asyncio.gather(*(site.get() for _ in range(4)))

    assert await refusal(access(_Fake(_fan_out)).read("fake")) == "too_many_requests"
    assert site.sent == 3


@pytest.mark.parametrize("then", ["returns", "raises"])
async def test_a_reader_cannot_hide_a_refusal(then):
    site = _Site()

    async def _swallow():
        try:
            await site.get(4)
        except Exception:
            if then == "raises":
                raise ToolTransportError("Source") from None
        return "looks fine"

    job = access(_Fake(_swallow))
    assert await refusal(job.read("fake")) == "too_many_requests"
    # Nor can a job that catches it.
    assert await refusal(job.read("fake")) == "too_many_requests"
    with pytest.raises(ToolRefusedError):
        job.finish("nothing is due")
    assert site.sent == 3


async def test_each_run_has_its_own_budget():
    site = _Site()
    registry = ToolRegistry([_Fake(lambda: site.get(3))], {})
    for _ in range(2):
        assert await JobAccess(registry).read("fake") == "records"
    assert site.sent == 6


async def test_conversations_have_no_request_limit():
    """Also not while a job is using the same client."""
    site = _Site()
    reading, release = asyncio.Event(), asyncio.Event()

    async def _slow():
        await site.get(3)
        reading.set()
        await release.wait()
        return "records"

    job = asyncio.create_task(access(_Fake(_slow)).read("fake"))
    await asyncio.wait_for(reading.wait(), 5)
    await site.get(5)
    release.set()
    assert await job == "records"
    await site.get(5)  # and none is left behind
    assert site.sent == 13


async def test_the_limit_ends_with_the_read():
    """Even for later requests made by the same task."""
    site = _Site()
    assert await access(_Fake(site.get)).read("fake") == "records"
    await site.get(5)
    assert site.sent == 6


# --- time, size, cancel --------------------------------------------------


async def test_a_read_is_limited_to_the_tools_timeout():
    job = access(_Fake(asyncio.Event().wait, timeout_s=0.05))
    with pytest.raises(ToolTimeLimitError):
        await asyncio.wait_for(job.read("fake"), 5)


async def test_a_readers_own_timeout_error_is_not_the_limit():
    async def _raise():
        raise TimeoutError

    with pytest.raises(TimeoutError):
        await access(_Fake(_raise)).read("fake")


def test_output_is_capped():
    job = JobAccess(ToolRegistry([], {}))
    assert job.finish("Lab 4 is due.") == "Lab 4 is due."
    capped = job.finish("An assignment is due soon. " * 1000)
    assert capped.endswith("[truncated]")
    assert _count_tokens(capped) <= _TOOL_RESULT_CAP_TOKENS


async def test_cancel_passes_through():
    started = asyncio.Event()

    async def _hang():
        started.set()
        await asyncio.Event().wait()

    call = asyncio.create_task(access(_Fake(_hang)).read("fake"))
    await asyncio.wait_for(started.wait(), 5)
    call.cancel()
    await asyncio.wait({call}, timeout=5)
    assert call.cancelled()


# --- with Canvas ---------------------------------------------------------


def _canvas_job(transport) -> JobAccess:
    tool = CanvasDueSoon(_URL, transport=transport, now=lambda: _NOW)
    return JobAccess(ToolRegistry([tool], _ENV))


async def test_canvas_reads_count():
    sent = []

    def _handle(request):
        sent.append(request)
        return httpx.Response(200, content=calendar(LAB))

    job = _canvas_job(httpx.MockTransport(_handle))
    for _ in range(3):
        reading = await job.read("canvas_due_soon")
        assert isinstance(reading, CanvasReading)
        assert [item.title for item in reading.items] == ["Lab 4"]
    assert await refusal(job.read("canvas_due_soon")) == "too_many_requests"
    assert len(sent) == 3


@pytest.mark.parametrize("env", [{}, {FEED_URL_ENV: "https://wrong.example/"}])
async def test_canvas_that_is_not_set_up_is_refused(env):
    job = JobAccess(ToolRegistry(canvas_tools(env), env))
    assert await refusal(job.read("canvas_due_soon")) == "unavailable"


@pytest.mark.parametrize(
    "outcome",
    [200, 404, httpx.ConnectError(f"{_URL} Lab 4"), RuntimeError(f"{_URL} Lab 4")],
    ids=str,
)
async def test_a_job_logs_no_feed_url_or_title(caplog, capsys, outcome):
    caplog.set_level(logging.DEBUG)

    def _handle(_request):
        if isinstance(outcome, Exception):
            raise outcome
        return httpx.Response(outcome, content=calendar(LAB))

    job = _canvas_job(httpx.MockTransport(_handle))
    if outcome == 200:
        await job.read("canvas_due_soon")
    else:
        with pytest.raises((ToolError, RuntimeError)):
            await job.read("canvas_due_soon")
    output = capsys.readouterr()
    everything = caplog.text + output.out + output.err
    assert _SECRET not in everything
    assert "Lab 4" not in everything
