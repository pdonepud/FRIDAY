"""What a scheduled job may do with the tools (ADR-0011 Decision 8).

A job reads through one :class:`JobAccess` per run. The registry decides
whether a tool may be used and applies its time limit, as it does for
Claude's calls. This adds the limit on external requests.

Requests are counted by a hook on the HTTP client, so every one counts,
wherever in the reader it is made. The budget is a context variable: it
follows the job's own tasks, and a conversation using the same client at
the same time is not affected.
"""

from __future__ import annotations

from collections.abc import Mapping
from contextvars import ContextVar
from typing import TYPE_CHECKING, Any, Final

from agent.tools._errors import ToolRefusedError
from agent.tools._registry import ToolRegistry, _cap_content, within_time_limit

if TYPE_CHECKING:
    import httpx

__all__ = ["JobAccess", "count_request"]

#: External requests one run of a job may make.
_MAX_REQUESTS: Final[int] = 3


class _Budget:
    """The requests of one run. Remembers a refusal, in case it is caught."""

    def __init__(self) -> None:
        self.tool = ""
        self._used = 0
        self._refused: str | None = None

    def spend(self) -> None:
        if self._used >= _MAX_REQUESTS:
            self._refused = self.tool
            self.check()
        self._used += 1

    def check(self) -> None:
        if self._refused is not None:
            raise ToolRefusedError(self._refused, "too_many_requests")


_budget: ContextVar[_Budget | None] = ContextVar("job_request_budget", default=None)


async def count_request(_request: httpx.Request) -> None:
    """httpx request hook: count one request, or refuse it before it is sent.

    Does nothing outside a job.
    """
    budget = _budget.get()
    if budget is not None:
        budget.spend()


class JobAccess:
    """One run's way to the tools. Make a new one for each run.

    Once a request has been refused, every later call raises too, so a
    reader or a job that catches the refusal can't finish normally.
    """

    def __init__(self, registry: ToolRegistry) -> None:
        self._registry = registry
        self._requests = _Budget()

    async def read(self, name: str, inp: Mapping[str, Any] | None = None) -> Any:
        """Return the typed records of tool ``name``.

        Raises :class:`~agent.tools.ToolRefusedError` if a job may not use
        it, and otherwise whatever the reader raised. Nothing is logged here,
        because an exception's text can quote a source.
        """
        self._requests.check()
        tool = self._registry.admit(name, for_job=True)
        self._requests.tool = name
        token = _budget.set(self._requests)
        try:
            records = await within_time_limit(tool.spec, tool.read(inp or {}))
        except Exception:
            self._requests.check()
            raise
        finally:
            _budget.reset(token)
        self._requests.check()
        return records

    def finish(self, text: str) -> str:
        """Return the run's whole output, cut to the cap for tool results."""
        self._requests.check()
        return _cap_content(text)
