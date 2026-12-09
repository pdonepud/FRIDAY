"""``agent.tools`` public surface (ADR-0008).

Re-exports only. Implementation lives in :mod:`agent.tools._registry`
and :mod:`agent.tools._errors`. Concrete tools (Canvas, stocks,
traffic) will land as sibling modules once this scaffolding is in.

By ADR-0008 Decision 2, nothing in :mod:`agent.tools` imports from
:mod:`agent.claude` — the seam calls into the registry, never the
other way, so a future refactor of the seam cannot pull tool
implementations into Anthropic-specific shapes.
"""

from __future__ import annotations

from agent.tools._errors import (
    ToolError,
    ToolInputError,
    ToolRateLimitError,
    ToolRoundInvariantError,
    ToolTransportError,
    ToolUpstreamError,
)
from agent.tools._registry import Tool, ToolRegistry, ToolResult, ToolSpec

__all__ = [
    "Tool",
    "ToolError",
    "ToolInputError",
    "ToolRateLimitError",
    "ToolRegistry",
    "ToolResult",
    "ToolRoundInvariantError",
    "ToolSpec",
    "ToolTransportError",
    "ToolUpstreamError",
]
