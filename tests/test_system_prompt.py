"""Tests for the registry-driven system prompt (ADR-0008 Decision 11)."""

from __future__ import annotations

from pathlib import Path

from agent.system_prompt import build_system_prompt
from agent.tools import ToolRegistry
from agent.tools.canvas import FEED_URL_ENV, canvas_tools

_AGENT_MD = Path(__file__).resolve().parents[1] / "AGENT.md"
_ENV = {FEED_URL_ENV: "https://canvas.ucsc.edu/feeds/calendars/user_FAKE.ics"}

_ETIQUETTE = """\
When FRIDAY needs a tool to answer, a brief acknowledgement feels
natural before the call lands — "Let me check," "One sec," "Pulling
that up now" — and nothing at all when the question is fast enough
that filler would just be in the way. Once the result comes back,
answer plainly; don't narrate the tool call itself. If the request
needs something outside the current toolset (sending messages,
placing trades, deleting files), acknowledge it and say it isn't
wired up yet."""


def _section(heading: str) -> str:
    text = _AGENT_MD.read_text(encoding="utf-8")
    return text.split(f"## {heading}\n", 1)[1].split("\n## ", 1)[0].strip()


def test_no_tools_prompt_claims_none():
    prompt = build_system_prompt(ToolRegistry([]))
    assert "You have no tools connected in this session." in prompt
    assert "say it isn't wired up yet" in prompt
    assert _ETIQUETTE not in prompt
    assert "Let me check" not in prompt


def test_one_tool_prompt_quotes_the_etiquette_and_names_no_tool():
    registry = ToolRegistry(canvas_tools(_ENV), _ENV)
    assert registry.names() == ["canvas_due_soon"]
    prompt = build_system_prompt(registry)
    assert _ETIQUETTE in prompt
    assert "no tools" not in prompt
    assert "canvas" not in prompt.lower()


def test_quoted_sections_match_agent_md():
    """AGENT.md is the source; an edit there must be mirrored."""
    assert _section("Tool etiquette") == _ETIQUETTE
    assert _section("Personality") in build_system_prompt(ToolRegistry([]))


def test_stale_text_mode_claim_is_gone():
    prompt = build_system_prompt(ToolRegistry([]))
    assert "Tier 1" not in prompt
    assert "text-only" not in prompt
    assert "by voice or in a text terminal" in prompt
