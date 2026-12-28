"""No test may reach the real data dir (#149).

``run()`` saves the session on exit, so a test that resolved the real
``session.json`` would overwrite the user's conversation. The guard is
``data_dir_sentinel`` and ``_isolated_data_dir`` in ``tests/conftest.py``.
"""

from __future__ import annotations

import json

import pytest

import agent.loop
import agent.memory
import agent.memory_cli
import agent.paths
import agent.session
import agent.tools.stocks
from tests.conftest import _point_data_dir_at


def _script_run(monkeypatch):
    """Real ``run()`` in text mode with nothing typed. Only the encoder
    and ``.env`` are stubbed: every path is resolved for real."""

    async def _noop():
        return None

    def _eof(_prompt):
        raise EOFError

    monkeypatch.setattr("sys.argv", ["agent", "--text"])
    monkeypatch.setenv("ANTHROPIC_API_KEY", "test-key")
    monkeypatch.setattr("agent.loop.load_dotenv", lambda: None)
    monkeypatch.setattr("agent.loop.warm_encoder", _noop)
    monkeypatch.setattr("builtins.input", _eof)


async def test_run_only_touches_the_tests_own_data_dir(monkeypatch, tmp_path):
    # First, so a broken guard fails here and not after a real write.
    for path in (
        agent.paths.get_data_dir(),
        agent.tools.stocks.get_data_dir(),
        agent.loop.default_session_path(),
        agent.loop.default_memory_db_path(),
        agent.memory.default_memory_db_path(),
        agent.memory_cli.default_session_path(),
        agent.session.default_session_path(),
    ):
        assert path.is_relative_to(tmp_path)

    _script_run(monkeypatch)
    assert await agent.loop.run() == 0

    saved = agent.session.default_session_path()
    assert json.loads(saved.read_text(encoding="utf-8")) == {"version": 1, "turns": []}
    assert agent.memory.default_memory_db_path().exists()


async def test_run_without_its_own_data_dir_raises(monkeypatch, data_dir_sentinel):
    """What a ``run()`` outside the per-test fixture hits."""
    before = data_dir_sentinel.read_bytes()
    _point_data_dir_at(monkeypatch, data_dir_sentinel)
    _script_run(monkeypatch)
    with pytest.raises(NotADirectoryError):
        await agent.loop.run()
    assert data_dir_sentinel.read_bytes() == before


@pytest.fixture(scope="module")
def module_data_dir_error():
    """Module fixtures run before the per-test data dir is set."""
    with pytest.raises(NotADirectoryError) as caught:
        agent.paths.get_data_dir()
    return caught


def test_module_fixtures_get_the_sentinel(module_data_dir_error, data_dir_sentinel):
    assert str(data_dir_sentinel) in str(module_data_dir_error.value)
