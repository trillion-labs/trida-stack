"""Check which replies count as answers to stale issues."""

import importlib.util
from pathlib import Path

import pytest

spec = importlib.util.spec_from_file_location("notify_stale", Path(__file__).with_name("notify_stale.py"))
notify_stale = importlib.util.module_from_spec(spec)
spec.loader.exec_module(notify_stale)


@pytest.mark.parametrize(
    ("users", "expected"),
    [
        pytest.param([], False, id="no-comments"),
        pytest.param([{"login": "alice"}], False, id="author-only"),
        pytest.param([{"login": "ci", "type": "Bot"}], False, id="bot-type"),
        pytest.param([{"login": "ci[bot]"}], False, id="bot-login"),
        pytest.param([{"login": "alice"}, {"login": "ci[bot]"}, {"login": "bob"}], True, id="human-reply"),
    ],
)
def test_answered_by_someone_else(monkeypatch, users, expected):
    comments = [{"user": user} for user in users]
    monkeypatch.setattr(notify_stale, "gh", lambda path, params=None: comments)

    assert notify_stale.answered_by_someone_else("owner/repo", 42, "alice") is expected
