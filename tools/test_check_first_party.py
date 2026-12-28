"""Roster parsing for the first-party metrics check."""
import importlib.util
from pathlib import Path

spec = importlib.util.spec_from_file_location("check_first_party", Path(__file__).with_name("check_first_party.py"))
check_first_party = importlib.util.module_from_spec(spec)
spec.loader.exec_module(check_first_party)


def test_logins_preserves_order_and_skips_comments_and_blanks(monkeypatch, tmp_path):
    roster = tmp_path / "first-party.txt"
    roster.write_text("# team\n  zoe  \n\n   \n  # alumni\n\tamy\t\n")
    monkeypatch.setattr(check_first_party, "ROSTER", roster)

    assert check_first_party.logins() == ["zoe", "amy"]
