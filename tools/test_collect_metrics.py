"""CPU tests for the metrics collector's logic.

The live run against trida-stack returns no_data for the right reason -- there are no
external contributors yet -- which means the response-time path never executes. A metric
that is correctly empty and one that is broken look identical from the outside, so the
logic is tested here with synthetic data instead.
"""

import datetime as dt
import sys
import pathlib

import pytest

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
import collect_metrics as cm  # noqa: E402

UTC = dt.timezone.utc


def test_business_hours_skips_the_weekend():
    # Friday 09:00 -> Monday 09:00 is 72 clock hours but 24 business hours.
    fri = dt.datetime(2026, 10, 2, 9, 0, tzinfo=UTC)   # a Friday
    mon = dt.datetime(2026, 10, 5, 9, 0, tzinfo=UTC)   # the following Monday
    assert round(cm.business_hours(fri, mon)) == 24


def test_business_hours_within_one_weekday():
    a = dt.datetime(2026, 10, 1, 9, 0, tzinfo=UTC)
    b = dt.datetime(2026, 10, 1, 17, 30, tzinfo=UTC)
    assert round(cm.business_hours(a, b), 1) == 8.5


def test_business_hours_is_zero_when_end_precedes_start():
    a = dt.datetime(2026, 10, 1, 9, 0, tzinfo=UTC)
    assert cm.business_hours(a, a - dt.timedelta(hours=5)) == 0.0


def test_business_hours_splits_midnight_boundary_across_weekend():
    # Hourly stepping attributed the whole hour to cur.weekday(): Fri 23:30->Sat 00:30
    # returned 1.0h and Sun 23:30->Mon 00:30 returned 0.0h instead of 0.5h each.
    fri_late = dt.datetime(2026, 10, 2, 23, 30, tzinfo=UTC)
    sat_early = dt.datetime(2026, 10, 3, 0, 30, tzinfo=UTC)
    sun_late = dt.datetime(2026, 10, 4, 23, 30, tzinfo=UTC)
    mon_early = dt.datetime(2026, 10, 5, 0, 30, tzinfo=UTC)
    assert cm.business_hours(fri_late, sat_early) == 0.5
    assert cm.business_hours(sun_late, mon_early) == 0.5
    assert cm.business_hours(fri_late, mon_early) == 1.0
    assert cm.business_hours(sat_early, sun_late) == 0.0
    assert cm.business_hours(fri_late, fri_late) == 0.0
    # Splitting across midnight must not introduce float drift at the 48h SLA boundary.
    mon_02 = dt.datetime(2026, 9, 28, 0, 0, 2, tzinfo=UTC)
    wed_02 = dt.datetime(2026, 9, 30, 0, 0, 2, tzinfo=UTC)
    assert cm.business_hours(mon_02, wed_02) == 48.0


def test_bot_detection():
    assert cm.is_bot({"type": "Bot", "login": "dependabot"})
    assert cm.is_bot({"type": "User", "login": "renovate[bot]"})
    assert cm.is_bot(None)
    assert not cm.is_bot({"type": "User", "login": None})
    assert not cm.is_bot({"type": "User", "login": "a-person"})


def test_paginate_raises_instead_of_silently_truncating(monkeypatch):
    def exact_cap(path, params=None):
        return [{"n": i} for i in range(100)] if params["page"] <= cm.MAX_PAGES else []

    monkeypatch.setattr(cm, "gh", exact_cap)
    assert len(cm.paginate("/repos/o/r/issues")) == cm.MAX_PAGES * 100

    def over_cap(path, params=None):
        return [{"n": i} for i in range(100)] if params["page"] <= cm.MAX_PAGES else [{"n": 0}]

    monkeypatch.setattr(cm, "gh", over_cap)
    with pytest.raises(RuntimeError, match="exceeded"):
        cm.paginate("/repos/o/r/issues")

    monkeypatch.setattr(cm, "gh", lambda path, params=None: {"message": "bad"})
    with pytest.raises(RuntimeError, match="expected list"):
        cm.paginate("/repos/o/r/issues")


def test_parse_handles_github_z_suffix_and_none():
    assert cm.parse("2026-10-01T09:00:00Z") == dt.datetime(2026, 10, 1, 9, 0, tzinfo=UTC)
    assert cm.parse(None) is None


def test_first_human_response_ignores_bots_and_the_author(monkeypatch):
    author = "reporter"
    comments = [
        {"user": {"type": "Bot", "login": "ci[bot]"}, "created_at": "2026-10-01T09:00:00Z"},
        {"user": {"type": "User", "login": author}, "created_at": "2026-10-01T10:00:00Z"},
        {"user": {"type": "User", "login": "maintainer"}, "created_at": "2026-10-01T12:00:00Z"},
        {"user": {"type": "User", "login": "other"}, "created_at": "2026-10-01T15:00:00Z"},
    ]
    monkeypatch.setattr(cm, "paginate", lambda path, params=None: comments)
    got = cm.first_human_response("o/r", 1, author, is_pr=False)
    # The bot at 09:00 and the author's own reply at 10:00 are not responses.
    assert got == dt.datetime(2026, 10, 1, 12, 0, tzinfo=UTC)


def test_first_human_response_is_none_when_only_bots_and_author(monkeypatch):
    monkeypatch.setattr(cm, "paginate", lambda path, params=None: [
        {"user": {"type": "Bot", "login": "ci[bot]"}, "created_at": "2026-10-01T09:00:00Z"},
        {"user": {"type": "User", "login": "reporter"}, "created_at": "2026-10-01T10:00:00Z"},
    ])
    assert cm.first_human_response("o/r", 1, "reporter", is_pr=False) is None


def test_first_human_response_does_not_drop_loginless_replies(monkeypatch):
    monkeypatch.setattr(cm, "paginate", lambda path, params=None: [
        {"user": {"type": "User", "login": None}, "created_at": "2026-10-01T12:00:00Z"},
    ])
    assert cm.first_human_response("o/r", 1, "", is_pr=False) == dt.datetime(2026, 10, 1, 12, 0, tzinfo=UTC)
    assert cm.first_human_response("o/r", 1, None, is_pr=False) == dt.datetime(2026, 10, 1, 12, 0, tzinfo=UTC)


def test_p90_is_nearest_rank():
    # Nearest-rank: p90 of 1..10 is the 9th value.
    assert cm.percentile([float(x) for x in range(1, 11)], 0.90) == 9.0


def test_p90_does_not_under_report_on_fractional_ranks():
    # Regression: the original int(n*q)-1 returned the 4th value here instead of the
    # 5th, quietly understating the tail the metric exists to expose.
    assert cm.percentile([1.0, 2.0, 3.0, 4.0, 100.0], 0.90) == 100.0
    assert cm.percentile([1.0, 2.0, 3.0], 0.90) == 3.0


def test_percentile_handles_a_single_value():
    assert cm.percentile([7.0], 0.90) == 7.0


# --- period labelling -------------------------------------------------------
# Two periods of the SAME measurement is what Lv3 asks for, so the boundary that
# decides which snapshot a run lands in is worth pinning down.

def test_period_is_the_iso_week():
    d = dt.datetime(2026, 10, 13, 12, 0, tzinfo=UTC)   # Tuesday
    assert cm.default_period(d) == "2026-W42"


def test_period_rolls_over_at_monday_midnight_kst():
    # Monday 00:00 KST is Sunday 15:00 UTC.
    before = dt.datetime(2026, 10, 18, 14, 59, tzinfo=UTC)
    after = dt.datetime(2026, 10, 18, 15, 0, tzinfo=UTC)
    assert cm.default_period(before) == "2026-W42"
    assert cm.default_period(after) == "2026-W43"


def test_scheduled_runs_keep_their_labels_across_the_schedule_change():
    # Before #54 the run fired Monday 01:20 UTC; after it, Monday 07:17 KST = Sunday 22:17 UTC.
    # Labelled in UTC, the first post-change run (Sunday 2026-11-01 UTC) repeated 2026-W44.
    assert cm.default_period(dt.datetime(2026, 10, 13, 7, 26, tzinfo=UTC)) == "2026-W42"   # recorded W42
    assert cm.default_period(dt.datetime(2026, 10, 26, 8, 35, tzinfo=UTC)) == "2026-W44"   # recorded W44
    assert cm.default_period(dt.datetime(2026, 11, 1, 22, 19, tzinfo=UTC)) == "2026-W45"   # Monday 11-02 KST
    assert cm.default_period(dt.datetime(2026, 11, 8, 22, 17, tzinfo=UTC)) == "2026-W46"   # the next run


def test_period_week_is_zero_padded():
    # 2026-W5 would sort after 2026-W42 as a string; the pad is load-bearing.
    d = dt.datetime(2026, 2, 2, 12, 0, tzinfo=UTC)
    assert cm.default_period(d) == "2026-W06"
    assert "W06" in cm.default_period(d)


def test_period_uses_the_iso_year_not_the_calendar_year():
    # 2027-01-01 is a Friday that still belongs to ISO week 53 of 2026. Labelling it
    # by the calendar year gives "2027-W53", a week that does not exist, and the
    # period would sort away from the snapshot taken three days earlier.
    d = dt.datetime(2027, 1, 1, 12, 0, tzinfo=UTC)
    assert cm.default_period(d) == "2026-W53"

    # ...and 2025-12-29, a Monday, is already ISO week 1 of 2026.
    d2 = dt.datetime(2025, 12, 29, 12, 0, tzinfo=UTC)
    assert cm.default_period(d2) == "2026-W01"


# --- the internal series ----------------------------------------------------

def test_internal_series_is_never_a_rate():
    """The external no-response RATE is meaningful; an internal one is not.

    Most first-party items are a maintainer opening and merging their own work, which
    never waited for anyone. Reporting that as a percentage produces a large number
    that reads as neglect. The snapshot must carry a count instead -- this test exists
    so a future edit cannot quietly reintroduce the rate.
    """
    src = (pathlib.Path(__file__).resolve().parent / "collect_metrics.py").read_text()
    assert "closed_without_an_outside_response" in src
    assert "M-102_no_response_rate_pct" not in src


# --- population split ---------------------------------------------------------
# The split decides which series an item lands in, so a silent change to it
# invalidates the comparison between periods that Lv3 is asking for.

def test_first_party_comes_from_the_roster_not_an_api():
    """Both API routes fail from a workflow because org membership here is private.

    /collaborators shows GITHUB_TOKEN only DIRECT collaborators; author_association
    reports MEMBER only when membership is visible. Collected in Actions, both called
    32 of our own items outside contributions, from a single account.
    """
    src = (pathlib.Path(__file__).resolve().parent / "collect_metrics.py").read_text()
    # Strip comments: both endpoints are named there, explaining why they are not used.
    code = "\n".join(l.split("#", 1)[0] for l in src.splitlines())
    assert "first-party.txt" in code
    assert "/collaborators" not in code
    assert "author_association" not in code


def test_the_roster_is_present_and_parses():
    roster = pathlib.Path(__file__).resolve().parent.parent / "docs/metrics/first-party.txt"
    names = [
        l.strip() for l in roster.read_text().splitlines()
        if l.strip() and not l.lstrip().startswith("#")
    ]
    assert names, "roster is empty"
    assert all(" " not in n for n in names), "a login cannot contain a space"
    assert len(names) == len(set(names)), "duplicate login"
