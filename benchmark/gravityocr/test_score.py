"""score.py's Markdown table conversion, on CPU: no OmniDocBench checkout, model or network needed."""
import re

import pytest
import score


def rows(md):
    html = score.md_table_to_html(md)
    return [re.findall(r"<td>(.*?)</td>", r) for r in re.findall(r"<tr>(.*?)</tr>", html)]


@pytest.mark.parametrize("md, want", [
    # a data row of dashes ("no value") is content; the separator is not
    ("| a | b |\n|---|---|\n| - | - |\n| 1 | 2 |", [["a", "b"], ["-", "-"], ["1", "2"]]),
    ("| a | b |\n|:-|-:|\n| 1 | 2 |\n| - | -- |", [["a", "b"], ["1", "2"], ["-", "--"]]),   # short separator
    ("|---|---|\n| - | - |\n| 1 | 2 |", [["-", "-"], ["1", "2"]]),          # no header row
    ("| - | - |\n|---|---|\n| 1 | 2 |", [["-", "-"], ["1", "2"]]),          # a header of dashes
])
def test_dash_rows_that_are_data_are_kept(md, want):
    assert rows(md) == want


@pytest.mark.parametrize("md, want", [
    ("| a | b |\n|---|---|\n| 1 | 2 |", [["a", "b"], ["1", "2"]]),
    ("|---|---|\n| 1 | 2 |", [["1", "2"]]),                                  # no header row
    ("|  |  |\n|---|---|\n| 1 | 2 |", [["1", "2"]]),                         # an empty header row
    ("| a |\n|---|\n| 1 |\n\n| b |\n|---|\n| 2 |", [["a"], ["1"], ["b"], ["2"]]),   # two tables, two separators
    ("|---|---|\n| a | b |\n|---|---|\n| 1 | 2 |\n|---|---|", [["a", "b"], ["1", "2"]]),     # rules around the rows
    ("| a | b |\n| c | d |\n|---|---|\n| 1 | 2 |", [["a", "b"], ["c", "d"], ["1", "2"]]),   # two header rows
    ("| a |\n|-|\n| 1 |\n\n| b |\n|-|\n| 2 |", [["a"], ["1"], ["b"], ["2"]]),         # short separators
    ("| a | b |\n| 1 | 2 |", [["a", "b"], ["1", "2"]]),                      # no separator
])
def test_separators_are_dropped(md, want):
    assert rows(md) == want


@pytest.mark.parametrize("compact, spaced, want", [
    ("||B|C|", "| |B|C|", ["", "B", "C"]),
    ("|A|B||", "|A|B| |", ["A", "B", ""]),
    ("||B||", "| |B| |", ["", "B", ""]),
])
def test_empty_edge_cells_are_kept(compact, spaced, want):
    header = "|a|b|c|\n|---|---|---|\n"
    assert rows(header + compact) == rows(header + spaced) == [["a", "b", "c"], want]


def test_text_without_a_table_is_returned_unchanged():
    assert score.md_table_to_html("no table here") == "no table here"


def test_to_md_summary():
    summary = {
        "protocol": "test",
        "by_task": {
            "text": {"n": 1, "Edit_dist": 0.25},
            "table": {"n": 2, "TEDS": 0.5},
            "formula": {"n": 1, "CDM": 1.0},
        },
        "by_source": {},
        "by_degradation": {},
        "by_kind": {},
        "by_lang": {
            "table/ko": {"n": 1, "mean": 0.25},
            "table/en": {"n": 1, "mean": 0.75},
        },
    }
    md = score.to_md(summary)
    assert "**Overall**" not in md
    assert "| text | 1 | Edit_dist=0.25 |" in md
    assert "| table | 2 | TEDS=0.5 |" in md
    assert "| formula | 1 | CDM=1.0 |" in md
    assert "| table/ko | 1 | 0.25 |" in md
    assert "| table/en | 1 | 0.75 |" in md

    summary["Overall"] = 75.0
    assert "**Overall** = mean(1 − text Edit_dist, table TEDS, formula CDM) × 100 = **75.0**" in score.to_md(summary)
