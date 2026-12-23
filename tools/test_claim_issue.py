"""`/take` assigns one person per issue, one good first issue per person, one open help wanted issue at a time."""
import importlib.util
import json
from pathlib import Path
import sys

import pytest

spec = importlib.util.spec_from_file_location("claim_issue", Path(__file__).with_name("claim_issue.py"))
claim_issue = importlib.util.module_from_spec(spec)
spec.loader.exec_module(claim_issue)


class FakeGitHub:
    """Stands in for the GitHub API: serves one issue and the user's other issues, records writes."""

    def __init__(self, assignees=(), held=(), state="open", labels=("good first issue",), assignable=True,
                 closed_by_merged_prs=()):
        self.issue = {"number": 7, "state": state, "labels": [{"name": n} for n in labels],
                      "assignees": [{"login": a} for a in assignees]}
        self.held, self.assignable = list(held), assignable
        self.closed_by_merged_prs = [
            {"number": n, "repository": {"nameWithOwner": repo}, "labels": {"nodes": [{"name": label}]}}
            for n, repo, label in closed_by_merged_prs]
        self.searches = []
        self.assigned, self.comments, self.queries = [], [], []

    def __call__(self, path, params=None, body=None):
        if path == "/graphql":
            self.searches.append(body["variables"]["q"])
            return {"data": {"search": {"nodes": [
                {"closingIssuesReferences": {"nodes": [i]}} for i in self.closed_by_merged_prs]}}}
        if path.endswith("/assignees"):
            self.assigned += body["assignees"]
            return {"assignees": [{"login": a} for a in body["assignees"]] if self.assignable else []}
        if path.endswith("/comments"):
            self.comments.append(body["body"])
            return {}
        if path.endswith("/issues/7"):
            return self.issue
        self.queries.append(params)
        return self.held


def run(monkeypatch, tmp_path, github, body="/take", login="newcomer", pull_request=False, user_type="User"):
    issue = {"number": 7, **({"pull_request": {}} if pull_request else {})}
    event = tmp_path / "event.json"
    event.write_text(json.dumps({"issue": issue, "repository": {"full_name": "o/r"},
                                 "comment": {"body": body, "user": {"login": login, "type": user_type}}}))
    monkeypatch.setattr(claim_issue, "gh", github)
    monkeypatch.setattr(sys, "argv", ["claim_issue", "--event", str(event)])
    assert claim_issue.main() == 0
    return github


@pytest.mark.parametrize("body", ["/take", " /take\r\n", "/TAKE"])
def test_free_issue_is_assigned(monkeypatch, tmp_path, body):
    github = run(monkeypatch, tmp_path, FakeGitHub(), body=body)
    assert github.assigned == ["newcomer"]
    assert len(github.comments) == 1 and "@newcomer" in github.comments[0]


def test_taken_issue_is_not_reassigned(monkeypatch, tmp_path):
    github = run(monkeypatch, tmp_path, FakeGitHub(assignees=["first"]))
    assert github.assigned == []
    assert "already" in github.comments[0]


def test_second_issue_is_refused_even_after_the_first_is_closed(monkeypatch, tmp_path):
    github = run(monkeypatch, tmp_path, FakeGitHub(held=[{"number": 3, "state": "closed"}]))
    assert github.assigned == []
    assert "#3" in github.comments[0]
    assert github.queries == [{"assignee": "newcomer", "labels": "good first issue", "state": "all"}]


def test_a_merged_pr_that_closed_a_good_first_issue_counts_without_take(monkeypatch, tmp_path):
    github = run(monkeypatch, tmp_path, FakeGitHub(closed_by_merged_prs=[(3, "o/r", "good first issue")]))
    assert github.assigned == []
    assert "#3" in github.comments[0]
    assert github.searches == ["repo:o/r is:pr is:merged author:newcomer"]


@pytest.mark.parametrize("closed", [(3, "o/r", "bug"), (3, "other/repo", "good first issue")])
def test_a_merged_pr_that_closed_anything_else_does_not_count(monkeypatch, tmp_path, closed):
    github = run(monkeypatch, tmp_path, FakeGitHub(closed_by_merged_prs=[closed]))
    assert github.assigned == ["newcomer"]


def test_a_labelled_pull_request_does_not_count_as_an_issue(monkeypatch, tmp_path):
    github = run(monkeypatch, tmp_path, FakeGitHub(held=[{"number": 3, "pull_request": {}}]))
    assert github.assigned == ["newcomer"]


def test_help_wanted_is_open_to_someone_who_already_finished_issues(monkeypatch, tmp_path):
    github = run(monkeypatch, tmp_path, FakeGitHub(
        labels=["help wanted", "bug"], closed_by_merged_prs=[(3, "o/r", "good first issue")]))
    assert github.assigned == ["newcomer"]
    assert github.queries == [{"assignee": "newcomer", "state": "open"}]


def test_help_wanted_is_one_open_issue_at_a_time(monkeypatch, tmp_path):
    github = run(monkeypatch, tmp_path, FakeGitHub(labels=["help wanted"], held=[{"number": 3, "state": "open"}]))
    assert github.assigned == []
    assert "#3" in github.comments[0]


def test_an_open_pull_request_does_not_block_help_wanted(monkeypatch, tmp_path):
    github = run(monkeypatch, tmp_path, FakeGitHub(labels=["help wanted"], held=[{"number": 3, "pull_request": {}}]))
    assert github.assigned == ["newcomer"]


def test_an_issue_with_both_labels_follows_the_good_first_issue_limit(monkeypatch, tmp_path):
    github = run(monkeypatch, tmp_path, FakeGitHub(
        labels=["help wanted", "good first issue"], closed_by_merged_prs=[(3, "o/r", "good first issue")]))
    assert github.assigned == []


def test_repeating_take_on_your_own_issue_stays_quiet(monkeypatch, tmp_path):
    github = run(monkeypatch, tmp_path, FakeGitHub(assignees=["Newcomer"]))
    assert github.assigned == [] and github.comments == []


def test_failed_assignment_is_not_reported_as_done(monkeypatch, tmp_path):
    github = run(monkeypatch, tmp_path, FakeGitHub(assignable=False))
    assert "maintainer" in github.comments[0]
    assert "assigned to you" not in github.comments[0]


@pytest.mark.parametrize("github, options", [
    (FakeGitHub(), {"body": "I would like to /take this"}),
    (FakeGitHub(), {"body": "/takeover"}),
    (FakeGitHub(), {"body": None}),
    (FakeGitHub(), {"pull_request": True}),
    (FakeGitHub(), {"user_type": "Bot"}),
    (FakeGitHub(state="closed"), {}),
    (FakeGitHub(labels=["bug"]), {}),
])
def test_everything_else_is_ignored(monkeypatch, tmp_path, github, options):
    run(monkeypatch, tmp_path, github, **options)
    assert github.assigned == [] and github.comments == []
