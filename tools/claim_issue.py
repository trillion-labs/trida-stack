#!/usr/bin/env python3
"""Assign a good first issue or a help wanted issue to whoever comments `/take` on it.

One person per issue, and one good first issue per person. The second rule counts
closed issues too, and issues closed by the person's merged pull requests, because
anyone can open one without `/take`. These are for first contributions, so a newcomer
should not find them all taken by the same few people. A maintainer can still assign
anyone by hand.

Help wanted issues are for people who come back: any number over time, but one open issue
at a time, so nobody holds several. An issue with both labels follows the first rule.

The issue is read again from the API instead of trusting the event, because two
people can comment before the first run finishes.

Usage (in Actions):
    GITHUB_EVENT_PATH=... GITHUB_TOKEN=... python tools/claim_issue.py
"""

from __future__ import annotations

import argparse
import json
import os
import pathlib
import sys
import urllib.parse
import urllib.request

API = "https://api.github.com"
LABEL = "good first issue"
HELP_WANTED = "help wanted"
# GitHub links a pull request to the issues it closes only in GraphQL, not in REST.
CLOSED_BY_MERGED_PRS = """
query($q: String!) {
  search(query: $q, type: ISSUE, first: 50) {
    nodes { ... on PullRequest { closingIssuesReferences(first: 20) { nodes {
      number repository { nameWithOwner } labels(first: 20) { nodes { name } }
    } } } }
  }
}"""


def gh(path: str, params: dict | None = None, body: dict | None = None):
    """Call the GitHub API: a GET, or a POST when `body` is given."""
    url = f"{API}{path}" + ("?" + urllib.parse.urlencode(params) if params else "")
    req = urllib.request.Request(url, data=None if body is None else json.dumps(body).encode(), headers={
        "Accept": "application/vnd.github+json",
        "User-Agent": "trida-stack-community",
        "Authorization": f"Bearer {os.environ['GITHUB_TOKEN']}",
    })
    with urllib.request.urlopen(req, timeout=30) as r:
        return json.load(r)


def finished(repo: str, login: str) -> list[int]:
    """Good first issues in `repo` that this person's merged pull requests closed."""
    found = gh("/graphql", body={"query": CLOSED_BY_MERGED_PRS, "variables": {
        "q": f"repo:{repo} is:pr is:merged author:{login}"}})
    return [i["number"] for pr in found["data"]["search"]["nodes"]
            for i in pr["closingIssuesReferences"]["nodes"]
            if i["repository"]["nameWithOwner"] == repo and LABEL in [n["name"] for n in i["labels"]["nodes"]]]


def claim(repo: str, number: int, login: str) -> str | None:
    """Assign the issue if the rules allow it. Returns the reply to post, or None to stay quiet."""
    issue = gh(f"/repos/{repo}/issues/{number}")
    labels = [label["name"] for label in issue["labels"]]
    if issue["state"] != "open" or not {LABEL, HELP_WANTED} & set(labels):
        return None
    first = LABEL in labels
    help_wanted = f"https://github.com/{repo}/issues?q=is%3Aopen+label%3A%22help+wanted%22+no%3Aassignee"

    assignees = [a["login"].lower() for a in issue["assignees"]]
    if login.lower() in assignees:
        return None
    if assignees:
        return f"Hi @{login}, this one is already taken. Please pick another from the " + (
            f"[open good first issues](https://github.com/{repo}/contribute)." if first else
            f"[open help wanted issues]({help_wanted}).")

    held = gh(f"/repos/{repo}/issues",
              {"assignee": login, "labels": LABEL, "state": "all"} if first else {"assignee": login, "state": "open"})
    held = [i["number"] for i in held if "pull_request" not in i]
    if held and not first:
        return (f"Hi @{login}, you are still assigned to #{held[0]}. Please finish it first, or say there that "
                "you can't continue, and then take this one.")
    if first and (held := held or finished(repo, login)):
        return (f"Hi @{login}, you already took #{held[0]}, and good first issues are one per person so "
                "that everyone gets a turn. To keep contributing, pick any open "
                f"[help wanted issue]({help_wanted}), or ask a maintainer here.")

    # GitHub ignores a login it cannot assign and still answers 201, so check who is on the issue now.
    after = gh(f"/repos/{repo}/issues/{number}/assignees", body={"assignees": [login]})
    if login.lower() not in [a["login"].lower() for a in after["assignees"]]:
        return f"Hi @{login}, the automatic assignment did not work. A maintainer will assign you by hand."
    return (f"Hi @{login}, thanks for picking this up! It is assigned to you. "
            "If anything is unclear, just ask here.")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--event", type=pathlib.Path, default=os.environ.get("GITHUB_EVENT_PATH"),
                    help="event payload json (default: $GITHUB_EVENT_PATH)")
    args = ap.parse_args()
    if not args.event:
        ap.error("no event payload: set GITHUB_EVENT_PATH or pass --event")

    event = json.loads(args.event.read_text())
    comment, issue = event["comment"], event["issue"]
    if (comment["body"] or "").strip().lower() != "/take" or "pull_request" in issue \
            or comment["user"]["type"] == "Bot":
        print("not a claim; nothing to do")
        return 0

    repo, number = event["repository"]["full_name"], issue["number"]
    reply = claim(repo, number, comment["user"]["login"])
    if reply:
        gh(f"/repos/{repo}/issues/{number}/comments", body={"body": reply})
    print(reply or "nothing to do")
    return 0


if __name__ == "__main__":
    sys.exit(main())
