[한국어](LABELS.md)

# Labels

Guide §2.3 requires that the **meaning** and **closing criteria** of a label must **match**. Each label is listed with what it means and **when it is removed**.

| Label | Meaning | Closing Criteria |
| --- | --- | --- |
| `triage` | Awaiting triage — assignee and home channel are not yet decided | Removed once an assignee is set and the type is confirmed |
| `community` | Item routed from chat or Discussions — source indicator | Never removed |
| `good first issue` | Task whose background, target file locations, expected change size, verification method, and place to ask questions are written **in the issue body** | Closed when merged |
| `help wanted` | Task that maintainers are not picking up right now and welcome external contributions for; claimed with `/take`, with no cap on total count, one at a time | Closed when merged |
| `question` | Usage question rather than a defect — prioritize moving to Discussions | Closed after answering or converting to a Discussion |
| `bug` | Defect with confirmed reproduction steps | Closed when the fix is released |
| `documentation` | Task changing documentation only | Closed when merged |
| `enhancement` | Feature task agreed upon with maintainers | Closed when merged |
| `duplicate` / `invalid` / `wontfix` | Closing reason | Closed immediately **after leaving a one-line reason** |

`good first issue` is about quality, not quantity. If background, target file locations, expected change size, verification method, and where to ask questions when stuck are not in the issue body, do not apply this label — because a first-time contributor cannot start without those five things.








