# Period review records

A snapshot is a number. This directory records **what we decided to do after seeing that number**.

Collecting measurements and letting a measurement change a decision are different things. Each time a period ends, add one file and write down three things: **what we saw, what we discovered, and what we decided to do. If nothing changed, write "nothing changed".** That is a decision too.

| File | Period |
| --- | --- |
| [`2026-W42.md`](2026-W42.md) | 2026-10-13 measurement |
| [`2026-W44.md`](2026-W44.md) | 2026-10-26 measurement, first period after the fix |
| [`2026-W51.md`](2026-W51.md) | 2026-12-14 measurement, recalculated after fixing the internal roster |

The weekly workflow **opens a pull request with the snapshot.** Before merging that pull request, add the review record for the period to the same pull request. This avoids a state where the numbers arrive and the review is empty, and that is the point Lv3 is asking about.

## Cadence

During the observation period it is **weekly** (Mondays at 07:17 KST). The period name is the **ISO week in KST at the time it runs**, because Monday 07:17 KST is still Sunday in UTC, and counting in UTC would give two runs the same week name. Looking at the metrics once a month would take a quarter to notice that collection had gone wrong. Once a 90 day baseline exists and the targets are set, it drops to monthly.

A snapshot is a cumulative value over the whole history of the repository. The cadence only decides **how often we write that cumulative value down and look at it**.
