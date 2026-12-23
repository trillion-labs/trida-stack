# Korean MCP servers (Zoro-1 Chat)

| | |
|---|---|
| 구분 | 외부유입 (seven separate programs, not vendored) |
| 라이선스 | per server, below |
| 획득 경로 | npm / PyPI / GitHub, fetched on the user's Mac by `npx` or `uv` when a server is switched on |
| 사용 위치 | `inference/zoro-1/mlx/app/Sources/TridaChat/KoreanMCP.swift` (Settings → Korean MCP) |
| 평가 기록일 | 2026-12-23 |
| 결정 시점 | PR #102 |
| 결정 | per server, below; the conditional ones need a code-owner review ([`GOVERNANCE.md`](../../../GOVERNANCE.md)) |
| 총점 | per server, below |
| 재평가 예정 | 2027-06-23 |

## Why we needed something here

The Mac app's agent answers questions about Korean law, companies, weather and places badly from memory. MCP servers
that call the public Korean APIs already exist, so the app offers a short list of them.

## Alternatives considered

| 후보 | 왜 선택하지 않았나 |
|---|---|
| ko-stdict-mcp (표준국어대사전) | AGPL-3.0-or-later, prohibited by [`LICENSE_POLICY.md`](../LICENSE_POLICY.md) |
| our own pykrx server (KOSPI, stock prices) | the KRX data portal's terms (Art. 10(2), 12) bar automated collection |
| writing our own clients for each API | seven API clients to maintain for an optional feature |

## Score

| 번호 | 서버 | 라이선스 | A | B | C | D | E | 총점 | 결정 |
|---|---|---|---|---|---|---|---|---|---|
| 0023 | `@winterjung/mcp-korean-spell` 1.0.1 | Apache-2.0 | 14 | 20 | 7 | 4 | 16 | **61** | 조건부 채택 |
| 0024 | `kordoc` 4.24.80 | MIT | 18 | 20 | 15 | 14 | 16 | **83** | 채택 |
| 0025 | `korean-law-mcp` 4.15.23 | MIT | 17 | 20 | 14 | 9 | 16 | **76** | 조건부 채택 |
| 0026 | `data-go-mcp.nts-business-verification` 0.2.0 | Apache-2.0 | 16 | 20 | 7 | 9 | 16 | **68** | 조건부 채택 |
| 0027 | `korea_weather` @ d8d6030 | no licence file; README statement | 15 | 10 | 10 | 9 | 16 | **60** | 조건부 채택 |
| 0028 | `mcp-server-kakao-map` 0.3.2 | MIT | 17 | 20 | 8 | 9 | 16 | **70** | 조건부 채택 |
| 0029 | `korea-stock-mcp` 1.4.1 | ISC | 17 | 20 | 13 | 4 | 16 | **70** | 조건부 채택 |

- **C:** kordoc and korean-law-mcp have many contributors; the others have one to three. mcp-korean-spell was last
  updated in 2025-04 and data-go-mcp-servers in 2025-09.
- **D:** only kordoc has a `SECURITY.md`. Resolved dependency trees were checked on 2026-12-23 with `npm audit`
  (npm servers) and `pip-audit` (0026). 0024, 0025, 0026 and 0028 had no known advisories. 0027's dependencies were
  not audited. The two with findings:
  - **0023:** 11 affected packages, 10 of them high, from `cheerio` (parse5, domutils, css-what) and `zod` 3. The
    ones that apply are denial of service while parsing a page, and the page comes from Naver.
  - **0029:** `adm-zip` and `zod` 3, both high: memory exhaustion, and unsafe extraction to disk. The server opens
    archives from DART in memory. No release fixes it yet (1.4.2 still asks for `adm-zip` ^0.5.16).
- **E:** each server is one catalogue entry; removing it removes the feature and nothing else.

## Decision

Offer them, under these conditions:

- Every server is off until the user switches it on, and its own version is pinned. npm dependencies are not pinned.
- **0023** asks before every call and shows the text, because the text goes to Naver. It uses a key read from Naver's
  search page, not an official API, so Naver can block it, and Naver's terms were not reviewed. Remove it if Naver
  objects or it stops working.
- **0024** asks before every call, because it opens files by path.
- **0027** has no licence file. Its README at the pinned commit says it may be freely distributed and modified without
  separate licence terms: <https://github.com/ohhan777/korea_weather/blob/d8d6030f4d050b8378188ac0266f6179ddb4d3f9/README.md>.
  We rely on that statement and do not redistribute the code.
- **0029** can also use a KRX Open API key. KRX's terms (Art. 6(2)) allow non-commercial use only, and the app says so.

## Obligations we take on

None of the code is redistributed here. [`NOTICE`](../../../NOTICE) lists the servers as installed separately.

## Re-evaluation trigger

2027-06-23, or earlier when 0023 or 0029 ships fixed dependencies, when a server changes its licence, or when an
API's terms change.
