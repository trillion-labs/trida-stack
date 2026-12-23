# transformers 5.10.1

| | |
|---|---|
| 구분 | 외부유입 |
| 라이선스 | Apache-2.0 |
| 획득 경로 | PyPI |
| 사용 위치 | `train/`, `inference/`, `benchmark/` (its own venv, 4.57.1); 5.3.0 in the separate `inference/gravityocr/` server environment (see Scope) |
| 평가 기록일 | 2026-10-13 |
| 결정 시점 | amended 2026-12-23: the `<5` ceiling is replaced by an exact 5.10.1 pin |
| 결정 | **조건부 채택** |
| 총점 | **84 / 100** |
| 재평가 예정 | 2027-04-13, or when the trainer supports 5.13 or later — whichever is first |

## Why we needed something here

Model definitions, tokenizers and checkpoint loading. Our checkpoints are published
in the Hugging Face format, so this is also our interoperability surface.

## Alternatives considered

| 후보 | 왜 선택하지 않았나 |
|---|---|
| Our own loader | we would then publish checkpoints nobody else can load |
| Stay on `>=4.57,<5` (until 2026-12-23) | it protected only Trida-7B-Preview's remote code, which runs in its own venv, and 4.x cannot load Qwen3.5, the trainer's default model |
| An open 5.x range | 5.13 renamed a layer attribute the trainer reads and 5.15 removed the methods it rebinds, so a fresh install would not train |

## Score

| 기준 | 점수 | 근거 |
|---|---|---|
| A 기능 적합성 | 18 | complete fit for loading and tokenization; the remote-code path is the part we have to reason about |
| B 라이선스 적합성 | 20 | Apache-2.0, allowed |
| C 유지보수 활성도 | 19 | very active, frequent releases — which is also why the exact pin matters |
| D 보안 대응 | 17 | advisories published and acted on. Several of the open entries in [`exceptions.md`](../../supply-chain/exceptions.md) are in this component, with the mitigation recorded as "load only from trusted repositories". |
| E 통합·이탈 비용 | 10 | the checkpoint format is the interoperability contract; leaving means changing what we publish |
| **총점** | **84** | |

## Decision

**Conditional**, despite a score in the adopt band. The condition is the exact pin:
`train/models/hybrid.py` rebinds methods inside transformers' Qwen3.5 layers, so it works
only with the releases it was checked against. This is the override in
[`SCORECARD.md`](../SCORECARD.md) — the score measures the component, the condition
describes our situation.

5.10.1 is the version the GPU training check ran (2026-11-13, PR 79): 20 steps of the
two-stream Qwen3.5-4B recipe on one node. That check did not cover checkpoint save and
resume, multi-node or long runs, or serving a checkpoint 5.10.1 saved. To move the pin, set
the new version in `requirements.txt` (the tests skip on any other), get
`train/test_tiny_models.py` to pass, then run a GPU training smoke test.

## Scope (amended 2026-12-23)

The pin applies to the environment resolved from `requirements.txt`. Zoro-1 and Zoro carry
no remote code and load on 5.x. Trida-7B-Preview's remote code does not, so the benchmark
serving venvs (`benchmark/serving/setup_serve_venv.sh`, `benchmark/bfcl_v4/register_bfcl.sh`)
keep 4.57.1. That version has the 4.x advisories (PYSEC-2026-2289 among them) and no scan
reads those scripts: use it only with checkpoints from trusted repositories
(trillionlabs/* and vetted upstreams).

`inference/gravityocr/` runs in a separate Python 3.12 environment, built from
`inference/gravityocr/sglang/requirements-lock.txt` and never installed together with
`requirements.txt`. There transformers is **5.3.0**, because SGLang v0.5.10 pins it
exactly. That environment needs 5.x anyway: GLM-OCR's architecture is built into
transformers 5.x, and the checkpoint carries no remote code. The pin is recorded and
owned in [`0010-sglang-gravityocr.md`](0010-sglang-gravityocr.md).

PYSEC-2026-3929, PYSEC-2026-2290 and PYSEC-2026-4174 in
[`exceptions.md`](../../supply-chain/exceptions.md) are for that 5.3.0 environment only.

## Obligations we take on

Apache-2.0 attribution in [`NOTICE`](../../../NOTICE). Plus the real one: keeping
the pin moving, because upstream fixes land only in newer releases.

## Re-evaluation trigger

Whichever comes first — the review date, the trainer supporting 5.13 or later, or an
exception for this component expiring. The third is the one CI will tell us about.
