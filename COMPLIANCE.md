# trida-stack — Third-Party Dependency & License Inventory

This project (`trida-stack`) is released under the **Apache License 2.0** (see
[`LICENSE`](LICENSE)). This document inventories the third-party software, benchmark
harnesses, and datasets it depends on, with their licenses. The project's own source
code is Apache-2.0; the **Trida** model weights, when released, carry their own
model-card license, and so do the **GravityOCR** weights that `inference/gravityocr/`
serves (§4b).

## 1. Bundled third-party code (redistributed in this repo)

| Component | Path | Upstream | License |
|---|---|---|---|
| Jev request encoding (vendored, adapted) | `inference/zoro-1/jev.py`, `inference/zoro-1/jev_head.py`, `scripts/export_decision_checkpoint.py`, `inference/zoro-1/decide_request.py`, `inference/zoro-1/decide_engine.py` | [jaredpalmer/kev](https://github.com/jaredpalmer/kev) | **Apache-2.0** |
| Typed-decision training, kev scheme (vendored, adapted) | `train/data/decision.py`, `train/models/decision.py`, `train/tools/export_decision_checkpoint.py` | [jaredpalmer/kev](https://github.com/jaredpalmer/kev) | **Apache-2.0** |
| mlx-vlm Qwen3-VL vision encoder (adapted) | `inference/zoro-1/mlx/trida_mlx/vision.py` | [Blaizzy/mlx-vlm](https://github.com/Blaizzy/mlx-vlm) `mlx_vlm/models/qwen3_vl/vision.py` | **MIT** |
| MLX gated-delta Metal kernel (adapted) | `inference/zoro-1/mlx/trida_mlx/kernels.py` | [ml-explore/mlx-lm](https://github.com/ml-explore/mlx-lm) `mlx_lm/models/gated_delta.py` | **MIT** |
| Qwen3.5 / Trida chat template (test fixture) | `inference/zoro-1/mlx/tests/fixtures/trida_chat_template.jinja` | shipped with `trillionlabs/Trida2.0-4B` (from Qwen3.5) | **Apache-2.0** |
| GravityOCR Mac engine (Trillion Labs code, copied unchanged) | `inference/gravityocr/mac/ocr/` | [trillion-labs/GravityOCR-macOS](https://github.com/trillion-labs/GravityOCR-macOS), the Gravity app 0.3.4 (`Contents/Resources/project/ocr`) | **Apache-2.0** (contributed by Trillion Labs) |
| SGLang self-speculative decoding patch for GravityOCR (derived) | `inference/gravityocr/sglang/` (`gravityocr_selfspec.patch` and the seven files under `sglang/python/`) | [sgl-project/sglang](https://github.com/sgl-project/sglang) v0.5.10 (commit `1519acf37c23f2189adb93f57ca9cd2db1bebf18`) | **Apache-2.0** |

These are the only third-party source code redistributed in the repository (see
[`NOTICE`](NOTICE)); `inference/zoro-1/jev.py` and `inference/zoro-1/jev_head.py` vendor kev's request
mapping, encoding and pointer head, and `scripts/export_decision_checkpoint.py` writes kev's
checkpoint format; `inference/zoro-1/decide_request.py` and `inference/zoro-1/decide_engine.py` (the
decision server) follow the same encoding and pointer head. On the training side,
`train/data/decision.py` vendors the same mapping and encoding plus kev's augmentation, and
`train/models/decision.py` vendors kev's pointer head and loss, both adapted to this
trainer's packed rows, and `train/tools/export_decision_checkpoint.py` writes the same format.
`inference/gravityocr/sglang/gravityocr_selfspec.patch` modifies 22 source files of upstream
SGLang plus `python/pyproject.toml` (it relaxes the `torchao` and `torchcodec` pins). The
seven new files the patch needs, which `sglang/setup.sh` copies into the checkout
(`selfspec_diffusion_worker.py`, `selfspec_fast_attn.py`, `selfspec_fast_commit.py`,
`selfspec_commit_rules.py`, `selfspec_sampling.py`, `glm_vit_graph_runner.py`,
`http_worker_keys.py`), are Trillion Labs code. Five of them adapt portions of SGLang code
(its n-gram verify bookkeeping, penalizers, sampler and spec utilities, and the GLM-OCR
vision encoder's forward) and carry SGLang's copyright notice, "Portions Copyright 2023-2024
SGLang Team", with the files they adapt. Two CPU tests, `test_gravityocr_selfspec_cpu.py` and
`test_gravityocr_gating.py`, embed verbatim copies of a few SGLang v0.5.10 functions as
reference behaviour and say so in their headers. The patch carries upstream
context lines, so it is listed here as derived Apache-2.0 code; the changes are stated in
`inference/gravityocr/NOTICE`. `sglang/setup.sh` applies it to a clone of the pinned
upstream commit at install time. `inference/gravityocr/mac/ocr/` is not third-party: it is
the Python engine of Trillion Labs' Gravity app for macOS, which GravityOCR-macOS publishes
without a licence file. Trillion Labs contributes it here under Apache-2.0. It is copied
byte for byte (`mac/VENDORED.sha256`, checked by a test), so the files carry no licence
header; `inference/gravityocr/README.md`, `inference/gravityocr/NOTICE` and this entry state
the licence. Everything else below is installed or fetched separately.

## 1b. Noncommercial upstream code (fetched via recipe, NOT bundled)

The two-stream Gated-DeltaNet + block-diffusion Triton kernels are **not vendored**
in this repo. They are fetched/patched from upstream at setup time and are
**PolyForm Noncommercial 1.0.0 — a noncommercial license, not permissive.**

| Component | Recipe | Upstream | License (upstream code and patched result) |
|---|---|---|---|
| Training kernels | `train/block_gated_delta_rule/` (`fetch_kernels.sh` + `trillion_mods.patch`) | [yuchen-zhu-zyc/HybridDiffusion](https://github.com/yuchen-zhu-zyc/HybridDiffusion) @ `6ca547a` | **PolyForm-NC 1.0.0** |
| sglang two-stream backend | `inference/zoro-1/sglang/two_stream_diffusion.patch` + `self_spec_eval_fixes.patch` + `unclosed_reasoning.patch` (`build_backend.sh` applies all three) | same upstream @ `6ca547a` | **PolyForm-NC 1.0.0** |
| vLLM diffusion readout | `inference/zoro-1/vllm/vllm_native_diffusion/KERNELS.md` | sglang `block_gdn` backend (above) | **PolyForm-NC 1.0.0** |

The changes Trillion Labs makes in its patch files against this upstream (the added
lines, in files such as `trillion_mods.patch` and `two_stream_diffusion.patch`) are
licensed Apache-2.0, like our other contributions. The upstream lines a patch quotes, as
context or as removals, are not ours and stay under their upstream licence. Applying a
patch produces a modified copy of the PolyForm-NC upstream, and that patched result stays
under PolyForm-NC 1.0.0. **The two-stream training and diffusion-serving paths are
therefore noncommercial-only.** Apart from those quoted lines, the repo does not
redistribute this noncommercial code. The GravityOCR recipe in `inference/gravityocr/`
does not use these kernels at all: it builds on upstream SGLang (§1, §2), which is
Apache-2.0.

## 2. Runtime dependencies (installed separately)

| Component | Role | Upstream | License |
|---|---|---|---|
| PyTorch | tensor / runtime (2.9.1 in the separate `inference/gravityocr/` server environment, pinned by SGLang v0.5.10) | [pytorch/pytorch](https://github.com/pytorch/pytorch) | **BSD-3-Clause** |
| HF Transformers | model loading (5.10.1 in the root environment; 4.57.1 in the benchmark serving venvs, which the released Trida-7B-Preview code needs; 5.3.0 in the separate `inference/gravityocr/` server environment, pinned by SGLang v0.5.10) | [huggingface/transformers](https://github.com/huggingface/transformers) | **Apache-2.0** |
| HF Datasets | eval-data loading | [huggingface/datasets](https://github.com/huggingface/datasets) | **Apache-2.0** |
| HF Accelerate | training | [huggingface/accelerate](https://github.com/huggingface/accelerate) | **Apache-2.0** |
| Pillow | image loading for image+text training | [python-pillow/Pillow](https://github.com/python-pillow/Pillow) | **MIT-CMU (HPND)** |
| SGLang | diffusion serving backend; stock ≥ 0.5.22 for the decision server (`inference/zoro-1/serve_decide.py`, no patch); upstream v0.5.10 plus the committed §1 patch for `inference/gravityocr/`, in its own Python 3.12 environment resolved from `inference/gravityocr/sglang/requirements-lock.txt` | [sgl-project/sglang](https://github.com/sgl-project/sglang) | **Apache-2.0** |
| FlashInfer | attention kernels in the `inference/gravityocr/` server environment (0.6.7.post2, pinned by SGLang v0.5.10; the patch's fast path checks this exact version) | [flashinfer-ai/flashinfer](https://github.com/flashinfer-ai/flashinfer) | **Apache-2.0** |
| FastAPI / Uvicorn | decision server HTTP layer (optional) | [fastapi/fastapi](https://github.com/fastapi/fastapi), [encode/uvicorn](https://github.com/encode/uvicorn) | **MIT** / **BSD-3-Clause** |
| vLLM | optional AR serving backend | [vllm-project/vllm](https://github.com/vllm-project/vllm) | **Apache-2.0** |
| GravityOCR Mac engine env | `inference/gravityocr/serve_mac.py`, in its own Python 3.12 venv from `inference/gravityocr/mac/requirements-lock.txt` (17 packages, `--no-deps`): MLX and mlx-vlm (MIT), coremltools (BSD-3-Clause), protobuf (BSD-3-Clause), NumPy, SymPy and mpmath (BSD), tokenizers (Apache-2.0), Pillow (MIT-CMU), attrs and cattrs (MIT), packaging (Apache-2.0 / BSD-2-Clause), PyYAML and pyaml (MIT), tqdm (MPL-2.0 / MIT), typing-extensions (PSF-2.0) | PyPI | as listed |
| MLX | on-device backend (`inference/zoro-1/mlx/`) | [ml-explore/mlx](https://github.com/ml-explore/mlx) | **MIT** |
| mlx-lm | Qwen3.5 model + kernels for `inference/zoro-1/mlx/` | [ml-explore/mlx-lm](https://github.com/ml-explore/mlx-lm) | **MIT** |

### Test tooling (development and CI only)

| Component | Role | Upstream | License |
|---|---|---|---|
| pytest-cov | pytest coverage plugin | [pytest-dev/pytest-cov](https://github.com/pytest-dev/pytest-cov) | **MIT** |
| coverage.py | line coverage measurement and reporting | [coveragepy/coveragepy](https://github.com/coveragepy/coveragepy) | **Apache-2.0** |

Neither is bundled or required to train or serve a model.

## 3. Benchmark harnesses (invoked from `benchmark/`, not bundled)

`benchmark/` holds **first-party wrapper scripts** (register/run drivers, handlers,
serving glue); the harnesses themselves are installed separately and executed.
Some run their task suites by executing third-party / untrusted code, so they are
run sandboxed (an operational detail, not a licensing one).

| Harness | Where | Upstream | License |
|---|---|---|---|
| lm-evaluation-harness | `benchmark/tasks/` (Trida task YAML only; not otherwise wired in-repo) | [EleutherAI/lm-evaluation-harness](https://github.com/EleutherAI/lm-evaluation-harness) | **MIT** |
| BFCL (Berkeley Function-Calling) | `benchmark/bfcl_v4/` | [ShishirPatil/gorilla](https://github.com/ShishirPatil/gorilla) | **Apache-2.0** |
| tau2-bench | `benchmark/tau2/` | [sierra-research/tau2-bench](https://github.com/sierra-research/tau2-bench) | **MIT** |
| FunctionChat-Bench | `benchmark/functionchat/` | [kakao/FunctionChat-Bench](https://github.com/kakao/FunctionChat-Bench) | **Apache-2.0** |
| KoAgentBench | `benchmark/ko_agentbench/` | [huggingface-KREW/Ko-AgentBench](https://huggingface.co/datasets/huggingface-KREW/Ko-AgentBench) | **Apache-2.0** |
| SWE-bench | `benchmark/swe_bench/` | [princeton-nlp/SWE-bench](https://github.com/princeton-nlp/SWE-bench) | **MIT** |
| Terminal-Bench | `benchmark/terminal_bench/` | [laude-institute/terminal-bench](https://github.com/laude-institute/terminal-bench) | **Apache-2.0** |
| WorkflowEvals (pinned; `trida` provider patch applied at setup) | `benchmark/workflow_evals/` | [typesafe-ai/WorkflowEvals](https://github.com/typesafe-ai/WorkflowEvals) | **Apache-2.0** |
| OmniDocBench metric code (pinned `0604d98`; with sacrebleu, PyMuPDF, Levenshtein, TeX Live in a separate venv) | `benchmark/gravityocr/` | [opendatalab/OmniDocBench](https://github.com/opendatalab/OmniDocBench) | **Apache-2.0**; PyMuPDF (AGPL-3.0) and Levenshtein (GPL-2.0-or-later) under a maintainer exception for this local tool ([intake 0016](docs/oss/intake/0016-gravityocr-eval.md)) |

## 4. Evaluation datasets (pulled on demand, not redistributed)

None are redistributed from this repo — all are downloaded at eval time. See
[`data/DATA_CATALOG.md`](data/DATA_CATALOG.md).

| Dataset | Used by | Source | License |
|---|---|---|---|
| GSM8K | `inference/zoro-1/eval.py` | openai/gsm8k | **MIT** |
| MMLU-Pro | `inference/zoro-1/eval.py` | [TIGER-Lab/MMLU-Pro](https://huggingface.co/datasets/TIGER-Lab/MMLU-Pro) | **MIT** |
| benchmark suites | `benchmark/` | each harness's own datasets | per upstream |
| evalsafe invoice processing | `benchmark/workflow_evals/` | [typesafe/evalsafe-invoice-processing](https://huggingface.co/datasets/typesafe/evalsafe-invoice-processing) | **Apache-2.0** |
| evalsafe customer service, security incidents, agent-trace observability | `benchmark/workflow_evals/` (local evaluation only, behind `--allow-unverified-datasets`) | [typesafe](https://huggingface.co/typesafe) | **No licence stated**: maintainer exception for local evaluation, no redistribution ([intake 0011](docs/oss/intake/0011-workflowevals.md)) |

## 4b. Model weights — base model and derived checkpoint

Software licences do not carry over to model weights, and the weights this stack serves
are **not** covered by this repository's Apache-2.0 licence. They are also not
redistributed here. The table covers the Zoro checkpoints and their bases, then the
GravityOCR checkpoint that `inference/gravityocr/` serves and its base.

| | component | licence | access | verified |
|---|---|---|---|---|
| base | [Qwen/Qwen3.5-4B](https://huggingface.co/Qwen/Qwen3.5-4B) | **Apache-2.0** | public | HF model metadata, 2026-11-09 |
| base | [Qwen/Qwen3.5-9B](https://huggingface.co/Qwen/Qwen3.5-9B) | **Apache-2.0** | public | HF model metadata, 2026-11-09 |
| base | [Qwen/Qwen3-4B](https://huggingface.co/Qwen/Qwen3-4B) | **Apache-2.0** | public | HF model metadata, 2026-11-09 |
| derived | [trillionlabs/Zoro-1](https://huggingface.co/trillionlabs/Zoro-1) | **Apache-2.0** | public | HF model metadata, 2026-12-23 |
| derived | [trillionlabs/Zoro](https://huggingface.co/trillionlabs/Zoro) (published as `trillionlabs/Trida2.0-4B`) | **Apache-2.0** | public | HF model metadata, 2026-11-09 |
| base | [zai-org/GLM-OCR](https://huggingface.co/zai-org/GLM-OCR) | **MIT** | public | HF model metadata, 2026-11-11 |
| derived | [trillionlabs/GravityOCR](https://huggingface.co/trillionlabs/GravityOCR) | **MIT** | public | HF model metadata, 2026-11-11 |

`tools/check_model_card.py` (weekly in CI, `model-card.yml`) compares the licence and access
columns of the derived rows against Hugging Face.

**Base models.** All three Qwen checkpoints the trainer targets are Apache-2.0, so no
use restriction propagates from the base model into a derived checkpoint. This matters
because a derived model can inherit the base model's terms — Apache-2.0 bases do not
impose any.

**Derived checkpoints.** `trillionlabs/Zoro-1`, the model `inference/zoro-1/` serves, and
`trillionlabs/Zoro` (first published as `trillionlabs/Trida2.0-4B`, which now redirects
there) are released under **Apache-2.0**. The inputs permit it: the base model is
Apache-2.0, and the training data is Trillion Labs' own. Both are public and
ungated on Hugging Face (`Zoro-1` was gated at first), so no access request or login is
needed to download them.

**GravityOCR.** `trillionlabs/GravityOCR` is a document-OCR checkpoint derived from
`zai-org/GLM-OCR`. Both are released under **MIT**, which places no use restriction on a
derived model, and both are public and ungated. The GravityOCR model repository states the
derivation (`base_model: zai-org/GLM-OCR`) and carries its own `LICENSE`; MIT's one
condition, keeping the copyright and licence notice with copies of the weights, is met
there, because this repository does not redistribute them. The checkpoint ships
`model.safetensors` and no remote code: `GlmOcrForConditionalGeneration` is built into
transformers 5.x. It is served from its own environment because SGLang v0.5.10 pins
transformers 5.3.0, while the root environment pins 5.10.1.

**The decode kernels are licensed separately from the weights.** Apache-2.0 on the
weights does not make the whole serving stack permissive:

| path | kernels | terms for the operator |
|---|---|---|
| `--mode causal` (AR) | stock vLLM, no §1b dependency | Apache-2.0 throughout |
| `--mode self-spec` (and vLLM `MODE=diffusion`) | §1b two-stream kernels | **PolyForm Noncommercial** |
| `inference/gravityocr/serve.sh`, `MODE=causal` / `MODE=self-spec` | upstream SGLang v0.5.10 + the Apache-2.0 §1 patch; no §1b dependency | Apache-2.0 throughout (weights MIT) |

The restriction attaches to *running those kernels*, not to holding the weights. Anyone
may use the weights; running the diffusion or self-speculative decode paths that use the
§1b kernels is noncommercial for whoever runs them. GravityOCR's self-speculative path
does not use them.

**Training data.** Trida's training data is internal and proprietary to Trillion Labs and
is out of scope for this inventory — see [`data/DATA_CATALOG.md`](data/DATA_CATALOG.md).
The datasets listed in §4 above are evaluation data only.

**Why the kernels do not encumber the weights.** The §1b kernels are *software* used to
train and serve. The weights are not a derivative work of that source — they derive from
the base model and the training data — so the noncommercial licence governs use of the
kernels rather than ownership of their output, in the same way a compiler's licence does
not reach the binaries it emits.

This is an engineering and compliance reading, not a legal opinion. The scope of
"noncommercial purpose" in PolyForm-NC is the point a lawyer should initial before any
commercial distribution of the weights.

## 5. License summary

All first-party and bundled code is **Apache-2.0**, and the *permissive* runtime
dependencies are **Apache-2.0**, **MIT**, or **BSD-3-Clause** — mutually compatible,
none copyleft (no GPL/AGPL). The one **non-permissive** dependency is the
PolyForm-Noncommercial two-stream kernel set in §1b, which is **not bundled** (fetched
via recipe) but is required for the two-stream training and diffusion-serving paths.

The separate `inference/gravityocr/` server environment also installs, unmodified and from
their own packages, a few dependencies outside that list: `pycountry` (LGPL-2.1, pulled
in through SGLang's `outlines` pin), MPL-2.0 packages such as `certifi`, `tqdm` and
`orjson`, and NVIDIA's CUDA libraries, `cuda-python` and `nvidia-cutlass-dsl` under
NVIDIA's own licences. None of them is redistributed or modified here; the LGPL and MPL
ones fall under the conditional list in [`docs/oss/LICENSE_POLICY.md`](docs/oss/LICENSE_POLICY.md),
and the condition is recorded in
[`docs/oss/intake/0010-sglang-gravityocr.md`](docs/oss/intake/0010-sglang-gravityocr.md).

The practical obligations when redistributing:

1. Preserve the `LICENSE` and `NOTICE` files and upstream copyright notices.
2. For Apache-2.0 files you modify, **state significant changes** (Apache-2.0 §4(b)).
3. For MIT components, retain the copyright + license text.
4. **Do not redistribute the §1b PolyForm-NC kernels, and do not use the two-stream
   training / diffusion-serving paths commercially.** Those paths are noncommercial.

No *bundled* code imposes a copyleft or noncommercial obligation. The PolyForm-NC
kernels are noncommercial but are a fetched dependency, not redistributed here.
