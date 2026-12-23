# SGLang diffusion backend — clone → patch → install → shape

`inference/zoro-1/serve.py` is a thin wrapper: it maps `--mode` to a decode algorithm +
config and launches an SGLang server. The heavy lifting (batching, KV cache, the
two-stream decode kernels) lives in an SGLang backend that is **not vendored in
this repo**. This directory is the reproducible recipe for building that backend
from its public upstream, so `--mode self-spec` / `causal` work against Zoro-1.

**Quick path:** `bash inference/zoro-1/sglang/build_backend.sh` runs steps 1–3 below (clone, both patches,
venv) and prints the `SGLANG_PYTHON` to use. Steps 4–5 are the same either way.

## What the patch adds

`two_stream_diffusion.patch` is a diff against the public
[`yuchen-zhu-zyc/HybridDiffusion`](https://github.com/yuchen-zhu-zyc/HybridDiffusion)
serving stack (a modified SGLang runtime). It adds the **two-stream Gated DeltaNet
block-end readout** and the **block-diffusion decode** algorithm needed to serve a
Qwen3.5 two-stream checkpoint — i.e. the `LowConfidenceShiftHybridDiffusion` and
`HybridDiffusionSelfSpec` decode paths (`serve.py`'s `self-spec` mode targets
the latter). It touches 14 files under `eval/sglang/srt/…` (config
registration, the dllm decode algorithms + scheduler mixin, the GDN attention
backend, the Qwen3.5 model/logits path, and the CUDA-graph / KV-cache plumbing).

It also fixes two bugs in the upstream fast decode loop. That loop lets a new
request prefill inside a batch that is already decoding (inline absorb):

- **Corrupted requests.** Re-initialising the batch flipped requests that were
  already decoding back to the prefill phase. On the next step self-spec emitted
  nothing for them, skipped their KV trim, and wrote the MASK/draft block into
  their KV cache and GDN state. Their outputs drifted and dropped spans whenever
  requests arrived while others were decoding, i.e. under any concurrent load.
  With the fix, self-spec matches AR again. On a 4B checkpoint, BFCL in
  self-spec went from 66.1 to 80.5, against 81.0 for AR at the same sampling
  settings.
- **Crash.** The absorbed request's radix-cache node was never locked, so
  releasing it underflowed the lock count
  (`AssertionError: dec_lock_ref ... mamba_lock_ref=0`).

Rebuild the backend from the current patch if you built it before this fix.

Known limitation: when self-spec samples (temperature > 0), a prompt that joins a
running batch gets full-vocabulary logits computed for every prompt token, although
only the last one is used. The spike is predictable from prompt length: about
1.5 MB per prompt token for the Qwen3.5 vocabulary (248k entries as bf16, then as
fp32), summed over every prompt absorbed in the same step.

| prompt tokens absorbed in one step | logits spike |
|---|---|
| 4k | ~6 GB |
| 8k | ~12 GB |
| 16k | ~24 GB |

The spike has to fit outside the static pool. `serve.py --mem-fraction` (default 0.8)
leaves about 16 GB of an 80 GB GPU outside it, enough for roughly 8k absorbed prompt
tokens after CUDA-graph and activation overhead. `--mem-fraction 0.7` leaves about
24 GB, enough for roughly 12–16k. Greedy self-spec (temperature 0) takes a tiled
argmax path and is not affected.

## What `self_spec_eval_fixes.patch` adds

Applied after `two_stream_diffusion.patch`; needed for the agentic eval suite (`benchmark/agentic/`), optional
otherwise. It touches 3 files:

- **Presence penalty in self-spec** (`presence_penalty` in the dllm config, e.g.
  `../configs/zoro1_self_spec_b15_g8_pp15.yaml`). The penalty is subtracted from the logit of every token the
  request has already generated, before top-k / top-p, on draft and verify rows alike. Set
  `SGLANG_DLLM_PRESENCE_ROWS` (at least max running requests × block size, e.g. 512) when serving with it: the
  penalty matrix has to exist before CUDA-graph capture, and the server refuses to start without it.
- **KV-slot leak.** A decode step in which every request was a newly absorbed prompt emitted no tokens; the
  loop then skipped those requests' bookkeeping, re-allocated their prompt chunks on the next step and leaked
  the old slots until the KV pool ran out. Servers died minutes into τ².
- **Prefill out-of-memory.** Prompts absorbed on earlier steps keep prefilling a chunk per step, but new
  absorbs didn't count them against the step's budget, so several overlapping absorbs put several 4,096-token
  chunks of fp32 full-vocabulary logits into one forward pass.

## What `unclosed_reasoning.patch` adds

Applied last; touches `serving_chat.py` only and does nothing unless the server runs with
`SGLANG_UNCLOSED_REASONING_AS_CONTENT=1` (the agentic suite sets it). The chat template opens a `<think>` block
and the `qwen3` reasoning parser files everything up to `</think>` as reasoning. A model that answers without ever
writing `</think>` therefore came back with its whole answer in `reasoning_content` and no content: an empty reply,
which τ² rejects. In a τ² airline run this was 48 of 58 empty replies. With the variable set, a non-streamed reply
that ended normally (`finish_reason` "stop", not cut off by the length limit) with no `</think>` is returned as the
content and parsed for tool calls. A reply that closes `</think>` and writes nothing after it stays empty.

## Recipe

### 1. Clone the pinned upstream

```bash
git clone https://github.com/yuchen-zhu-zyc/HybridDiffusion
cd HybridDiffusion
git checkout 6ca547a          # "Initial public release" — the pinned base commit
```

### 2. Apply the patch

```bash
git apply /path/to/inference/zoro-1/sglang/two_stream_diffusion.patch
git apply /path/to/inference/zoro-1/sglang/self_spec_eval_fixes.patch   # optional; see above
git apply /path/to/inference/zoro-1/sglang/unclosed_reasoning.patch     # optional; see above
```

Verify before applying with `git apply --check <patch>` (exit 0 = applies
cleanly). The patch is a diff against this exact commit; apply it from the repo
root.

### Decision readout

For experimental self-spec decisions, also apply this overlay **last**, before
installing. It applies with or without the two optional patches. On the quick
path, run `build_backend.sh` with `SKIP_SETUP=1`, apply the overlay in the
checkout, then run `build_backend.sh` again to build the venv:

```bash
git apply --check /path/to/inference/zoro-1/sglang/decision_readout.patch
git apply /path/to/inference/zoro-1/sglang/decision_readout.patch
```

It exports normalized last-position states from pure causal prefill. The server
requires overlay version **2** before loading weights and verifies prompt endpoint
IDs and sequence lengths. `TRIDA_DECISION_READOUT_AUDIT=1` additionally checks
the exact FP32 export. The server uses one eager worker and serial admission;
each prefix generates and discards one token to retain existing KV cleanup.
Readout mismatches abort only the affected request. A readout deadline drains
the native request; failed abort cleanup makes the server unhealthy. Native
generation holds admission, but client reading speed does not. Rebuild from the
pinned base if the installed overlay is version 1.
Images, zero-token completion, and concurrent readout are not supported.

Run `serve.py --mode decide --decision-backend self-spec --mem-fraction 0.5`
with this environment's Python (`SGLANG_PYTHON`; `DECIDE_PYTHON` selects the stock decision environment). Read
[`DECISION_PROBE.md`](DECISION_PROBE.md) for the failed parity gates and H100 results.

### 3. Install per upstream's instructions

Follow the upstream `eval/` install (validated on Linux / Python 3.10 / NVIDIA
CUDA / H100, uv-based). From the patched `eval/` directory:

```bash
cd eval
HYBRID_DIFFUSION_CACHE_ROOT=/persistent/hybrid-diffusion-cache \
  bash scripts/setup_eval_env.sh
```

This builds a venv (default
`$HYBRID_DIFFUSION_CACHE_ROOT/venvs/hybrid-diffusion-eval`) with the patched
SGLang runtime and its matching FlashInfer source installed. That venv's
`bin/python` is the interpreter that has the patched backend importable — it is
what `serve.py` needs as `SGLANG_PYTHON` below. See the upstream `eval/README.md`
for env knobs and checkpoint download.

### 4. Shape the checkpoint for SGLang

SGLang loads a two-stream Qwen3.5 checkpoint through the
`Qwen3_5DLLMForConditionalGeneration` architecture (the text backbone nested in a
vision-language wrapper — the vision tower is built but never used for text). A
*raw* training checkpoint instead ships a flat `Qwen3_5ForCausalLM` /
`model_type: qwen3_5_text` config, which this SGLang build has no implementation
for: serving it raw fails at load (`causal`) or at the first decode block
(with `missing the decode seed`).

`serve.py` does this automatically for `causal` / `self-spec` (it shapes once into
`$TRIDA_SHAPED_DIR`, default `~/.cache/trida/sglang`, and reuses it). By hand,
`tools/shape_for_sglang.py` fixes this by writing a lightweight *shim* directory:
a rewritten `config.json` plus symlinks of the (unchanged) weights and tokenizer.
Run it once per checkpoint:

```bash
python inference/zoro-1/sglang/tools/shape_for_sglang.py <RAW_CKPT> [<OUT>] [--copy]
# default <OUT> is <RAW_CKPT>_sglang; --copy instead of symlink for a portable dir
```

This is an SGLang-only step — vLLM registers the raw architecture directly and
needs no shaping.

### 5. Point nano-inference at the patched backend

`serve.py` launches `python -m sglang.launch_server` using `$SGLANG_PYTHON`
(defaulting to the current `python`). Set it to the venv interpreter from step 3
and serve the **shaped** directory from step 4:

```bash
export SGLANG_PYTHON=/persistent/hybrid-diffusion-cache/venvs/hybrid-diffusion-eval/bin/python

# trillionlabs/Zoro-1 by default (shaped automatically, step 4), or a local checkpoint as <CKPT>
python inference/zoro-1/serve.py --mode self-spec  --port 30000
python inference/zoro-1/serve.py --mode causal     --port 30000
```

Add `--dry-run` to print the launch command without starting the server.

Once it is up, confirm it generates (SGLang serves the same OpenAI-compatible API).
SGLang uses the `--model-path` it was launched with as the model id. For `causal` /
`self-spec` that is the shaped shim directory under `$TRIDA_SHAPED_DIR` (the `--model-path` in the
`[serve]` launch line), not the repo id, unless you passed `--no-shape`; read it from `GET /v1/models`:

```bash
CKPT=$(curl -s http://localhost:30000/v1/models | python -c 'import json,sys; print(json.load(sys.stdin)["data"][0]["id"])')
curl -s http://localhost:30000/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d "{\"model\":\"$CKPT\",\"messages\":[{\"role\":\"user\",\"content\":\"What is 17 * 24?\"}],\"max_tokens\":64}" \
  | python -m json.tool
```

A JSON reply with `choices[0].message.content` means the backend is serving.

The `self-spec` mode references the shipped decode config in
[`../configs/`](../configs/) — `zoro1_self_spec_b15_g8.yaml` (override with
`--config`). `causal` needs no dllm config. See [`../README.md`](../README.md) for what each mode does
and [`../MODEL_CONTRACT.md`](../MODEL_CONTRACT.md) for what makes a checkpoint
compatible.

## Provenance

- **Base:** `yuchen-zhu-zyc/HybridDiffusion` @ `6ca547a` ("Initial public
  release").
- **Patches:** `two_stream_diffusion.patch`, then `self_spec_eval_fixes.patch` and `unclosed_reasoning.patch` — pure code, no vendored weights.

See [`NOTICE`](NOTICE) for attribution and licensing.
