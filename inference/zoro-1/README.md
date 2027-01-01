<div align="center">

# Zoro-1 nano-inference

**A minimal, hackable inference stack for one model: [`trillionlabs/Zoro-1`](https://huggingface.co/trillionlabs/Zoro-1).**
Self-speculative generation and typed decisions from one set of weights, behind an OpenAI-compatible API, in a handful of readable files.

[![License](https://img.shields.io/badge/license-Apache%202.0-blue.svg)](../../LICENSE)
[![Python](https://img.shields.io/badge/python-3.11%2B-blue.svg)](https://www.python.org/)
[![Backends](https://img.shields.io/badge/backends-SGLang%20%C2%B7%20vLLM%20%C2%B7%20MLX-8A2BE2.svg)](#backends)

[Quickstart](#quickstart) · [Test it](#test-it) · [Usage](#usage) · [Decisions](#decisions) · [Backends](#backends) · [Contributing](#contributing)

</div>

---

In the spirit of nanoGPT, this directory serves **one model** and nothing else, so every line can be read with that model in mind. Zoro-1 is a 4B two-stream block-diffusion model (Qwen3.5-4B, trained with this repo's [`train/`](../../train/)) that is both an agent model and a decision model:

| `--mode` | what it does |
|---|---|
| `causal` | native autoregressive decoding — the reference |
| **`self-spec`** (default) | the diffusion stream drafts a block, the model's own AR stream verifies it in the same forward pass: generation block 8 (`b15_g8`), several tokens per forward, the AR model's output distribution |
| `decide` | typed decisions (`/v1/systemone`: yes/no, choice, score with probabilities), reason-then-decide, and OpenAI chat from one engine ([Decisions](#decisions)) |

Zoro-1 does not support pure iterative diffusion decoding, so there is no `diffusion` mode. Other models get their own nano-inference next to this one (`inference/<model>/`).

## Quickstart

```bash
# 1. install client deps + point at your serving backend (see Backends below)
source env.example.sh              # sets SGLANG_PYTHON + cache dirs
pip install -r requirements.txt

# 2. serve Zoro-1 (public on Hugging Face: no login needed)
python serve.py --port 30000                 # default mode: self-spec

# 3. call it (OpenAI-compatible)
python chat.py "What is 17 times 24? Answer with just the number."
```

That's it — an OpenAI-compatible endpoint at `http://localhost:30000/v1/chat/completions`. `--mode causal` serves the *same weights* autoregressively; `--mode decide` serves decisions; `--dry-run` prints the launch command without starting a server.

### Model access

The model is resolved as **positional arg → `$TRIDA_MODEL` → `trillionlabs/Zoro-1`** (for `decide`, `$TRIDA_DECIDE_MODEL` first), and the same rule applies to the vLLM script (`CKPT` → `$TRIDA_MODEL` → default) and the notebook. Zoro-1 is public on Hugging Face, so no login is needed (an `HF_TOKEN` only raises download rate limits).

`serve.py` downloads the checkpoint itself before it starts the backend, in every mode, so a `401` / `Repository not found` at that step means a wrong model id, or a private checkpoint your token can't read. The exceptions are `--no-shape`, which passes the id through and leaves the download (and any `401`) to the backend, and `--dry-run`, which downloads nothing. A local checkpoint directory needs no token. The SGLang shim for `causal` / `self-spec` goes to `$TRIDA_SHAPED_DIR` (default `~/.cache/trida/sglang`); `--no-shape` serves the path as given.

## Test it

Three levels, from no hardware to the full stack:

1. **No model, any machine** — wiring, request encoding, decision head, chat parsing:
   ```bash
   pytest -q            # from the repo root; CI runs the same
   ```
2. **Apple Silicon, real generation** — the MLX backend runs Zoro-1 on a Mac (q8 fits 16–18 GB). `verify` checks that self-spec reproduces greedy AR, apart from rounding at near-ties:
   ```bash
   cd mlx && uv sync
   uv run trida-mlx-convert --model trillionlabs/Zoro-1 --out ~/models/Zoro-1-mlx-q8 --bits 8
   uv run trida-mlx-verify  --model ~/models/Zoro-1-mlx-q8
   uv run trida-mlx-server  --model ~/models/Zoro-1-mlx-q8 --port 8080
   ```
   The same server answers decisions at `POST /v1/systemone`: see [`mlx/README.md`](mlx/README.md#decisions-zoro-1-pointer-head).
3. **GPU, everything** — serve each mode and compare with the model card (GSM8K 89.4, MMLU-Pro 63.1 self-spec):
   ```bash
   # wait until the server on port $1 (process $2) answers; give up if it exits or after 30 minutes
   wait_up() {
     for _ in $(seq 180); do
       curl -sf "localhost:$1/v1/models" >/dev/null && return 0
       kill -0 "$2" 2>/dev/null || { echo "server exited before it was ready" >&2; return 1; }
       sleep 10
     done
     echo "server not ready after 30 minutes" >&2; return 1
   }
   # `wait` lets the old server free the port and GPU before the next one starts
   for mode in causal self-spec; do
     python serve.py --mode $mode --port 30000 & pid=$!
     wait_up 30000 $pid && python eval.py gsm8k --num-problems 200
     kill $pid; wait $pid
   done
   python serve.py --mode decide --port 30001        # then the /v1/systemone example under Decisions
   ```

## Usage

**Serve** — two decode modes over one checkpoint, plus `decide`:

```bash
python serve.py --port 30000                       # trillionlabs/Zoro-1 (or $TRIDA_MODEL), self-spec (default)
python serve.py --mode causal    --port 30000
python serve.py /path/to/local/zoro-1 --port 30000   # a local copy
```

Optional `--reasoning-parser qwen3` (or `deepseek-r1`) makes the *server* split the `<think>…</think>` trace, returning `message.reasoning_content` and a clean `message.content`.

### Network access

`serve.py` listens on `127.0.0.1`, so only this machine can reach the API. From another machine, an SSH tunnel needs no
change on the server:

```bash
ssh -N -L 30000:127.0.0.1:30000 <server>
```

To listen on the network, or inside a container with a published port, `causal` and `self-spec` need a key:

```bash
export API_KEY="$(openssl rand -hex 32)"
python serve.py --host 0.0.0.0 --port 30000
```

- Clients then send `Authorization: Bearer <key>`. `chat.py`, `eval.py` and the notebook send no key, so use them
  against a server without one (through the tunnel if it is remote). An `API_KEY` already exported in your shell also
  turns the check on; `serve.py` prints a note when it does.
- **Give the key only to people you trust with the server.** It also opens SGLang's management endpoints, which can
  replace the model's weights. For anyone else, put a reverse proxy that forwards only `/v1/chat/completions` and
  `/v1/models` in front.
- The key is not in the process list, but SGLang writes it to its startup log, so keep that output (and the `--log`
  file) private.
- `--mode decide` has no key. It listens on `127.0.0.1` too; with another `--host`, let only trusted clients reach the
  port.

**Chat:**

```bash
python chat.py "What is 17 * 23?"     # one-shot
python chat.py                         # interactive REPL
```

**Evaluate** — one run, all the numbers. Serve with `--log` so the server's own counters are captured, then point `eval.py` at both the endpoint and that log:

```bash
python serve.py --port 30000 --log server.log &          # any mode; self-spec also logs tok/fwd + acceptance
python eval.py gsm8k --server-log server.log              # full test set
python eval.py mmlu_pro --num-problems 1000               # random subsample (seed 42)
```

```text
gsm8k: 36/40 = 90.00%   errors=0   wall=110s
  throughput : 170 tok/s aggregate (C=8), 45 tok/s per request
  latency    : p50 4.81s  p90 7.92s  mean 5.03s   (mean output 228 tokens, 0.0% hit max_tokens=8192)
  tok/forward: 1.87   [vLLM DiffusionDecoding counters]
  -> results/gsm8k_20260918-160102/summary.json, .../requests.jsonl
```

From the *same* requests you get **accuracy**, **tok/s** (aggregate at the client concurrency `--max-workers`, and per request), **latency** p50/p90/mean, mean output length, and — with `--server-log` — **tokens per forward** (vLLM: from its `DiffusionDecoding` counters; SGLang self-spec: from the algorithm's stats line; SGLang causal logs no counter → `n/a`; causal is 1 by definition). Every request is written to `requests.jsonl` (prediction, gold, tokens, latency) so you can re-slice without re-running. For a per-stream latency profile use `--max-workers 1`; for aggregate throughput raise it. Keep `--max-tokens` a *budget*, not a knob: if the truncation percentage is not ~0, the number measures the budget, not the model. On the vLLM script use `LOG=server.log bash vllm/serve_diffusion.sh`.

Defaults: temp 1.0 / top_p 0.95 / top_k 20, no presence penalty, thinking on, `--max-tokens 8192` — Zoro-1's self-spec sampling setting (the model card's), identical to the SGLang self-spec config. The sampling matches on either backend, but the default draft block does not yet: `serve.py` runs `b15_g8`, `vllm/serve_diffusion.sh` defaults to `SELFSPEC_N=4`, so compare tok/forward and speed across backends only at a matching block setting. Both backends honor these fields in self-spec (vLLM via its stock rejection sampler, `TRIDA_SS_SAMPLE=0` for exact greedy). `gsm8k`/`mmlu_pro` are self-contained (extraction-based). For IFEval and the other suites, use `benchmark/` (lm-evaluation-harness). `chat.py`/`eval.py` pick the served model id up from `/v1/models`, so they work unchanged against either backend.

## Decisions

For stock vLLM 0.32.0, use the [vLLM decision server](vllm/README.md#typed-decisions-stock-vllm-0320).
It shares this API contract and uses one generation engine for decisions, reasoning, and chat.
The instructions below use SGLang.

`serve_decide.py` serves a **decision checkpoint**: one that carries a pointer head (`jev_head.pt`, see [`MODEL_CONTRACT.md`](MODEL_CONTRACT.md#decision-checkpoints-serve_decidepy)). It answers typed questions about a state with calibrated probabilities. It can also reason first and then decide, and it chats with tool calls. All three run from one in-process engine and one copy of the weights, on **stock SGLang ≥ 0.5.22** with causal decoding. No fork or patch is needed.

```bash
pip install "sglang>=0.5.22" fastapi uvicorn             # a stock SGLang env, separate from the diffusion backend's
python serve.py --mode decide --port 30001
#   = python serve_decide.py /path/to/decision-checkpoint --port 30001
#   serve.py runs it under $DECIDE_PYTHON (default: the current python); $TRIDA_DECIDE_MODEL can name the checkpoint
```

```bash
curl -s localhost:30001/v1/systemone -H 'content-type: application/json' -d '{
  "model": "zoro-1",
  "state": {"ticket": "Order #W1 arrived broken. I want my money back.", "order": {"status": "delivered", "total": 42.0}},
  "questions": {
    "intent":  {"type": "choice", "instructions": "What does the customer want?",
                "criteria": {"refund": "money back", "exchange": "a replacement", "info": "just information"}},
    "urgent":  {"type": "noul", "instructions": "Should this jump the queue?"},
    "anger":   {"type": "score", "instructions": "How upset is the customer?", "criteria": ["calm", "annoyed", "angry"]}}}'
# -> {"model": "<served model name>",
#     "answers": {"intent": {"type": "choice", "choice": "refund", "confidence": 0.9794,
#                            "probabilities": {"refund": 0.9863, "exchange": 0.011, "info": 0.0027}},
#                 "urgent": {"type": "noul", "noul": 0.9256},
#                 "anger":  {"type": "score", "score": 1.6872, "legend": {"0": "calm", "1": "annoyed", "2": "angry"}, ...}},
#     "usage": {"input_tokens": ..., "output_tokens": 0}, "timing_ms": ...}
```

- **The API:** `POST /v1/systemone` takes and returns TypeSafe's System One API (0.2.0) shapes, so System One clients, such as the TypeSafe SDK and WorkflowEvals' `typesafe` provider, work
  against this server.
  - `model` is required, as in System One; any name is accepted and the response names the served model
    (the checkpoint directory's basename on `serve_decide.py`, and its lowercased basename on MLX unless overridden).
  - `usage.input_tokens` counts the state once (including its image tokens), plus each question's branch, plus the
    reasoning prompt when `reasoning` runs; `usage.output_tokens` counts the reasoning tokens generated. The CUDA
    and MLX servers use the same definition.
  - Validation errors return 422 with System One's `{"detail": [{"loc", "msg", "type"}]}` body.
  - Our extensions: `images` (one image: base64, a data URL, or `{"url": ...}`), `reasoning`,
    `max_reasoning_tokens` and `temperature`; the response then also carries the reasoning and timing fields.
    Both servers check them the same way, and a bad value is a 422: `reasoning` is `true` / `false` (MLX also
    takes `"auto"`), `max_reasoning_tokens` an integer from 1 to the configured cap (at most 8192), `temperature` a finite number above 0.
    `null` means unset.
  - `POST /v1/decide`, the earlier `{"request": {...}, "reasoning", "temperature"}` envelope, still answers, with a
    `Deprecation` header, and goes away in the next release. Its score `legend` is a list and it has no `model`.
  - Not System One's: `GET /v1/models` keeps the OpenAI shape that `chat.py` and `eval.py` read.
- **Question types:**
  - `noul`: yes/no; the answer is P(yes).
  - `choice`: `{key: description}`.
  - `score`: a list of levels, lowest first; the answer is the expected level.
- **`"reasoning": true`:** the model first writes its reasoning (returned as `reasoning`), then decides with that reasoning added to the state.
  `max_reasoning_tokens` defaults to the configured cap (4,096 by default) and must be between 1 and the server's
  `--reasoning-token-limit` (default 4,096; configurable up to 8,192). The prompt
  plus this budget must fit the configured context; invalid budgets return HTTP 422 on `/v1/systemone` (400 on the deprecated alias).
  Responses include `reasoning_stats.finish_reason`. Both CUDA and MLX use this contract:
  - `answers_source: "reasoned"` means the decision used reasoning. If only the
    conclusion fits the state budget, `reasoning_trimmed: true` reports that trimming;
    the full generated text is still returned as `reasoning`.
  - `cut: "length"` (generation budget), `"empty"` (empty completed text), or
    `"state_limit"` (no room for reasoning) means `answers` holds **direct answers**.
    Every unfinished pass, including aborts or missing completion metadata, uses
    `cut: "length"`; `reasoning_stats.finish_reason` preserves the actual reason.
    `answers_source` is `"direct"`. MLX also retains its `direct` result object.
    `cut: "state_limit"` also sets `reasoning_trimmed: true`: none of the generated
    reasoning fits, so the returned direct answers use no reasoning.
    Clients must check these fields before treating the answers as reasoned.
  WorkflowEvals rejects every `cut` and any `reasoning_trimmed` response in reasoning mode.
  CUDA's decision encoding defaults to `--decision-max-state 7552` and
  `--decision-max-row 8192`. Experimental longer inputs can opt into larger limits,
  with `1 <= state <= row - 640` and `row <= --context-length`. The 640-token
  gap reserves question space; longer questions may need a wider gap. Reasoning
  fitting reserves the longest question's actual encoded length, including delimiters. Existing defaults and strict completion checks are unchanged.
- **Images:** add `"images": [...]` with one base64 string or data URL. A singular `"image"` is a 422. Requests never
  name server files.
- **`POST /v1/chat/completions`:** OpenAI-compatible, streaming (`"stream": true`) or not.
  - It takes `tools`; tool calls come back as `tool_calls`.
  - The thinking comes back as `reasoning_content` (streamed as `reasoning_content` deltas before the content).
  - It honours `max_tokens`, `temperature`, `top_p`, `top_k`, `presence_penalty` and `chat_template_kwargs.enable_thinking`.
  - Responses carry `usage`, and `finish_reason` is `"length"` when `max_tokens` cut the turn.
- **`GET /v1/models`:** the served model id, so `chat.py` and `eval.py` work against this server unchanged.
- **Concurrency:** decisions and chat share the engine and batch together. A decision sent while a long chat is generating returns in tens of milliseconds.
- **From Python:** `DecideEngine(ckpt).decide(...)` / `.chat(...)` / `.chat_stream(...)`, or the `async` versions (`adecide`, `achat`, ...) on `eng.loop` ([`decide_engine.py`](decide_engine.py)).

How it fits a stock engine: a request row is causal, so an option's hidden state is the last hidden state of the row cut off at that option. Each question with K options therefore becomes K+1 prefix prompts in one batched call with `return_hidden_states="last"`, and SGLang's prefix cache shares the work. The head then runs on those vectors. Checked against a transformers implementation of the same head on 200 held-out decision records, the outputs matched to within 0.1% mean probability difference.

## Backends

Two ways to run the decode kernels behind `serve.py`'s API — pick one.

### SGLang (wrapped by `serve.py`)

The default path. `serve.py` launches an SGLang server built from its public upstream. One-time setup: **clone → patch → install** (see [`sglang/README.md`](sglang/README.md)), then:

```bash
export SGLANG_PYTHON=/path/to/backend-venv/bin/python
python serve.py --port 30000
```

SGLang loads Zoro-1 through the two-stream `Qwen3_5DLLMForConditionalGeneration` architecture, so on first use `serve.py` downloads the checkpoint and writes a small shim for it (rewritten `config.json`, symlinked weights) under `$TRIDA_SHAPED_DIR` (default `~/.cache/trida/sglang`), then reuses it. `--no-shape` serves a path as given; [`sglang/tools/shape_for_sglang.py`](sglang/tools/shape_for_sglang.py) does the same step by hand.

### vLLM (native plugin, no fork)

A **self-contained** serve inside a stock **vLLM 0.27.x** install — no fork, no SGLang, no shaping:

```bash
pip install vllm==0.27.*
pip install -e vllm                       # registers the `trida_diffusion` plugin
# one-time: fetch the block-end readout kernel (PolyForm-NC upstream, not vendored)
#   -> vllm/vllm_native_diffusion/KERNELS.md
bash vllm/serve_diffusion.sh                              # trillionlabs/Zoro-1 (or $TRIDA_MODEL), self-spec
MAX_NUM_SEQS=8 bash vllm/serve_diffusion.sh               # batched self-spec (PIECEWISE cuda graphs)
MODE=causal bash vllm/serve_diffusion.sh                  # AR reference; CKPT=<hf-id-or-local-path> for another checkpoint
```

Runs self-spec as an out-of-tree plugin (arch `Qwen3_5ForBlockDiffusion`): FULL cuda graphs for a single stream, PIECEWISE for batched serving, lossless in both. It listens on `127.0.0.1`; `SERVE_HOST` with an `API_KEY` opens it to the network. See [`vllm/README.md`](vllm/README.md) for env knobs, network access and status.

## Install & environment

`serve.py` stays thin and does not set backend plumbing (cache dirs, flashinfer workspace, CUDA stubs). On a fresh machine, source the example first:

```bash
source env.example.sh          # TRIDA_MODEL + SGLANG_PYTHON + cache dirs
pip install -r requirements.txt
```

The **SGLang** backend is not vendored here — build it from its public upstream with the recipe in [`sglang/`](sglang/), then point `SGLANG_PYTHON` at its interpreter. The `shape` step is SGLang-only; vLLM loads the raw architecture directly.

The **vLLM** backend likewise needs one file fetched: `block_causal_readout.py`, the block-end readout kernel, which is PolyForm-Noncommercial upstream. Follow [`vllm/vllm_native_diffusion/KERNELS.md`](vllm/vllm_native_diffusion/KERNELS.md) once; until it is present the plugin will not import.

## Tests

```bash
python test_smoke.py              # no GPU: command construction, modes, the b15_g8 config
pytest -q test_decide_cpu.py      # no GPU: decision requests, prefix prompts, head, chat parsing, HTTP
```

## Contributing

Open directions:

- prefer server-parsed `content`/`reasoning_content` in `chat.py`/`eval.py` when `--reasoning-parser` is set
- decisions on vLLM and MLX ([#60](https://github.com/trillion-labs/trida-stack/issues/60), [#61](https://github.com/trillion-labs/trida-stack/issues/61))
- packaging: pin the SGLang backend dependency (currently the `SGLANG_PYTHON` seam)

Read [`MODEL_CONTRACT.md`](MODEL_CONTRACT.md) for what the serving code expects from the checkpoint, and the repo's [`CONTRIBUTING.md`](../../CONTRIBUTING.md) for the PR process.

## License

Apache-2.0 — see [`LICENSE`](../../LICENSE). Bundled third-party components retain their own licenses; see [`NOTICE`](NOTICE).
