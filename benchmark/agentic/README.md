# Agentic suite

`run_suite.sh` runs the four tool-use benchmarks against one checkpoint, at the setting our agentic numbers
are measured with, and `summary.py` scores the result:

| Benchmark | What runs | Score |
|---|---|---|
| BFCL v4 | non-live: simple (Python, Java, JavaScript), multiple, parallel, parallel-multiple | non-live overall accuracy |
| Ko-AgentBench | L1–L7, all tasks | judge-voted success rate (SR), levels pooled |
| FunctionChat-Bench | dialog, singlecall, call decision, full sets | mean of the three |
| τ²-bench | airline, retail, telecom, all tasks, 1 trial | mean reward per domain, then plain mean of the three domains |

Each benchmark keeps its own `run_eval.sh` (see its directory); the suite serves the model once and points
all four at it.

## Before the first run

1. Build the diffusion-serving SGLang backend: `bash inference/zoro-1/sglang/build_backend.sh`, then
   `export SGLANG_PYTHON=<the interpreter it prints>` (details: `inference/zoro-1/sglang/README.md`).
2. Set up each benchmark checkout (default `$SCRATCH/<name>`) with its register script:
   `benchmark/bfcl_v4/register_bfcl.sh`, `benchmark/ko_agentbench/register_ko_agentbench.sh`,
   `benchmark/functionchat/register_functionchat.sh`, `benchmark/tau2/register_tau2.sh`.
   The Ko-AgentBench and FunctionChat scripts apply small patches to those benchmarks
   (both named `trida_eval.patch`); the scripts say what each one changes.
3. OpenRouter API key (every simulator and judge goes through OpenRouter): `OPENROUTER_API_KEY` in this repo's
   `.env` (τ² simulator and judge) and in `$KOAB_DIR/.env` (Ko-AgentBench judge), and in
   `$FCBENCH_DIR/config/openai.cfg` for the FunctionChat judge:
   `{"api_type": "openai", "api_key": "<key>", "base_url": "https://openrouter.ai/api/v1", "api_version": "openai/gpt-4.1", "temperature": 0.1, "max_tokens": 32768, "n": 3}`.

## Run

```bash
bash benchmark/agentic/run_suite.sh                                   # trillionlabs/Zoro-1, self-spec, GPUs 0-7
MODEL=/path/to/ckpt MODE=causal bash benchmark/agentic/run_suite.sh
BENCHES="bfcl tau2" bash benchmark/agentic/run_suite.sh               # a subset

# one benchmark each (same serving and settings as the suite; same env knobs)
bash benchmark/agentic/run_bfcl.sh            # BFCL v4 non-live
bash benchmark/agentic/run_koab.sh            # Ko-AgentBench L1-L7
bash benchmark/agentic/run_functionchat.sh    # FunctionChat-Bench
bash benchmark/agentic/run_tau2.sh            # tau2-bench

python benchmark/agentic/summary.py agentic_out/<tag>_<mode> [...]     # BFCL / KOAB / FC / tau2 / mean
python benchmark/agentic/tau2_split_score.py agentic_out/<tag>_<mode>  # tau2 on the test split
```

All knobs are listed at the top of `run_suite.sh`. One full run takes about 3–4 hours on one 8-GPU node; τ² is
most of it.

Before it starts any server, the suite checks that each selected benchmark is set up (checkout, env, patch) and
that its simulator or judge has a key, and lists everything missing at once.

Runs can share the benchmark checkouts: each run sends the benchmarks its own agent label
(`<model name>-<host>-<pid>`, e.g. `trida-2.0-A-node1-12345`), which names its Ko-AgentBench logs and reports, its FunctionChat cache and output, and
its τ² simulations, so two suites at once (two models, or two nodes on one `$SCRATCH`) never touch each other's
results. Give each concurrent run on one node its own `GPUS`, `ROUTER_PORT` and `BASE_PORT`.

## The tracked setting

These are the settings our reported numbers use. Changing any of them changes the scores, so compare
runs only within one setting.

- **Serving:** one SGLang replica per GPU behind `benchmark/serving/router.py`, `--tool-call-parser qwen3_coder`,
  `--reasoning-parser qwen3`, `--chunked-prefill-size 4096`, memory fraction 0.6, 32 running requests.
- **Sampling:** temperature 1.0, top-p 0.95, top-k 20, min-p 0, **presence penalty 1.5**, for every benchmark.
  In `MODE=causal` the router forces these on every request (`FORCE_SAMPLING`), overriding what each benchmark
  sends (BFCL asks for 0.001, FunctionChat 0.1, τ² 0). In `MODE=self-spec` the server samples with the
  settings in the dllm config (`SS_CFG`, default `zoro1_self_spec_b15_g8_pp15.yaml`) and ignores the request's.
- **Budgets:** Ko-AgentBench 32,768 tokens per call, 1,200 s timeout, 8 tasks at a time; τ² 16,384 tokens per
  agent turn, 1,200 s per simulation, 16 conversations at a time.
- **Simulator and judges:** each benchmark's own model, always through OpenRouter; no local judge.

  | Role | Model | Set by |
  |---|---|---|
  | τ² user simulator | gpt-4.1 (τ²'s own default) | `USER_LLM` |
  | τ² natural-language assertions (retail) | gpt-4.1 | `TAU2_NL_ASSERTIONS_LLM` (`benchmark/tau2/nl_judge.patch`) |
  | Ko-AgentBench judge | gpt-4.1-mini | `JUDGE` |
  | FunctionChat judge | gpt-4.1 | `$FCBENCH_DIR/config/openai.cfg` |

  BFCL has no LLM judge.
The simulator changes τ² scores a lot: the same checkpoint scored 0.65 / 0.55 / 0.85 (airline / retail /
telecom, test split) with gpt-4o-mini as the simulator, and differently with other simulators. Report which
simulator and judges a number came from.

### Self-spec needs the patched backend

Without a presence penalty the model can repeat the same tool call in a loop, which costs most in
Ko-AgentBench (0.846 without vs 0.890 with, causal, same checkpoint). In self-spec the penalty comes from the
dllm config (`zoro1_self_spec_b15_g8_pp15.yaml`, the suite's default `SS_CFG`) and is applied by
`inference/zoro-1/sglang/self_spec_eval_fixes.patch`. The same patch fixes two ways the servers died under
long multi-turn load (mostly in τ²): a leak of KV-cache slots when a decode step held only new prompts, and an
out-of-memory error when several new prompts were prefilled in one step. Build the backend with
`inference/zoro-1/sglang/build_backend.sh`, which applies both patches. `run_suite.sh` refuses to run self-spec
with a penalty on a backend without the patch, which would otherwise ignore it silently.

### Answers left inside the reasoning

The chat template opens a `<think>` block, so the `qwen3` reasoning parser treats everything up to `</think>` as
reasoning. The model sometimes answers without ever closing the block, and that answer came back as
`reasoning_content` with no content: an empty reply. τ² rejects an empty reply and retries the whole simulation,
and a simulation that fails three times scores 0. `inference/zoro-1/sglang/unclosed_reasoning.patch` returns such a
reply (one that ended normally, with no `</think>`) as the content, and the suite turns it on
(`SGLANG_UNCLOSED_REASONING_AS_CONTENT=1`; set it to 0 for the parser's plain behaviour). On τ² airline it took
the score from 0.54 to 0.64 and the empty replies from 58 to 3, with every simulation ending normally.

### CUDA graphs in self-spec

With CUDA graphs, about 1 self-spec reply in 25–40 decoded into runs of `!` (token id 0): `!!!!`, `cannot!see!the`,
or came back empty. Every one of them (53 in two τ² airline runs) was a request that resumed from a cached prompt
prefix. Replaying the servers' logged traffic offline reproduced it (9 of 80 requests), and without CUDA graphs
the same replay gave none; neither the presence penalty nor overlap scheduling is the cause. Without graphs a τ²
airline run had 0 corrupted replies in 597 and took 18% longer.

Turning graphs off is no clean fix, though: it changes what the model does. On τ² telecom, two runs that differed
only in CUDA graphs scored 0.939 with them and 0.693 without (33 tasks passed only with graphs, 5 only without),
almost all of it in `mobile_data_issue` (32/36 against 10/36); the graphs-on run still had corrupted replies in 10
of 114 simulations. A second pair agrees (0.851 with, 0.737 without). Either path may be the faulty one; neither
is found yet.

On BFCL the two scored the same (0.817 with graphs, 0.825 without, in a side-by-side run), and graphs-on
generated 1.8× faster. So the suite serves every benchmark with CUDA graphs and accepts the occasional corrupted
reply; `CUDA_GRAPH=0` turns them off.
`--disable-radix-cache` is no alternative: self-spec then crashes (`IndexError` in its decode loop).

To look at what the model wrote in empty replies, run with `CAPTURE_EMPTY=1` (the router records them and the
servers log every raw reply) and then `python benchmark/agentic/empty_replies.py <out_dir>`. `SERVER_EXTRA` passes
more flags to every SGLang server.

## τ² splits

τ²-bench ships train and test task splits (`data/tau2/domains/<domain>/split_tasks.json`: airline 30/20,
retail 74/40, telecom 74/40). The suite runs all tasks; `tau2_split_score.py` rescores a run on one split.
Score a model tuned on τ² train-split trajectories on the test split only. The test split is 100 tasks,
so one task moves a domain by 2.5–5 points.

`benchmark/tau2/run_eval.sh` also takes `TAU2_SPLIT=train|test` to run one split, and
`TAU2_TASK_IDS_DIR=<dir>` (files `<domain>.txt`, one task id per line) to run chosen tasks.

The τ² score is the plain mean of the three domain scores, as the official leaderboard (taubench.com) computes
its overall score; each domain counts equally regardless of its number of tasks. `tau2_split_score.py` also
prints the task-weighted score (tasks passed over all tasks) for reference.

## Output

`OUT` (default `agentic_out/<tag>_<mode>/`) holds the server, simulator and router logs, `bfcl_score/`,
`koab_reports/`, `fc_output/` and `tau2_results/trida_<domain>/results.json` (every simulation, with the
agent's reasoning).
