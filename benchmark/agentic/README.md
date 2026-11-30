# Agentic suite

`run_suite.sh` runs the four tool-use benchmarks against one checkpoint, at the setting our agentic numbers
are measured with, and `summary.py` scores the result:

| Benchmark | What runs | Score |
|---|---|---|
| BFCL v4 | non-live: simple (Python, Java, JavaScript), multiple, parallel, parallel-multiple | non-live overall accuracy |
| Ko-AgentBench | L1–L7, all tasks | judge-voted success rate (SR), levels pooled |
| FunctionChat-Bench | dialog, singlecall, call decision, full sets | mean of the three |
| τ²-bench | airline, retail, telecom, all tasks, 1 trial | mean reward per domain, then mean of the domains |

Each benchmark keeps its own `run_eval.sh` (see its directory); the suite serves the model once and points
all four at it.

## Before the first run

1. Build the diffusion-serving SGLang backend: `bash inference/zoro-1/sglang/build_backend.sh`, then
   `export SGLANG_PYTHON=<the interpreter it prints>` (details: `inference/zoro-1/sglang/README.md`).
2. Set up each benchmark checkout (default `$SCRATCH/<name>`) with its register script:
   `benchmark/bfcl_v4/register_bfcl.sh`, `benchmark/ko_agentbench/register_ko_agentbench.sh`,
   `benchmark/functionchat/register_functionchat.sh`, `benchmark/tau2/register_tau2.sh`.
   The Ko-AgentBench and FunctionChat scripts apply small patches to those benchmarks
   (`trida_eval.patch`, `local_judge.patch`); the scripts say what each one changes.
3. API keys in `.env`, unless you use the local simulator below: `OPENROUTER_API_KEY` (τ² user simulator,
   Ko-AgentBench judge) and the FunctionChat judge's key in `$FCBENCH_DIR/config/openai.cfg`.

## Run

```bash
bash benchmark/agentic/run_suite.sh                                   # trillionlabs/Zoro-1, self-spec, GPUs 0-7
MODEL=/path/to/ckpt MODE=causal bash benchmark/agentic/run_suite.sh
SIM_GPUS=6,7 GPUS=0,1,2,3,4,5 bash benchmark/agentic/run_suite.sh     # local simulator + judges on GPUs 6,7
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
- **Simulator and judges (default, API):** each benchmark's own judge, reached through OpenRouter.

  | Role | Model | Set by |
  |---|---|---|
  | τ² user simulator | gpt-4o-mini | `USER_LLM` (τ²'s own default is gpt-4.1: `USER_LLM=openrouter/openai/gpt-4.1`) |
  | τ² natural-language assertions (retail) | gpt-4.1 | `TAU2_NL_ASSERTIONS_LLM` (`benchmark/tau2/nl_judge.patch`) |
  | Ko-AgentBench judge | gpt-4.1-mini | `JUDGE` |
  | FunctionChat judge | gpt-4.1 | `$FCBENCH_DIR/config/openai.cfg` |

  BFCL has no LLM judge.
- **Simulator and judges (local):** with `SIM_GPUS`, Qwen3.6-35B-A3B on those GPUs is the τ² user simulator and the
  Ko-AgentBench, FunctionChat and τ² natural-language judge. The simulator runs at temperature 0 with thinking off, except in
  telecom (`SIM_USER_THINK_DOMAINS`). Thinking off, it never ends telecom conversations and loops on goodbyes
  until the step limit, which scores 0. Thinking on in retail, turns take minutes and hit the timeout.
  The simulator also needs `--tool-call-parser`: τ²'s telecom user calls tools of its own.

The simulator changes τ² scores a lot. The same checkpoint scored 0.65 / 0.55 / 0.85 (airline / retail /
telecom, test split) with OpenRouter gpt-4o-mini and 0.45 / 0.73 / 0.35 with an earlier local setup that
lacked the two simulator fixes above. Report which simulator and judges a number came from.

### Self-spec needs the patched backend

Without a presence penalty the model can repeat the same tool call in a loop, which costs most in
Ko-AgentBench (0.846 without vs 0.890 with, causal, same checkpoint). In self-spec the penalty comes from the
dllm config (`zoro1_self_spec_b15_g8_pp15.yaml`, the suite's default `SS_CFG`) and is applied by
`inference/zoro-1/sglang/self_spec_eval_fixes.patch`. The same patch fixes two ways the servers died under
long multi-turn load (mostly in τ²): a leak of KV-cache slots when a decode step held only new prompts, and an
out-of-memory error when several new prompts were prefilled in one step. Build the backend with
`inference/zoro-1/sglang/build_backend.sh`, which applies both patches. `run_suite.sh` refuses to run self-spec
with a penalty on a backend without the patch, which would otherwise ignore it silently.

## τ² splits

τ²-bench ships train and test task splits (`data/tau2/domains/<domain>/split_tasks.json`: airline 30/20,
retail 74/40, telecom 74/40). The suite runs all tasks; `tau2_split_score.py` rescores a run on one split.
Score a model tuned on τ² train-split trajectories on the test split only. The test split is 100 tasks,
so one task moves a domain by 2.5–5 points.

`benchmark/tau2/run_eval.sh` also takes `TAU2_SPLIT=train|test` to run one split, and
`TAU2_TASK_IDS_DIR=<dir>` (files `<domain>.txt`, one task id per line) to run chosen tasks.

## Output

`OUT` (default `agentic_out/<tag>_<mode>/`) holds the server, simulator and router logs, `bfcl_score/`,
`koab_reports/`, `fc_output/` and `tau2_results/trida_<domain>/results.json` (every simulation, with the
agent's reasoning).
