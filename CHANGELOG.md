# Changelog

All notable changes to this project will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

## [0.3.0] — 2026-12-28

Security fixes for the MLX server, Zoro-1 Chat and decision requests: please update if you use any of them.

What may need a change on your side:

- The MLX server needs a flag for browser UIs, other host names and local image paths (Security).
- `serve_diffusion.sh` (vLLM) listens on this machine only, unless you set an address and a key (Changed).
- The training/eval stack, the vLLM plugin and the MLX package need Python 3.11 or later (Changed).

### Added

- Zoro-1 Chat: a starter set of Korean MCP servers (Settings → Korean MCP, off until switched on) and a chart tool.
  The spell checker and the document reader ask before every call. Records:
  `docs/oss/intake/0023-korean-mcp-servers.md`.
- Commenting `/take` on a `good first issue` assigns it to you (`tools/claim_issue.py`): one person per issue, one
  such issue per person. An issue closed by the person's merged pull request counts, with or without `/take`.
  It also works on `help wanted` issues, with no limit over time but one open issue at a time.
- `tau2_split_score.py` also prints the task-weighted τ² score (tasks passed over all tasks) next to the official
  plain mean of the domain scores.
- `benchmark/agentic/`: `run_suite.sh` runs BFCL v4 non-live, Ko-AgentBench L1–L7, FunctionChat-Bench and
  τ²-bench against one checkpoint at the setting our agentic numbers use, with each benchmark's own simulator and
  judges through OpenRouter; `summary.py` and `tau2_split_score.py` score the output.
- τ²-bench runner: any OpenAI-compatible user simulator (`USER_LLM_ARGS`, per domain with
  `USER_LLM_ARGS_<domain>`), train/test splits (`TAU2_SPLIT`), task lists (`TAU2_TASK_IDS_DIR`), `AGENT_TEMP`,
  and `TAU2_SAVE_PREFIX` so two runs sharing a checkout do not overwrite each other's simulations.
- `inference/zoro-1/sglang/build_backend.sh` builds the SGLang diffusion backend in one step (clone at the pinned
  commit, apply the patches, build the venv). New `self_spec_eval_fixes.patch`, applied after
  `two_stream_diffusion.patch`: presence penalty in self-spec decoding (`presence_penalty` in the dllm config,
  with `SGLANG_DLLM_PRESENCE_ROWS` set at serve time), and fixes for two ways servers died under long multi-turn
  load (a KV-slot leak when a decode step held only new prompts, and an out-of-memory error when several new
  prompts were prefilled in one step). New config `zoro1_self_spec_b15_g8_pp15.yaml` (presence penalty 1.5),
  the agentic suite's default in self-spec.
- τ²-bench runner: the default user simulator is now OpenRouter gpt-4.1, τ²-bench's own default (was gpt-4o-mini).
  τ² scores depend strongly on the simulator, so they are not comparable with gpt-4o-mini runs.
- `benchmark/agentic/run_bfcl.sh`, `run_koab.sh`, `run_functionchat.sh`, `run_tau2.sh`: one benchmark each, with
  the suite's serving and settings.
- τ²-bench: `register_tau2.sh` pins tau2-bench to `1901a30` (it cloned the latest commit before) and applies
  `nl_judge.patch`, so `TAU2_NL_ASSERTIONS_LLM` can route the natural-language-assertion judge (retail; upstream
  hard-codes OpenAI gpt-4.1). With an OpenRouter simulator, `run_eval.sh` sends it to OpenRouter gpt-4.1.
- FunctionChat: the judge config's `base_url` is honoured, so the gpt-4.1 judge can run through OpenRouter, and
  `FC_JUDGE_CFG` picks the config file per run. BFCL handler: `TRIDA_BFCL_SAMPLING` sampling override.
- Experimental stock vLLM decision serving at `/v1/systemone`, with one model,
  request-indexed hidden-state capture, shared reasoning/usage and disconnect cleanup.
  `/v1/decide` remains a deprecated alias; existing parity and latency limits are documented.
  The vLLM reader supports both head filenames, context validation follows the configured
  row limit, and disconnected nonstreaming chats cancel and drain their native work.
- Community demos for Zoro-1 (`demo/zoro-1/`), with a guide and templates for adding your own: Zoro Draw (a multiplayer
  drawing game), second-thought (a toy self-driving car) and jev-router (routes prompts by effort and skill). Demos are
  in the repository, not in the release archive.
- Guides for newcomers: `FAQ.md`, `SUPPORT.md` (where to ask what) and `docs/troubleshooting.md` (error messages and
  their fixes).

### Changed

- Decision `usage` now has one definition on both servers: `input_tokens` counts the shared state once (including
  image tokens), each question's branch, and the reasoning prompt when reasoning runs; `output_tokens` counts the
  reasoning tokens the engine generated.
- The training/eval stack pins transformers 5.10.1 (was `>=4.57,<5`). 4.x cannot load Qwen3.5, the trainer's default
  model; 5.13 and later break the trainer, so the pin is exact, and CI now installs it instead of the newest release.
  This also moves `huggingface_hub` to 1.x. To run Trida-7B-Preview (`trust_remote_code`), use the benchmark serving
  venv, which keeps transformers 4.57.1. Fixes PYSEC-2026-2289, PYSEC-2026-3929 and PYSEC-2026-4174 for this stack.
- **Breaking** for remote clients: `inference/zoro-1/vllm/serve_diffusion.sh` listens on `127.0.0.1` instead of every
  interface. To serve other machines, set `SERVE_HOST=<address>` and `API_KEY` (clients send
  `Authorization: Bearer <key>`), or use an SSH tunnel; a non-loopback `SERVE_HOST` without a key exits 2. The key
  covers vLLM's `/v1` routes, not all of them (`inference/zoro-1/vllm/README.md`, Network access).
- `CONTRIBUTING.md`: a quick setup without a GPU, from a fork, with the packages CI installs. The GravityOCR
  `setup.sh` tests skip on bash older than 4 (macOS) instead of failing; Linux CI still runs them.
- `CONTRIBUTING.md`: the push guard is for clones of the internal repository only. Contributors who followed the old
  text could not push to their own fork.
- **Breaking:** the training/eval stack and the vLLM plugin require Python 3.11 or later (was 3.10). filelock
  4.2.1 and later, which the advisory floors need, have no 3.10 release, so `pip install -r requirements.txt`
  already failed on 3.10. CI runs 3.11. `requirements-lock.txt` is regenerated for 3.11 from the existing pins: it
  drops the 3.10 backports (`async-timeout`, `exceptiongroup`), adds `pillow`, which `requirements.txt` declared
  but the lock missed, and pins setuptools 81.0.0, since torch 2.11.0 requires `setuptools<82` (the 84.1.0 pin
  from #77 could not be installed alongside it). Environments with their own pins stay on 3.10: the
  HybridDiffusion SGLang backend venv, the GravityOCR scoring venv and Ko-AgentBench's venv.
- `tools/check_advisories.py` fails when a report it is given is missing or empty: on 3.10 the root and
  `inference/zoro-1` pip-audit scans could not resolve and wrote none, which the gate read as clean. An
  exception now covers its advisory only on the package it names (`component`, PEP 503-normalised), not
  the same advisory id in another package; and an `expires` that is not a date (a quoted string never
  expired) fails the gate.
- Documented a known issue: with CUDA graphs, about 1 self-spec reply in 25–40 decodes into runs of token 0
  (`!!!!`) or comes back empty. Turning graphs off (`CUDA_GRAPH=0`) avoids it, but τ² telecom then fell from 0.939
  to 0.693 in an A/B run (BFCL unchanged), so the suite keeps them on. Which path is faulty is still open.
- The agentic suite returns a reply that never closes its reasoning block as the content instead of an empty reply
  (`inference/zoro-1/sglang/unclosed_reasoning.patch`, applied by `build_backend.sh`; on by default through
  `SGLANG_UNCLOSED_REASONING_AS_CONTENT`, checked at preflight). τ² airline: 0.54 → 0.64, empty replies 58 → 3.
- `CAPTURE_EMPTY=1` makes the suite record every empty reply (router, `ROUTER_CAPTURE_EMPTY`) and every raw reply
  (server request logs); `benchmark/agentic/empty_replies.py` shows what the model wrote in each. `SERVER_EXTRA`
  passes more flags to the SGLang servers.
- `benchmark/agentic/run_suite.sh` sends the benchmarks a label unique to each run (`SERVED`, default
  `trida-suite-<host>-<pid>`) and moves out only its own Ko-AgentBench, FunctionChat and τ² results, so concurrent
  runs sharing the benchmark checkouts no longer delete or overwrite each other's. It also checks every selected
  benchmark's setup and keys before serving.
- `benchmark/agentic/summary.py`: the τ² score averages each task's trials first; with more than one trial it
  summed every simulation over the task count and could exceed 1.
- `inference/zoro-1/sglang/build_backend.sh` installs a uv-managed Python 3.10 when none is on PATH (upstream's
  venv setup requires one), or takes `PYTHON_BIN`.
- `benchmark/bfcl_v4/run_eval.sh` no longer launches a second set of server replicas after `launch_pool`
  (it did so even when `REMOTE_OPENAI_BASE_URL` pointed at a running endpoint). `BFCL_PROJECT_ROOT` and
  `BFCL_THREADS` can now be set from outside.
- `benchmark/serving/router.py` polls each replica's `/health` and skips replicas that stop answering (a hung
  scheduler never errors, so failover alone did not catch it). `ROUTER_FORCE_SAMPLING` (JSON) overrides the
  sampling settings of every request.
- `benchmark/serving/pool.sh`: the startup chat self-check allows 4,096 tokens (`SELFCHECK_MAX_TOKENS`); 512
  could be spent entirely on reasoning and fail a healthy server.
- Ko-AgentBench and FunctionChat-Bench setup now patch those checkouts (`trida_eval.patch` in each). `ko_agentbench/run_eval.sh` passes `--concurrency`, which upstream Ko-AgentBench
  does not have, so earlier setups failed at the first run.
- `trillionlabs/Zoro-1` is public on Hugging Face, so the docs no longer tell users to request access and
  `hf auth login` before downloading it: COMPLIANCE.md section 4b (now `public`, which the model-card check
  compares against the Hub), the root and Korean READMEs, `inference/zoro-1` (README, `serve.py`,
  `env.example.sh`, notebook, vLLM README and `serve_diffusion.sh`) and `demo/zoro-1/README.md`.
- MLX package (`inference/zoro-1/mlx`): requires Python 3.11 or later (was 3.10; `uv sync` already used
  3.12). Pillow 13 and filelock 4.1.1+, which fix the advisories under Security, dropped 3.10.
- CI: `supply-chain.yml` runs the release's advisory gate (syft + grype over the tracked tree, every
  lockfile including `uv.lock`) on every PR, push and weekly, so a lock the pip-audit steps don't read
  fails on the PR instead of at release. An advisory in any lock now fails PRs unless that advisory already
  has an exception (exceptions match by advisory id or alias). `check_advisories.py` also counts matches a
  `.grype.yaml` told grype to ignore: suppressions belong in `exceptions.md`. Cutting a release
  (GOVERNANCE.md) now needs Supply chain green, from a run that day.
- Decision servers: deprecated `POST /v1/decide` responses now also include `usage` (`input_tokens`, `output_tokens`).
- Decision servers: a request with a singular `image` is refused with 422 and pointed to `images`. It was ignored, so
  the answer came from the text alone.
- MLX server: a decision request to a checkpoint without a decision head returns 503 (was 400), and a bad option in a
  streamed request is refused before the stream starts instead of inside it.
- MLX: `decision_head.*` is preferred over `jev_head.*` whatever the file type, as `MODEL_CONTRACT.md` says. An old
  `jev_head.safetensors` used to win over a newer `decision_head.pt`.
- Exporting a decision checkpoint requires text weights that are all bf16 or all fp32, and refuses anything else before
  writing. The export recorded the type of the first tensor only.
- Licensing: the lines we add in our patches to the HybridDiffusion kernels are Apache-2.0. The patched kernels stay
  PolyForm Noncommercial, so two-stream training and diffusion serving are still noncommercial-only (`COMPLIANCE.md`).
- `inference/zoro-1/serve.py --mode decide` stops with an error for options it can't use (`--tp`, `--dtype`,
  `--max-running`, `--cuda-graph-bs`, `--config`, `--reasoning-parser`). They were ignored without a message.

### Deprecated

- Still here in this release: `POST /v1/decide`, and the old training imports (`train.jev`, `train.hf_block_diffusion*`),
  which earlier notes said would be gone by now. They will be removed in a later release, so please move to
  `/v1/systemone` and the new import paths.

### Removed

- `inference/zoro-1/eval_ifeval.py` and the bundled Google Research IFEval scorer (`inference/zoro-1/ifeval_lib/`),
  with their dependencies (`absl-py`, `immutabledict`, `langdetect`, `nltk`). Run IFEval through
  lm-evaluation-harness (see `benchmark/README.md`).
- Development notes and one-off cluster jobs that nothing referenced: seven design notes in
  `inference/zoro-1/vllm/docs/`, the two draft-align notes in `train/docs/`, `train/tools/draftalign/` and
  `benchmark/serving/dflash/`. They stay in git history. The work logs, job scripts and results behind numbers the
  docs still quote are kept.
- `benchmark/bfcl_v4/run_eval_ext.sh`, a stale copy of `run_eval.sh`.

### Fixed

- Training no longer destroys the model on one NaN or infinite gradient: that update is skipped and logged, and ten in
  a row stop the run before another checkpoint is saved.
- The README's training command now includes the required `--dataset`.
- `inference/zoro-1/eval.py`: `mmlu_extract` no longer reads the first letter of a word, or the article "a", as the
  choice ("The answer is clearly (D)" gave C, now D). MMLU-Pro accuracy from `eval.py` can differ slightly from
  earlier runs, up or down.
- `inference/zoro-1/eval.py`: `gsm8k_extract` reads "$18.00" as 18 (was 00, or 18.00 inside `\boxed{}`) and
  "5 apples, yes" as 5 (was empty). These replies were marked wrong, so GSM8K accuracy from `eval.py` can differ
  slightly from earlier runs.
- `benchmark/gravityocr/score.py`: a Markdown table row of `-` cells (no value) is kept as data instead of being
  dropped as a separator. Predictions that are HTML tables, which GravityOCR writes, score as before.
- Resuming a run no longer fails when some parameters never received a gradient, for example with `--decision_only`.
  They start with fresh optimizer state, and the log names them.
- Training stops with a clear error when a rank gets no usable batch in a full pass over the data. It used to loop
  forever.
- Single-turn training keeps Qwen3.5 answers that have no reasoning. They were dropped.
- Decision servers: numbers that are infinite, not a number or extremely large are refused with a clear error instead
  of failing with a 500.
- Decision servers: tool use with OpenAI clients works past the first step, and `developer` messages and later system
  messages are accepted. These requests failed with a 500. Invalid tool arguments, messages the template rejects, and a
  prompt or `max_tokens` that does not fit the context length now get a 400, before a stream starts.
- MLX server and Zoro-1 Chat: a `write_file` call cut off by the token limit no longer empties the file. The server drops
  the unfinished call, keeps complete ones, and reports `finish_reason: "length"` whenever the limit cut the reply. The
  app refuses `write_file` without `content`.
- MLX agent: the calculator refuses powers too large to work out, which could hang it.
- MLX data tools: mining decision logs skips broken records instead of stopping, and reads `/v1/systemone` requests
  correctly. The user simulator reads the first complete JSON object in a reply.
- `benchmark/gravityocr/score.py`: empty cells at the edge of a Markdown table row are kept, so columns stay aligned.
- GravityOCR: `setup.sh` and `verify_fetch.sh` work without GNU `install -D`.
- `tools/check_advisories.py` handles empty lists and YAML timestamps in a report, and fails when a grype report has no
  `matches` list.
- `run_eval.sh` for FunctionChat, Ko-AgentBench and τ²-bench runs without `SCRATCH` set and uses the home folder, as the
  setup scripts do.
- `benchmark/serving/serve_qwen3_ar_openai.py` starts again. It imported a file that isn't in this repository.
- Docs: decisions do work on MLX, the MLX server's default context length is 65,536, and the training notebook names the
  right requirements file. The install steps now include `flash-linear-attention`, which Qwen3.5 training needs.

### Security

- MLX server: web pages can no longer call it. It sent `Access-Control-Allow-Origin: *`, so any site open in the
  user's browser could use the model and read the replies. Requests with an `Origin` are refused unless
  `--allow-origin` names it, and on a loopback address the `Host` must be local too. **Breaking:** a browser UI needs
  `--allow-origin <its origin>`, a client that uses another host name for this machine needs `--allow-host`, and image
  sources that are local paths need `--allow-local-images`.
- Zoro-1 Chat: a command run in the read-only sandbox can no longer leave code that a later approved command runs, and
  its `git` ignores the repository's `core.fsmonitor`. Auto mode now asks for risky commands however they are written
  (`/bin/rm`, `sh -c`, `git -C . push`), and for links and redirects to the user's own network.
- Decisions with reasoning: control tokens (`<|im_end|>`) in a request's state or questions are neutralised, as they
  already were without reasoning. Such text could add a system message of its own.
- `filelock` 4.3.0 everywhere: 17 advisories published 2026-12-04 (GHSA-v72p-9mx4-gh3c and others) affect
  every earlier version, and failed the weekly advisory scan on main. The root `requirements.txt` floor and
  `requirements-lock.txt`, and the GravityOCR server lock (`inference/gravityocr/sglang`, regenerated with
  `--exclude-newer-package filelock=…` so only filelock moves past its resolution date); #125 moved
  `inference/zoro-1` and the vLLM decide lock.
- MLX `uv.lock` (`inference/zoro-1/mlx`): Pillow 13.0.0 (was 12.3.0, 42 advisories), filelock 4.3.0 (was
  4.0.6, 14, plus the 17 above) and certifi 2026.10.23 (v0.2.0 had 2026.7.22; GHSA-6q48-6c7w-9gw2 is fixed in 2026.10.18). These failed the v0.2.0 release
  SBOM gate, so v0.2.0 shipped without its SBOM, checksums or attestation. All three are
  floored in `pyproject.toml` (filelock and certifi as uv constraints, since they are transitive) and in
  `requirements.txt`.
- GravityOCR: `serve.sh` refuses a `TMPDIR` that another local user could change, and `setup.sh` checks the SGLang
  checkout without running commands from its git settings.
- Every `torch.load` of a decision head passes `weights_only=True`. The pinned torch already did this by default.

## [0.2.0] — 2026-11-16

GravityOCR serving with self-speculative decoding, the System One decision API, and Zoro-1 Chat for the Mac.

### Added

- `inference/gravityocr/mac/`: the Gravity app's MLX engine (0.3.4), copied unchanged into `mac/ocr` with
  `VENDORED.sha256` (checked by a test), contributed by Trillion Labs under Apache-2.0, and a hashed
  lock of the package versions the app bundles (Pillow raised to 13.0.0 for 42 advisories) that
  `mac/setup.sh` installs from PyPI. CI scans the lock with pip-audit. `benchmark/gravityocr/run.sh` evaluates
  on an Apple Silicon Mac with it (`BACKEND=mac`, the default there).
- `benchmark/workflow_evals/`: [TypeSafe WorkflowEvals](https://github.com/typesafe-ai/WorkflowEvals),
  pinned and patched at setup with a `trida` provider, runs the four business workflows against
  `/v1/systemone`, directly or with reasoning, and rejects every cut or trimmed reasoning response.
  Code and dataset revisions are pinned. The invoice dataset is Apache-2.0; the other three state no
  licence and run only locally behind `--allow-unverified-datasets` (maintainer exception,
  [intake 0011](docs/oss/intake/0011-workflowevals.md)); no dataset content is committed. CI runs the
  adapter and setup tests offline with a read-only token.
- `POST /v1/systemone` on the SGLang decision server (`serve_decide.py`) and the MLX server: typed
  decisions in TypeSafe's System One API 0.2.0 shape (`{"state", "model", "questions"}` ->
  `{"model", "answers", "usage"}`, score `legend` as `{"0": level, ...}`, 422 validation errors), so
  System One clients such as the TypeSafe SDK work unchanged. `images`, `reasoning`,
  `max_reasoning_tokens` and `temperature` are extensions (#92),
  checked the same way on both servers (a bad value is a 422).
- System One reasoning: `POST /v1/systemone` (and its deprecated `/v1/decide` alias) with `"reasoning": true` (CUDA `inference/zoro-1/serve_decide.py`
  and the MLX server): `max_reasoning_tokens` (default: the configured cap, 4,096) must be between 1 and the server's
  `--reasoning-token-limit` (default 4,096, at most 8,192) and fit the context with the prompt, or the
  request gets HTTP 422 (400 on the deprecated alias). Responses add `reasoning_stats` and `answers_source`. Reasoning that does not
  finish (`cut: "length"`, with the actual reason in `reasoning_stats.finish_reason`), that finishes empty (`"empty"`), or that
  has no room in the state (`"state_limit"`) returns the **direct** answers with `answers_source: "direct"` instead of
  deciding on partial reasoning; reasoning too long for the state keeps its end and reports
  `reasoning_trimmed`. Clients that treated every reasoning response as reasoned must check these
  fields. CUDA adds opt-in `--decision-max-state` / `--decision-max-row` limits (defaults unchanged).
  The shared option validator uses the configured server cap, including requests with reasoning disabled.
- `inference/gravityocr/`: serving for `trillionlabs/GravityOCR`, a GLM-OCR-based document OCR
  model, with self-speculative decoding. It runs on upstream SGLang v0.5.10 (Apache-2.0) plus a
  committed patch and the seven new files the patch needs, in a separate Python 3.12
  environment that `sglang/setup.sh` builds from a resolved lock: it applies the patch, verifies
  the checkout byte for byte, and builds SGLang offline with the locked build backend.
  `validated-freeze.txt` and a fixed resolution date make the lock reproducible from the repo.
  `serve.sh` launches it (`MODE=self-spec` by default, or `causal`), binds to 127.0.0.1 by
  default, refuses a non-loopback `SERVE_HOST` without `API_KEY`, and runs one tokenizer worker
  unless `TOKENIZER_WORKERS` asks for more. It locks SGLang's management endpoints with a
  fresh random admin key on every start and hands the keys over through a FIFO, so they never
  reach a file, a command line or an environment. `EXTRA_ARGS`
  accepts only a fixed list of logging and capacity options. `ocr_request.py` sends one crop
  through the OpenAI-compatible API (`--task text|table|formula`, key from `$API_KEY` only,
  redirects refused). Self-spec applies the request's sampling settings, penalties,
  `logit_bias`, `min_tokens` and grammars as causal decoding does, and returns log
  probabilities; the README states what it reproduces. The patch also changes four upstream
  SGLang behaviours for every server it builds: every tokenizer worker checks the keys, `/server_info` and the logged server arguments
  no longer contain them, the tokenizer workers' shared-memory segment is private, and a
  single-node server's torch.distributed rendezvous runs on 127.0.0.1 with a store that listens
  on loopback only (upstream binds it on every interface). CPU tests cover the patch and its
  pin, `setup.sh` and the lock, the launcher, the request client, the self-spec commit,
  sampling and grammar logic, the auth changes, the ViT graph settings, the loopback
  rendezvous, and that the patch leaves other SGLang models and speculative algorithms as
  upstream has them.
  The advisory job scans the lock; the findings its SGLang, torch, transformers and diskcache
  pins cannot fix carry exceptions in `docs/supply-chain/exceptions.md`, and the weekly
  fetch-recipe job checks that the patch still applies at its pinned commit. None of it uses
  the PolyForm-NC kernels.
- Zoro-1 Chat 0.6.0: **a personal knowledge graph** learned from chats (`inference/zoro-1/mlx/app/Knowledge`,
  a standalone Swift package with its own `kg-selftest`).
  - **Learning:** after each reply, Zoro-1 decides whether there is something lasting to remember and
    proposes `subject —relation→ object` facts from your messages, grounded web answers and the documents
    it read. Web and document facts need a quote that is really in what was read. Each relation has types
    for its two ends: a fact that fits only the other way round is turned around, and one that fits neither
    way is dropped. Zoro-1 also types new entries (a Role type for job titles) and links names to existing
    entries.
  - **Provenance:** each fact records when and how it was added, the chat, the model, the source page or
    file with its quote, your message, and a history of changes. Functional relations end the older fact
    instead of deleting it.
  - **`/update-kg [focus]`:** learns from the whole chat (every turn, page and document), without the gate.
  - **Using it:** the facts relevant to a message go with it, fixed when the message is sent so the prompt
    cache still matches; `recall`, `remember` and `forget` tools.
  - **Knowledge window** (⇧⌘K): Focus, All (every entry and group, isolated ones too, laid out by force;
    drag, pinch, Fit) and Relations views. Facts are arrows from subject to object, dashed once ended.
    An inspector edits entries and facts. A chip under each reply lists what it added, with Undo.
  - **Brain button** in the sidebar: a pixel brain with a graph on it that shows learning, new facts and
    relations waiting for review.
- Zoro-1 Chat:
  - **Web browsing:** `fetch_url` returns a page outline (title, sections, links, start of the text), and
    `find_in_page`, `read_section` and `open_link` navigate the page. The system prompt carries today's
    date and asks for answers quoted from the page, and a "backed by the pages" reply check runs after web
    tools.
  - **Auto and manual approvals:** auto mode runs writes and commands without asking. Risky patterns always
    ask, and Zoro-1 judges the rest (P(safe) ≥ 0.8 runs).
  - **Code viewer:** a right-hand panel with each written file's diff or current contents.
  - **Scratch folder:** each chat gets a working folder that the model writes to without approval.
    Long tool outputs are saved there with a preview and a path, `read_file` reads slices with `offset`,
    and the toolbar's *Scratch* button lists the files.
  - **Decision labels:** each reply keeps its typed decisions. You mark the right answers, and
    `trida-mlx-datamine` writes them to `decision_labels.jsonl` as kev records (`--jev_data`).
  - **`read_pdf`:** reads PDF text, with scanned pages as images.
  - **Undo for `write_file`.**
  - **Chats:** search and rename, and a context meter next to the composer.
  - **`locate_files`:** a folder step for folders over 480 files, and an on-disk index of file summaries.
  - **Agent mode is always on;** the toggle and `/agent` are gone.
  - **Mascot:** a bigger panel; tool props and speed lines; tidying during compaction; numbers under the
    caption; reactions to feedback, edits and clicks; listening and dozing; trainer levels with
    accessories and badges; time-of-day touches; the mascot as the app icon and a live Dock icon.
- Zoro-1 Chat:
  - **Look:** a forest-and-sand theme for light and dark mode, sand bubbles for the user, and serif
    Markdown headings.
  - **Reply footer:** one line under each reply, with a self-spec draft meter and a check seal.
  - **Sidebar:** chat rows with a green selection.
  - **Mascot:** an animated pixel figure in the sidebar, showing the model's state (reading, thinking,
    deciding, using a tool, answering, checking, done, error, waiting).
- Zoro-1 Chat renders replies from Markdown natively: headings, nested and task lists, quotes,
  aligned tables, rules, code blocks with a language label and a copy button, and display math shown as
  LaTeX source. The parser is `Markdown.parse` in TridaChatCore.
- `inference/zoro-1/mlx/filesearch/`: an offline eval of file search with the decision model
  (DecisionRAG-style, arXiv:2610.35868): 35 questions with known answer files over a pinned snapshot of
  this repository, comparing BM25, per-file yes/no, per-batch choice and tree navigation.
- Zoro-1 Chat: a `locate_files` decision tool that finds files by meaning in any language. It ranks
  every file's opening lines with per-batch choice questions, plus keyword search's top 10.
- Shared SGLang/MLX decision requests and answer formatting, torch-free pointer-head
  conversion to safetensors, bounded state reuse, and parity/HTTP regression tests (#61).
- Typed decisions in the MLX server (`POST /v1/decide`): Zoro-1's pointer head answers choice / yes-no /
  score questions over a state (one shared state prefill, a branch per question), and below a confidence
  threshold the model reasons once (self-spec) and decides again. The server also gained a `<tool_call>`
  ban for `tool_choice: "none"` (tools stay in the prompt, so the prompt cache still matches), and two
  opt-in generation guards, off by default so evals and speedrun runs decode unguarded: a tool-call gate
  (`--tool-call-gate P`, a call only where its raw probability is at least P) and a loop guard
  (`--loop-guard`: exact and n-gram repeats; a loop while thinking closes the thinking and answers).
  `/v1/models` reports both. Also `--log-requests` (old logs pruned at start, `--log-requests-keep-days`,
  default 7), `--mlx-cache-limit-mb`, and `memory_mb` in `/v1/models`. A reply the loop guard cuts short
  ends with `finish_reason: "length"`.
- Zoro-1 Chat, a native macOS app for the MLX server (`inference/zoro-1/mlx/app`): streaming chat with decode
  stats, images, agent tools (files, a per-chat terminal, screenshots, UI control), decision-model tool
  routing, reply checks with one rewrite, `/decide`, compaction near the context limit, saved chats, and a
  self-contained bundle / DMG build.
- `trida-mlx-datamine` (the app's chats and request logs → scrubbed candidate training data: preference
  pairs, feedback, tool use, decisions, failures, trajectories) and `trida-mlx-simuser` (an LLM plays the
  user of the app to collect more trajectories, through a local, token-protected automation API).
- `README.ko.md`: a Korean README, linked from the English one (#57).
- README: a Models table with Hugging Face links for Zoro-1 and Zoro (formerly Trida2.0-4B), and
  sections on typed-decision joint training, image training, `--mode decide` serving, the backends
  (SGLang, vLLM, MLX) and the two getting-started notebooks (#57).
- Image+text training for Qwen3.5 vision-language checkpoints. Conversations under
  `--pack --multiturn` may carry image parts. The vision encoder is frozen and the
  projector trains at `--projector_lr_scale` × `--lr`. Images above
  `--max_image_pixels` are downscaled, and image tokens get Qwen's 3-D RoPE
  positions. `train/tools/compose_vl_checkpoint.py` attaches the base vision tower
  to a text-only checkpoint. `shape_for_sglang.py` passes VL checkpoints through.
  The FSDP ranks stay in lockstep when a batch has no images.
- Typed-decision training in [kev](https://github.com/jaredpalmer/kev)'s scheme
  (`train/data/decision.py`, `train/models/decision.py`, `--decision_data` / `--decision_only`). A pointer head on the clean causal
  stream answers typed questions (yes/no, pick one, score) over a state. kev's
  encoding, augmentation and loss are ported. It runs alone or interleaved with SFT,
  with `--decision_head_lr_scale`, `--decision_loss_weight` and `--decision_micro_per_step`.
  `train/tools/export_decision_checkpoint.py` exports a checkpoint to kev's layout for
  `kev.benchmark` / `kev.serve`.
- `--fp32_master` (fp32 weights and AdamW state over bf16 compute; needed at small
  LRs) and `--adam_beta2`.
- `inference/serve_decide.py`, `decide_engine.py`, `decide_request.py` — a decision
  server for checkpoints that carry a pointer head (`jev_head.pt`): typed decisions
  (`/v1/decide`: yes/no, choice, score, with probabilities), reason-then-decide (the
  model writes its reasoning, then decides with it in the state) and OpenAI-compatible
  chat with tool calls, all from one in-process engine and one copy of the weights. It
  runs on stock SGLang ≥ 0.5.22 (Apache-2.0) with causal decoding; the two-stream
  decode modes stay with `serve.py`. Each question becomes K+1 prefix prompts whose
  last hidden states feed the head, so the prefix cache shares the work. The request
  format follows kev's (Apache-2.0, credited in `NOTICE`). CPU tests in
  `test_decide_cpu.py`. `serve.py --mode decide` launches it (under `$DECIDE_PYTHON`).
  Chat streams (server-sent events, reasoning before content), reports `usage` and
  serves `/v1/models`, so `chat.py` and `eval.py` run against it unchanged. The HTTP
  server runs on the engine's event loop, so concurrent decisions and chat batch
  together.
- `inference/jev.py` — the Jev request encoding a Trida checkpoint's typed-decision
  head reads (`materialize`, `encode_rows`, including `image_tokens`), and
  `inference/jev_head.py`, the `PointerHead` that `jev_head.pt` loads into. The
  encoder is the training stack's, copied unchanged and kept torch-free, so a
  serving process or demo builds the same rows as the training encoder.
  `inference/test_jev_golden.py` checks the rows against golden fixtures from the
  training encoder (provenance in `inference/fixtures/jev_golden/PROVENANCE.md`).
  Derived from kev (Apache-2.0); attributed in `NOTICE` and `COMPLIANCE.md` §1.
- `scripts/export_decision_checkpoint.py` — exports a checkpoint to kev's layout. The
  Trida2.1-4B model card points here for scoring and serving with kev's tools.
- `inference/mlx/`: on-device (Apple Silicon, MLX) serving of Trida2.0-4B with lossless
  self-speculative decoding (`bd_bidir_shift` b7/g4 semantics), an OpenAI-compatible server with
  tool calls and a prompt cache, a minimal agent loop, MLX quantization, and offline tests.
- `inference/mlx/`: image input for vision-language checkpoints (Trida-2.0-4B-1006): Qwen3.5 vision
  encoder + projector, HF-identical preprocessing, multimodal RoPE, image-aware prompt cache,
  OpenAI `image_url` parts in the server.
- `metrics/` and `docs/metrics/reviews/` — the response metrics are now collected in
  the repository on a weekly snapshot, with a written review per period recording what
  was measured, what it showed and what was decided. The external series is `no_data`
  because there are no outside contributors yet; a separate internal series measures
  maintainer response time so a period with no external items still produces a number
  rather than a row of nulls. The internal series carries a count, never a rate.
- `docs/oss/` — project evaluation records: the licence policy (allowed /
  conditional / prohibited), a five-criteria selection scorecard, an intake register,
  and the evaluation record behind each of the eight components already adopted.
  The records postdate the decisions they describe and say so.
- `GOVERNANCE.md` — roles, how a decision is made, where decisions are recorded,
  the release procedure, and how maintainers join or step down. States plainly that
  `require_code_owner_review` is not yet enabled, so CODEOWNERS is advisory today.

### Changed

- `inference/gravityocr/serve_mac.py` no longer needs the Gravity app: it runs the MLX engine copied into
  `inference/gravityocr/mac/ocr`, in a venv `mac/setup.sh` builds. **Breaking** for the command from #86:
  `--gravity-app` is replaced by `--engine` (a directory holding the `ocr` package; pass
  `/Applications/Gravity.app/Contents/Resources/project` to run an installed app's own copy), the server runs on
  `mac/.venv/bin/python` instead of Gravity's bundled Python, and the notebook's `GRAVITY_APP` setting is
  replaced by `MAC_PYTHON`. `serve_mac.py` also gains `--revision`, sends `HF_TOKEN` (or the `hf auth login`
  token) to the Hub only, and starts from a cached checkpoint without the network.
- `export_kev_checkpoint.py` is renamed `export_decision_checkpoint.py`, in both places it lives
  (`scripts/` and `train/tools/`); the arguments and output (kev's checkpoint layout) are unchanged.
- Released checkpoints name the decision head `decision_head.pt` (Zoro-1 on the Hub ships it under that name).
  Every reader (`serve_decide.py` / `decide_engine.py`, both export scripts, training's head init, the MLX
  loader, download filter and converter) prefers `decision_head.pt` and falls back to `jev_head.pt`, which
  training still writes, so existing checkpoints load unchanged. Zoro-1 Chat's *Decision head → Download*
  fetches `decision_head.pt`. The MLX converter still writes `jev_head.safetensors`, so folders it converts
  keep loading in older MLX builds. Older `serve_decide.py`, MLX builds and Zoro-1 Chat apps do not look for
  `decision_head.pt` and lose `/v1/systemone` on the renamed Zoro-1; update them.
- MLX server: `tool_choice: "none"` now keeps the tool schemas in the prompt and bans `<tool_call>`
  (before, the tools were dropped from the prompt), so clients sending it (evals, Hermes) get a different
  prompt than earlier baselines.
- Zoro-1 Chat: agent mode is always on, and its toolbar toggle, setting and `/agent` command are gone.
  With it off, the model still wrote tool calls as text that nothing could run; tool routing already
  keeps tools out of replies that don't need them.
- `trida-mlx-server`: without `--served-model-name`, the model id is the model folder or repo name,
  lowercased (e.g. `zoro-1-mlx-q8`), instead of always `trida2.0-4b`. Zoro-1 Chat names a server it
  did not start by the folder that server loaded.
- Zoro-1 Chat reply review is one direct decision, with no reasoning pass. P(yes) below 0.2 fails and
  triggers the rewrite; 0.2–0.5 is shown as unsure and changes nothing. "Claims match results" runs only
  after an action tool or a failed or refused call, and is split into two questions: does the reply
  claim an action, and did the tools show it succeeded.
- MLX `POST /v1/decide` now defaults to `reasoning: false` instead of `"auto"`.
  Send `reasoning: "auto"` explicitly to retain confidence-based escalation. Both
  `true` and `"auto"` default to self-spec reasoning; `trida_mode: "causal"` overrides it.
- **nano-inference is now one stack per model.** `inference/` moved to `inference/zoro-1/` and serves
  only `trillionlabs/Zoro-1`:
  - the default model is `trillionlabs/Zoro-1` (gated) instead of `trillionlabs/Trida2.0-4B`
  - `self-spec` uses the model card's setting, `configs/zoro1_self_spec_b15_g8.yaml` (generation
    block 8, top-k 20), and `eval.py` defaults to top-k 20 to match
  - `--mode decide` defaults to the same checkpoint, since Zoro-1 carries `jev_head.pt`
  - `inference/` is no longer a Python package (`pyproject.toml` packages `train` only); the scripts
    keep their sibling imports, and paths across docs, CI and tooling point at `inference/zoro-1/`
- Training orchestration is split into model construction, distributed setup/sharding,
  data loaders, optimizer and checkpointing modules. Training-loop functions stay
  above `main()` in `train/train.py`; `main()` shows the stages directly. Model implementations live in `train/models/`;
  existing model import paths remain available.
- **Breaking:** typed-decision training now uses only `--decision_*` CLI flags,
  Python model arguments, and metrics. W&B config keys use `decision_*` too;
  update external job scripts, sweeps, and dashboard filters that use `jev_*`.
  Data/encoding lives in `train/data/decision.py`, head/loss in
  `train/models/decision.py`. Only the real pre-refactor imports (`train.jev` and
  `train.hf_block_diffusion*`) remain as shims until **0.2.0**. Checkpoint names,
  `jev_head.*` parameter keys and optimizer group order are unchanged.
- Vulnerability reports have a second private channel: GitHub private vulnerability
  reporting is enabled, so the Security tab's **Report a vulnerability** button now
  works, and `SECURITY.md` names it beside the role-alias email. `community-check`
  fails if that route disappears from the document, which is what kept the address
  check honest.
- The handle checker reads every file that names people, not only `CODEOWNERS`.
  `hongjoonahn-tri` was fixed in `CODEOWNERS` two weeks ago and survived in
  `GOVERNANCE.md` -- the document that says who is responsible -- as a link that 404s,
  because the check added at the time read one file. It now covers `GOVERNANCE.md` and
  `docs/community/README.md`, and a failure names which file to edit.
- `--model_id` now defaults to `Qwen/Qwen3.5-4B` (was `Qwen/Qwen3-4B`).
- Assistant turns without reasoning now train with their empty
  `<think>\n\n</think>` block. They were previously left unsupervised.
- `--pack --multiturn` now packs conversations with buffered first-fit
  (`PackedMultiTurnRowDataset`). A conversation that doesn't fit the current row
  waits for a later one instead of being dropped; only conversations longer than
  `--max_length` are skipped. `--micro_batch_size` is again the number of rows per
  forward. **Removed:** `--pack_examples` and `--max_packed_rows`. The packer also
  enforces its two preconditions instead of failing silently: a conversation that does
  not fit a row alone, and a `buffer_size` below one, each raise instead of yielding an
  oversized row or dropping the whole stream.
- All four scheduled workflows moved off the hour and into the UTC evening, and
  their weekday fields shifted a day to compensate: 21:00 UTC is already the next
  day in Seoul, so `* * 1-5` would have run Tuesday through Saturday. Measured
  lateness was 38-40 minutes every weekday on `0 0` and 13-24 on `0 3`. The
  snapshot now runs last, so it sees that morning's results rather than last
  week's.
- `--model_id` now defaults to `Qwen/Qwen3.5-4B` (was `Qwen/Qwen3-4B`).
- Assistant turns without reasoning now train with their empty
  `<think>\n\n</think>` block. They were previously left unsupervised.
- `--pack --multiturn` now packs conversations with buffered first-fit
  (`PackedMultiTurnRowDataset`). A conversation that doesn't fit the current row
  waits for a later one instead of being dropped; only conversations longer than
  `--max_length` are skipped. `--micro_batch_size` is again the number of rows per
  forward. **Removed:** `--pack_examples` and `--max_packed_rows`.
- The metrics workflow opens a pull request instead of pushing to the default
  branch. Two reasons, and the second one is that the old version could not have
  worked: the ruleset on main requires a pull request and only an organization
  admin bypasses it, so a direct push from `github-actions[bot]` is rejected. The
  first is that a weekly bot commit does not justify standing write access to main.
  The PR body also asks for the period review to be added before merging.
- The four community duty roles are assigned across all three maintainers, each
  with a backup who is not the person holding it. Moderator and security contact
  are deliberately different people: of the four, that is the pair whose overlap
  carries the sharpest conflict, since a report about the security contact would
  otherwise be received by its subject. This closes launch-hold condition H3 and
  makes the conduct recusal in `GOVERNANCE.md` executable -- whoever a report is
  about, someone is left to handle it.
- `docs/community/README.md`: the pre-launch checklist names the three participant
  types and where each one's question is meant to end up, which was the last item on
  it that nobody could close by writing something down. Its metrics line also said
  the numbers are not kept in this repository, which stopped being true when the
  weekly snapshots landed.
- Conduct reports go to `admin@trillionlabs.co` (was `conduct@`). Both reporting
  addresses are role aliases rather than an individual, so neither depends on one
  person reading their mail. `CODE_OF_CONDUCT.md` now also states that a report about
  a maintainer should be sent anyway, because the recusal that makes that safe is
  written into `GOVERNANCE.md`.

### Deprecated

- `POST /v1/decide` (the `{"request": {...}}` envelope) on both decision servers: it still answers, with a
  `Deprecation` header and a `Link` to `/v1/systemone`, and will be removed in the next release.

### Removed

- `serve.py --mode diffusion` (Zoro-1 does not support pure diffusion decoding) and the third-party
  `sdar`, `llada2-0`, `llada2-1-speed` and `llada2-1-quality` modes with their configs.
- `docs/community/LAUNCH_PLAN.md`. It was an internal execution plan — phase tables
  with owners, acceptance criteria, a rollback plan, and a readiness checklist whose
  rows still read ❌ — published where only rules and expectations belong. It had also
  started to rot: three references to a file that is not in this repository, and two
  claims that stopped being true this week. A public document that is wrong is worse
  than no public document. The rules it referenced stay in `docs/community/`.

### Fixed

- Zoro-1 Chat:
  - **Prompt cache across messages:** the tool router's empty reply placeholder was sent as an empty
    assistant turn, so each new message re-read the whole chat (about 80 s at 42k tokens).
  - **Agent loop:** the last step answers without tools instead of stopping at "Stopped after N agent
    steps". A call repeated in the same turn, or a URL already opened earlier in the chat, is not run again.
    After five web calls, the results say how many steps are left.
  - **Searches:** a search that uses none of the user's words gets a note to search with their words as
    written, since names were being romanized wrongly. `fetch_url` suggests Naver and namu.wiki for Korean
    subjects.
  - **Tool-call gate:** when the gate held back a call the model meant to make and the reply degenerated
    into `|` until the loop guard, the step is retried once with the gate relaxed. Saving to the knowledge
    graph now routes to the memory tools.
- `inference/zoro-1/mlx`: tool calls written without the `<tool_call>` wrapper (bare `<function=…>` blocks after a first wrapped call) are now parsed instead of dropped. A stray `</tool_call>` no longer shows up in the reply.
- Metrics snapshots are labelled with the ISO week in KST. The weekly run moved to Monday 07:17 KST
  (#54), which is still Sunday in UTC, so labelling by the UTC date named the first post-change run
  2026-W44 again and its PR (#71) would have overwritten the reviewed W44 snapshot. Every existing
  label is unchanged; that run is 2026-W45.
- The metrics population split is read from `docs/metrics/first-party.txt` instead
  of an API lookup. Organisation membership here is private, so neither
  `/collaborators` nor `author_association` can answer it from a workflow: both
  classified 32 of our own items as outside contributions when collected in Actions,
  while passing locally against a user token. Snapshots also record distinct author
  counts, which is what made the bug legible -- 32 external items from 1 author.
  `tools/check_first_party.py` fails CI when a listed login stops resolving.
- SGLang backend patch: self-speculative decoding corrupted requests when a new
  request was prefilled inside a running decode batch. Their outputs drifted below
  AR quality under concurrent load. The patch also stops a radix-cache lock
  underflow (`mamba_lock_ref=0`) on the same path. `inference/sglang/README.md`
  documents the remaining memory spike when a long prompt joins a sampling batch,
  sized per prompt token.
- BFCL handler (`benchmark/bfcl_v4/trida_handler.py`): every prompt silently fell
  back to the QwenFC JSON format. The handler imported `inference.bd_generate`, which
  is not in this repo, from a placeholder path. It now loads the served checkpoint's
  own chat template. It also stops adding a second `<think>` prefill and types XML
  tool-call values per test language (Python literals for Python; strings for
  Java/JavaScript, which BFCL checks as strings).
- FunctionChat runner: it resumed from a per-model-name response and grade cache, so
  new checkpoints were partly graded with earlier models' results. Each run now starts
  clean.

### Security

- Decision requests never name files. `decide_request.parse` (both copies, SGLang and MLX) takes an image only
  in memory: a PIL image, base64 or a data URL. Reading a file moved to `decide_request.open_image(path)`,
  which Python callers call themselves, and the `allow_paths` flag every HTTP entry point had to remember to
  turn off is gone. Before, `/v1/decide` was safe only because both servers passed `allow_paths=False`
  (CodeQL: uncontrolled data used in a path expression).
- `filelock` floored at `>=4.2.1` and both lock files moved off 4.1.0. Six
  advisories, the worst GHSA-v4x8-3wr5-3wq8 (HIGH). It is transitive, so the floor
  goes in `requirements.txt` as well as the lock: regenerating the lock otherwise
  drops straight back to a vulnerable resolution.
- Every GitHub Action is pinned to a commit SHA instead of a moving tag, and
  `tools/check_action_pins.py` fails CI if one comes back as a tag. The repository
  pins third-party kernels to a commit and fails on drift; the workflows that
  generate the SBOM and sign its attestation were running from tags upstream can
  move. `ci.yml` also moves from checkout v4 to v6, which the rest already used.

## [0.1.2] — 2026-10-13

A security dependency bump, and the supply-chain plumbing that v0.1.1 was cut thirty
minutes too early to include.

### Changed

- `datasets` floored at `>=5.0.1` (GHSA-379c-qx7v-6h59, path traversal in
  folder-based builders). Unpinned it resolved to 2.14.4; we do not use those
  builders, but nothing held us at an old version either.
- `SECURITY.md` states the support window: the latest release only. This is also the
  denominator of the SBOM-coverage metric, so older tags are out of scope by policy
  rather than counted as gaps.

### Fixed

- Vulnerability exceptions now carry every id a finding is known by. pip-audit leads
  with PYSEC and grype with GHSA, so an exception keyed to one silently failed to
  cover the other -- all eight approved exceptions were blocking the release.
- The release workflow no longer passes `--clobber`. Replacing an SBOM already
  published against a tag rewrites what consumers were told it contains; the upload
  now fails if the tag already has assets.

## [0.1.1] — 2026-10-13

Supply-chain and community operations. No change to the training or serving code --
`train/` and `inference/` are byte-identical to 0.1.0.

### Added

- **Supply-chain CI** (`.github/workflows/supply-chain.yml`): pinned-commit drift check
  across the files that quote the third-party kernel commit, dependency advisories via
  `pip-audit` gated by an approved-exception policy, and a weekly run of the kernel
  fetch recipe against real upstream (resolve, checksums, patch applies, output parses).
- **Release SBOM** (`.github/workflows/release-sbom.yml`): source tarball, SHA-256
  checksums, SPDX and CycloneDX from one scan boundary, metadata validation, a scan
  gated by the same exception policy, and build/SBOM attestation.
- **Resolved dependency sets** — `requirements-lock.txt` (85 packages) and
  `inference/requirements-lock.txt` (49), so the SBOM describes the real surface rather
  than the single pinned declaration.
- **Community operations** (`docs/community/`): channel matrix, chat policy, moderator
  runbook, label definitions and a launch plan; `COMMUNITY.md`; a help/contribute/report
  section in the README.
- **Community automation**: a weekday alert for items with no human response for 48h,
  and an alert when `help wanted` or `good first issue` is applied. Both post to
  whichever chat webhook secret is configured and print without failing when none is.
- `.github/CODEOWNERS` over licensing, security and CI paths, with a CI check that every
  handle still resolves.
- `docs/metrics/README.md` — what response-time measurement covers, and the explicit
  commitment not to measure individuals.
- `COMPLIANCE.md` §4b — base-model and derived-checkpoint licensing.

### Changed

- Build backend requires `setuptools>=83` (PYSEC-2026-3447).
- Dependabot update PRs paused as `.github/dependabot.yml.disabled`.

### Fixed

- `release-sbom.yml` ran its tooling from the released tag, which fails for any tag
  older than the tooling. It now builds the artifact with `git archive <tag>` while the
  tooling stays on the default branch.
- CODEOWNERS handles after two owner renames; GitHub does not redirect a renamed handle
  and CODEOWNERS ignores unknown ones silently.

## [0.1.0] — 2026-09-30

Initial public release of `trida-stack` — the training and serving stack for
Trillion Labs' **Trida** two-stream block-diffusion language models
(Qwen3 / Qwen3.5-based), under the Apache License 2.0.

### Added

- **Two-stream block-diffusion training stack** (`train/`): AR → diffusion SFT
  (Fast-dLLM v2 style) that converts a pretrained autoregressive checkpoint into
  a block-diffusion model, with an AR auxiliary loss that keeps a usable causal
  head. Native-torch FSDP2 (no DeepSpeed); packing, length/response bucketing,
  multi-turn supervision, activation offload, and fused cross-entropy. Supports
  dense Qwen3 (full attention) and hybrid Qwen3.5 (gated-delta linear + periodic
  full attention) paths. Saved checkpoints are stock HF causal LMs plus a
  `<|mask|>` token and a `block_diffusion.json` sidecar.
- **nano-inference serving stack** (`inference/`): a thin, nanoGPT-style wrapper
  (`serve.py` / `chat.py` / `eval.py`) that serves one checkpoint in several
  decode modes — causal, block-diffusion, and lossless self-speculative — behind
  an OpenAI-compatible API, plus per-family decode configs and quick quality /
  throughput benchmarks (gsm8k / mmlu_pro / ifeval).
- **SGLang serving recipe**: true block-diffusion (bidirectional-within-block
  attention, variable-length commits) and the self-speculative path.
- **vLLM serving backend** (`inference/vllm/`): out-of-tree plugin
  (`VLLM_PLUGINS=trida_diffusion`) for block-diffusion and self-spec / AR-Trust
  decoding, with a CPU correctness test for the two-stream GDN decode crux.
- **Benchmark harness wrappers** (`benchmark/`): first-party register/run drivers
  and serving glue for BFCL, tau2-bench, FunctionChat, KoAgentBench, SWE-bench,
  Terminal-Bench, and lm-evaluation-harness (the harnesses themselves install
  separately).
- Community and compliance docs: `README.md`, `COMPLIANCE.md`, `NOTICE`,
  `LICENSE`, `CONTRIBUTING.md`, `CODE_OF_CONDUCT.md`, `SECURITY.md`, issue / PR
  templates, `CITATION.cff`, and the dataset catalog.
- **Setup docs for the one-time third-party kernel fetch** in the root, `train/`,
  `inference/` and `inference/vllm/` READMEs — the fetched kernels are
  PolyForm-Noncommercial and not vendored, so a fresh clone cannot build the
  two-stream training or diffusion-serving paths without running the recipe.

### Notes

- The two-stream Gated-DeltaNet + block-diffusion Triton kernels are **not
  bundled**. They are fetched/patched via recipe
  (`train/block_gated_delta_rule/fetch_kernels.sh`, `inference/sglang/`) and are
  **PolyForm Noncommercial 1.0.0** — the two-stream training and diffusion-serving
  paths are **noncommercial-only**. See [`COMPLIANCE.md`](COMPLIANCE.md) §1b.

[Unreleased]: https://github.com/trillion-labs/trida-stack/compare/v0.3.0...HEAD
[0.3.0]: https://github.com/trillion-labs/trida-stack/releases/tag/v0.3.0
[0.2.0]: https://github.com/trillion-labs/trida-stack/releases/tag/v0.2.0
[0.1.2]: https://github.com/trillion-labs/trida-stack/releases/tag/v0.1.2
[0.1.1]: https://github.com/trillion-labs/trida-stack/releases/tag/v0.1.1
[0.1.0]: https://github.com/trillion-labs/trida-stack/releases/tag/v0.1.0
