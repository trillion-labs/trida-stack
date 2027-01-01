#!/bin/bash
# The agentic suite: BFCL v4 non-live, Ko-AgentBench L1-L7, FunctionChat-Bench (all three subsets) and tau2-bench
# (airline / retail / telecom, all tasks) against one checkpoint, at the setting our tool-use numbers are measured
# with. One node, no scheduler: wrap it in your own sbatch / job script.
#
#   bash benchmark/agentic/run_suite.sh                                    # Zoro-1, self-spec, GPUs 0-7
#   MODEL=/path/to/ckpt MODE=causal bash benchmark/agentic/run_suite.sh
#
# Serving: one SGLang replica of inference/zoro-1/serve.py per GPU in GPUS (MODE causal | self-spec) behind
# benchmark/serving/router.py; every benchmark's run_eval.sh then runs against that endpoint (REMOTE_OPENAI_BASE_URL
# is preset, so they launch no servers of their own).
#
# Simulator and judges: each benchmark's own model, always through OpenRouter (OPENROUTER_API_KEY in .env): gpt-4.1
# for the tau2 user simulator and its NL-assertion judge, gpt-4.1-mini for the Ko-AgentBench judge, gpt-4.1 for the
# FunctionChat judge. No local judge: scores are only comparable between runs with the same simulator and judges.
#
# Env knobs (defaults = the tracked setting):
#   MODEL (trillionlabs/Zoro-1)   MODE (self-spec)   GPUS (0,1,2,3,4,5,6,7)   OUT (agentic_out/<tag>_<mode>)   TAG
#   SS_CFG          self-spec dllm config (inference/zoro-1/configs/zoro1_self_spec_b15_g8_pp15.yaml: presence penalty
#                   1.5; needs the backend built by inference/zoro-1/sglang/build_backend.sh)
#   CAPTURE_EMPTY   1: record every reply with neither text nor a tool call (OUT/empty_replies.jsonl, by the router)
#                   and every request's raw generated text (OUT/request_logs/, by the servers); read them with
#                   benchmark/agentic/empty_replies.py. A diagnostic: the request logs are large (full prompts).
#   FORCE_SAMPLING  causal: JSON sampling forced on every request by the router (default: T 1.0, top-p 0.95,
#                   top-k 20, min-p 0, presence penalty 1.5); set to {} to pass each benchmark's own settings
#   BENCHES         subset of "bfcl koab fc tau2" (all four); run_bfcl.sh / run_koab.sh / run_functionchat.sh /
#                   run_tau2.sh run one each. Runs that share OUT replace only their own benchmark's results.
#   SGLANG_PYTHON   interpreter with the diffusion-serving SGLang (inference/zoro-1/sglang/README.md)
#   ROUTER_PYTHON   interpreter with fastapi + httpx + uvicorn (default: SGLANG_PYTHON)
#   TAU2_DIR KOAB_DIR FCBENCH_DIR   benchmark checkouts (default $SCRATCH/<name>), set up by their register_*.sh
#   SERVED          agent label sent to the benchmarks (default <model name>-<host>-<pid>, unique per run); set it
#                   only to resume a run, and never to one another live run is using
# The whole script is one { } block, so bash reads all of it before running any of it: an edit or a git pull
# during a run (they take hours) cannot make it run a mix of old and new lines.
{
set -uo pipefail

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO="$(cd "$HERE/../.." && pwd)"
B="$REPO/benchmark"
cd "$REPO"
set -a; [ -f ./.env ] && . ./.env; set +a
export TOKENIZERS_PARALLELISM=false PYTORCH_CUDA_ALLOC_CONF="${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}"
# the self-spec radix path leaks a little under long multi-turn traffic; a strict idle check kills schedulers mid-run
export SGLANG_ENABLE_STRICT_MEM_CHECK_DURING_IDLE=0
# On SIGTERM SGLang otherwise drains first and waits for every request in flight; a request that never finishes
# (its client gave up) kept a server alive after its run, holding its GPU and port, and the next run's server there
# died with "Not enough memory". With this flag SIGTERM exits at once and takes the server's child processes with it.
# (SGLANG_FORCE_SHUTDOWN is the new name; this backend's shutdown path still reads the old one, so set both)
export SGL_FORCE_SHUTDOWN=1 SGLANG_FORCE_SHUTDOWN=1
# A reply that ends without closing the reasoning block the chat template opened (no </think>) is the model answering
# inside it; return it as the content instead of an empty reply, which tau2 rejects and retries the whole simulation
# over (inference/zoro-1/sglang/unclosed_reasoning.patch). Set it to 0 for the parser's plain behaviour.
export SGLANG_UNCLOSED_REASONING_AS_CONTENT="${SGLANG_UNCLOSED_REASONING_AS_CONTENT:-1}"

MODEL="${MODEL:-trillionlabs/Zoro-1}"
MODE="${MODE:-self-spec}"
case "$MODE" in causal|self-spec) ;; *) echo "MODE must be causal or self-spec (got $MODE)"; exit 2 ;; esac
TAG="${TAG:-$(basename "${MODEL%/}")}"
OUT="${OUT:-$REPO/agentic_out/${TAG}_${MODE}}"; mkdir -p "$OUT"; OUT="$(cd "$OUT" && pwd)"
BENCHES=" ${BENCHES:-bfcl koab fc tau2} "
SGLANG_PYTHON="${SGLANG_PYTHON:-python3}"; ROUTER_PYTHON="${ROUTER_PYTHON:-$SGLANG_PYTHON}"
# the backend's venv is used without being activated, but FlashInfer's JIT runs `ninja` from it: put its bin/ on PATH
case "$SGLANG_PYTHON" in */*) PATH="$(dirname "$SGLANG_PYTHON"):$PATH"; export PATH ;; esac
export SCRATCH="${SCRATCH:-$HOME}"
export TAU2_DIR="${TAU2_DIR:-$SCRATCH/tau2-bench}" KOAB_DIR="${KOAB_DIR:-$SCRATCH/Ko-AgentBench}"
export FCBENCH_DIR="${FCBENCH_DIR:-$SCRATCH/FunctionChat-Bench}"
read -r -a GPUS <<< "${GPUS:-0,1,2,3,4,5,6,7}"; read -r -a GPUS <<< "${GPUS[*]//,/ }"
ROUTER_PORT="${ROUTER_PORT:-30500}"; BASE_PORT="${BASE_PORT:-31000}"
# Client-side label for the agent (servers ignore it). Ko-AgentBench and FunctionChat name their logs, caches and
# reports after it, and runner scripts clear them by that name, so it is unique per run: two suites sharing the
# benchmark checkouts (two models at once, or two nodes on one $SCRATCH) never touch each other's results.
# BFCL reports under the evaluated model's own name (BFCL_MODEL below); its output lives under OUT.
RUN_ID="$(hostname -s | tr -c 'a-zA-Z0-9\n' -)-$$"
SERVED="${SERVED:-$(printf %s "$TAG" | tr -c 'a-zA-Z0-9.\n' -)-$RUN_ID}"
# BFCL reports under this name: the HF id (a local checkpoint: its dir name), with no '_' (see bfcl_v4/run_eval.sh)
if [ -d "$MODEL" ]; then BFCL_MODEL="$TAG"; else BFCL_MODEL="$MODEL"; fi
BFCL_MODEL="${BFCL_MODEL//_/-}"
echo "[suite] model=$MODEL mode=$MODE gpus=${GPUS[*]} out=$OUT benches=$BENCHES label=$SERVED"
# the runners log the served checkpoint from this (their MODEL / SERVED are client-side labels)
export TRIDA_CKPT="$MODEL"

# ---- preflight: everything each benchmark needs, checked before hours of serving rather than at its judge step ----
preflight() {
    local bad=() d
    applied() { git -C "$1" apply --reverse --check "$2" 2>/dev/null; }   # $1 checkout, $2 patch
    has_key() { [ -n "${OPENROUTER_API_KEY:-}" ] || grep -qs '^ *OPENROUTER_API_KEY=..*' "$1"; }
    if [[ $BENCHES == *" bfcl "* ]]; then
        local bfcl="${BFCL:-$REPO/.venv-bfcl/bin/bfcl}"
        if [ ! -x "$bfcl" ]; then
            bad+=("BFCL: no bfcl CLI; run benchmark/bfcl_v4/register_bfcl.sh")
        elif ! TRIDA_BFCL_MODEL="$BFCL_MODEL" "$(dirname "$bfcl")/python" -c \
                'import os, sys; from bfcl_eval.constants.model_config import MODEL_CONFIG_MAPPING as M; sys.exit(os.environ["TRIDA_BFCL_MODEL"] not in M)' 2>/dev/null; then
            bad+=("BFCL: cannot register $BFCL_MODEL; rerun benchmark/bfcl_v4/register_bfcl.sh (it adds the run-time entry)")
        fi
    fi
    if [[ $BENCHES == *" koab "* ]]; then
        d=$KOAB_DIR
        [ -d "$d/.venv" ] || bad+=("Ko-AgentBench: no env at $d; run benchmark/ko_agentbench/register_ko_agentbench.sh")
        [ -d "$d/.venv" ] && ! applied "$d" "$B/ko_agentbench/trida_eval.patch" \
            && bad+=("Ko-AgentBench: trida_eval.patch not applied to $d; rerun register_ko_agentbench.sh")
        has_key "$d/.env" || bad+=("Ko-AgentBench judge: OPENROUTER_API_KEY in neither the environment, ./.env nor $d/.env")
    fi
    if [[ $BENCHES == *" fc "* ]]; then
        d=$FCBENCH_DIR
        local cfg="${FC_JUDGE_CFG:-$d/config/openai.cfg}"
        [ -x "$d/.venv/bin/python" ] || bad+=("FunctionChat: no env at $d; run benchmark/functionchat/register_functionchat.sh")
        [ -d "$d/.venv" ] && ! applied "$d" "$B/functionchat/trida_eval.patch" \
            && bad+=("FunctionChat: trida_eval.patch not applied to $d (the judge would ignore base_url); rerun register_functionchat.sh")
        python3 -c 'import json,sys; c=json.load(open(sys.argv[1])); assert c.get("api_key") and c.get("base_url")' "$cfg" 2>/dev/null \
            || bad+=("FunctionChat judge: $cfg missing, or without api_key / base_url (see benchmark/agentic/README.md)")
    fi
    if [[ $BENCHES == *" tau2 "* ]]; then
        [ -d "$TAU2_DIR/.venv" ] || bad+=("tau2: no env at $TAU2_DIR; run benchmark/tau2/register_tau2.sh")
        case "${USER_LLM:-openrouter/}" in openrouter/*)
            [ -n "${OPENROUTER_API_KEY:-}" ] || bad+=("tau2 simulator: OPENROUTER_API_KEY not set (add it to $REPO/.env)") ;;
        esac
    fi
    if [ "$SGLANG_UNCLOSED_REASONING_AS_CONTENT" = 1 ] && ! "$SGLANG_PYTHON" -c \
            'import inspect, sys, sglang.srt.entrypoints.openai.serving_chat as m; sys.exit("_UNCLOSED_REASONING_AS_CONTENT" not in inspect.getsource(m))' 2>/dev/null; then
        bad+=("SGLang backend at $SGLANG_PYTHON lacks unclosed_reasoning.patch; rerun inference/zoro-1/sglang/build_backend.sh (or set SGLANG_UNCLOSED_REASONING_AS_CONTENT=0)")
    fi
    # the GPUs and ports this run uses must be free: a server left by an earlier run makes ours die at startup
    local g p who used
    for g in "${GPUS[@]}"; do
        p=$((BASE_PORT + g))
        who="$(ss -ltnpH "sport = :$p" 2>/dev/null | grep -oE 'pid=[0-9]+' | head -n 1)"
        [ -z "$(ss -ltnH "sport = :$p" 2>/dev/null)" ] || bad+=("port $p (GPU $g) is in use ${who:+by $who }(a server left by an earlier run? see 'ps -fp ${who#pid=}')")
        used="$(nvidia-smi -i "$g" --query-gpu=memory.used --format=csv,noheader,nounits 2>/dev/null | tr -d ' ')"
        [ "${used:-0}" -lt 2048 ] || bad+=("GPU $g already has ${used} MiB in use: $(nvidia-smi -i "$g" --query-compute-apps=pid,process_name --format=csv,noheader 2>/dev/null | tr '\n' ' ')")
    done
    [ -z "$(ss -ltnH "sport = :$ROUTER_PORT" 2>/dev/null)" ] || bad+=("router port $ROUTER_PORT is in use")
    [ ${#bad[@]} -eq 0 ] && return 0
    echo "[suite] preflight failed:"; printf '  - %s\n' "${bad[@]}"; exit 2
}
preflight
# BFCL renders prompts client-side with the checkpoint's chat template, from its own venv and HF_HOME, where a
# private HF id does not resolve: give it the local snapshot (the same one the servers load; downloaded here if new)
CKPT_DIR="$MODEL"
if [[ $BENCHES == *" bfcl "* ]] && [ ! -d "$MODEL" ]; then
    CKPT_DIR="$("$SGLANG_PYTHON" -c 'import sys; from huggingface_hub import snapshot_download; print(snapshot_download(sys.argv[1]))' "$MODEL" | tail -n 1)" \
        && [ -d "$CKPT_DIR" ] || { echo "[suite] could not fetch $MODEL from Hugging Face (gated or private: hf auth login)"; exit 2; }
fi

PIDS=()
# SIGTERM (an immediate exit, with SGL_FORCE_SHUTDOWN), then SIGKILL for whatever is still alive after 60 s, with its
# child processes (the scheduler holds the GPU memory), so no server outlives the run
cleanup() {
    [ ${#PIDS[@]} -gt 0 ] || return 0
    local pid kids _
    kill "${PIDS[@]}" 2>/dev/null
    for _ in $(seq 60); do kill -0 "${PIDS[@]}" 2>/dev/null || return 0; sleep 1; done
    for pid in "${PIDS[@]}"; do
        kill -0 "$pid" 2>/dev/null || continue
        kids="$(pgrep -P "$pid" | tr '\n' ' ')"
        echo "[suite] $pid still alive after SIGTERM; killing it${kids:+ and its children $kids}"
        kill -KILL "$pid" $kids 2>/dev/null
    done
}
trap cleanup EXIT

wait_health() {  # $1 url, $2 pid, $3 log, $4 tries (10 s each)
    for _ in $(seq 1 "$4"); do
        curl -sf -m 3 "$1/health" >/dev/null && return 0
        kill -0 "$2" 2>/dev/null || { echo "=== A SERVER DIED ($1) ==="; tail -n 40 "$3"; exit 1; }
        sleep 10
    done
    echo "=== HEALTH TIMEOUT ($1) ==="; tail -n 40 "$3"; exit 1
}

# ---- agent replicas: one per GPU; the first one alone, so it shapes the checkpoint for SGLang once ----
SS_CFG="${SS_CFG:-$REPO/inference/zoro-1/configs/zoro1_self_spec_b15_g8_pp15.yaml}"
if [ "$MODE" = self-spec ] && grep -Eq '^presence_penalty: *[0-9.]*[1-9]' "$SS_CFG"; then
    # the penalty matrix (rows >= max running requests x block size) must exist before CUDA-graph capture
    export SGLANG_DLLM_PRESENCE_ROWS="${SGLANG_DLLM_PRESENCE_ROWS:-512}"
    # a backend without self_spec_eval_fixes.patch ignores presence_penalty silently: refuse to run on it
    "$SGLANG_PYTHON" - <<'PYCHK' || { echo "[suite] the SGLang backend at $SGLANG_PYTHON has no self-spec presence penalty; rebuild it with inference/zoro-1/sglang/build_backend.sh (or set SS_CFG to a config without presence_penalty)"; exit 2; }
import inspect
import sglang.srt.dllm.algorithm.hybrid_diffusion_self_spec as m
assert "presence_penalty" in inspect.getsource(m)
PYCHK
fi
SARGS=(--mode "$MODE" --mem-fraction 0.6 --max-running 32 --cuda-graph-bs "1 2 4 8 16 32" --reasoning-parser qwen3)
[ "$MODE" = self-spec ] && SARGS+=(--config "$SS_CFG")
# --chunked-prefill-size 4096: self-spec builds fp32 full-vocab logits for a whole prefill chunk (16k tokens x 248k
# vocab = 15 GB), which runs out of memory on long multi-turn contexts
PASS=(--tool-call-parser qwen3_coder --chunked-prefill-size 4096)
# CUDA graphs stay on (benchmark/agentic/README.md, "CUDA graphs in self-spec"). With them about 1 reply in 25-40
# decodes into runs of token 0 ("!!!!"), but without them τ² telecom fell from 0.94 to 0.69 in an A/B run, BFCL
# scored the same, and decoding is slower. CUDA_GRAPH=0 turns them off.
[ "$MODE" = self-spec ] && [ "${CUDA_GRAPH:-1}" = 0 ] && PASS+=(--disable-cuda-graph)
# SERVER_EXTRA: more SGLang server flags, word-split (e.g. SERVER_EXTRA="--disable-radix-cache")
read -r -a _extra <<< "${SERVER_EXTRA:-}"; PASS+=("${_extra[@]}")
UPS=""
[ "${CAPTURE_EMPTY:-0}" = 1 ] && rm -rf "$OUT/request_logs"   # this run's logs only
for i in "${!GPUS[@]}"; do
    g=${GPUS[$i]}; p=$((BASE_PORT + g))
    LOGREQ=()   # CAPTURE_EMPTY: the raw text of every reply, one dir per replica (SGLang names its file by host)
    [ "${CAPTURE_EMPTY:-0}" = 1 ] && LOGREQ=(--log-requests --log-requests-level 3 --log-requests-format json
                                            --log-requests-target "$OUT/request_logs/g$g")
    API_KEY="" CUDA_VISIBLE_DEVICES=$g SGLANG_PYTHON="$SGLANG_PYTHON" "$SGLANG_PYTHON" "$REPO/inference/zoro-1/serve.py" \
        "${SARGS[@]}" --port "$p" -- "$MODEL" "${PASS[@]}" "${LOGREQ[@]}" > "$OUT/server_g$g.log" 2>&1 &
    PIDS+=($!); UPS="${UPS:+$UPS,}http://127.0.0.1:$p"
    [ "$i" -eq 0 ] && wait_health "http://127.0.0.1:$p" "$!" "$OUT/server_g$g.log" 120
done
for i in "${!GPUS[@]}"; do
    g=${GPUS[$i]}; wait_health "http://127.0.0.1:$((BASE_PORT + g))" "${PIDS[$((i + ${#PIDS[@]} - ${#GPUS[@]}))]}" "$OUT/server_g$g.log" 120
done
echo "[suite] ${#GPUS[@]} replicas healthy"

# ---- router ----
if [ "$MODE" = causal ]; then
    export ROUTER_FORCE_SAMPLING="${FORCE_SAMPLING-{\"temperature\": 1.0, \"top_p\": 0.95, \"top_k\": 20, \"min_p\": 0.0, \"presence_penalty\": 1.5, \"repetition_penalty\": 1.0\}}"
else
    unset ROUTER_FORCE_SAMPLING   # self-spec samples with the server-wide settings of SS_CFG
fi
if [ "${CAPTURE_EMPTY:-0}" = 1 ]; then
    export ROUTER_CAPTURE_EMPTY="$OUT/empty_replies.jsonl"; : > "$ROUTER_CAPTURE_EMPTY"
else
    unset ROUTER_CAPTURE_EMPTY
fi
"$ROUTER_PYTHON" "$B/serving/router.py" --port "$ROUTER_PORT" --upstreams "$UPS" > "$OUT/router.log" 2>&1 &
RPID=$!; PIDS+=("$RPID")
wait_health "http://127.0.0.1:$ROUTER_PORT" "$RPID" "$OUT/router.log" 12
export REMOTE_OPENAI_BASE_URL="http://127.0.0.1:$ROUTER_PORT/v1" REMOTE_OPENAI_API_KEY=EMPTY
export PY="${PY:-python3}"   # the runners' self-checks only need the standard library

FAILED=()
run() { echo "=========== $1 start $(date +%T) ==========="; local n=$1; shift
        if "$@"; then echo ">>> $n OK $(date +%T)"; else echo ">>> $n FAIL rc=$? $(date +%T)"; FAILED+=("$n"); fi; }

# ---- BFCL v4 non-live (raw /completions, client-side parsing) ----
if [[ $BENCHES == *" bfcl "* ]]; then
    rm -rf "$OUT/bfcl_project"; mkdir -p "$OUT/bfcl_project"
    run BFCL env BFCL_PROJECT_ROOT="$OUT/bfcl_project" MODEL="$BFCL_MODEL" CKPT="$CKPT_DIR" TRIDA_CKPT="$CKPT_DIR" \
        CATEGORIES="${BFCL_CATS:-simple_python,simple_java,simple_javascript,multiple,parallel,parallel_multiple}" \
        BFCL_THREADS=32 bash "$B/bfcl_v4/run_eval.sh"
    rm -rf "$OUT/bfcl_score"; cp -r "$OUT/bfcl_project/score" "$OUT/bfcl_score" 2>/dev/null || true
    echo "[suite] BFCL results: $OUT/bfcl_score/ (per-question outputs: $OUT/bfcl_project/result/)"
fi

# ---- Ko-AgentBench L1-L7 ----
if [[ $BENCHES == *" koab "* ]]; then
    # the evaluator scores the first same-day run log it finds for this model name: move earlier ones aside
    KBM="$KOAB_DIR/logs/benchmark_results/by_model/openai_$SERVED"
    for d in "$KBM"/"$(date +%Y%m%d)"_*; do [ -d "$d" ] && mv "$d" "$KBM/arch_$(basename "$d")_$$"; done
    run KOAB env SERVED="$SERVED" LEVELS="${KOAB_LEVELS:-L1,L2,L3,L4,L5,L6,L7}" KOAB_CONCURRENCY=8 KOAB_TIMEOUT=1200 \
        KOAB_MAX_TOKENS=32768 bash "$B/ko_agentbench/run_eval.sh"
    # run_eval.sh collects into the shared benchmark/ko_agentbench/reports/: move only this run's report out of it
    rm -rf "$OUT/koab_reports"; mkdir -p "$OUT/koab_reports"
    for r in "$B/ko_agentbench/reports/openai_${SERVED}_"*; do [ -d "$r" ] && mv "$r" "$OUT/koab_reports/"; done
    # the evaluator prints paths relative to its own checkouts; say where the files are now
    echo "[suite] Ko-AgentBench report (moved here; the paths above are before the move): $(ls -d "$OUT"/koab_reports/*/ 2>/dev/null | tr '\n' ' ')"
    echo "[suite] Ko-AgentBench per-level replies: $(ls -d "$KBM"/"$(date +%Y%m%d)"_*/ 2>/dev/null | tr '\n' ' ')"
fi

# ---- FunctionChat-Bench (dialog, singlecall, call decision; full sets) ----
if [[ $BENCHES == *" fc "* ]]; then
    run FUNCTIONCHAT env MODEL="$SERVED" SUBSETS="dialog singlecall common" bash "$B/functionchat/run_eval.sh"
    # likewise from the shared benchmark/functionchat/output/ (SERVED has no '/', so it is the dir name as is)
    rm -rf "$OUT/fc_output"; mkdir -p "$OUT/fc_output"
    [ -d "$B/functionchat/output/$SERVED" ] && mv "$B/functionchat/output/$SERVED" "$OUT/fc_output/"
    echo "[suite] FunctionChat results (moved here; the paths above are before the move): $OUT/fc_output/$SERVED/"
fi

# ---- tau2-bench, all tasks of the three domains, 1 trial ----
if [[ $BENCHES == *" tau2 "* ]]; then
    TP="suite-$RUN_ID"   # no '_': the domain is taken from after the last one below
    run TAU2 env SERVED="$SERVED" DOMAINS="${TAU2_DOMAINS:-retail airline telecom}" NUM_TRIALS=1 CONCURRENCY=16 \
        TAU2_SAVE_PREFIX="$TP" TAU2_SIM_TIMEOUT=1200 AGENT_MAX_TOKENS=16384 bash "$B/tau2/run_eval.sh"
    mkdir -p "$OUT/tau2_results"
    for r in "$B/tau2/results/${TP}_"*; do [ -d "$r" ] && rm -rf "$OUT/tau2_results/trida_${r##*_}" && mv "$r" "$OUT/tau2_results/trida_${r##*_}"; done
    echo "[suite] tau2 results (moved here; the paths above are before the move): $OUT/tau2_results/"
fi

echo "===== AGENTIC SUITE ($MODE) DONE $(date) ; out=$OUT ====="
python3 "$HERE/summary.py" "$OUT"
[ ${#FAILED[@]} -eq 0 ] || { echo "failed: ${FAILED[*]}"; exit 1; }
exit 0
}
