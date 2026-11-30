#!/bin/bash
# The agentic suite: BFCL v4 non-live, Ko-AgentBench L1-L7, FunctionChat-Bench (all three subsets) and tau2-bench
# (airline / retail / telecom, all tasks) against one checkpoint, at the setting our tool-use numbers are measured
# with. One node, no scheduler: wrap it in your own sbatch / job script.
#
#   bash benchmark/agentic/run_suite.sh                                    # Zoro-1, self-spec, GPUs 0-7
#   MODEL=/path/to/ckpt MODE=causal bash benchmark/agentic/run_suite.sh
#   SIM_GPUS=6,7 GPUS=0,1,2,3,4,5 bash benchmark/agentic/run_suite.sh      # local user simulator + judges
#
# Serving: one SGLang replica of inference/zoro-1/serve.py per GPU in GPUS (MODE causal | self-spec) behind
# benchmark/serving/router.py; every benchmark's run_eval.sh then runs against that endpoint (REMOTE_OPENAI_BASE_URL
# is preset, so they launch no servers of their own).
#
# Simulator and judges: by default each benchmark's own model, through OpenRouter (keys in .env): gpt-4.1 for the
# tau2 user simulator and its NL-assertion judge, gpt-4.1-mini for the Ko-AgentBench judge, gpt-4.1 for the
# FunctionChat judge. SIM_GPUS serves SIM_MODEL (default Qwen/Qwen3.6-35B-A3B) on those GPUs with stock SGLang and
# uses it for all of them. Scores are only comparable between runs with the same simulator and judges.
#
# Env knobs (defaults = the tracked setting):
#   MODEL (trillionlabs/Zoro-1)   MODE (self-spec)   GPUS (0,1,2,3,4,5,6,7)   OUT (agentic_out/<tag>_<mode>)   TAG
#   SS_CFG          self-spec dllm config (inference/zoro-1/configs/zoro1_self_spec_b15_g8_pp15.yaml: presence penalty
#                   1.5; needs the backend built by inference/zoro-1/sglang/build_backend.sh)
#   FORCE_SAMPLING  causal: JSON sampling forced on every request by the router (default: T 1.0, top-p 0.95,
#                   top-k 20, min-p 0, presence penalty 1.5); set to {} to pass each benchmark's own settings
#   BENCHES         subset of "bfcl koab fc tau2" (all four); run_bfcl.sh / run_koab.sh / run_functionchat.sh /
#                   run_tau2.sh run one each. Runs that share OUT replace only their own benchmark's results.
#   SIM_GPUS SIM_MODEL SIM_NAME SIM_PORT SIM_PYTHON SIM_USER_THINK_DOMAINS (telecom)
#   SGLANG_PYTHON   interpreter with the diffusion-serving SGLang (inference/zoro-1/sglang/README.md)
#   ROUTER_PYTHON   interpreter with fastapi + httpx + uvicorn (default: SGLANG_PYTHON)
#   TAU2_DIR KOAB_DIR FCBENCH_DIR   benchmark checkouts (default $SCRATCH/<name>), set up by their register_*.sh
set -uo pipefail

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO="$(cd "$HERE/../.." && pwd)"
B="$REPO/benchmark"
cd "$REPO"
set -a; [ -f ./.env ] && . ./.env; set +a
export TOKENIZERS_PARALLELISM=false PYTORCH_CUDA_ALLOC_CONF="${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}"
# the self-spec radix path leaks a little under long multi-turn traffic; a strict idle check kills schedulers mid-run
export SGLANG_ENABLE_STRICT_MEM_CHECK_DURING_IDLE=0

MODEL="${MODEL:-trillionlabs/Zoro-1}"
MODE="${MODE:-self-spec}"
case "$MODE" in causal|self-spec) ;; *) echo "MODE must be causal or self-spec (got $MODE)"; exit 2 ;; esac
TAG="${TAG:-$(basename "${MODEL%/}")}"
OUT="${OUT:-$REPO/agentic_out/${TAG}_${MODE}}"; mkdir -p "$OUT"; OUT="$(cd "$OUT" && pwd)"
BENCHES=" ${BENCHES:-bfcl koab fc tau2} "
SGLANG_PYTHON="${SGLANG_PYTHON:-python3}"; ROUTER_PYTHON="${ROUTER_PYTHON:-$SGLANG_PYTHON}"
export SCRATCH="${SCRATCH:-$HOME}"
export TAU2_DIR="${TAU2_DIR:-$SCRATCH/tau2-bench}" KOAB_DIR="${KOAB_DIR:-$SCRATCH/Ko-AgentBench}"
export FCBENCH_DIR="${FCBENCH_DIR:-$SCRATCH/FunctionChat-Bench}"
read -r -a GPUS <<< "${GPUS:-0,1,2,3,4,5,6,7}"; read -r -a GPUS <<< "${GPUS[*]//,/ }"
ROUTER_PORT="${ROUTER_PORT:-30500}"; BASE_PORT="${BASE_PORT:-31000}"
# client-side label for the agent (servers ignore it); BFCL's handler is registered under the Trida key
SERVED=trida-7b-preview BFCL_MODEL=trillionlabs/Trida-7B-Preview
echo "[suite] model=$MODEL mode=$MODE gpus=${GPUS[*]} out=$OUT benches=$BENCHES"

PIDS=()
cleanup() { [ ${#PIDS[@]} -gt 0 ] && kill "${PIDS[@]}" 2>/dev/null; sleep 5; }
trap cleanup EXIT

wait_health() {  # $1 url, $2 pid, $3 log, $4 tries (10 s each)
    for _ in $(seq 1 "$4"); do
        curl -sf -m 3 "$1/health" >/dev/null && return 0
        kill -0 "$2" 2>/dev/null || { echo "=== A SERVER DIED ($1) ==="; tail -n 40 "$3"; exit 1; }
        sleep 10
    done
    echo "=== HEALTH TIMEOUT ($1) ==="; tail -n 40 "$3"; exit 1
}

# ---- local user simulator + judges (optional) ----
if [ -n "${SIM_GPUS:-}" ]; then
    SIM_MODEL="${SIM_MODEL:-Qwen/Qwen3.6-35B-A3B}"; SIM_NAME="${SIM_NAME:-qwen3.6-35b-a3b}"
    SIM_PORT="${SIM_PORT:-30600}"; SIM_PYTHON="${SIM_PYTHON:-$SGLANG_PYTHON}"
    read -r -a _sg <<< "${SIM_GPUS//,/ }"
    # --tool-call-parser: tau2's telecom user calls tools of its own; without the parser they come back as plain text
    CUDA_VISIBLE_DEVICES=$(IFS=,; echo "${_sg[*]}") "$SIM_PYTHON" -m sglang.launch_server --model-path "$SIM_MODEL" \
        --served-model-name "$SIM_NAME" --port "$SIM_PORT" --tp "${#_sg[@]}" --context-length 65536 \
        --mem-fraction-static 0.85 --reasoning-parser qwen3 --tool-call-parser qwen3_coder --disable-custom-all-reduce \
        > "$OUT/sim_server.log" 2>&1 &
    SIM_PID=$!; PIDS+=("$SIM_PID")
    # The simulator runs at T=0 with thinking off, except in SIM_USER_THINK_DOMAINS (default telecom): with thinking
    # off it never ends a telecom conversation with ###STOP### and loops on goodbyes until max_steps (reward 0); with
    # thinking on in retail, turns take minutes and hit the simulation timeout.
    _ua() { echo "{\"temperature\":0.0,\"api_base\":\"http://127.0.0.1:$SIM_PORT/v1\",\"api_key\":\"EMPTY\",\"extra_body\":{\"chat_template_kwargs\":{\"enable_thinking\":$1}}}"; }
    export USER_LLM="openai/$SIM_NAME" USER_LLM_ARGS="$(_ua false)"
    for _d in ${SIM_USER_THINK_DOMAINS-telecom}; do export "USER_LLM_ARGS_$_d=$(_ua true)"; done
    export JUDGE="openai/$SIM_NAME" KOAB_JUDGE_BASE="http://127.0.0.1:$SIM_PORT/v1"
    export TAU2_NL_ASSERTIONS_LLM="openai/$SIM_NAME" \
        TAU2_NL_ASSERTIONS_LLM_ARGS="{\"api_base\":\"http://127.0.0.1:$SIM_PORT/v1\",\"api_key\":\"EMPTY\"}"
    export FC_JUDGE_CFG="$OUT/fc_judge.cfg"   # read by FunctionChat-Bench with local_judge.patch applied
    printf '{"api_type": "openai", "api_key": "EMPTY", "base_url": "http://127.0.0.1:%s/v1", "api_version": "%s", "temperature": 0.1, "max_tokens": 8192, "n": 3}\n' \
        "$SIM_PORT" "$SIM_NAME" > "$FC_JUDGE_CFG"
fi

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
UPS=""
for i in "${!GPUS[@]}"; do
    g=${GPUS[$i]}; p=$((BASE_PORT + g))
    CUDA_VISIBLE_DEVICES=$g SGLANG_PYTHON="$SGLANG_PYTHON" "$SGLANG_PYTHON" "$REPO/inference/zoro-1/serve.py" \
        "${SARGS[@]}" --port "$p" -- "$MODEL" "${PASS[@]}" > "$OUT/server_g$g.log" 2>&1 &
    PIDS+=($!); UPS="${UPS:+$UPS,}http://127.0.0.1:$p"
    [ "$i" -eq 0 ] && wait_health "http://127.0.0.1:$p" "$!" "$OUT/server_g$g.log" 120
done
for i in "${!GPUS[@]}"; do
    g=${GPUS[$i]}; wait_health "http://127.0.0.1:$((BASE_PORT + g))" "${PIDS[$((i + ${#PIDS[@]} - ${#GPUS[@]}))]}" "$OUT/server_g$g.log" 120
done
[ -n "${SIM_GPUS:-}" ] && wait_health "http://127.0.0.1:$SIM_PORT" "$SIM_PID" "$OUT/sim_server.log" 120
echo "[suite] ${#GPUS[@]} replicas healthy"

# ---- router ----
if [ "$MODE" = causal ]; then
    export ROUTER_FORCE_SAMPLING="${FORCE_SAMPLING-{\"temperature\": 1.0, \"top_p\": 0.95, \"top_k\": 20, \"min_p\": 0.0, \"presence_penalty\": 1.5, \"repetition_penalty\": 1.0\}}"
else
    unset ROUTER_FORCE_SAMPLING   # self-spec samples with the server-wide settings of SS_CFG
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
    run BFCL env BFCL_PROJECT_ROOT="$OUT/bfcl_project" MODEL="$BFCL_MODEL" CKPT="$MODEL" TRIDA_CKPT="$MODEL" \
        CATEGORIES="${BFCL_CATS:-simple_python,simple_java,simple_javascript,multiple,parallel,parallel_multiple}" \
        BFCL_THREADS=32 bash "$B/bfcl_v4/run_eval.sh"
    rm -rf "$OUT/bfcl_score"; cp -r "$OUT/bfcl_project/score" "$OUT/bfcl_score" 2>/dev/null || true
fi

# ---- Ko-AgentBench L1-L7 ----
if [[ $BENCHES == *" koab "* ]]; then
    # the evaluator scores the first same-day run log it finds for this model name: move earlier ones aside
    KBM="$KOAB_DIR/logs/benchmark_results/by_model/openai_$SERVED"
    for d in "$KBM"/"$(date +%Y%m%d)"_*; do [ -d "$d" ] && mv "$d" "$KBM/arch_$(basename "$d")_$$"; done
    rm -rf "$B/ko_agentbench/reports"
    run KOAB env SERVED="$SERVED" LEVELS="${KOAB_LEVELS:-L1,L2,L3,L4,L5,L6,L7}" KOAB_CONCURRENCY=8 KOAB_TIMEOUT=1200 \
        KOAB_MAX_TOKENS=32768 bash "$B/ko_agentbench/run_eval.sh"
    rm -rf "$OUT/koab_reports"; cp -r "$B/ko_agentbench/reports" "$OUT/koab_reports" 2>/dev/null || true
fi

# ---- FunctionChat-Bench (dialog, singlecall, call decision; full sets) ----
if [[ $BENCHES == *" fc "* ]]; then
    rm -rf "$B/functionchat/output"
    run FUNCTIONCHAT env MODEL="$SERVED" SUBSETS="dialog singlecall common" bash "$B/functionchat/run_eval.sh"
    rm -rf "$OUT/fc_output"; cp -r "$B/functionchat/output" "$OUT/fc_output" 2>/dev/null || true
fi

# ---- tau2-bench, all tasks of the three domains, 1 trial ----
if [[ $BENCHES == *" tau2 "* ]]; then
    TP="suite$$"
    run TAU2 env SERVED="$SERVED" DOMAINS="${TAU2_DOMAINS:-retail airline telecom}" NUM_TRIALS=1 CONCURRENCY=16 \
        TAU2_SAVE_PREFIX="$TP" TAU2_SIM_TIMEOUT=1200 AGENT_MAX_TOKENS=16384 bash "$B/tau2/run_eval.sh"
    mkdir -p "$OUT/tau2_results"
    for r in "$B/tau2/results/${TP}_"*; do [ -d "$r" ] && rm -rf "$OUT/tau2_results/trida_${r##*_}" && cp -r "$r" "$OUT/tau2_results/trida_${r##*_}"; done
fi

echo "===== AGENTIC SUITE ($MODE) DONE $(date) ; out=$OUT ====="
python3 "$HERE/summary.py" "$OUT"
[ ${#FAILED[@]} -eq 0 ] || { echo "failed: ${FAILED[*]}"; exit 1; }
