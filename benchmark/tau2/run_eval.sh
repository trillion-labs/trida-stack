#!/bin/bash
# End-to-end tau2-bench eval for Trida-7B: launch the shared Trida server pool (chat route) as the
# AGENT, run the user-simulated multi-turn conversations, collect rewards. The user simulator is
# OpenRouter gpt-4.1 (tau2's own default).
#
# tau2 runs --max-concurrency conversations in parallel, each issuing serial agent calls, so the
# agent pool benefits from data-parallel replicas — CONCURRENCY defaults to NUM_GPUS.
#
# Env knobs: NUM_GPUS (8), MODEL, PORT, BLOCK_SIZE, THRESHOLD, DOMAINS ("airline retail telecom"),
#            NUM_TRIALS (1), CONCURRENCY (=NUM_GPUS), NUM_TASKS (cap; optional), TASK_IDS (optional),
#            USER_LLM (openrouter/openai/gpt-4.1), USER_LLM_ARGS (LiteLLM JSON, default T=0),
#            USER_LLM_ARGS_<domain> (per-domain override, e.g. USER_LLM_ARGS_telecom), SERVED, TAU2_DIR,
#            AGENT_TEMP (0.0), AGENT_MAX_TOKENS (2048), TAU2_SPLIT (train | test; default base = all tasks),
#            TAU2_TASK_IDS_DIR (<dir>/<domain>.txt task lists), TAU2_SAVE_PREFIX (trida; unique per concurrent run).
# The whole script is one { } block, so bash reads all of it before running any of it: an edit or a git pull
# during a run (they take hours) cannot make it run a mix of old and new lines.
{
set -euo pipefail

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO="$(cd "$HERE/../.." && pwd)"
SCRATCH="${SCRATCH:-$HOME}"   # same default as register_*.sh
TAU2_DIR="${TAU2_DIR:-$SCRATCH/tau2-bench}"

cd "$REPO"
set -a; [ -f ./.env ] && . ./.env; set +a
export HF_HOME="${HF_HOME:-$REPO/.hf_cache}"
export TOKENIZERS_PARALLELISM=false

export NUM_GPUS="${NUM_GPUS:-8}"
export MODEL="${MODEL:-trillionlabs/Trida-7B-Preview}"
export PORT="${PORT:-8000}"
export BLOCK_SIZE="${BLOCK_SIZE:-32}"
export THRESHOLD="${THRESHOLD:-0.9}"
export POOL_LOG_DIR="$HERE"
DOMAINS="${DOMAINS:-airline retail telecom}"
NUM_TRIALS="${NUM_TRIALS:-1}"
CONCURRENCY="${CONCURRENCY:-$NUM_GPUS}"
USER_LLM="${USER_LLM:-openrouter/openai/gpt-4.1}"       # user simulator on OpenRouter: tau2's own default model
SERVED="${SERVED:-trida-7b-preview}"                    # LiteLLM agent model label (server ignores it)

[ -d "$TAU2_DIR/.venv" ] || { echo "tau2 not set up; run benchmark/tau2/register_tau2.sh"; exit 1; }
case "$USER_LLM" in openrouter/*)
  [ -n "${OPENROUTER_API_KEY:-}" ] || { echo "OPENROUTER_API_KEY not set (needed for the user simulator); add it to $REPO/.env"; exit 1; }
  export OPENROUTER_API_KEY ;;
esac
# USER_LLM_ARGS: LiteLLM args for the user simulator (JSON)
UARGS="${USER_LLM_ARGS:-}"; [ -n "$UARGS" ] || UARGS='{"temperature":0.0}'
# NL-assertion judge (retail): tau2's own judge model, gpt-4.1, reached through OpenRouter when the simulator is
# (needs nl_judge.patch, applied by register_tau2.sh). Never through OPENAI_API_BASE: callers that point it at the
# agent endpoint would have the evaluated model grade itself.
case "$USER_LLM" in openrouter/*) export TAU2_NL_ASSERTIONS_LLM="${TAU2_NL_ASSERTIONS_LLM:-openrouter/openai/gpt-4.1}" ;; esac
export TAU2_DATA_DIR="${TAU2_DATA_DIR:-$TAU2_DIR/data}"   # domains load from here; sims written here

source "$REPO/benchmark/serving/pool.sh"
launch_pool                                             # exports REMOTE_OPENAI_BASE_URL
trap cleanup_pool EXIT
echo "[run] chat self-check..."; pool_selfcheck_chat

# Agent -> local Trida server via LiteLLM's openai/ provider (api_base spread into completion()).
# max_tokens caps each turn's generation so a reasoning model's verbose <think> doesn't accumulate
# and blow past the model's context window over a long multi-turn conversation (AGENT_MAX_TOKENS).
AGENT_LLM_ARGS="{\"temperature\":${AGENT_TEMP:-0.0},\"max_tokens\":${AGENT_MAX_TOKENS:-2048},\"api_base\":\"$REMOTE_OPENAI_BASE_URL\",\"api_key\":\"EMPTY\"}"

summarize() {  # $1 = results.json
    "$TAU2_DIR/.venv/bin/python" - "$1" <<'PY'
import json, sys
sims = json.load(open(sys.argv[1])).get("simulations", [])
n = len(sims)
rw = [ (s.get("reward_info") or {}).get("reward", 0.0) or 0.0 for s in sims ]
succ = sum(1 for r in rw if r >= 0.999)
avg = sum(rw)/n if n else 0.0
print(f"    sims={n}  avg_reward={avg:.3f}  pass@1={succ}/{n} ({(succ/n if n else 0):.3f})")
PY
}

# TAU2_SAVE_PREFIX isolates concurrent jobs: the simulation store and results dir are
# shared, and two jobs using the same save name auto-resume/overwrite each other's sims.
SAVE_PREFIX="${TAU2_SAVE_PREFIX:-trida}"
for d in $DOMAINS; do
    RUN_NAME="${SAVE_PREFIX}_${d}"
    # clear any stale save for this run name so --auto-resume can't conflict on a changed task set
    # ("Tasks were removed from the task set"); set TAU2_KEEP_RESUME=1 to genuinely resume instead.
    [ "${TAU2_KEEP_RESUME:-0}" = "1" ] || rm -rf "$TAU2_DATA_DIR/simulations/$RUN_NAME" 2>/dev/null || true
    _dv="USER_LLM_ARGS_$d"; DUARGS="${!_dv:-$UARGS}"   # per-domain user-sim args override (USER_LLM_ARGS_telecom)
    echo "[run] === tau2 domain=$d  agent=${TRIDA_CKPT:-$CKPT} (label openai/$SERVED)  user=$USER_LLM  trials=$NUM_TRIALS conc=$CONCURRENCY ==="
    ARGS=(run --domain "$d"
          --agent-llm "openai/$SERVED" --agent-llm-args "$AGENT_LLM_ARGS"
          --user-llm "$USER_LLM" --user-llm-args "$DUARGS"
          --num-trials "$NUM_TRIALS" --max-concurrency "$CONCURRENCY"
          --timeout "${TAU2_SIM_TIMEOUT:-900}"
          --save-to "$RUN_NAME" --auto-resume)
    [ -n "${NUM_TASKS:-}" ] && ARGS+=(--num-tasks "$NUM_TASKS")
    [ -n "${TASK_IDS:-}" ] && ARGS+=(--task-ids "$TASK_IDS")
    # TAU2_TASK_IDS_DIR/<domain>.txt (one task id per line): run only those tasks of that domain
    if [ -n "${TAU2_TASK_IDS_DIR:-}" ] && [ -s "$TAU2_TASK_IDS_DIR/$d.txt" ]; then
        mapfile -t _ids < "$TAU2_TASK_IDS_DIR/$d.txt"; ARGS+=(--task-ids "${_ids[@]}"); fi
    [ -n "${TAU2_SPLIT:-}" ] && ARGS+=(--task-split-name "$TAU2_SPLIT")   # train | test (default: base = all)
    ( cd "$TAU2_DIR" && uv run tau2 "${ARGS[@]}" )

    SRC="$TAU2_DATA_DIR/simulations/$RUN_NAME/results.json"
    mkdir -p "$HERE/results/$RUN_NAME"
    if [ -f "$SRC" ]; then
        cp "$SRC" "$HERE/results/$RUN_NAME/results.json"
        echo "[run] $d results -> $HERE/results/$RUN_NAME/results.json"
        summarize "$SRC"
    else
        echo "[run] WARNING: no results.json for $d at $SRC"
    fi
done
echo "[run] done."
exit 0
}
