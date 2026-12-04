#!/bin/bash
# End-to-end BFCL v4 eval for Trida-7B: launch the shared data-parallel Trida server pool + router
# (benchmark/serving/), point BFCL at it, generate + evaluate, collect scores. Runs interactively
# on a GPU node or from sbatch.
#
# Env knobs: NUM_GPUS (default 8), CATEGORIES, MODEL, THRESHOLD, BLOCK_SIZE, PORT, BFCL_THREADS
#            (default 2 x NUM_GPUS), TRIDA_BFCL_SAMPLING (JSON sampling override, see trida_handler.py).
# REMOTE_OPENAI_BASE_URL already set (e.g. by benchmark/agentic/run_suite.sh): use that endpoint, launch nothing.
# The whole script is one { } block, so bash reads all of it before running any of it: an edit or a git pull
# during a run (they take hours) cannot make it run a mix of old and new lines.
{
set -euo pipefail

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO="$(cd "$HERE/../.." && pwd)"
BFCL="${BFCL:-$REPO/.venv-bfcl/bin/bfcl}"       # the bfcl CLI (separate venv; see register_bfcl.sh)

cd "$REPO"
set -a; [ -f ./.env ] && . ./.env; set +a
export HF_HOME="${HF_HOME:-$REPO/.hf_cache}"
export TOKENIZERS_PARALLELISM=false

NUM_GPUS="${NUM_GPUS:-8}"
MODEL="${MODEL:-trillionlabs/Trida-7B-Preview}"   # the name BFCL reports (no '_': BFCL maps result dirs back with _ -> /)
# register_bfcl.sh's run-time entry registers the Trida handler under this name, so any MODEL works
export TRIDA_BFCL_MODEL="${TRIDA_BFCL_MODEL:-$MODEL}"
CKPT="${CKPT:-$MODEL}"                            # weights to load (a local BD checkpoint dir)
# "all scoring except web_search": non_live (simple/multiple/parallel/irrelevance) + live + multi_turn + agentic memory
CATEGORIES="${CATEGORIES:-non_live,live,multi_turn,memory}"

# BFCL writes result/ and score/ under BFCL_PROJECT_ROOT — keep them under this dir.
export BFCL_PROJECT_ROOT="${BFCL_PROJECT_ROOT:-$HERE}"
export REMOTE_OPENAI_API_KEY="EMPTY"
export REMOTE_OPENAI_TOKENIZER_PATH="${REMOTE_OPENAI_TOKENIZER_PATH:-$CKPT}"

source "$REPO/benchmark/serving/pool.sh"
launch_pool                                     # exports REMOTE_OPENAI_BASE_URL (skipped if already set)
trap cleanup_pool EXIT

# One-shot self-check before the (long) BFCL run: a tool-calling prompt must return non-empty text.
echo "[run] server self-check..."
"$PY" - "$REMOTE_OPENAI_BASE_URL" <<'PYCHK'
import sys, json, urllib.request
base = sys.argv[1]
prompt = ('<|im_start|>system\n# Tools\n<tools>\n{"name":"get_weather","parameters":{"type":"object",'
          '"properties":{"city":{"type":"string"}},"required":["city"]}}\n</tools>\nReturn calls in '
          '<tool_call></tool_call>.<|im_end|>\n<|im_start|>user\nWeather in Seoul?<|im_end|>\n<|im_start|>assistant\n')
req = urllib.request.Request(base + "/completions",
    data=json.dumps({"model":"trida","prompt":prompt,"max_tokens":64,"temperature":0.0}).encode(),
    headers={"content-type":"application/json"})
r = json.load(urllib.request.urlopen(req, timeout=600))
txt = r["choices"][0]["text"]
print("  self-check output[:200]:", repr(txt[:200]))
assert txt.strip(), "empty completion"
PYCHK

# The handler renders every prompt with the served checkpoint's chat template, and on any load error silently falls
# back to the stock Qwen JSON format, which is off-distribution (scores near 0). Load it here, in BFCL's own venv and
# environment (HF_HOME above), and stop instead: e.g. a private HF id fails here when HF_HOME has no login token.
echo "[run] chat-template check (${TRIDA_CKPT:-$CKPT})..."
"$(dirname "$BFCL")/python" - "${TRIDA_CKPT:-$CKPT}" <<'PYCHK' || { echo "[run] cannot load the chat template of ${TRIDA_CKPT:-$CKPT}; pass a local checkpoint dir as CKPT / TRIDA_CKPT"; exit 1; }
import sys
from transformers import AutoTokenizer
tok = AutoTokenizer.from_pretrained(sys.argv[1])
assert tok.chat_template, "no chat template"
print("  OK:", type(tok).__name__)
PYCHK

echo "[run] bfcl generate — model=$MODEL ckpt=${TRIDA_CKPT:-$CKPT} categories=$CATEGORIES"
"$BFCL" generate --model "$MODEL" --test-category "$CATEGORIES" --skip-server-setup --num-threads "${BFCL_THREADS:-$((NUM_GPUS*2))}"

echo "[run] bfcl evaluate"
"$BFCL" evaluate --model "$MODEL" --test-category "$CATEGORIES"

echo "[run] scores under $BFCL_PROJECT_ROOT/score/ :"
ls -R "$BFCL_PROJECT_ROOT/score" 2>/dev/null | head -40 || true
echo "[run] done."
exit 0
}
