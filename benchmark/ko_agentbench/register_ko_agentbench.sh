#!/bin/bash
# Set up Ko-AgentBench for Trida eval (idempotent). The target model is selected via LiteLLM's OpenAI
# provider (--model openai/<name> + OPENAI_API_BASE). This builds the shared serving venv, applies
# trida_eval.patch and syncs Ko-AgentBench's own env.
#
# Judge uses Ko-AgentBench's OPENROUTER_API_KEY (its .env); the run script routes the judge through
# the openrouter/ prefix so scoring hits OpenRouter, not the local Trida endpoint.
set -euo pipefail
SCRATCH="${SCRATCH:-$HOME}"   # same default as benchmark/agentic/run_suite.sh

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO="$(cd "$HERE/../.." && pwd)"
KOAB_DIR="${KOAB_DIR:-$SCRATCH/Ko-AgentBench}"

[ -d "$KOAB_DIR" ] || { echo "Ko-AgentBench not found: $KOAB_DIR (set KOAB_DIR)"; exit 1; }

# 1) shared Trida serving venv (.venv-serve)
bash "$REPO/benchmark/serving/setup_serve_venv.sh"

# 1b) trida_eval.patch (Apache-2.0 Ko-AgentBench, our changes): the --concurrency flag run_eval.sh passes,
# KOAB_MAX_TOKENS / KOAB_TEMPERATURE / KOAB_LLM_TIMEOUT overrides for reasoning models (the <think> span counts
# against the default 1024-token cap), optional reasoning capture (KOAB_SAVE_REASONING=1), and tool calls +
# reasoning kept in the saved conversation logs.
PATCH="$HERE/trida_eval.patch"
if git -C "$KOAB_DIR" apply --reverse --check "$PATCH" 2>/dev/null; then
    echo "[register] trida_eval.patch already applied"
elif git -C "$KOAB_DIR" apply --check "$PATCH" 2>/dev/null; then
    git -C "$KOAB_DIR" apply "$PATCH"; echo "[register] applied trida_eval.patch"
else
    echo "[register] ERROR: trida_eval.patch does not apply to $KOAB_DIR (run_eval.sh needs its --concurrency flag)"; exit 1
fi

# 2) Ko-AgentBench env (its own .venv via uv sync; python 3.10, litellm/jsonschema)
echo "[register] uv sync Ko-AgentBench env at $KOAB_DIR"
( cd "$KOAB_DIR" && uv sync >/dev/null )

echo "[register] verifying (litellm import)..."
( cd "$KOAB_DIR" && uv run python -c "import litellm, jsonschema; from importlib.metadata import version; print('  OK: litellm', version('litellm'))" )

# 3) judge key reminder
if [ -f "$KOAB_DIR/.env" ] && grep -q "OPENROUTER_API_KEY" "$KOAB_DIR/.env"; then
    echo "[register] judge: OPENROUTER_API_KEY present in $KOAB_DIR/.env"
else
    echo "[register] WARNING: OPENROUTER_API_KEY not found in $KOAB_DIR/.env — judging will fail"
fi
echo "[register] done."
