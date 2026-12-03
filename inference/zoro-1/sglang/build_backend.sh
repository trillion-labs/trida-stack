#!/bin/bash
# Build the SGLang diffusion backend that serve.py's causal / self-spec modes need (README.md, steps 1-3):
# clone HybridDiffusion at the pinned commit, apply this directory's patches, and build its eval venv.
#
#   bash inference/zoro-1/sglang/build_backend.sh                      # clones into $SCRATCH/HybridDiffusion
#   HD_DIR=/path/HybridDiffusion bash inference/zoro-1/sglang/build_backend.sh
#
# Patches, in order (each one is skipped if the checkout already has it):
#   two_stream_diffusion.patch     two-stream Gated DeltaNet readout + block-diffusion decode (required)
#   self_spec_eval_fixes.patch     presence penalty for self-spec, and two fixes for servers dying under long
#                                  multi-turn load (KV-slot leak, logits OOM); needed for the agentic suite
#                                  (benchmark/agentic/); SKIP_EVAL_FIXES=1 leaves it out
#   unclosed_reasoning.patch       opt-in (SGLANG_UNCLOSED_REASONING_AS_CONTENT=1): a reply that ends without closing
#                                  the reasoning block the chat template opened is returned as content, not an empty
#                                  reply; the agentic suite turns it on; also skipped by SKIP_EVAL_FIXES=1
#
# Env: HD_DIR (default $SCRATCH/HybridDiffusion), HYBRID_DIFFUSION_CACHE_ROOT (where the venv and build caches go;
# default $SCRATCH/hybrid-diffusion-cache), SKIP_SETUP=1 (patch only, don't build the venv).
# PYTHON_BIN: the python3.10 the venv is built from (default: python3.10 on PATH, else one uv installs).
# The base is PolyForm Noncommercial 1.0.0, and so is the patched backend (see NOTICE).
set -euo pipefail

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
SCRATCH="${SCRATCH:-$HOME}"
HD_DIR="${HD_DIR:-$SCRATCH/HybridDiffusion}"
BASE_COMMIT=6ca547a
export HYBRID_DIFFUSION_CACHE_ROOT="${HYBRID_DIFFUSION_CACHE_ROOT:-$SCRATCH/hybrid-diffusion-cache}"

_top="$(git -C "$HD_DIR" rev-parse --show-toplevel 2>/dev/null || true)"
if [ -z "$_top" ] || [ "$_top" != "$(cd "$HD_DIR" && pwd -P)" ]; then
    [ -e "$HD_DIR" ] && { echo "[backend] ERROR: $HD_DIR exists but is not a git checkout"; exit 1; }
    echo "[backend] cloning HybridDiffusion into $HD_DIR"
    git clone https://github.com/yuchen-zhu-zyc/HybridDiffusion "$HD_DIR"
    git -C "$HD_DIR" checkout -q "$BASE_COMMIT"
fi
echo "[backend] HybridDiffusion at $HD_DIR ($(git -C "$HD_DIR" rev-parse --short HEAD))"

apply_patch() {  # $1 = patch file
    local p="$1" n; n="$(basename "$1")"
    if git -C "$HD_DIR" apply --reverse --check "$p" 2>/dev/null; then
        echo "[backend] $n already applied"
    elif git -C "$HD_DIR" apply --check "$p" 2>/dev/null; then
        git -C "$HD_DIR" apply "$p"; echo "[backend] applied $n"
    else
        echo "[backend] ERROR: $n does not apply to $HD_DIR."
        echo "          It expects HybridDiffusion @ $BASE_COMMIT with the patches before it in this script applied;"
        echo "          for a checkout with other changes, start from a fresh clone (move $HD_DIR aside)."
        exit 1
    fi
}
apply_patch "$HERE/two_stream_diffusion.patch"
[ "${SKIP_EVAL_FIXES:-0}" = 1 ] || apply_patch "$HERE/self_spec_eval_fixes.patch"
[ "${SKIP_EVAL_FIXES:-0}" = 1 ] || apply_patch "$HERE/unclosed_reasoning.patch"

if [ "${SKIP_SETUP:-0}" = 1 ]; then
    echo "[backend] SKIP_SETUP=1: patched only"
    exit 0
fi
# upstream's setup wants python3.10 (PYTHON_BIN, else python3.10 on PATH); fetch a uv-managed one if there is none
if [ -z "${PYTHON_BIN:-}" ] && ! command -v python3.10 >/dev/null 2>&1; then
    command -v uv >/dev/null 2>&1 || { echo "[backend] ERROR: needs python3.10 (or PYTHON_BIN), or uv to install one"; exit 1; }
    echo "[backend] no python3.10 on PATH: installing one with uv"
    uv python install 3.10
    PYTHON_BIN="$(uv python find 3.10)"; export PYTHON_BIN
fi
echo "[backend] building the eval venv under $HYBRID_DIFFUSION_CACHE_ROOT (upstream eval/scripts/setup_eval_env.sh)"
( cd "$HD_DIR/eval" && bash scripts/setup_eval_env.sh )
PY="$HYBRID_DIFFUSION_CACHE_ROOT/venvs/hybrid-diffusion-eval/bin/python"
[ -x "$PY" ] || { echo "[backend] ERROR: expected interpreter not found: $PY (check the setup log above)"; exit 1; }
"$PY" -c "import sglang.srt.dllm.algorithm.hybrid_diffusion_self_spec" \
    || { echo "[backend] ERROR: the patched self-spec module does not import with $PY"; exit 1; }
echo "[backend] done. Serve with:"
echo "  export SGLANG_PYTHON=$PY"
