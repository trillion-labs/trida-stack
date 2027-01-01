#!/usr/bin/env python3
"""nano-inference for Zoro-1 — serve trillionlabs/Zoro-1, one checkpoint for generation and decisions.

Zoro-1 is a two-stream block-diffusion agent model (Qwen3.5-4B) with a typed-decision (Jev) head. Modes over the
SAME weights:

  causal      native autoregressive (the reference for self-spec)
  self-spec   self-speculative: diffusion draft + autoregressive verify, block 15 / gen 8 (b15_g8, the setting the
              model card reports). DEFAULT; lossless vs causal at matched sampling settings
  decide      typed decisions, reason-then-decide and OpenAI-compatible chat from one in-process engine
              (serve_decide.py, causal decoding on stock SGLang >= 0.5.22)

Zoro-1 does not support pure iterative diffusion decoding, so there is no diffusion mode.

Usage:
  python serve.py --port 30000                       # trillionlabs/Zoro-1, self-spec
  python serve.py --mode causal --port 30000
  python serve.py --mode decide --port 30001
  python serve.py /path/to/local/zoro-1 --port 30000 # a local copy, or $TRIDA_MODEL

The model is the optional positional argument; when omitted it falls back to $TRIDA_MODEL (for decide, first
$TRIDA_DECIDE_MODEL), then to `trillionlabs/Zoro-1`. serve.py downloads a Hugging Face id itself before it starts
the backend (except with --no-shape, which passes the id through for the backend to download, and --dry-run). Zoro-1
is public on Hugging Face, so no login is needed.

SGLang loads Zoro-1 through the two-stream architecture, so for causal / self-spec the checkpoint is shaped once
(sglang/tools/shape_for_sglang.py): an HF id is downloaded, then a shim with a rewritten config.json and symlinked
weights is written to $TRIDA_SHAPED_DIR (default ~/.cache/trida/sglang) and served. --no-shape serves the path as is.

Dependency seam: causal and self-spec wrap the diffusion-serving SGLang backend (sglang/README.md). Point
SGLANG_PYTHON at the interpreter that has it installed (defaults to current python). decide runs on stock SGLang
instead: DECIDE_PYTHON names that interpreter (defaults to current python).

Network: the server listens on 127.0.0.1. For causal / self-spec any other --host needs a key in $API_KEY, because
SGLang lets every caller replace the model's weights when no key is set (README.md, Network access).
"""
import argparse
import hashlib
import importlib.util
import ipaddress
import json
import os
import shlex
import shutil
import signal
import subprocess
import sys
import tempfile
from pathlib import Path

CONFIGS = Path(__file__).parent / "configs"

# Default checkpoint: positional arg > $TRIDA_MODEL > this id.
DEFAULT_MODEL = "trillionlabs/Zoro-1"

# mode -> (backend algorithm id, config filename or None, extra server flags)
# The algorithm ids are the SGLang backend's --dllm-algorithm identifiers (API
# contract with the serving backend), not user-facing names.
MODES = {
    "causal":     (None, None, []),
    "self-spec":  ("HybridDiffusionSelfSpec", "zoro1_self_spec_b15_g8.yaml", []),
}


# Served by serve_decide.py rather than sglang.launch_server; not a decode algorithm, so not in MODES.
DECIDE_MODE = "decide"
# Options serve_decide.py has no equivalent for.
NOT_FOR_DECIDE = ("tp", "max_running", "cuda_graph_bs", "dtype", "config", "reasoning_parser")


# Starts SGLang with the key from $API_KEY: read inside the process, so the key is not in the process list, and removed
# from the environment its workers inherit.
LAUNCH_WITH_KEY = ("import os, runpy, sys; sys.argv.append('--api-key=' + os.environ.pop('API_KEY')); "
                   "runpy.run_module('sglang.launch_server', run_name='__main__', alter_sys=True)")


def is_loopback(host):
    try:
        return ipaddress.ip_address(host).is_loopback
    except ValueError:
        return host == "localhost"


def network_error(args, key):
    """Why these options would expose the server, or None."""
    for flag in (a.split("=", 1)[0] for a in args.passthrough):
        if flag.startswith("--ho") and "--host".startswith(flag):   # argparse accepts abbreviations; the last one wins
            return "set the address with serve.py --host, not after --"
    if args.mode == DECIDE_MODE:
        return None   # serve_decide.py has its own HTTP server, without SGLang's management endpoints
    if key and not (key.isascii() and key.isprintable() and " " not in key):
        return "API_KEY must be printable ASCII without spaces"
    if not key and not is_loopback(args.host):
        return f"--host {args.host} is not a loopback address: set API_KEY, or keep --host 127.0.0.1"
    return None


def _shape_tool():
    spec = importlib.util.spec_from_file_location("shape_for_sglang",
                                                  Path(__file__).parent / "sglang" / "tools" / "shape_for_sglang.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def local_checkpoint(model):
    """`model` as a local directory: a path is used as is, an HF id is downloaded (the HF cache is reused)."""
    if Path(model).is_dir():
        return Path(model).resolve()
    from huggingface_hub import snapshot_download
    print(f"[serve] fetching {model} from Hugging Face (the first run downloads the full checkpoint)", flush=True)
    return Path(snapshot_download(model)).resolve()


def _complete_shim(out, raw, tool):
    """True when `out` is a finished shim of `raw`: a shaped config.json plus every file `raw` carries, each link
    still resolving."""
    names = tool.carried_names(raw)
    try:
        if not tool.is_shaped(json.loads((out / "config.json").read_text())):
            return False
        present = {p.name for p in out.iterdir()}   # `out` can be moved aside by another replica at any point
    except (OSError, ValueError):
        return False
    return present == {"config.json", *names} and all((out / n).exists() for n in names)


def for_sglang(model, cache=None):
    """The checkpoint directory the SGLang backend should load: `model` itself when it is already shaped, else a
    shim of it under `cache` (made once, reused after). An HF id is downloaded first.

    The shim is built in a temp dir unique to this build and renamed into place, so a crash, Ctrl-C or another
    replica (even PID 1 in another container on a shared cache) never sees a half-written one. If another replica
    installed a complete shim first, it is used, not rebuilt. A shim that is incomplete, or whose links no longer
    resolve, is moved aside and replaced; when several replicas race on a stale one, the path can be absent for
    the moment between two renames, and the shim that ends up there is equivalent to the one moved aside."""
    raw = local_checkpoint(model)
    tool = _shape_tool()
    cfg_text = (raw / "config.json").read_text()
    if tool.is_shaped(json.loads(cfg_text)):
        return str(raw)
    cache = Path(cache or os.environ.get("TRIDA_SHAPED_DIR", Path.home() / ".cache" / "trida" / "sglang"))
    if Path(model).is_dir():
        # a local dir can be re-saved in place, so its config is part of the key
        key = hashlib.sha1((str(raw) + "\n" + cfg_text).encode()).hexdigest()[:8]
        name = f"{raw.name}-{key}"
    else:
        # an HF snapshot dir is named by its revision; keep the repo name too so the cache reads well. The snapshot's
        # path is in the key as well: the shim links to it, and a shim cache shared by nodes with their own HF caches
        # (an NFS home, per-node scratch) must give each node its own shim rather than one they keep replacing.
        where = hashlib.sha1(str(raw).encode()).hexdigest()[:8]
        name = f"{model.replace('/', '--')}-{raw.name[:12]}-{where}"
    out = cache / name
    if _complete_shim(out, raw, tool):
        return str(out)
    cache.mkdir(parents=True, exist_ok=True)
    work = Path(tempfile.mkdtemp(prefix=f".{name}.tmp-", dir=cache))
    try:
        tmp = work / "shim"                       # shape() wants a directory that does not exist yet
        tool.shape(raw, tmp)
        if _install(tmp, out, work, lambda: _complete_shim(out, raw, tool)):
            print(f"[serve] shaped {raw} -> {out}", flush=True)
        elif _complete_shim(out, raw, tool):
            print(f"[serve] reusing the shim another replica just made: {out}", flush=True)
        else:
            raise RuntimeError(f"could not install the SGLang shim at {out}")
    finally:
        shutil.rmtree(work, ignore_errors=True)
    return str(out)


def _install(tmp, out, work, out_is_complete):
    """Rename the finished shim `tmp` to `out`. -> True if ours is now at `out`; False if `out` holds a complete shim
    another process installed (kept: it may be loading from it) or a racing process got there first. A stale `out` is
    moved into `work`, which the caller deletes; nothing is deleted at `out` itself, so `out` is absent only between
    the two renames below."""
    try:
        os.replace(tmp, out)                      # succeeds when `out` is absent (or an empty dir)
        return True
    except OSError:
        pass
    if out_is_complete():
        return False
    try:
        os.replace(out, work / "stale")
        os.replace(tmp, out)
        return True
    except OSError:
        return False


def build_decide_command(args):
    python = os.environ.get("DECIDE_PYTHON", sys.executable)
    return [python, str(Path(__file__).parent / "serve_decide.py"), args.model, "--host", args.host,
            "--port", str(args.port), "--mem-fraction", str(args.mem_fraction)] + args.passthrough


def build_command(args, key=None):
    if args.mode == DECIDE_MODE:
        return build_decide_command(args)
    algo, cfg_name, extra = MODES[args.mode]
    python = os.environ.get("SGLANG_PYTHON", sys.executable)
    cmd = [
        python, *(["-c", LAUNCH_WITH_KEY] if key else ["-m", "sglang.launch_server"]),
        "--model-path", args.model,
        "--trust-remote-code",
        "--tp-size", str(args.tp),
        "--dtype", args.dtype,
        "--attention-backend", "flashinfer",
        "--mem-fraction-static", str(args.mem_fraction),
        "--max-running-requests", str(args.max_running),
        "--cuda-graph-bs", *args.cuda_graph_bs.split(),
        "--host", args.host,
        "--port", str(args.port),
    ]
    if args.reasoning_parser:
        # server-side splits <think>…</think> into reasoning_content vs content
        cmd += ["--reasoning-parser", args.reasoning_parser]
    if algo:
        cfg = args.config or str(CONFIGS / cfg_name)
        cmd += ["--dllm-algorithm", algo, "--dllm-algorithm-config", cfg]
    cmd += extra + args.passthrough
    return cmd


def main():
    ap = argparse.ArgumentParser(
        description="Serve Zoro-1: generation (causal / self-spec) or typed decisions (decide).")
    ap.add_argument("model", nargs="?", default=None,
                    help="HF repo id (auto-downloaded) or local checkpoint path "
                         f"(default: $TRIDA_MODEL, else {DEFAULT_MODEL}; --mode decide: $TRIDA_DECIDE_MODEL)")
    ap.add_argument("--mode", choices=list(MODES) + [DECIDE_MODE], default="self-spec",
                    help="decode mode (default self-spec, b15_g8); decide serves typed decisions and chat "
                         "(serve_decide.py)")
    ap.add_argument("--port", type=int, default=30000)
    ap.add_argument("--host", default="127.0.0.1",
                    help="bind address (default 127.0.0.1); causal / self-spec need $API_KEY for a non-loopback one")
    ap.add_argument("--tp", type=int, default=1, help="tensor-parallel size (1 = one full model per GPU)")
    ap.add_argument("--mem-fraction", type=float, default=0.8)
    ap.add_argument("--max-running", type=int, default=32)
    ap.add_argument("--cuda-graph-bs", default="1 2 4 8")
    ap.add_argument("--dtype", default="bfloat16")
    ap.add_argument("--config", default=None, help="override the mode's dllm config YAML")
    ap.add_argument("--reasoning-parser", default=None,
                    help="server-side thinking parser (e.g. qwen3, deepseek-r1): splits "
                         "<think>...</think> into message.reasoning_content vs message.content")
    ap.add_argument("--log", default=None,
                    help="also write the server output to this file; feed it to `eval.py --server-log` "
                         "for tokens-per-forward")
    ap.add_argument("--no-stats", dest="stats", action="store_false",
                    help="self-spec: don't log the periodic tok/fwd + acceptance stats line")
    ap.add_argument("--no-shape", dest="shape", action="store_false",
                    help="causal / self-spec: serve the checkpoint as given, without shaping it for SGLang")
    ap.add_argument("--dry-run", action="store_true", help="print the launch command and exit (no download, no shaping)")
    ap.add_argument("passthrough", nargs="*",
                    help="extra flags forwarded verbatim to sglang.launch_server (serve_decide.py for decide)")
    args = ap.parse_args()
    if args.mode == DECIDE_MODE:
        ignored = ["--" + d.replace("_", "-") for d in NOT_FOR_DECIDE if getattr(args, d) != ap.get_default(d)]
        if ignored:
            ap.error(f"--mode decide does not support {', '.join(ignored)} (see serve_decide.py --help)")
    key = os.environ.get("API_KEY")
    problem = network_error(args, key)
    if problem:
        ap.error(problem)
    if args.model is None and args.mode == DECIDE_MODE:
        args.model = os.environ.get("TRIDA_DECIDE_MODEL")   # Zoro-1 carries decision_head.pt, so the default works too
    if args.model is None:
        args.model = os.environ.get("TRIDA_MODEL", DEFAULT_MODEL)

    if args.mode in MODES and args.shape and not args.dry_run:
        args.model = for_sglang(args.model)
    elif args.mode == DECIDE_MODE and not args.dry_run:
        args.model = str(local_checkpoint(args.model))   # serve_decide.py reads the decision head from disk
    cmd = build_command(args, key)
    if key and args.mode in MODES:
        print("[serve] note: API_KEY is set: requests must send 'Authorization: Bearer <key>'", flush=True)
    print("[serve]", " ".join(shlex.quote(c) for c in cmd), flush=True)
    if args.dry_run:
        return
    if args.mode == "self-spec" and args.stats:
        # backend logs "[HybridDiffusionSelfSpec] ... tok/fwd=X, accept=Y%" every N forwards
        os.environ.setdefault("SGLANG_HYBRID_DIFFUSION_SELF_SPEC_TIMING", "1")
        os.environ.setdefault("SGLANG_HYBRID_DIFFUSION_SELF_SPEC_TIMING_INTERVAL", "100")
    if not args.log:
        os.execvp(cmd[0], cmd)
    # tee: stream to the terminal AND the log file (eval.py --server-log reads the file).
    # Without --log we exec, so the server inherits our pid and signals reach it directly. Here we
    # are a parent, so SIGTERM/SIGINT must be forwarded or `kill`/SLURM leaves the server holding
    # the GPU (an orphaned server blocks the next job with an out-of-memory error at startup).
    with open(args.log, "ab") as fh, subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT) as proc:
        def _forward(signum, _frame):
            proc.send_signal(signum)
        for _sig in (signal.SIGTERM, signal.SIGINT, signal.SIGHUP):
            signal.signal(_sig, _forward)
        try:
            for line in proc.stdout:
                sys.stdout.buffer.write(line); sys.stdout.flush()
                fh.write(line); fh.flush()
        except KeyboardInterrupt:
            proc.terminate()
        sys.exit(proc.wait())


if __name__ == "__main__":
    main()
