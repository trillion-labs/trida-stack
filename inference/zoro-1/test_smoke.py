#!/usr/bin/env python3
"""Zoro-1 nano-inference smoke tests — no GPU, no network. Run: python test_smoke.py

A safety net for contributors: checks the wiring (command construction, config
parsing, mode registry) without needing a served model.
"""
import sys
from pathlib import Path

import serve

HERE = Path(__file__).parent
CONFIGS = HERE / "configs"


class Args:
    def __init__(self, **kw):
        d = dict(model="dummy/model", mode="self-spec", port=30000, host="0.0.0.0",
                 tp=1, mem_fraction=0.8, max_running=32, cuda_graph_bs="1 2 4 8",
                 dtype="bfloat16", config=None, reasoning_parser=None,
                 dry_run=True, passthrough=[])
        d.update(kw)
        self.__dict__.update(d)


def test_modes_registry():
    # Zoro-1 only: no pure diffusion mode (the model does not support it), no other model families
    assert set(serve.MODES) == {"causal", "self-spec"}
    assert serve.DEFAULT_MODEL == "trillionlabs/Zoro-1"


def test_self_spec_is_the_card_setting():
    text = (CONFIGS / serve.MODES["self-spec"][1]).read_text()
    assert "block_size: 15" in text and "gen_block_size: 8" in text and "mask_id: 248077" in text


def test_causal_has_no_dllm_args():
    cmd = serve.build_command(Args(mode="causal"))
    assert "--dllm-algorithm" not in cmd
    assert "--model-path" in cmd and "--trust-remote-code" in cmd


def test_all_modes_wire_and_configs_exist():
    for mode, (algo, cfg, _extra) in serve.MODES.items():
        cmd = serve.build_command(Args(mode=mode))
        if algo is None:                      # causal: no dllm args
            assert "--dllm-algorithm" not in cmd
            continue
        assert algo in cmd, mode
        assert any(cfg in c for c in cmd), mode
        assert (CONFIGS / cfg).exists(), f"missing config {cfg} for mode {mode}"


def test_overrides_pass_through():
    cmd = serve.build_command(Args(port=31234, tp=2))
    assert "31234" in cmd and "2" in cmd


def test_reasoning_parser_optional():
    assert "--reasoning-parser" not in serve.build_command(Args())
    cmd = serve.build_command(Args(reasoning_parser="qwen3"))
    assert "--reasoning-parser" in cmd and "qwen3" in cmd


def test_decide_mode_launches_serve_decide():
    cmd = serve.build_command(Args(mode="decide", model="/ckpt", port=30001))
    assert cmd[1].endswith("serve_decide.py") and cmd[2] == "/ckpt"
    assert "sglang.launch_server" not in cmd and "--dllm-algorithm" not in cmd
    assert "30001" in cmd

def test_build_decide_command_host_passthrough_and_python():
    import os
    from unittest.mock import patch

    flags = ["--context-length", "4096", "--decision-max-row", "512"]
    args = Args(mode="decide", host="127.0.0.1", passthrough=flags)
    with patch.dict(os.environ, DECIDE_PYTHON="/custom/python"):
        cmd = serve.build_decide_command(args)

    assert cmd[0] == "/custom/python"
    assert cmd[cmd.index("--host") + 1] == "127.0.0.1"
    assert cmd[-len(flags):] == flags

def _main(monkeypatch, *argv, key=None):
    monkeypatch.delenv("API_KEY", raising=False)
    if key is not None:
        monkeypatch.setenv("API_KEY", key)
    monkeypatch.setattr(sys, "argv", ["serve.py", "/ckpt", "--dry-run", *argv])
    serve.main()


def test_listens_on_loopback_by_default(monkeypatch, capsys):
    for mode in ("self-spec", "causal", "decide"):
        _main(monkeypatch, "--mode", mode)
        assert "--host 127.0.0.1 " in capsys.readouterr().out, mode


def test_sglang_refuses_the_network_without_a_key(monkeypatch, capsys):
    import pytest
    for host in ("0.0.0.0", "::", "10.0.0.5", "gpu-box", "127.0.0.1.example.com", ""):
        for key in (None, ""):
            with pytest.raises(SystemExit) as stop:
                _main(monkeypatch, "--host", host, key=key)
            assert stop.value.code == 2, host
            assert "API_KEY" in capsys.readouterr().err
    for host in ("127.0.0.1", "127.0.0.2", "::1", "localhost"):
        _main(monkeypatch, "--host", host)


def test_host_cannot_bypass_the_check_as_an_extra_flag(monkeypatch, capsys):
    import pytest
    for extra in (["--host", "0.0.0.0"], ["--host=0.0.0.0"], ["--hos", "0.0.0.0"]):
        monkeypatch.setattr(sys, "argv", ["serve.py", "--dry-run", "--", "/ckpt", *extra])
        with pytest.raises(SystemExit) as stop:
            serve.main()
        assert stop.value.code == 2, extra
        assert "serve.py --host" in capsys.readouterr().err


def test_key_allows_the_network_and_is_never_printed(monkeypatch, capsys):
    _main(monkeypatch, "--host", "0.0.0.0", key="s3cret-key")
    out = capsys.readouterr()
    assert "--host 0.0.0.0 " in out.out
    assert "s3cret-key" not in out.out + out.err


def test_unusable_key_is_refused(monkeypatch, capsys):
    import pytest
    for key in ("two words", "line\nbreak", "키"):
        with pytest.raises(SystemExit) as stop:
            _main(monkeypatch, key=key)
        assert stop.value.code == 2
        assert key not in capsys.readouterr().err


def test_key_reaches_sglang_but_not_the_command_line_or_environment(tmp_path):
    """Run the real launch command against a stand-in sglang that starts a child process, as SGLang does."""
    import json
    import os
    import subprocess
    pkg = tmp_path / "sglang"
    pkg.mkdir()
    (pkg / "__init__.py").write_text("")
    (pkg / "launch_server.py").write_text(
        "import json, multiprocessing, os, sys\n"
        "def child(q): q.put(os.environ.get('API_KEY'))\n"
        "if __name__ == '__main__':\n"
        "    ctx = multiprocessing.get_context('spawn'); q = ctx.Queue()\n"
        "    p = ctx.Process(target=child, args=(q,)); p.start(); in_child = q.get(timeout=60); p.join()\n"
        "    print(json.dumps({'argv': sys.argv[1:], 'env': os.environ.get('API_KEY'), 'child': in_child}))\n")
    for key in ("-starts-with-a-dash", None):
        env = {k: v for k, v in os.environ.items() if k not in ("API_KEY", "SGLANG_PYTHON")}
        env["PYTHONPATH"] = str(tmp_path)
        cmd = serve.build_command(Args(mode="causal"), key=key)
        assert not any("starts-with" in c for c in cmd)
        if key:
            env["API_KEY"] = key
        run = subprocess.run(cmd, env=env, capture_output=True, text=True, timeout=120)
        assert run.returncode == 0, run.stderr
        got = json.loads(run.stdout)
        assert got["env"] is None and got["child"] is None
        assert [a for a in got["argv"] if a.startswith("--api-key")] == ([f"--api-key={key}"] if key else [])
        assert got["argv"][:2] == ["--model-path", "dummy/model"]


def test_decide_says_it_has_no_key_when_it_leaves_loopback(capsys):
    import serve_decide
    serve_decide.warn_if_exposed("127.0.0.1")
    assert capsys.readouterr().err == ""
    serve_decide.warn_if_exposed("0.0.0.0")
    assert "no API key" in capsys.readouterr().err


def test_decide_refuses_flags_it_would_ignore(monkeypatch, capsys):
    import pytest
    for flag, value in [("--tp", "2"), ("--dtype", "float16"), ("--max-running", "8"), ("--cuda-graph-bs", "1"),
                        ("--reasoning-parser", "qwen3"), ("--config", "x.yaml")]:
        monkeypatch.setattr(sys, "argv", ["serve.py", "/ckpt", "--mode", "decide", "--dry-run", flag, value])
        with pytest.raises(SystemExit) as stop:
            serve.main()
        assert stop.value.code == 2
        assert f"does not support {flag}" in capsys.readouterr().err


def test_configs_have_required_keys():
    for y in CONFIGS.glob("*.yaml"):
        text = y.read_text()
        assert "mask_id:" in text, f"{y.name} missing mask_id"
        assert "block_size:" in text, f"{y.name} missing block_size"


def _raw_ckpt(root):
    import json
    raw = root / "zoro-1"
    raw.mkdir()
    cfg = {"architectures": ["Qwen3_5ForConditionalGeneration"], "model_type": "qwen3_5", "vision_config": {}}
    (raw / "config.json").write_text(json.dumps(cfg))
    (raw / "model-00001-of-00002.safetensors").write_bytes(b"w")
    (raw / "tokenizer.json").write_text("{}")
    return raw


def test_for_sglang_shapes_once_and_reuses(tmp_path):
    import json
    raw = _raw_ckpt(tmp_path)
    cache = tmp_path / "cache"
    out = Path(serve.for_sglang(str(raw), cache))
    cfg = json.loads((out / "config.json").read_text())
    assert cfg["architectures"] == ["Qwen3_5DLLMForConditionalGeneration"] and "vision_config" in cfg
    assert (out / "model-00001-of-00002.safetensors").is_symlink() and (out / "tokenizer.json").exists()
    assert serve.for_sglang(str(raw), cache) == str(out)          # same dir next time, no re-shape
    assert serve.for_sglang(str(out), cache) == str(out)          # an already-shaped dir is served as is


def test_dry_run_and_no_shape_leave_the_model_alone(monkeypatch):
    called = []
    monkeypatch.setattr(serve, "for_sglang", lambda m, cache=None: called.append(m) or m)
    for extra in (["--dry-run"], ["--no-shape", "--dry-run"]):
        monkeypatch.setattr(sys, "argv", ["serve.py", "trillionlabs/Zoro-1", *extra])
        serve.main()
    monkeypatch.setattr(sys, "argv", ["serve.py", "trillionlabs/Zoro-1", "--mode", "decide", "--dry-run"])
    serve.main()
    assert called == []


def _launch(monkeypatch, argv):
    """Run serve.main() up to the exec and return the command it would exec."""
    import pytest
    launched = []

    def fake_exec(prog, cmd):           # the real execvp never returns
        launched.append(cmd)
        raise SystemExit(0)
    monkeypatch.setattr(serve.os, "execvp", fake_exec)
    monkeypatch.setattr(sys, "argv", ["serve.py", *argv])
    with pytest.raises(SystemExit):
        serve.main()
    assert len(launched) == 1
    return launched[0]


def test_no_shape_skips_shaping_without_dry_run(monkeypatch):
    called = []
    monkeypatch.setattr(serve, "for_sglang", lambda m, cache=None: called.append(m) or m)
    _launch(monkeypatch, ["trillionlabs/Zoro-1", "--no-shape"])
    assert called == []
    _launch(monkeypatch, ["trillionlabs/Zoro-1"])
    assert called == ["trillionlabs/Zoro-1"]


def test_decide_default_model_reaches_serve_decide_as_a_local_dir(monkeypatch, tmp_path):
    # serve_decide.py opens the decision head file in <ckpt>, so it needs a directory, not the HF id
    import types
    snap = tmp_path / "snapshot"
    snap.mkdir()
    monkeypatch.setitem(sys.modules, "huggingface_hub",
                        types.SimpleNamespace(snapshot_download=lambda repo: str(snap)))
    monkeypatch.delenv("TRIDA_MODEL", raising=False)
    monkeypatch.delenv("TRIDA_DECIDE_MODEL", raising=False)
    cmd = _launch(monkeypatch, ["--mode", "decide"])
    ckpt = cmd[[i for i, c in enumerate(cmd) if c.endswith("serve_decide.py")][0] + 1]
    assert Path(ckpt).is_dir() and Path(ckpt) == snap.resolve()


def test_for_sglang_shapes_a_flat_causal_lm_checkpoint(tmp_path):
    import json
    raw = _raw_ckpt(tmp_path)
    (raw / "config.json").write_text(json.dumps({"architectures": ["Qwen3_5ForCausalLM"],
                                                 "model_type": "qwen3_5_text", "hidden_size": 8}))
    cfg = json.loads((Path(serve.for_sglang(str(raw), tmp_path / "cache")) / "config.json").read_text())
    assert cfg["architectures"] == ["Qwen3_5DLLMForConditionalGeneration"]
    assert cfg["text_config"]["model_type"] == "qwen3_5_text" and cfg["text_config"]["hidden_size"] == 8
    assert "architectures" not in cfg["text_config"]


def test_an_incomplete_shim_is_rebuilt(tmp_path):
    # a crash between writing config.json and the weight links must not leave a shim that is reused forever
    raw = _raw_ckpt(tmp_path)
    cache = tmp_path / "cache"
    out = Path(serve.for_sglang(str(raw), cache))
    (out / "model-00001-of-00002.safetensors").unlink()
    assert serve.for_sglang(str(raw), cache) == str(out)
    assert (out / "model-00001-of-00002.safetensors").is_symlink()


def test_a_dangling_shim_link_is_rebuilt(tmp_path):
    raw = _raw_ckpt(tmp_path)
    cache = tmp_path / "cache"
    out = Path(serve.for_sglang(str(raw), cache))
    (raw / "tokenizer.json").unlink()                    # e.g. the HF cache was cleaned
    assert serve.for_sglang(str(raw), cache) == str(out)
    assert not (out / "tokenizer.json").is_symlink()     # rebuilt from what the checkpoint now has


def test_a_changed_local_checkpoint_gets_a_fresh_shim(tmp_path):
    import json
    raw = _raw_ckpt(tmp_path)
    cfg = {"architectures": ["Qwen3_5ForCausalLM"], "model_type": "qwen3_5_text", "hidden_size": 8}
    (raw / "config.json").write_text(json.dumps(cfg))
    cache = tmp_path / "cache"
    first = serve.for_sglang(str(raw), cache)
    (raw / "config.json").write_text(json.dumps({**cfg, "hidden_size": 16}))   # re-saved in place
    second = serve.for_sglang(str(raw), cache)
    assert second != first
    assert json.loads((Path(second) / "config.json").read_text())["text_config"]["hidden_size"] == 16


def test_shim_build_leaves_no_temp_dirs(tmp_path):
    raw = _raw_ckpt(tmp_path)
    cache = tmp_path / "cache"
    out = Path(serve.for_sglang(str(raw), cache))
    assert [p.name for p in cache.iterdir()] == [out.name]


def test_a_shim_another_replica_finished_first_is_kept(monkeypatch, tmp_path):
    # Two replicas start together and both miss the cache. The one that finishes second must use the
    # winner's shim, never delete it: the winner's SGLang may already be loading from it.
    import types
    raw = _raw_ckpt(tmp_path)
    name = Path(serve.for_sglang(str(raw), tmp_path / "probe")).name
    cache = tmp_path / "cache"
    winner = cache / name
    real = serve._shape_tool()
    seen = {}

    def shape_while_another_replica_wins(raw_dir, out_dir, copy=False):
        if not winner.exists():
            real.shape(raw_dir, winner)                       # the other replica's finished shim
            seen["inode"] = (winner / "config.json").stat().st_ino
        return real.shape(raw_dir, out_dir)

    monkeypatch.setattr(serve, "_shape_tool", lambda: types.SimpleNamespace(
        is_shaped=real.is_shaped, carried_names=real.carried_names, shape=shape_while_another_replica_wins))
    assert serve.for_sglang(str(raw), cache) == str(winner)
    assert (winner / "config.json").stat().st_ino == seen["inode"]   # not deleted and rebuilt
    assert [p.name for p in cache.iterdir()] == [name]               # no temp dirs left behind


def test_temp_dirs_are_unique_per_build_not_per_pid(monkeypatch, tmp_path):
    # PID 1 in two containers sharing one cache must not build into the same temp dir
    raw = _raw_ckpt(tmp_path)
    monkeypatch.setattr(serve.os, "getpid", lambda: 1)
    made = []
    real_mkdtemp = serve.tempfile.mkdtemp
    monkeypatch.setattr(serve.tempfile, "mkdtemp", lambda **kw: made.append(real_mkdtemp(**kw)) or made[-1])
    serve.for_sglang(str(raw), tmp_path / "a")
    serve.for_sglang(str(raw), tmp_path / "b")
    assert len(made) == 2 and Path(made[0]).name != Path(made[1]).name


def test_hf_shims_from_different_caches_get_different_names(monkeypatch, tmp_path):
    # One shared shim cache (e.g. an NFS home), a per-node HF cache: the same repo and revision then live at
    # different paths, and each node's shim must link to its own copy instead of replacing the other's.
    import shutil
    import types
    snaps = []
    for node in ("node-a", "node-b"):
        snap = tmp_path / node / "snapshots" / "766c5522cfb7aaaa"
        snap.parent.mkdir(parents=True)
        shutil.copytree(_raw_ckpt(tmp_path / node), snap)
        snaps.append(snap)
    cache = tmp_path / "shared-cache"
    outs = []
    for snap in snaps:
        monkeypatch.setitem(sys.modules, "huggingface_hub",
                            types.SimpleNamespace(snapshot_download=lambda repo, s=snap: str(s)))
        outs.append(serve.for_sglang("trillionlabs/Zoro-1", cache))
    assert outs[0] != outs[1]
    assert all(Path(o).name.startswith("trillionlabs--Zoro-1-766c5522cfb7") for o in outs)   # still readable
    assert serve._complete_shim(Path(outs[0]), snaps[0].resolve(), serve._shape_tool())       # neither replaced


def test_a_shim_moved_away_mid_check_is_incomplete_not_a_crash(monkeypatch, tmp_path):
    # another replica can move `out` aside between reading its config and listing it
    raw = _raw_ckpt(tmp_path)
    out = Path(serve.for_sglang(str(raw), tmp_path / "cache"))
    real_iterdir = Path.iterdir

    def vanished(self):
        if self == out:
            raise FileNotFoundError(str(self))
        return real_iterdir(self)
    monkeypatch.setattr(Path, "iterdir", vanished)
    assert serve._complete_shim(out, raw.resolve(), serve._shape_tool()) is False


def test_mmlu_extract_does_not_read_a_word_as_the_letter():
    # the first letter of an ordinary word after "answer is" / "Answer:" is not a choice
    import eval as ev
    for reply, want in [
        ("The answer is clearly (D).", "D"),            # was C
        ("The answer is definitely **B**", "B"),        # was D
        ("Answer: clearly (D)", "D"),                   # was C
        ("The answer is clearly \\boxed{D}.", "D"),     # was C
        ("<think>maybe (A)</think>\nThe answer is clearly (D).", "D"),
        ("The answer is clearly D because (A) fails.", "D"),
        ("The answer is definitely a hard one. The answer is (D).", "D"),
        ("The answer is a function of x. So the answer is (D).", "D"),            # was A
        ("The answer is not (A).", "?"),                # a rejected choice is not the answer
        ("The answer is clear from the text.", "?"),    # names no choice
    ]:
        assert ev.mmlu_extract(reply) == want, reply


def test_mmlu_extract_reads_the_usual_forms():
    import eval as ev
    for reply in ["The answer is (D).", "The answer is D", "the answer is d.", "The answer is **(D)**",
                  "The answer is: D. Because ...", "The answer is D입니다.", "The answer is D because (A) fails.", "Answer: D", "\\boxed{D}",
                  "\\boxed{\\text{D}}"]:
        assert ev.mmlu_extract(reply) == "D", reply
    assert ev.mmlu_extract("The answer is (a) because ...") == "A"


def test_gsm8k_extract_reads_the_final_number():
    import eval as ev
    for reply, want in [
        ("He pays $18.00", "18"),                       # was 00
        ("It is 5 apples, yes", "5"),                   # was empty: the last comma counted as a number
        ("The answer is 42.5", "42.5"),                 # was 5
        ("\\boxed{18.00}", "18"),                       # was 18.00, which never equals the gold 18
        ("\\boxed{\\$1,000.00}", "1000"),
        ("The answer is 1,234.", "1234"),
        ("First 3, then 4. So 12.", "12"),
        ("\\boxed{18}", "18"),
        ("\\boxed{100}", "100"),                        # zeros of a whole number stay
        ("</think>no number here", "?"),
    ]:
        assert ev.gsm8k_extract(reply) == want, reply


def test_eval_summary_records_which_problems_ran():
    # summary.json must say which problems were asked, not just how many: a shard of a bigger subsample has the
    # same n but different problems
    import argparse
    import eval as ev
    recs = [{"correct": i < 3, "error": None, "completion_tokens": 10, "latency_s": 1.0, "finish_reason": "stop"}
            for i in range(4)]

    def summary(num_problems, shard):
        args = argparse.Namespace(task="gsm8k", num_problems=num_problems, shard=shard, max_workers=1,
                                  max_tokens=8192, temperature=1.0, top_p=0.95, top_k=20, presence_penalty=0.0,
                                  think=True)
        return ev.summarize(args, "http://h:1", "m", len(recs), recs, 2.0)

    s = summary(4, None)
    assert (s["num_problems"], s["seed"], s["shard"]) == (4, 42, None)
    assert (s["n"], s["correct"], s["accuracy_pct"], s["errors"]) == (4, 3, 75.0, 0)
    assert (summary(16, "0/4")["num_problems"], summary(16, "0/4")["shard"]) == (16, "0/4")
    assert summary(0, None)["seed"] is None                                   # the full set


def test_forward_counters_without_counters(tmp_path):
    import eval as ev

    log = tmp_path / "server.log"
    assert ev.forward_counters(log) is None
    log.write_text("Server started\nNo metrics yet\n")
    assert ev.forward_counters(log) is None


def test_forward_counters_vllm(tmp_path):
    import eval as ev

    log = tmp_path / "server.log"
    log.write_text("Committed: 10 tokens, Denoising steps: 4\n"
                   "Committed: 6 tokens, Denoising steps: 3\n")
    assert ev.forward_counters(log) == (23, 7, "vLLM DiffusionDecoding counters (+1 bonus token per step)")


def test_forward_counters_sglang(tmp_path):
    import eval as ev

    log = tmp_path / "server.log"
    log.write_text("[HybridDiffusionSelfSpec] fwd=8, tok/fwd=1.25\n"
                   "[HybridDiffusionSelfSpec] fwd=20, tok/fwd=2.5\n")
    assert ev.forward_counters(log) == (50, 20, "SGLang HybridDiffusionSelfSpec stats")


def test_tokens_per_forward_without_after():
    import eval as ev

    result = ev.tokens_per_forward((100, 10, "old"), None)
    assert result["tok_per_fwd"] is None


def test_tokens_per_forward_without_before():
    import eval as ev

    result = ev.tokens_per_forward(None, (60, 10, "test"))
    assert result["tok_per_fwd"] == 6.0
    assert result["forwards"] == 10
    assert result["committed_tokens"] == 60


def test_tokens_per_forward_uses_counter_difference():
    import eval as ev

    result = ev.tokens_per_forward(
        (100, 10, "old"),
        (160, 20, "new")
    )
    assert result["tok_per_fwd"] == 6.0
    assert result["forwards"] == 10
    assert result["committed_tokens"] == 60


def test_tokens_per_forward_when_counter_does_not_move():
    import eval as ev

    result = ev.tokens_per_forward(
        (100, 10, "old"),
        (100, 10, "new")
    )
    assert result["tok_per_fwd"] is None


def main():
    import inspect
    tests = [v for k, v in sorted(globals().items()) if k.startswith("test_")]
    fixtured = [t for t in tests if inspect.signature(t).parameters]   # need pytest fixtures: run under pytest
    tests = [t for t in tests if t not in fixtured]
    failed = 0
    for t in tests:
        try:
            t()
            print(f"  ok   {t.__name__}")
        except Exception as e:
            failed += 1
            print(f"  FAIL {t.__name__}: {e}")
    print(f"\n{len(tests) - failed}/{len(tests)} passed ({len(fixtured)} more under `pytest test_smoke.py`)")
    sys.exit(1 if failed else 0)


if __name__ == "__main__":
    main()
