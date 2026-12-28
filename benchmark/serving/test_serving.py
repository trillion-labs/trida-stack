"""CPU tests for the benchmark servers and launch scripts. No GPU, no network."""
import importlib.util
import os
import subprocess
import sys
import types
from argparse import Namespace
from pathlib import Path

import pytest

BENCHMARK = Path(__file__).resolve().parents[1]


def _load(name, monkeypatch):
    if importlib.util.find_spec("uvicorn") is None:     # only the server's own main needs it
        monkeypatch.setitem(sys.modules, "uvicorn", types.ModuleType("uvicorn"))
    spec = importlib.util.spec_from_file_location(name, BENCHMARK / "serving" / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _tiny_qwen3(path):
    from tokenizers import Tokenizer, models, pre_tokenizers
    from transformers import PreTrainedTokenizerFast, Qwen3Config, Qwen3ForCausalLM

    vocab = {"<unk>": 0, "<eos>": 1, "hello": 2, "world": 3}
    tok = Tokenizer(models.WordLevel(vocab, unk_token="<unk>"))
    tok.pre_tokenizer = pre_tokenizers.Whitespace()
    PreTrainedTokenizerFast(tokenizer_object=tok, unk_token="<unk>", eos_token="<eos>").save_pretrained(path)
    Qwen3ForCausalLM(Qwen3Config(vocab_size=len(vocab), hidden_size=16, intermediate_size=16, num_hidden_layers=1,
                                 num_attention_heads=2, num_key_value_heads=2, head_dim=8)).save_pretrained(path)


def test_ar_baseline_server_loads_a_checkpoint_and_answers(tmp_path, monkeypatch):
    for package in ("torch", "transformers", "httpx"):
        pytest.importorskip(package)
    TestClient = pytest.importorskip("fastapi.testclient").TestClient

    _tiny_qwen3(tmp_path)
    server = _load("serve_qwen3_ar_openai", monkeypatch)
    args = Namespace(model=str(tmp_path), served_name="tiny", device="cpu", dtype="float32", top_p=0.95,
                     max_new_tokens_cap=4)
    reply = TestClient(server.build_app(args)).post(
        "/v1/completions", json={"model": "tiny", "prompt": "hello world", "max_tokens": 4, "temperature": 0})
    assert reply.status_code == 200
    assert reply.json()["usage"]["prompt_tokens"] == 2


@pytest.mark.parametrize("name", ["functionchat", "ko_agentbench", "tau2"])
def test_run_eval_looks_in_the_home_folder_when_scratch_is_unset(name, tmp_path):
    # An empty home has no benchmark checkout, so each script stops at its own "not set up" message.
    env = {"PATH": os.environ["PATH"], "HOME": str(tmp_path), "PY": str(tmp_path / "no-python")}
    run = subprocess.run(["bash", str(BENCHMARK / name / "run_eval.sh")], env=env, capture_output=True, text=True,
                         timeout=60)
    assert "unbound variable" not in run.stderr
    assert run.returncode == 1
    assert f"benchmark/{name}/register_" in run.stdout + run.stderr
