"""CPU regression tests for the Decision checkpoint exporters; no model download."""
import importlib
import json

import pytest
import torch
from safetensors.torch import load_file, save_file

EXPORTERS = ("scripts.export_decision_checkpoint", "train.tools.export_decision_checkpoint")


@pytest.mark.parametrize("module", EXPORTERS)
@pytest.mark.parametrize("dtype,weight_dtype,config_dtype", [
    (torch.float32, "fp32", "float32"),
    (torch.bfloat16, "bf16", "bfloat16"),
])
@pytest.mark.parametrize("vl", [False, True])
def test_export_preserves_text_weights_and_head(tmp_path, module, dtype, weight_dtype, config_dtype, vl):
    exporter = importlib.import_module(module)
    ckpt, out = tmp_path / "input", tmp_path / "output"
    ckpt.mkdir()
    text_cfg = {"hidden_size": 2, "torch_dtype": config_dtype}
    cfg = {"text_config": text_cfg, "vision_config": {}} if vl else text_cfg
    (ckpt / "config.json").write_text(json.dumps(cfg))
    (ckpt / "tokenizer_config.json").write_text('{"model_max_length": 128}')
    weights = {"a": torch.tensor([[1, 2]], dtype=dtype), "b": torch.tensor([3, 4], dtype=dtype)}
    prefix = "model.language_model." if vl else "model."
    buffer = torch.tensor([0, 1], dtype=torch.int64)
    save_file({prefix + "0_buffer": buffer, prefix + "a": weights["a"]}, ckpt / "model-00001.safetensors")
    other = {prefix + "b": weights["b"]}
    if vl:
        other["model.visual.proj"] = torch.ones(2)
    save_file(other, ckpt / "model-00002.safetensors")
    head = {"q.weight": torch.tensor([[5, 6]], dtype=dtype)}
    torch.save({"head": head, "head_dim": 1}, ckpt / "jev_head.pt")

    exporter.export(ckpt, out, temperature=0.7)

    exported = load_file(out / "model.safetensors")
    assert set(exported) == {"model.0_buffer", "model.a", "model.b"}
    torch.testing.assert_close(exported["model.0_buffer"], buffer)
    for key, value in weights.items():
        torch.testing.assert_close(exported["model." + key], value)
    actual_cfg = json.loads((out / "config.json").read_text())
    assert actual_cfg["dtype"] == config_dtype and "torch_dtype" not in actual_cfg
    assert actual_cfg["model_type"] == "qwen3_5_text"
    assert actual_cfg["architectures"] == ["Qwen3_5ForCausalLM"]
    assert actual_cfg["hidden_size"] == 2 and "vision_config" not in actual_cfg
    assert (out / "tokenizer_config.json").read_bytes() == (ckpt / "tokenizer_config.json").read_bytes()
    actual_head = torch.load(out / "head.pt", map_location="cpu", weights_only=True)
    assert actual_head["head_dim"] == 1 and actual_head["weights"] == "full"
    assert actual_head["weights_dtype"] == weight_dtype and actual_head["temperature"] == 0.7
    torch.testing.assert_close(actual_head["head"]["q.weight"], head["q.weight"].float())


@pytest.mark.parametrize("module", EXPORTERS)
def test_export_prefers_released_head_name(tmp_path, module):
    exporter = importlib.import_module(module)
    old, new = tmp_path / "jev_head.pt", tmp_path / "decision_head.pt"
    with pytest.raises(FileNotFoundError, match="decision head"):
        exporter.head_file(tmp_path)
    old.touch()
    assert exporter.head_file(tmp_path) == str(old)
    new.touch()
    assert exporter.head_file(tmp_path) == str(new)


@pytest.mark.parametrize("module", EXPORTERS)
@pytest.mark.parametrize("dtypes", [
    (torch.float32, torch.bfloat16),
    (torch.bfloat16, torch.float32),
    (torch.float16, torch.float16),
])
def test_export_rejects_unrepresentable_weight_dtypes(tmp_path, module, dtypes):
    exporter = importlib.import_module(module)
    ckpt, out = tmp_path / "input", tmp_path / "output"
    ckpt.mkdir()
    (ckpt / "config.json").write_text('{"hidden_size": 2}')
    torch.save({"head": {"q.weight": torch.ones(1, 2)}, "head_dim": 1}, ckpt / "jev_head.pt")
    # Two shards so the test detects relying on the first tensor's dtype.
    for i, dtype in enumerate(dtypes):
        save_file({f"model.layer{i}": torch.ones(2, dtype=dtype)}, ckpt / f"model-{i}.safetensors")
    with pytest.raises(ValueError, match="weight dtype"):
        exporter.export(ckpt, out)
    assert not out.exists()
