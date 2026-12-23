"""CPU tests that build tiny random Qwen3 / Qwen3.5 models through the trainer classes (no GPU, no network).

The trainer replaces methods and reads attributes inside transformers' Qwen3.5 layers, so a transformers release
can break it without breaking an import. These tests run that code on the version requirements.txt allows.
"""
import re
import sys
from pathlib import Path

import pytest
import torch
import transformers

REQUIREMENTS = Path(__file__).resolve().parents[1] / "requirements.txt"
SMALL = dict(vocab_size=64, hidden_size=32, intermediate_size=64, num_attention_heads=2, num_key_value_heads=1,
             head_dim=16, max_position_embeddings=512, tie_word_embeddings=False)


@pytest.fixture(autouse=True)
def allowed_transformers():
    # CI installs the version requirements.txt pins, so nothing skips there, and a new pin runs these tests.
    spec = pytest.importorskip("packaging.specifiers").SpecifierSet(
        re.search(r"^transformers(.*)$", REQUIREMENTS.read_text(), re.M)[1])
    if transformers.__version__ not in spec:
        pytest.skip(f"transformers {transformers.__version__} is outside requirements.txt ({spec})")


def save_tiny(path, config, model_cls):
    from tokenizers import Tokenizer, models, pre_tokenizers

    vocab = {w: i for i, w in enumerate(["<unk>", "<pad>", "<eos>"] + [f"w{i}" for i in range(61)])}
    tok = Tokenizer(models.WordLevel(vocab, unk_token="<unk>"))
    tok.pre_tokenizer = pre_tokenizers.Whitespace()
    transformers.PreTrainedTokenizerFast(
        tokenizer_object=tok, unk_token="<unk>", pad_token="<pad>", eos_token="<eos>").save_pretrained(path)
    torch.manual_seed(0)
    model_cls(config).float().save_pretrained(path)
    return str(path)


def test_hybrid_packed_documents_stay_isolated(tmp_path):
    from transformers.models.qwen3_5.configuration_qwen3_5 import Qwen3_5TextConfig
    from transformers.models.qwen3_5.modeling_qwen3_5 import Qwen3_5ForCausalLM

    from train.models.hybrid import HFBlockDiffusionHybrid

    path = save_tiny(tmp_path, Qwen3_5TextConfig(num_hidden_layers=4, **SMALL), Qwen3_5ForCausalLM)
    model = HFBlockDiffusionHybrid(path, dtype=torch.float32, bd_size=4, ar_only=True, require_kernels=False,
                                   attn_impl="eager").eval()
    assert len(model._packed_scan_fused) == 3   # every linear-attention layer was found and wrapped

    hidden = []
    model.tm.norm.register_forward_hook(lambda _module, _args, out: hidden.append(out.detach()))
    ids = torch.randint(3, 60, (1, 16))
    changed = ids.clone()
    changed[:, :8] = torch.randint(3, 60, (1, 8))
    seg_id = torch.tensor([[0] * 8 + [1] * 8])
    for row in (ids, changed):
        model(input_ids=row, labels=row, attention_mask=torch.ones_like(row), seg_id=seg_id)
    assert not torch.allclose(hidden[0][:, :8], hidden[1][:, :8])
    assert torch.allclose(hidden[0][:, 8:], hidden[1][:, 8:], atol=1e-6)


@pytest.mark.skipif(sys.platform == "darwin" or not torch.backends.cpu.get_cpu_capability().startswith("AVX"),
                    reason="torch compiles FlexAttention for CPU only on Linux with AVX2")
def test_dense_packed_documents_stay_isolated_with_flex_attention(tmp_path):
    from transformers import Qwen3Config, Qwen3ForCausalLM

    from train.models.block_diffusion import HFBlockDiffusion

    path = save_tiny(tmp_path, Qwen3Config(num_hidden_layers=2, **SMALL), Qwen3ForCausalLM)
    model = HFBlockDiffusion(path, dtype=torch.float32, bd_size=4, ar_loss_weight=0.2, response_buckets=None).eval()
    assert model.tm.config._attn_implementation == "flex_attention"

    hidden = []
    model.tm.norm.register_forward_hook(lambda _module, _args, out: hidden.append(out.detach()))
    # 40 tokens + 24 clean response tokens = 64: torch 2.11's CPU FlexAttention returned NaN or wrong values at
    # length 56, and none at 64, 128 or 256.
    ids = torch.randint(3, 60, (1, 40))
    changed = ids.clone()
    changed[:, :20] = torch.randint(3, 60, (1, 20))
    seg_id = torch.tensor([[0] * 20 + [1] * 20])
    resp_pos = torch.tensor([([-1] * 8 + list(range(12))) * 2])
    for row in (ids, changed):
        torch.manual_seed(1)   # same noise for both rows
        with torch.no_grad():
            loss = model.forward_packed(row, torch.where(resp_pos >= 0, row, -100), torch.ones_like(row), seg_id, resp_pos)
        assert torch.isfinite(loss[0] if isinstance(loss, tuple) else loss)
    assert not torch.allclose(hidden[0][:, :20], hidden[1][:, :20])
    assert torch.allclose(hidden[0][:, 20:40], hidden[1][:, 20:40], atol=1e-5)
