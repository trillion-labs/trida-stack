"""CPU regression tests for self-spec first-token sampling."""

import importlib.util
import os
import sys
from pathlib import Path
from types import SimpleNamespace as NS
from unittest.mock import Mock

import numpy as np
import pytest
import torch


@pytest.fixture
def plugin(monkeypatch):
    with monkeypatch.context() as patch:
        for key in list(os.environ):
            if key.startswith("TRIDA_"):
                patch.delenv(key)
        patch.setenv("TRIDA_SELFSPEC_N", "2")
        patch.setenv("TRIDA_SS_SPECSHAPE", "1")
        patch.setenv("TRIDA_SS_SAMPLE", "1")
        patch.setattr(torch, "compile", lambda **kw: lambda fn: fn)
        triton = NS(jit=lambda fn: fn, language=NS())
        patch.setitem(sys.modules, "triton", triton)
        patch.setitem(sys.modules, "triton.language", triton.language)
        gpu = "vllm.v1.worker.gpu."
        for name in (
            "vllm",
            "vllm.triton_utils",
            "vllm.config",
            "vllm.config.compilation",
            "vllm.model_executor.layers.mamba.abstract",
            "vllm.model_executor.models.qwen3_5",
            "vllm.platforms",
            "vllm.v1.kv_cache_interface",
            gpu + "attn_utils",
            gpu + "buffer_utils",
            gpu + "model_states.interface",
            gpu + "sample.output",
        ):
            patch.setitem(
                sys.modules,
                name,
                Mock(
                    Qwen3_5ForCausalLM=object,
                    ModelState=object,
                    ModelSpecificAttnMetadata=object,
                    async_copy_to_gpu=torch.as_tensor,
                    SamplerOutput=NS,
                ),
            )
        spec = importlib.util.spec_from_file_location(
            "_prefill_test", Path(__file__).with_name("qwen3_5_diffusion.py")
        )
        module = importlib.util.module_from_spec(spec)
        patch.setitem(sys.modules, spec.name, module)
        spec.loader.exec_module(module)
    return module


def first(plugin, seed, temperature=1.0, mask_logit=-10.0, mixed=False):
    # Slot 0 completes its prompt. Slot 1 is still prefilling.
    batch = NS(
        num_reqs=2,
        num_draft_tokens=0,
        idx_mapping_np=np.array([1, 0]),
        num_computed_prefill_tokens_np=np.array([0, 0]),
        num_scheduled_tokens=np.array([1, 2]),
        prefill_len_np=np.array([3, 2]),
        cu_num_logits_np=np.array([0, 1, 2]),
        logits_indices=torch.tensor([0, 2]),
        positions=torch.tensor([0, 0, 1]),
        input_ids=torch.tensor([5, 6, 7]),
        expanded_local_pos=torch.zeros(2, dtype=torch.int32),
    )
    base = Mock()
    base.sampling_states.temperature.np = np.array([temperature, 1.0])
    params = NS(seed=seed, temperature=temperature, top_k=2, top_p=0.99, repetition_penalty=1.2)

    def sample(logits, expanded_idx_mapping, idx_mapping_np, pos, input_ids, expanded_local_pos):
        assert expanded_idx_mapping.tolist() == idx_mapping_np.tolist() == [0]
        assert pos.tolist() == [1] and input_ids.tolist() == [7]
        assert expanded_local_pos.tolist() == [0]
        assert torch.isneginf(logits[0, 2])
        base.add_request.assert_called_once_with(0, 2, params)
        base.apply_staged_writes.assert_called_once_with()
        generator = torch.Generator().manual_seed(params.seed)
        return torch.multinomial(logits.softmax(-1), 1, generator=generator).flatten(), logits

    base.sample.side_effect = sample
    states = plugin.TridaDiffusionStates(2, 3, 3, 1, torch.device("cpu"))
    sampler = plugin.TridaDiffusionSampler(
        base,
        NS(canvas_length=2 if plugin._SS_SPECSHAPE else 3),
        3,
        states,
        confidence_threshold=0.9,
        mask_id=2,
        req_states=NS(draft_tokens=torch.zeros(2, 3, dtype=torch.long)),
    )
    sampler.add_request(0, 2, params)
    sampler.apply_staged_writes()
    logits = torch.tensor([[9.0, 0.0, 0.0], [0.0, 0.01, mask_logit]])
    if mixed:
        # Decode has three logits. The completed prompt uses logit 3 and token 4.
        batch.num_draft_tokens = 2
        batch.idx_mapping = torch.tensor([1, 0])
        batch.is_prefilling_np = np.array([False, True])
        batch.cu_num_logits_np = np.array([0, 3, 4])
        batch.num_scheduled_tokens = np.array([3, 2])
        batch.logits_indices = torch.tensor([0, 1, 2, 4])
        batch.positions = torch.tensor([3, 4, 5, 0, 1])
        batch.input_ids = torch.tensor([4, 2, 2, 6, 7])
        batch.expanded_local_pos = torch.tensor([0, 1, 2, 0])
        logits = torch.cat([logits[:1].repeat(3, 1), logits[1:]])
        sampler._build_output = lambda b, ids, counts, n: NS(sampled_token_ids=ids, num_sampled=counts)
    original = logits.clone()
    out = sampler(logits, batch)
    assert torch.equal(logits, original)
    if not plugin._SS_SAMPLE or temperature == 0:
        base.sample.assert_not_called()
    if plugin._SS_SPECSHAPE and plugin._SS_SAMPLE:
        assert sampler.penalties_state is base.penalties_state
    else:
        assert sampler.penalties_state.output_bin_counts is None
    if not plugin._SS_SPECSHAPE:
        base.add_request.assert_not_called()
        base.sample.assert_not_called()
        assert out.num_sampled.tolist() == [0, 0]
        return sampler.req_states.draft_tokens[0, 0].item()
    assert out.num_sampled.tolist() == [0, 1]
    token = out.sampled_token_ids[1, 0].item()
    assert states.canvas[0].tolist() == [token, 2, 2]
    return token


def test_mixed_decode_and_prefill(plugin):
    assert first(plugin, 5, mixed=True) == first(plugin, 5)


def test_first_token_varies_and_replays(plugin):
    draws = [first(plugin, seed) for seed in range(16)]
    assert set(draws) == {0, 1}
    assert draws == [first(plugin, seed) for seed in range(16)]


@pytest.mark.parametrize("enabled,temperature", [(True, 0.0), (False, 1.0)])
def test_greedy(plugin, enabled, temperature):
    plugin._SS_SAMPLE = enabled
    assert {first(plugin, seed, temperature) for seed in range(8)} == {1}
    assert first(plugin, 0, temperature, mask_logit=100.0) == 1


def test_mask_never_wins(plugin):
    assert {first(plugin, seed, mask_logit=100.0) for seed in range(16)} == {0, 1}


def test_canvas_as_query_keeps_greedy_seed(plugin):
    plugin._SS_SPECSHAPE = False
    assert first(plugin, 0, mask_logit=100.0) == 1


def test_greedy_reuse_resets_decode_processors(plugin):
    from dataclasses import dataclass

    @dataclass
    class Params:
        temperature: float
        seed: int
        repetition_penalty: float = 1.0
        logit_bias: dict | None = None

    base = Mock()
    states = plugin.TridaDiffusionStates(2, 3, 3, 1, torch.device("cpu"))
    sampler = plugin.TridaDiffusionSampler(
        base, NS(canvas_length=2), 3, states, confidence_threshold=0.9, mask_id=2, req_states=None
    )
    previous = Params(1.0, 42, 1.2, {0: 10})
    greedy = Params(0.0, 7, 1.5, {1: 20})
    for params in (previous, greedy, previous):
        sampler.add_request(0, 2, params)
        sampler.apply_staged_writes()
    # The rejection sampler consumes these same registered settings on later steps.
    assert [call.args[2] for call in base.add_request.call_args_list] == [
        previous, Params(0.0, 7), previous
    ]
    assert greedy.repetition_penalty == 1.5 and greedy.logit_bias == {1: 20}
    assert base.apply_staged_writes.call_count == 3


def test_greedy_decode_excludes_mask_without_changing_logits(plugin):
    plugin._SS_SAMPLE = False
    states = plugin.TridaDiffusionStates(1, 3, 3, 1, torch.device("cpu"))
    sampler = plugin.TridaDiffusionSampler(
        Mock(), NS(canvas_length=2), 3, states, confidence_threshold=0.9, mask_id=2,
        req_states=NS(draft_tokens=torch.zeros(1, 2, dtype=torch.long)),
    )
    sampler._build_output = lambda b, ids, counts, n: ids
    slots = torch.tensor([0])
    logits = torch.tensor([[[0., 1., 9.], [1., 0., 9.], [0., 1., 9.]]])
    original = logits.clone()
    out = sampler._selfspec_step(
        None, logits, slots, slots, slots, sampler._sampled, sampler._num_sampled, np.array([3])
    )
    assert out[0, 0] == 1
    assert states.canvas[0].tolist() == [1, 0, 2]
    assert torch.equal(logits, original)
