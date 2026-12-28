"""Exercise the real greedy self-spec sampler on CPU, with N=4 (three drafts)."""

import importlib.util
import os
import sys
from pathlib import Path
from types import ModuleType, SimpleNamespace as NS

import numpy as np
import pytest
import torch

MASK = 15
WIDTH = 7


class CpuBuffer:
    """The CPU and device views already share storage on CPU."""

    def __init__(self, size, dtype):
        self.gpu = torch.empty(size, dtype=dtype)
        self.np = self.gpu.numpy()

    def copy_to_uva(self):
        pass


@pytest.fixture
def sampler(monkeypatch):
    # Limit import replacements to module execution, including the dataclass lookup.
    with monkeypatch.context() as patch:
        for key in list(os.environ):
            if key.startswith("TRIDA_"):
                patch.delenv(key)
        patch.setenv("TRIDA_SELFSPEC_N", "4")
        patch.setenv("TRIDA_SS_SAMPLE", "0")
        patch.setattr(torch, "compile", lambda **kw: lambda fn: fn)
        triton = ModuleType("triton")
        triton.jit = lambda fn: fn
        triton.language = ModuleType("triton.language")
        patch.setitem(sys.modules, "triton", triton)
        patch.setitem(sys.modules, "triton.language", triton.language)
        patch.setitem(sys.modules, "vllm", ModuleType("vllm"))
        for name, attrs in {
            "triton_utils": NS(tldevice=None),
            "config": NS(VllmConfig=object),
            "config.compilation": NS(CUDAGraphMode=None),
            "model_executor.layers.mamba.abstract": NS(MambaBase=object),
            "model_executor.models.qwen3_5": NS(Qwen3_5ForCausalLM=object),
            "platforms": NS(current_platform=None),
            "v1.kv_cache_interface": NS(MambaSpec=object),
            "v1.worker.gpu.attn_utils": NS(build_attn_metadata=None),
            "v1.worker.gpu.buffer_utils": NS(
                UvaBackedTensor=CpuBuffer, async_copy_to_gpu=torch.as_tensor
            ),
            "v1.worker.gpu.model_states.interface": NS(
                ModelState=object, ModelSpecificAttnMetadata=object
            ),
            "v1.worker.gpu.sample.output": NS(SamplerOutput=NS),
        }.items():
            patch.setitem(sys.modules, "vllm." + name, attrs)
        spec = importlib.util.spec_from_file_location(
            "_cpu_diffusion", Path(__file__).with_name("qwen3_5_diffusion.py")
        )
        plugin = importlib.util.module_from_spec(spec)
        patch.setitem(sys.modules, spec.name, plugin)
        spec.loader.exec_module(plugin)

    states = plugin.TridaDiffusionStates(3, WIDTH, MASK + 1, 1, torch.device("cpu"))
    for slot in range(3):
        states.add_request(slot)
    return plugin.TridaDiffusionSampler(
        NS(sampling_states=None),
        NS(canvas_length=WIDTH - 1),
        MASK + 1,
        states,
        confidence_threshold=0.9,
        mask_id=MASK,
        req_states=NS(draft_tokens=torch.zeros(3, WIDTH - 1, dtype=torch.long)),
    )


def step(sampler, slots, predictions, *, prefill=False):
    """Each prediction names the sole high logit at that position."""
    n = len(slots)
    offsets = np.arange(n + 1, dtype=np.int32)
    starts = offsets * (2 if prefill else WIDTH)
    batch = NS(
        num_reqs=n,
        idx_mapping_np=np.array(slots),
        idx_mapping=torch.tensor(slots),
        num_draft_tokens=0 if prefill else n * (WIDTH - 1),
        cu_num_logits_np=offsets if prefill else starts,
        query_start_loc_np=starts,
        query_start_loc=torch.from_numpy(starts),
        is_prefilling_np=np.full(n, prefill),
        num_computed_prefill_tokens_np=np.zeros(n, dtype=int),
        num_scheduled_tokens=np.diff(starts),
        prefill_len_np=np.full(n, 2),
    )
    logits = torch.nn.functional.one_hot(torch.tensor(predictions), MASK + 1).float()
    out = sampler(logits, batch)
    tokens = [row[:count].tolist() for row, count in zip(out.sampled_token_ids, out.num_sampled)]
    return tokens, out.num_rejected.tolist()


def test_prompt_emits_seed_once(sampler):
    assert step(sampler, [2], [9], prefill=True) == ([[9]], [0])
    assert sampler.diffusion_states.canvas[2].tolist() == [9] + [MASK] * 6
    assert sampler.req_states.draft_tokens[2].tolist() == [MASK] * 6
    assert step(sampler, [2], [1, 2, 3, 4, 0, 0, 0]) == ([[1]], [6])


def offer_drafts(sampler):
    step(sampler, [0], [9], prefill=True)
    step(sampler, [0], [1, 2, 3, 4, 0, 0, 0])
    assert sampler.req_states.draft_tokens[0].tolist() == [2, 3, 4, MASK, MASK, MASK]


def test_accept_all_and_emit_bonus(sampler):
    offer_drafts(sampler)
    assert step(sampler, [0], [2, 3, 4, 5, 6, 7, 8]) == ([[2, 3, 4, 5]], [3])
    assert sampler.diffusion_states.canvas[0].tolist() == [5, 6, 7, 8, MASK, MASK, MASK]


def test_middle_rejection_discards_even_a_matching_suffix(sampler):
    offer_drafts(sampler)
    # 2 matches, 8 replaces 3. The later match at 4 must not escape.
    assert step(sampler, [0], [2, 8, 4, 5, 6, 7, 0]) == ([[2, 8]], [5])
    assert sampler.req_states.draft_tokens[0].tolist() == [MASK] * 6
    assert step(sampler, [0], [6, 7, 8, 9, 0, 0, 0]) == ([[6]], [6])


def test_batch_reorders_slots_with_different_acceptance(sampler):
    assert step(sampler, [2, 0], [9, 8], prefill=True) == ([[9], [8]], [0, 0])
    step(sampler, [2, 0], [1, 2, 3, 4, 0, 0, 0, 5, 6, 7, 8, 0, 0, 0])
    # Slot 0 rejects 6 immediately, slot 2 accepts all three.
    rows = [3, 7, 8, 9, 0, 0, 0, 2, 3, 4, 5, 6, 7, 8]
    assert step(sampler, [0, 2], rows) == ([[3], [2, 3, 4, 5]], [6, 3])
    assert sampler.diffusion_states.sspec_k.tolist() == [0, 0, 3]


def test_reused_slot_forgets_drafts(sampler):
    offer_drafts(sampler)
    states = sampler.diffusion_states
    states.remove_request(0)
    states.add_request(0)
    assert not states.has_seed[0]
    assert step(sampler, [0], [7], prefill=True) == ([[7]], [0])
    assert states.sspec_k[0] == 0
    # These logits would accept every draft from the old request.
    assert step(sampler, [0], [2, 3, 4, 5, 6, 7, 8]) == ([[2]], [6])


def test_only_offered_drafts_can_be_accepted(sampler):
    offer_drafts(sampler)
    # Simulate a gate offering only 2. Even matching stale slots 3 and 4
    # cannot extend the accepted prefix. The next 3 is the bonus token.
    sampler.diffusion_states.sspec_k[0] = 1
    assert step(sampler, [0], [2, 3, 4, 5, 6, 7, 8]) == ([[2, 3]], [5])
    assert sampler.req_states.draft_tokens[0].tolist() == [4, 5, 6, MASK, MASK, MASK]
