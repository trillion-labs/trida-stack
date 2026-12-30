"""CPU checks for training orchestration; no checkpoint downloads or CUDA required."""
import itertools
import json
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch

from train import checkpoint, distributed
from train import train as trainer
from train.cli import build_parser
from train.data.loaders import TrainingLoaders
from train.models.block_diffusion import bucketed_clean_len
from train.optimizer import MAX_NONFINITE_STEPS, apply_optimizer_step, build_optimizer, get_lr


class ToyModel(torch.nn.Module):
    """Real autograd with a scalar weight and recorded FSDP sync decisions."""
    def __init__(self):
        super().__init__()
        self.weight = torch.nn.Parameter(torch.tensor(1.0))
        self.events = []

    def set_requires_gradient_sync(self, enabled):
        self.events.append(('sync', enabled))

    def forward(self, ids, labels, mask, *, decision=None, **kwargs):
        if decision is not None:
            self.events.append(('decision', None))
            return 2 * self.weight.square(), {
                'decision_acc': 1.0, 'decision_questions': 1, 'decision_tokens': 4,
            }
        self.events.append(('text', kwargs))
        loss = self.weight.square()
        return loss, {'diff_loss': loss.detach(), 'ar_loss': loss.detach(), 'ntok': 2}


@pytest.mark.parametrize('batches', [[], [None, None]], ids=['empty', 'all-dropped'])
def test_training_rejects_pass_without_usable_batches(monkeypatch, batches):
    monkeypatch.setenv('RANK', '3')
    args = build_parser().parse_args([])

    # Fail promptly instead of hanging if training retries the empty pass.
    loader = Mock()
    loader.__iter__ = Mock(side_effect=[iter(batches), AssertionError('retried empty pass')])
    with pytest.raises(RuntimeError, match=r'rank 3.*no usable batches.*--max_response_length'):
        trainer.run_training(args, 'cpu', ToyModel(), TrainingLoaders(loader, None), None)


def test_training_accumulates_one_usable_batch_per_pass(monkeypatch):
    args = build_parser().parse_args([])
    args.grad_accum = 2
    args.max_steps = 1
    model = ToyModel()
    optim = torch.optim.SGD(model.parameters(), lr=args.lr)
    batch = {k: torch.ones(1, 2, dtype=torch.long) for k in ('input_ids', 'labels', 'attention_mask')}
    save = Mock()
    monkeypatch.setattr(trainer, 'save_checkpoint', save)

    trainer.run_training(args, 'cpu', model, TrainingLoaders([None, batch, None], None), optim)

    assert [enabled for event, enabled in model.events if event == 'sync'] == [False, True]
    save.assert_called_once_with(model, optim, 1, args, (1, 2))


@pytest.mark.parametrize('mode', ['text', 'mixed', 'decision'])
@pytest.mark.parametrize('resume', [False, True])
def test_training_updates_sync_resume_and_checkpoint_boundaries(monkeypatch, mode, resume):
    args = build_parser().parse_args([])
    args.decision_only = mode == 'decision'
    args.decision_micro_per_step = 2
    args.decision_loss_weight = 0.5
    args.grad_accum = 2
    args.grad_clip = 100
    args.lr = 0.1
    args.lr_min_ratio = 1
    args.warmup = 0
    args.max_steps = 3
    args.log_every = 1
    args.save_every = 2
    args.resume = 'checkpoint' if resume else None
    args.start_step = 0
    args.wandb = False
    model = ToyModel()
    optim = torch.optim.SGD(model.parameters(), lr=args.lr)
    batch = {k: torch.ones(1, 2, dtype=torch.long) for k in (
        'input_ids', 'labels', 'attention_mask', 'seg_id', 'resp_pos',
        'resp_block', 'turn_id', 'pixel_values', 'image_grid_thw', 'mrope_pos',
    )}
    # Three usable micro-batches per epoch: accumulation must survive the epoch boundary.
    text = [None, batch, batch, batch] if mode != 'decision' else None
    decision = itertools.repeat({'questions': [{'variant': 0}]}) if mode != 'text' else None
    saved, logs = [], []

    def save(model, optimizer, step, args, cursor=None):
        assert model.weight.grad is None  # saves happen after step + zero_grad
        saved.append(step)

    load = Mock(return_value=1)
    monkeypatch.setattr(trainer, 'load_train_state', load)
    monkeypatch.setattr(trainer, 'save_checkpoint', save)
    monkeypatch.setattr(trainer, 'log', logs.append)
    monkeypatch.setattr(trainer.dist, 'all_reduce', lambda *a, **k: None)
    monkeypatch.setattr(torch.cuda, 'max_memory_allocated', lambda: 0)
    trainer.run_training(args, 'cpu', model, TrainingLoaders(text, decision), optim)

    steps = 2 if resume else 3
    # text: grad=2*w; mixed: grad=2*w + 0.5*4*w; Decision-only: grad=0.5*4*w.
    factor = 0.6 if mode == 'mixed' else 0.8
    assert model.weight.item() == pytest.approx(factor ** steps, abs=1e-6)
    assert saved == [2, 3]
    assert len(logs) == steps
    assert [e[1] for e in model.events if e[0] == 'sync'] == {
        'text': [False, True] * steps,
        'mixed': [False, False, False, True] * steps,
        'decision': [False, True] * steps,
    }[mode]
    assert sum(e[0] == 'text' for e in model.events) == (0 if mode == 'decision' else 2 * steps)
    assert sum(e[0] == 'decision' for e in model.events) == (0 if mode == 'text' else 2 * steps)
    for kind, kwargs in model.events:
        if kind == 'text':
            assert set(kwargs) == {'seg_id', 'resp_pos', 'resp_block', 'turn_id',
                                   'pixel_values', 'image_grid_thw', 'mrope_pos'}
    assert load.call_count == int(resume)


def test_optimizer_preserves_parameter_group_scales():
    args = build_parser().parse_args([])
    base = torch.nn.Parameter(torch.ones(1))
    head = torch.nn.Parameter(torch.ones(1))
    model = SimpleNamespace(is_vl=False, param_groups=Mock(return_value=[
        {'params': [base]}, {'params': [head], 'lr_scale': 5},
    ]))
    optimizer = build_optimizer(args, model)
    model.param_groups.assert_called_once_with(
        projector_lr_scale=args.projector_lr_scale, decision_head_lr_scale=args.decision_head_lr_scale,
    )
    assert optimizer.defaults['betas'] == (0.9, args.adam_beta2)
    assert optimizer.defaults['weight_decay'] == args.weight_decay
    assert optimizer.param_groups[1]['lr_scale'] == 5
    assert get_lr(0, 1, 2, 10, 0.1) == 0.5
    assert get_lr(10, 1, 2, 10, 0.1) == 0.1


def _one_step(model, optim, grad):
    args = SimpleNamespace(lr=0.1, warmup=0, max_steps=1000, lr_min_ratio=1.0, grad_clip=1.0)
    for p in model.parameters():
        p.grad = torch.full_like(p, 0.1)
    model.weight.grad[0, 0] = grad
    return apply_optimizer_step(model, optim, 0, args)


@pytest.mark.parametrize("bad", [float("nan"), float("inf")])
def test_nonfinite_gradient_skips_the_step(bad):
    model = torch.nn.Linear(3, 2)
    optim = torch.optim.AdamW(model.parameters(), lr=0.1)
    _one_step(model, optim, 0.1)
    weights = [p.detach().clone() for p in model.parameters()]
    moments = [optim.state[p]["exp_avg"].clone() for p in model.parameters()]

    _one_step(model, optim, bad)

    assert all(torch.equal(p, w) for p, w in zip(model.parameters(), weights))
    assert all(torch.equal(optim.state[p]["exp_avg"], m) for p, m in zip(model.parameters(), moments))
    assert all(p.grad is None for p in model.parameters())   # the bad gradient must not leak into the next step

    _one_step(model, optim, 0.1)
    assert not torch.equal(model.weight, weights[0])
    assert all(torch.isfinite(p).all() for p in model.parameters())


def test_repeated_nonfinite_gradients_stop_training():
    model = torch.nn.Linear(3, 2)
    optim = torch.optim.AdamW(model.parameters(), lr=0.1)
    for _ in range(MAX_NONFINITE_STEPS - 1):
        _one_step(model, optim, float("nan"))
    _one_step(model, optim, 0.1)   # a good step starts the count again
    for _ in range(MAX_NONFINITE_STEPS - 1):
        _one_step(model, optim, float("nan"))
    with pytest.raises(RuntimeError, match="in a row"):
        _one_step(model, optim, float("nan"))


def test_checkpoint_saves_weights_before_optimizer(monkeypatch):
    events = []
    monkeypatch.setattr(checkpoint, 'save_hf', lambda *a: events.append(('weights', a[-1])))
    monkeypatch.setattr(checkpoint, 'save_train_state', lambda *a: events.append(('optimizer', a[4])))
    checkpoint.save_checkpoint(None, None, 12, None)
    assert events == [('weights', 'step_12'), ('optimizer', 'step_12')]


@pytest.fixture
def partial_optimizer_checkpoint(tmp_path, monkeypatch):
    model = torch.nn.ParameterDict({
        "used": torch.nn.Parameter(torch.ones(2)),
        "unused": torch.nn.Parameter(torch.ones(2)),
    })
    optim = torch.optim.AdamW(model.parameters(), lr=0.03)
    model["used"].sum().backward()
    optim.step()
    optim.zero_grad()
    monkeypatch.setattr(checkpoint.dist, "barrier", lambda: None)
    args = SimpleNamespace(save_dir=str(tmp_path), save_optim_state=True, fp32_master=False)
    checkpoint.save_train_state(model, optim, 7, args, "step_7")
    return model, optim, tmp_path / "step_7"


def test_resume_optimizer_with_unused_parameter(partial_optimizer_checkpoint):
    model, optim, path = partial_optimizer_checkpoint
    resumed = torch.nn.ParameterDict({
        name: torch.nn.Parameter(param.detach().clone()) for name, param in model.items()
    })
    resumed_optim = torch.optim.AdamW(resumed.parameters(), lr=0.1)

    assert checkpoint.load_train_state(resumed, resumed_optim, str(path)) == 7
    assert resumed_optim.param_groups[0]["lr"] == 0.03
    assert resumed["unused"] not in resumed_optim.state
    for key in ("step", "exp_avg", "exp_avg_sq"):
        torch.testing.assert_close(resumed_optim.state[resumed["used"]][key],
                                   optim.state[model["used"]][key])
    resumed["unused"].sum().backward()
    resumed_optim.step()
    assert resumed_optim.state[resumed["unused"]]["step"].item() == 1


def test_resume_rejects_mismatched_optimizer_parameters(partial_optimizer_checkpoint):
    _, _, path = partial_optimizer_checkpoint
    model = torch.nn.ParameterDict({
        "used": torch.nn.Parameter(torch.ones(2)),
        "different": torch.nn.Parameter(torch.ones(2)),
    })
    optim = torch.optim.AdamW(model.parameters())
    with pytest.raises(ValueError, match="optimizer parameter groups"):
        checkpoint.load_train_state(model, optim, str(path))


def test_resume_rejects_mismatched_optimizer_shape(partial_optimizer_checkpoint):
    _, _, path = partial_optimizer_checkpoint
    model = torch.nn.ParameterDict({
        "used": torch.nn.Parameter(torch.ones(1)),
        "unused": torch.nn.Parameter(torch.ones(2)),
    })
    optim = torch.optim.AdamW(model.parameters())
    with pytest.raises(torch.distributed.checkpoint.CheckpointException, match="Size mismatch"):
        checkpoint.load_train_state(model, optim, str(path))


def test_resume_rejects_incomplete_existing_optimizer_state(partial_optimizer_checkpoint):
    model, optim, path = partial_optimizer_checkpoint
    del optim.state[model["used"]]["exp_avg"]
    args = SimpleNamespace(save_dir=str(path.parent), save_optim_state=True, fp32_master=False)
    checkpoint.save_train_state(model, optim, 8, args, "broken")
    resumed = torch.nn.ParameterDict({
        name: torch.nn.Parameter(param.detach().clone()) for name, param in model.items()
    })
    resumed_optim = torch.optim.AdamW(resumed.parameters())
    with pytest.raises(torch.distributed.checkpoint.CheckpointException, match="Missing key.*exp_avg"):
        checkpoint.load_train_state(resumed, resumed_optim, str(path.parent / "broken"))


def test_distributed_binds_gpu_before_initializing_process_group(monkeypatch):
    events = []
    monkeypatch.setenv('LOCAL_RANK', '2')
    monkeypatch.setattr(torch.cuda, 'set_device', lambda n: events.append(('device', n)))
    monkeypatch.setattr(distributed.dist, 'init_process_group',
                        lambda backend, device_id: events.append((backend, str(device_id))))
    monkeypatch.setattr(torch, 'manual_seed', lambda seed: events.append(('seed', seed)))
    monkeypatch.setattr(torch.cuda, 'current_device', lambda: 2)
    assert distributed.setup_distributed(SimpleNamespace(seed=42)) == 2
    assert events == [('device', 2), ('nccl', 'cuda:2'), ('seed', 42)]


def test_legacy_model_imports_share_the_implementation():
    import train.hf_block_diffusion as old_dense
    import train.hf_block_diffusion_hybrid as old_hybrid
    from train.models import block_diffusion, hybrid
    assert old_dense is block_diffusion
    assert old_hybrid is hybrid
    assert old_hybrid._cu_seqlens_from_seg is hybrid._cu_seqlens_from_seg


@pytest.mark.parametrize(
    "needed, buckets, expected",
    [
        (10, None, 16),
        (0, None, 8),
        (10, [64, 30], 32),
        (100, [32, 64], 104),
    ],
)
def test_bucketed_clean_len(needed, buckets, expected):
    assert bucketed_clean_len(needed, 8, buckets) == expected


def test_single_turn_keeps_empty_think_block_but_rejects_other_prefix_changes():
    from train.data.text_sft_data import build_sample

    # Like Qwen3.5, tokenize a double newline as one token distinct from a single newline.
    def encode(text, add_special_tokens=False):
        return list(map(ord, text.replace("\n\n", "\u2029")))

    header = "2+2?<|im_start|>assistant\n"
    response = "<think>\n\n</think>\n\n4<|im_end|>\n"
    tok = SimpleNamespace(encode=encode, get_vocab=lambda: {})
    ex = {"messages": [{"role": "user", "content": "2+2?"}, {"role": "assistant", "content": "4"}]}

    def sample(prompt, answer=response):
        tok.apply_chat_template = lambda msgs, add_generation_prompt, **kw: encode(
            prompt if add_generation_prompt else header + answer
        )
        return build_sample(tok, ex)

    prompt = header + "<think>\n"
    s = sample(prompt)
    assert s is not None
    assert s["labels"].tolist() == [-100] * len(encode(header)) + encode(response)
    assert sample("different " + prompt) is None
    assert sample(header + "different") is None
    assert sample(prompt, "<think>\n\nNot empty</think>\n\n4") is None


@pytest.mark.parametrize('pack,multiturn,collator', [
    (False, False, 'TextSftCollator'),
    (False, True, 'MultiTurnTextSftCollator'),
    (True, False, 'StreamPackedCollator'),
    (True, True, 'StreamPackedMultiTurnCollator'),
])
def test_data_loader_preserves_text_paths(monkeypatch, pack, multiturn, collator):
    from train.data import loaders
    args = build_parser().parse_args([])
    args.dataset = 'local-data'
    args.pack, args.multiturn = pack, multiturn
    args.linear_block_mode = 'bidirectional'
    monkeypatch.setattr(loaders, 'download_jsonl_paths', Mock(return_value=['data.jsonl']))
    barrier = Mock()
    monkeypatch.setattr(loaders.dist, 'barrier', barrier)
    monkeypatch.setattr(loaders, 'is_master', lambda: True)
    monkeypatch.setattr(loaders, 'rank', lambda: 0)
    monkeypatch.setattr(loaders, 'world_size', lambda: 1)
    for name in ['JsonlAgenticDataset', 'PackedRowDataset', 'PackedMultiTurnRowDataset',
                 'TextSftCollator', 'MultiTurnTextSftCollator',
                 'StreamPackedCollator', 'StreamPackedMultiTurnCollator', 'DataLoader']:
        monkeypatch.setattr(loaders, name, Mock())
    model = SimpleNamespace(tokenizer=object())
    result = loaders.build_data_loaders(args, model)
    assert result.decision is None
    assert result.text is loaders.DataLoader.return_value
    assert loaders.DataLoader.call_args.kwargs['collate_fn'] is getattr(loaders, collator).return_value
    assert loaders.DataLoader.call_args.kwargs['batch_size'] == args.micro_batch_size
    assert loaders.DataLoader.call_args.kwargs['drop_last'] is True
    assert loaders.PackedRowDataset.call_count == int(pack and not multiturn)
    assert loaders.PackedMultiTurnRowDataset.call_count == int(pack and multiturn)
    barrier.assert_called_once()


def test_sharding_orders_children_before_root_and_warms_optional_units(monkeypatch):
    class Unit(torch.nn.Module):
        def unshard(self):
            events.append(('unshard', self))

        def reshard(self):
            events.append(('reshard', self))

    model = Unit()
    model.tm = torch.nn.Module()
    model.tm.layers = torch.nn.ModuleList([Unit(), Unit()])
    model.is_vl = True
    model.visual = torch.nn.Module()
    model.visual.blocks = torch.nn.ModuleList([Unit()])
    model.visual.merger = Unit()
    model.decision_head = Unit()
    args = SimpleNamespace(fsdp_keep_params=True, model_id='toy', fp32_master=False)
    events = []
    monkeypatch.setattr(distributed, 'fully_shard',
                        lambda unit, **kwargs: events.append(('shard', unit, kwargs)))
    monkeypatch.setattr(distributed, 'FSDPModule', Unit)
    distributed.shard_model(model, args)
    children = [*model.tm.layers, *model.visual.blocks, model.visual.merger, model.decision_head]
    sharded = [e for e in events if e[0] == 'shard']
    assert [e[1] for e in sharded] == children + [model]
    for event in sharded[:3]:
        assert event[2]['reshard_after_forward'] is False
    assert [e[:2] for e in events if e[0] != 'shard'] == [
        (operation, child) for child in children for operation in ('unshard', 'reshard')
    ]
    assert model.training


@pytest.mark.parametrize('hybrid', [False, True])
def test_build_model_selects_implementation_and_resume_source(monkeypatch, tmp_path, hybrid):
    from train.models import build
    args = build_parser().parse_args([])
    args.resume = str(tmp_path)
    args.fp32_master = True
    args.decision_data = 'records.jsonl' if hybrid else ''
    model = torch.nn.Linear(1, 1, dtype=torch.bfloat16)
    model.is_vl = True
    model.decision_head = torch.nn.Linear(1, 1) if hybrid else None
    if hybrid:
        saved_head = {key: torch.full_like(value, 0.25) for key, value in model.decision_head.state_dict().items()}
        torch.save({'head_dim': args.decision_head_dim, 'head': saved_head},
                   tmp_path / 'jev_head.pt')
    dense, hybrid_ctor = Mock(return_value=model), Mock(return_value=model)
    monkeypatch.setattr(build, 'HFBlockDiffusion', dense)
    monkeypatch.setattr(build, 'HFBlockDiffusionHybrid', hybrid_ctor)
    monkeypatch.setattr(build, 'is_hybrid_model_id', Mock(return_value=hybrid))
    image_proc = Mock(return_value=object())
    monkeypatch.setattr(build, 'load_image_processor', image_proc)
    assert build.build_model(args) is model
    constructor = hybrid_ctor if hybrid else dense
    assert constructor.call_args.kwargs['model_id'] == str(tmp_path)
    assert constructor.call_args.kwargs['response_buckets'] == (512, 1024, 2048, 4096)
    assert constructor.call_args.kwargs['dtype'] == torch.bfloat16
    if hybrid:
        assert constructor.call_args.kwargs['decision_head_dim'] == args.decision_head_dim
        assert all(torch.equal(value, saved_head[key]) for key, value in model.decision_head.state_dict().items())
    image_proc.assert_called_once_with(str(tmp_path))
    assert model.image_processor is image_proc.return_value
    assert all(p.dtype == torch.float32 for p in model.parameters())


def test_build_model_head_init_prefers_released_decision_head_name(monkeypatch, tmp_path):
    # Zoro-1 on the Hub ships decision_head.pt; training checkpoints carry jev_head.pt
    from train.models import build
    args = build_parser().parse_args([])
    args.resume, args.decision_data = str(tmp_path), 'records.jsonl'
    model = torch.nn.Linear(1, 1)
    model.is_vl, model.decision_head = False, torch.nn.Linear(1, 1)
    for name, fill in (('jev_head.pt', 0.25), ('decision_head.pt', 0.5)):
        head = {key: torch.full_like(value, fill) for key, value in model.decision_head.state_dict().items()}
        torch.save({'head_dim': args.decision_head_dim, 'head': head}, tmp_path / name)
    monkeypatch.setattr(build, 'HFBlockDiffusionHybrid', Mock(return_value=model))
    monkeypatch.setattr(build, 'is_hybrid_model_id', Mock(return_value=True))
    monkeypatch.setattr(build, 'load_image_processor', Mock(return_value=None))
    build.build_model(args)
    assert all(torch.all(value == 0.5) for value in model.decision_head.state_dict().values())


@pytest.mark.parametrize('suffix,value,expected', [
    ('data', 'records.jsonl', 'records.jsonl'), ('only', None, True),
    ('loss_weight', '0.5', 0.5), ('micro_per_step', '2', 2),
    ('max_tokens', '1024', 1024), ('max_variant_tokens', '2048', 2048),
    ('max_state', '384', 384), ('p_none_pair', '0.1', 0.1),
    ('head_dim', '32', 32), ('head_lr_scale', '5', 5.0),
])
def test_decision_cli_accepts_new_flags_and_rejects_legacy(suffix, value, expected):
    parser = build_parser()
    extra = [] if value is None else [value]
    args = parser.parse_args([f'--decision_{suffix}', *extra])
    assert getattr(args, f'decision_{suffix}') == expected
    assert not hasattr(args, f'jev_{suffix}')
    with pytest.raises(SystemExit) as error:
        parser.parse_args([f'--jev_{suffix}', *extra])
    assert error.value.code == 2


def test_actual_legacy_imports_remain_until_020():
    import importlib
    from train.data import decision as data
    from train.models import decision as model
    with pytest.warns(DeprecationWarning, match='0.2.0'):
        legacy = importlib.import_module('train.jev')
    assert legacy.JevRowDataset is data.DecisionRowDataset
    assert legacy.pack_jev is data.pack_decision
    assert legacy.load_jev_records is data.load_decision_records
    assert legacy.jev_loss is model.decision_loss
    assert legacy.PointerHead is model.PointerHead
    assert importlib.import_module('train.hf_block_diffusion') is importlib.import_module('train.models.block_diffusion')
    assert importlib.import_module('train.hf_block_diffusion_hybrid') is importlib.import_module('train.models.hybrid')


def _decision_test_model():
    from train.models.decision import PointerHead
    from train.models.hybrid import HFBlockDiffusionHybrid

    model = object.__new__(HFBlockDiffusionHybrid)
    torch.nn.Module.__init__(model)
    # Registered under its existing name: no renamed/duplicated state-dict keys.
    model.jev_head = PointerHead(4, 2)
    decoder = SimpleNamespace(embed_tokens=torch.nn.Embedding(10, 4),
                              norm=torch.nn.Identity(), rotary_emb=lambda *a, **kw: None)
    model.model = SimpleNamespace(get_decoder=lambda: decoder)
    model.compute_dtype, model.is_vl, model.grad_checkpoint = torch.float32, False, False
    model._ar_doc_mask = lambda *a, **kw: (None, 'eager')
    model._set_attn_impl = lambda *a: None
    model._run_decoder_stack_ar = lambda hidden, *a, **kw: hidden
    return model


def _baseline():
    def unpack(value):
        if isinstance(value, dict):
            if set(value) == {'tensor', 'dtype'}:
                return torch.tensor(value['tensor'], dtype=getattr(torch, value['dtype'].split('.')[-1]))
            return {key: unpack(item) for key, item in value.items()}
        if isinstance(value, list):
            return [unpack(item) for item in value]
        return value
    return unpack(json.loads((Path(__file__).parent / 'fixtures/decision_138239d.json').read_text()))


def _model_from_baseline(data):
    model = _decision_test_model()
    model.load_state_dict(data['head'], strict=True)
    with torch.no_grad():
        model.tm.embed_tokens.weight.copy_(data['embedding'])
    return model


def test_decision_loss_and_gradients_match_pre_refactor_138239d():
    data = _baseline()
    model = _model_from_baseline(data)
    loss, logs = model(None, None, None, decision=data['batch'])
    # Independently generated with the original forward_jev / jev_loss at 138239d.
    assert loss.item() == pytest.approx(0.7800275087356567, abs=1e-7)
    loss.backward()
    for name, parameter in model.named_parameters():
        torch.testing.assert_close(parameter.grad, data['gradients'][name], rtol=1e-6, atol=1e-7)
    assert set(logs) == {'decision_loss', 'decision_acc', 'decision_questions', 'decision_tokens'}


def test_checkpoint_layout_and_adamw_resume_match_pre_refactor_138239d():
    data = _baseline()
    model = _model_from_baseline(data)
    assert model.decision_head is model.jev_head
    assert list(model.state_dict()) == ['jev_head.q.weight', 'jev_head.q.bias', 'jev_head.k.weight', 'jev_head.k.bias']
    groups = model.param_groups(decision_head_lr_scale=5)
    names = {id(parameter): name for name, parameter in model.named_parameters()}
    # Literal historical ordering also catches q/k swaps, despite their identical shapes.
    assert [(g['lr_scale'], [names[id(p)] for p in g['params']]) for g in groups] == [
        (1.0, []),
        (5, ['jev_head.q.weight', 'jev_head.q.bias', 'jev_head.k.weight', 'jev_head.k.bias']),
    ]
    assert [(g['lr_scale'], [tuple(p.shape) for p in g['params']]) for g in groups] == [
        (1.0, []), (5, [(2, 4), (2,), (2, 4), (2,)])]
    optimizer = torch.optim.AdamW(groups, lr=0.001)
    # Isolate optimizer compatibility from backend rounding in backward. The loss
    # test above checks computed gradients; AdamW can amplify tiny differences in
    # near-zero gradients (notably k.bias) into different first-step updates.
    for name, parameter in model.named_parameters():
        parameter.grad = data['gradients'][name].clone()
    optimizer.step()
    for name, parameter in model.state_dict().items():
        torch.testing.assert_close(parameter, data['updated_head'][name])
    historical_state = data['optimizer']
    historical_state['state'] = {int(key): value for key, value in historical_state['state'].items()}
    optimizer.load_state_dict(historical_state)
    head_names = data['groups'][1]['parameters']
    parameters = dict(model.named_parameters())
    for index, name in enumerate(head_names):
        for key, value in historical_state['state'][index].items():
            torch.testing.assert_close(optimizer.state[parameters[name]][key], value)


def test_removed_model_aliases_are_not_accepted():
    model = _decision_test_model()
    with pytest.raises(TypeError, match='jev'):
        model(None, None, None, jev={})
    with pytest.raises(TypeError, match='jev_head_lr_scale'):
        model.param_groups(jev_head_lr_scale=5)


def test_set_config_dtype_updates_nested_model_configs(tmp_path):
    path = tmp_path / "config.json"
    path.write_text(json.dumps({
        "dtype": "float32", "text_config": {"dtype": "float32"},
        "vision_config": {"torch_dtype": "float32", "hidden_size": 32},
    }))
    checkpoint._set_config_dtype(path, torch.bfloat16)
    assert json.loads(path.read_text()) == {
        "dtype": "bfloat16", "text_config": {"dtype": "bfloat16"},
        "vision_config": {"torch_dtype": "bfloat16", "hidden_size": 32},
    }


def test_build_model_rejects_mismatched_decision_head_dim(monkeypatch, tmp_path):
    from train.models import build
    args = build_parser().parse_args([])
    args.resume, args.decision_data = str(tmp_path), "records.jsonl"
    model = torch.nn.Linear(1, 1)
    model.is_vl, model.decision_head = False, torch.nn.Linear(1, 1)
    torch.save({"head_dim": args.decision_head_dim + 1, "head": model.decision_head.state_dict()},
               tmp_path / "decision_head.pt")
    monkeypatch.setattr(build, "HFBlockDiffusionHybrid", Mock(return_value=model))
    monkeypatch.setattr(build, "is_hybrid_model_id", Mock(return_value=True))
    with pytest.raises(ValueError, match="head_dim"):
        build.build_model(args)


def _collate_records(records):
    ids = torch.tensor([record["messages"] for record in records])
    if 0 in ids:
        return None
    return dict(input_ids=ids, labels=ids, attention_mask=torch.ones_like(ids))


@pytest.mark.parametrize("workers", [0, 2])
def test_resume_text_stream(tmp_path, monkeypatch, workers):
    from train.data.text_sft_data import JsonlAgenticDataset

    path = tmp_path / "data.jsonl"
    path.write_text("".join(json.dumps({"messages": [i]}) + "\n" for i in range(12)))
    monkeypatch.setattr(checkpoint.dist, "barrier", lambda: None)
    monkeypatch.setattr(checkpoint, "save_hf", lambda *args: None)

    def train(steps, resume=None):
        args = build_parser().parse_args([])
        args.save_dir = str(tmp_path)
        args.save_optim_state = True
        args.resume = resume
        args.max_steps = steps
        args.grad_accum = 2
        args.save_every = args.log_every = 100
        dataset = JsonlAgenticDataset([path], shuffle_buffer=4)
        loader = torch.utils.data.DataLoader(dataset, batch_size=2, num_workers=workers,
                                             collate_fn=_collate_records, drop_last=True)
        model = ToyModel()
        optim = torch.optim.AdamW(model.parameters(), lr=args.lr)
        seen = []
        model.register_forward_pre_hook(lambda m, inputs: seen.append(
            (inputs[0].tolist(), torch.rand(1).item())))
        trainer.run_training(args, "cpu", model, TrainingLoaders(loader, None), optim)
        return seen

    torch.manual_seed(42)
    uninterrupted = train(6)
    torch.manual_seed(42)
    first = train(3)
    torch.manual_seed(123)
    resumed = train(6, str(tmp_path / "step_3"))
    assert first + resumed == uninterrupted


def test_resume_fp32_master(partial_optimizer_checkpoint):
    model, optim, path = partial_optimizer_checkpoint
    args = SimpleNamespace(save_dir=str(path.parent), save_optim_state=True, fp32_master=True)
    expected = model["used"].detach().clone()
    checkpoint.save_train_state(model, optim, 8, args, "master")
    with torch.no_grad():
        model["used"].copy_(expected.bfloat16())
    assert not torch.equal(model["used"], expected)
    checkpoint.load_train_state(model, torch.optim.AdamW(model.parameters()), str(path.parent / "master"), fp32_master=True)
    assert torch.equal(model["used"], expected)


def test_resume_legacy_checkpoint(partial_optimizer_checkpoint, capsys):
    model, optim, path = partial_optimizer_checkpoint
    (path / "rank_state.pt").unlink()
    state = {}
    fresh = torch.optim.AdamW(model.parameters())
    assert checkpoint.load_train_state(model, fresh, str(path), resume_state=state) == 7
    assert not state
    assert "restarting text stream and RNG" in capsys.readouterr().out
