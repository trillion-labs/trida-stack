# FLARE training-step kernel work (work in progress)

Changes to the two-stream (FLARE) training step that keep the model arithmetic and remove repeated work.
Every change is off by default and is switched on with an environment variable, so the trainer behaves as
before unless a flag is set.

## Flags

| Variable | Effect |
|---|---|
| `TRIDA_CONV_SHARED=1` | ShortConv of `[x0 ; xt_1 ; … ; xt_V]`: the clean stream is convolved once and all noisy views go through one batched kernel call (`conv_shared.py`). Used only for packed rows with block-aligned length; otherwise the original path runs. |
| `TRIDA_CONV_NOCOPY=1` | With `TRIDA_CONV_SHARED`: return the transposed view instead of a contiguous copy that the caller transposes straight back. |
| `TRIDA_SHARED_NOISY_INIT=1` | The block-start states of the noisy stream are built once and shared by all views. |
| `TRIDA_GC_MODE=sub` | Checkpoint only the norms and the MLP of each layer instead of the whole layer. Needs far more memory; kept for experiments. |
| `TRIDA_NO_GC_LAYERS=N` | The first `N` layers are not checkpointed. |

These combine with the existing `--compile_layers` option.

## Diagnostics

| Variable | Effect |
|---|---|
| `TRIDA_MEM_PROBE=0,1,2` | Runs the listed layers once without checkpointing and prints the memory each submodule keeps. |
| `TRIDA_TIME_PROBE=1` | Prints synchronised forward time per layer part at exit. Slows the run; not for speed measurements. |
| `TRIDA_PROF_DIR=<dir>` | Wraps optimizer steps in `torch.profiler` and writes summaries to `<dir>`. `TRIDA_PROF_START` (first step, default 6), `TRIDA_PROF_STEPS` (default 2), `TRIDA_PROF_SHAPES=1` (group by input shape), `TRIDA_PROF_STACK=1`. |

## Checks

Run on a GPU from the repository root, after `train/block_gated_delta_rule/fetch_kernels.sh`:

```bash
python train/kernels_ext/tests/test_conv_shared.py        # shared conv against the original pair path
python train/kernels_ext/tests/test_shared_init.py        # shared noisy initial states against the original
python train/kernels_ext/tests/test_noisy_closed_form.py  # closed form of the noisy pass against the kernel
```

Each prints the largest difference of outputs and gradients between the new path and the original.

## Not wired in

`noisy_closed_form.py` holds a closed form of the bidirectional noisy pass (one product with the block-start
state instead of sequential state updates), as plain PyTorch with autograd and with a hand-written backward.
It agrees with the Triton kernel but is not faster in this form, so the trainer does not call it. A fused
Triton version is the open follow-up.
