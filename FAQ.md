# Frequently asked questions

## What is Trida?

Trida turns a pretrained autoregressive language model into a
block-diffusion model and serves it with parallel decoding. This
repository covers the full path: training, inference, benchmarks and
metrics.

## How is block diffusion different from autoregressive decoding?

An autoregressive model generates one token at a time, each conditioned on
the tokens before it. A block-diffusion model generates a block of tokens
in parallel and refines it over several denoising steps. The goal is lower
latency at comparable quality, especially for longer outputs.

## Do I need to train a model from scratch?

No. The approach starts from a pretrained autoregressive checkpoint and
adapts it, rather than training a diffusion language model from random
initialisation. See the training documentation for the conversion and
fine tuning stages.

## What hardware do I need?

Training and serving large models need suitable GPU hardware, and the
requirements depend on the checkpoint size and sequence length you choose.
Start with the documented example configuration, confirm it runs end to
end, then scale up. If you run out of memory, reduce the batch size or
sequence length first.

## Where should I start in this repository?

Read the README for the pipeline overview, then look at the folder for the
stage you need: `train/` for training, `inference/` for serving,
`benchmark/` for evaluation and `metrics/` for measurement. The `docs/`
folder holds the longer guides.

## How do I report a problem?

Open an issue with the checkpoint and configuration you used, your GPU and
software versions, the exact command, and the full error output. For
quality or speed claims, include the benchmark settings so results can be
compared fairly. Remove tokens and private data before posting.
