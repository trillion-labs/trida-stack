# Frequently asked questions

## What is Trida?

Trida turns a pretrained autoregressive language model into a block-diffusion model and serves it with parallel
decoding. This repository has the training code, the serving code and the benchmarks. More: [README](README.md).

## How is block diffusion different from autoregressive decoding?

An autoregressive model writes one token at a time, each based on the tokens before it. A block-diffusion model works on
a block of tokens together. The blocks still come in order, so later blocks see the earlier ones. More:
[How the conversion works](README.md#how-the-conversion-works).

## Does faster decoding change the answers?

Not in the default mode, `self-spec`. The diffusion side drafts several tokens and the model's own autoregressive side
checks them in the same step, so at the same sampling settings the output follows the autoregressive model. More:
[Inference](README.md#inference-serving--nano-inference-one-stack-per-model).

## Do I need to train a model from scratch?

No. Training starts from a pretrained autoregressive checkpoint, such as Qwen3 or Qwen3.5, and adapts it. If you only
want to run a model, [Zoro-1](https://huggingface.co/trillionlabs/Zoro-1) is ready to download, with no login. More:
[Launching a training run](train/README.md#launching) and [Zoro-1 quickstart](inference/zoro-1/README.md#quickstart).

## What hardware do I need?

- **To run Zoro-1 on a Mac:** an Apple Silicon Mac. The q8 version fits in 16–18 GB of memory. More:
  [MLX backend](inference/zoro-1/mlx/README.md#quickstart).
- **To run it on a server, or to train:** an NVIDIA GPU. How much memory you need depends on the checkpoint, the sequence
  length and the batch size. More: [Backends](README.md#backends).
- **To contribute:** a laptop is enough for docs, tests and tools. More:
  [Development environment](CONTRIBUTING.md#development-environment).

## Can I use it commercially?

The code in this repository is Apache-2.0. Training Qwen3.5 models and running `self-spec` on a GPU also need third-party
kernels, which you download separately and which are for noncommercial use only. More:
[Third-party kernels](README.md#third-party-kernels--one-time-fetch-required) and [COMPLIANCE.md](COMPLIANCE.md).

## Where should I start in this repository?

| you want to | start with |
|---|---|
| run Zoro-1 | [`inference/zoro-1/`](inference/zoro-1/README.md) |
| train a model | [`train/`](train/README.md) |
| run benchmarks | [`benchmark/`](benchmark/README.md) |
| see what others built | [`demo/zoro-1/`](demo/zoro-1/README.md) |
| contribute | [CONTRIBUTING.md](CONTRIBUTING.md) |

## How do I report a problem or ask a question?

See [SUPPORT.md](SUPPORT.md).
