# Troubleshooting

Errors people can run into in this repository, and what to do about each one. Search this page for part of your message.

## Install

**`No matching distribution found for filelock>=4.3.0`**

Your Python is older than 3.11. Make a new virtual environment with Python 3.11 or later:
[Development environment](../CONTRIBUTING.md#development-environment).

## Training

**`ImportError: cannot import name ... from 'train.block_gated_delta_rule'`**

Qwen3.5 training needs third-party kernels that are not in this repository. Download them once, from the repository root:

```bash
bash train/block_gated_delta_rule/fetch_kernels.sh
```

They are for noncommercial use only: [Third-party kernels](../README.md#third-party-kernels--one-time-fetch-required).

**`` Qwen3.5 linear-attention layers need `fla` (flash-linear-attention) + `causal_conv1d` ``**

Run `pip install flash-linear-attention` in the environment you train with. `requirements.txt` does not include it. The
message also names `causal_conv1d`, but that package is optional.

**`--dataset is required (unless --decision_only)`**

Add `--dataset` with a Hugging Face dataset or a folder of JSONL files: [Launching](../train/README.md#launching).

**`conversation has images; only --pack --multiturn supports them`**

Add both flags: [Images](../train/README.md#images-vision-language-checkpoints).

**`rank N received no usable batches in a full pass over the training data`**

One GPU process had nothing to train on. Use more records or fewer processes, and check that a filter such as
`--max_response_length` does not remove every sample.

**`gradient norm was not finite for 10 steps in a row; stopping`**

Training became unstable. Resume from the last checkpoint with a lower `--lr`.

## Serving on a GPU

**`No module named sglang`**

`serve.py` starts SGLang with the current Python unless you name another one. For `self-spec` and `causal`, build the
patched backend and set `SGLANG_PYTHON` to its Python: [SGLang recipe](../inference/zoro-1/sglang/README.md#recipe). For
`--mode decide`, install stock SGLang and set `DECIDE_PYTHON`: [Decisions](../inference/zoro-1/README.md#decisions).

**`<checkpoint> has no decision head (decision_head.pt, jev_head.pt)`**

`--mode decide` needs a checkpoint trained for decisions, such as `trillionlabs/Zoro-1`. Use `--mode self-spec` for a
chat-only checkpoint.

**`--host ... is not a loopback address: set API_KEY, or keep --host 127.0.0.1`**

`serve.py` needs a key before it listens to other machines: [Network access](../inference/zoro-1/README.md#network-access).

**`SERVE_HOST=... is not a loopback address: set API_KEY, or keep SERVE_HOST=127.0.0.1`**

The vLLM script needs a key before it listens to other machines:
[Network access](../inference/zoro-1/vllm/README.md#network-access).

**Replies turn into `!!!!` or come back empty**

A known issue with CUDA graphs in `self-spec` on SGLang. `CUDA_GRAPH=0` avoids it in the benchmark suite, but one
benchmark scored lower that way: [details](../benchmark/agentic/README.md).

## Serving on a Mac (MLX)

**`requests from web pages are refused; start the server with --allow-origin to allow a site`**

Start the server with your page's address, for example `--allow-origin http://localhost:3000`.

**`this server only answers requests to localhost; start it with --allow-host to allow another name`**

Add the name your client uses, for example `--allow-host host.docker.internal` for a container.

**`an image must be a data: or http(s) URL (local paths need --allow-local-images)`**

Send the image as a data URL. Use `--allow-local-images` only if you trust every client, because it lets them open files
on your Mac.

**`This model's maximum context length is ... tokens`**

Shorten the chat, or start the server with a larger `--context-length`.

## Still stuck?

Ask in [Discussions Q&A](https://github.com/trillion-labs/trida-stack/discussions/categories/q-a). For a bug,
[open an issue](https://github.com/trillion-labs/trida-stack/issues/new/choose) with the command, the full error message
and your versions. Remove tokens and private data first.
