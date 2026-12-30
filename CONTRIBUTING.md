# Contributing to trida-stack

Thanks for your interest in `trida-stack` — the training and serving stack for
Trillion Labs' **Trida** two-stream block-diffusion language models. This guide
covers setting up a dev environment, our lint/format/test conventions, and how to
open a pull request.

By contributing you agree that your contributions are licensed under the project's
[Apache License 2.0](LICENSE).

---

## Before you start: the noncommercial kernel caveat

The two-stream Gated-DeltaNet + block-diffusion Triton kernels are **not part of
this repository**. They are **PolyForm Noncommercial 1.0.0** upstream code that is
*fetched and patched via recipe* at setup time (see
[`COMPLIANCE.md`](COMPLIANCE.md) §1b and [`NOTICE`](NOTICE)):

- `train/block_gated_delta_rule/fetch_kernels.sh` + `trillion_mods.patch`
- `inference/zoro-1/sglang/two_stream_diffusion.patch` + `self_spec_eval_fixes.patch` + `unclosed_reasoning.patch` (`build_backend.sh`)
- `inference/zoro-1/vllm/vllm_native_diffusion/KERNELS.md`

**The two-stream training and diffusion-serving paths are noncommercial-only.**
Please do not paste or vendor those kernels, or a patched copy of them, into this
Apache-2.0 repository in a PR. Changes to them go in as patch files, like
`trillion_mods.patch`. The rest of the repo (HF/AR model code, data/eval/serving glue,
benchmark wrappers) is Apache-2.0 and contributions there are unrestricted.

---

## Claiming a good first issue

Comment `/take` on an open [good first issue](https://github.com/trillion-labs/trida-stack/contribute)
and it is assigned to you. It is one person per issue and one good first issue per person,
so that everyone gets a turn. An issue that your merged pull request closed counts too, even if you
did not `/take` it. If you can no longer work on it, say so on the issue.

To keep contributing after that, `/take` any open
[help wanted issue](https://github.com/trillion-labs/trida-stack/issues?q=is%3Aopen+label%3A%22help+wanted%22+no%3Aassignee).
You can do as many of these as you like, one at a time.

## Maintainers only: the push guard

**Working from a fork or a clone of the public repository? Skip this section.** The guard
would block pushes to your fork.

In a clone of the **internal** repository, a stale `origin` left over from the repository
rename would publish internal work. Turn the guard on once per internal clone:

```bash
git remote -v   # should say trida-stack-internal
git config core.hooksPath .githooks
```

`.githooks/pre-push` then refuses any push to a remote that is not
`trida-stack-internal`. If a push really is intended, it takes an explicit override:
`TRIDA_ALLOW_PUBLIC_PUSH=1 git push ...`.

## Development environment

Requires **Python 3.11+** (filelock 4.3, which the advisory floors need, has no 3.10 release).

**Quick setup, no GPU.** Enough for the good first issues, docs, tests and tools. Fork the repository
on GitHub first, then:

```bash
# 1. Clone your fork
git clone https://github.com/<your-username>/trida-stack.git
cd trida-stack
git remote add upstream https://github.com/trillion-labs/trida-stack.git

# 2. Virtual environment
#    No python3.11? Use python3.12, python3.13 or python3.14 instead.
#    Not 3.15 or later: the pinned torch has no build for it.
python3.11 -m venv .venv
source .venv/bin/activate

# 3. The same CPU packages CI installs, plus the lint tools
pip install "$(grep -oE '^torch==[0-9.]+' requirements.txt)" --index-url https://download.pytorch.org/whl/cpu
pip install "$(grep -oE '^transformers==[0-9.]+' requirements.txt)" pillow fastapi httpx pyyaml pytest pytest-cov==7.1.0 coverage==7.18.0 ruff==0.9.10 pre-commit
pip install -e . --no-deps

# 4. Check it works
pytest -q
```

Around 90 tests skip on a laptop: they need a GPU, SGLang or, on macOS, a newer bash. That is expected;
CI runs the bash ones on Linux.

**Full setup, for a CUDA machine.** Training and serving need the pinned GPU packages. Use this instead
of step 3:

```bash
pip install -e ".[dev]"    # requirements.txt + pytest, ruff, pre-commit
pip install -r inference/zoro-1/requirements.txt   # optional: inference/eval client deps
```

### Fetching the two-stream kernels (only if you touch those paths)

The two-stream training / diffusion-serving paths need the PolyForm-NC kernels
fetched into place first — **for noncommercial use only**:

```bash
bash train/block_gated_delta_rule/fetch_kernels.sh
```

For the SGLang / vLLM diffusion backends, follow the recipes referenced above.
You do **not** need these to work on the Apache-2.0 parts of the codebase.

---

## Lint and format (ruff)

We use [ruff](https://docs.astral.sh/ruff/) (pinned to `0.9.10`, same as pre-commit),
configured in [`pyproject.toml`](pyproject.toml).

```bash
ruff check .          # lint (what CI runs)
ruff check . --fix    # lint + autofix
```

The rule set is intentionally narrow for now — syntax errors, invalid comparisons,
misplaced statements, and undefined names (`E9`, `F63`, `F7`, `F82`) — so CI catches
real bugs without failing on the existing style backlog. The formatter is **not**
enforced yet; please don't reformat whole files in unrelated PRs. We'll widen the
rules and turn on `ruff format --check` in follow-up PRs.

## Pre-commit hooks

We ship a [`.pre-commit-config.yaml`](.pre-commit-config.yaml) (ruff lint,
end-of-file/whitespace fixers, large-file and private-key guards). Install it once:

```bash
pre-commit install                 # run on staged files at every commit
pre-commit run --all-files         # run against the whole tree
```

## Tests

Tests run with [pytest](https://docs.pytest.org/). Most of the stack needs a GPU
and a served model, but there are **CPU-safe** tests you can (and CI does) run with
no GPU:

```bash
pytest -q          # no paths: reads `testpaths` from pyproject.toml, same as CI
```

Pass no paths. pytest ignores `testpaths` whenever paths are given on the command
line, so a test listed in `pyproject.toml` but missing from your command (or from
CI's) is registered and never run.

CI also measures line coverage across `train/`, `inference/` and `tools/`, counting
unimported source files as uncovered and excluding test files, test fixtures and fetched
noncommercial kernels. The CPU-only suite cannot exercise every GPU/backend path;
the aggregate minimum is a regression guard, not a claim of full-stack test coverage.
Run the same measurement locally (including the minimum enforced in `pyproject.toml`):

```bash
pytest -q --cov --cov-report=term --cov-report=xml:coverage.xml
for package in train inference tools; do
  printf '%s/: ' "$package"
  coverage report --include="$package/*" --fail-under=0 --format=total
done
```

CI uploads the XML report as the `cpu-coverage` artifact; it includes file and line
details for identifying gaps. Raise the minimum deliberately after adding coverage,
rather than lowering it to silence unexpected regressions.

Zoro-1's Mac code has its own environments, so the root `pytest -q` and the coverage number
leave it out. CI runs its tests as separate jobs. If you change `inference/zoro-1/mlx/`, run them too:

```bash
(cd inference/zoro-1/mlx && uv run --with torch pytest)  # Mac or Linux; a Mac also covers the Metal kernels
(cd inference/zoro-1/mlx/app && swift test)              # Mac only
```

- `inference/zoro-1/test_smoke.py` — offline wiring checks (mode registry, command
  construction, config keys); stdlib only.
- `inference/zoro-1/test_jev.py` — the Jev encoder imports without torch, and the pointer
  head on hand-worked values; needs `torch` (CPU is fine). The token-level check,
  `inference/zoro-1/test_jev_golden.py`, needs the gated Trida2.1-4B tokenizer in the local
  cache and is run by hand (see its docstring).
- `inference/zoro-1/vllm/vllm_native_diffusion/test_two_stream_cpu.py` — pins the
  two-stream GDN snapshot/restore decode algorithm in pure PyTorch on tiny
  tensors; needs `torch` (CPU is fine), no GPU or vLLM.
- `inference/zoro-1/vllm/test_serve_diffusion_launcher.py` — `serve_diffusion.sh`'s command
  line and its bind-address and API-key rules, run under `bash` against a stub `vllm`.
- `inference/gravityocr/test_gravityocr_patch.py`, `test_gravityocr_launcher.py` and
  `test_gravityocr_request.py` — the committed SGLang patch and its pinned base, `sglang/setup.sh`
  and the server lock (read; `setup.sh`'s patch-and-verify steps run against a small synthetic
  repository), `serve.sh`'s command line and guards (run under `bash` against a stub server
  binary and a local checkpoint directory), and the OCR request client.
  `test_gravityocr_selfspec_cpu.py`, `test_gravityocr_vit_graph.py`, `test_gravityocr_gating.py`
  and `test_gravityocr_dist_init.py` cover the patch's host-side logic (self-spec commit,
  sampling, penalty and grammar rules; ViT graph settings; what the patch leaves untouched; the
  loopback-only rendezvous store). They need
  only what CI installs: no GPU, no SGLang, no network. Their parts that need the patched
  SGLang, and `test_gravityocr_auth.py`, skip in CI; `inference/gravityocr/README.md` says how
  to run them in the server environment.
- `tools/test_chat.py` — the chat CLI's offline paths.
- `train/test_stream_pack.py` — buffered first-fit packing for `--pack --multiturn`,
  on synthetic docs; needs `torch` and `transformers` (its import chain reaches
  `train.models.block_diffusion`), but downloads no model.

If you add tests, keep the CPU-safe ones runnable without a GPU or network, add them
to `testpaths` in `pyproject.toml`, and check that whatever they import at module
level is installed by the `Install CPU deps` step in `.github/workflows/ci.yml` —
`pip install -e . --no-deps` skips `requirements.txt`, which targets a GPU cluster.

---

## Opening a pull request

1. Fork and branch from `main` (e.g. `feat/…`, `fix/…`, `docs/…`).
2. Make focused commits; keep unrelated changes out of the PR.
3. Run `ruff check .`, `pre-commit run` (on your staged files), and the CPU-safe
   tests locally.
4. Update docs (`README.md`, `inference/zoro-1/README.md`,
   `inference/gravityocr/README.md`, `train/README.md`) when you
   change behavior, flags, or the model contract. `README.md` is the source of truth;
   mirror changes in `README.ko.md` when you can, or note in the PR that it needs a follow-up.
5. If you touch dependencies or third-party code, update
   [`COMPLIANCE.md`](COMPLIANCE.md) and [`NOTICE`](NOTICE) accordingly — and never
   introduce a copyleft or bundle a noncommercial dependency.
6. Push and open a PR against `trillion-labs/trida-stack`; fill in the PR template.
7. On your first PR the checks wait until a maintainer approves the run. You don't need to do anything.

Found a security issue? **Do not open a public issue** — see
[`SECURITY.md`](SECURITY.md).

Thanks for contributing!
