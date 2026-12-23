# Supply chain

What third-party code enters trida-stack, how it is checked, and what happens when a
finding has no fix. Applies the NIPA/오픈업 오픈소스 공급망 관리 가이드라인 to this
repository rather than reproducing it.

| file | what it is |
|---|---|
| [`asset-register.csv`](asset-register.csv) | 통합자산목록 — one row per component, 직접개발 / 외부유입 / 수정포함 |
| [`exceptions.md`](exceptions.md) | approved vulnerability exceptions; CI enforces them |
| [`../../COMPLIANCE.md`](../../COMPLIANCE.md) | the licence narrative and redistribution obligations |
| [`../oss/`](../oss/) | 프로젝트 평가 — licence policy, selection scorecard, and the intake record behind each adopted component |

The register and the SBOM are not duplicates. A generated SBOM carries components and
versions; it cannot carry why something was adopted, who owns it, or what was decided
about a finding. The register holds that, which is why both exist.

## What is unusual about this repository

The install path is not only `pip install`. Four code paths assemble third-party
sources **at build time** from a pinned upstream commit:

| path | recipe |
|---|---|
| two-stream training kernels | `train/block_gated_delta_rule/fetch_kernels.sh` |
| SGLang diffusion backend | `inference/zoro-1/sglang/` |
| vLLM block-end readout kernel | `inference/zoro-1/vllm/vllm_native_diffusion/KERNELS.md` |
| GravityOCR SGLang backend | `inference/gravityocr/sglang/setup.sh` |

The first three resolve to `yuchen-zhu-zyc/HybridDiffusion@6ca547a`, which is
PolyForm Noncommercial 1.0.0 and is therefore **never committed here**. See
[`../../COMPLIANCE.md`](../../COMPLIANCE.md) §1b.

The fourth is upstream `sgl-project/sglang` at tag v0.5.10, the commit recorded in
`inference/gravityocr/sglang/BASE_COMMIT.txt`. It is Apache-2.0, so our patch against it
and the seven new files the patch needs (copied in by `sglang/setup.sh`) are committed in
that folder, and only the upstream checkout is fetched. Its environment, `sglang==0.5.10` included, is committed as a
resolved lock that the advisory job and the release SBOM both read.

Two consequences of the first three shape the CI below. What the fourth lacks is under
[Known gaps](#known-gaps).

**Dependency scanners cannot see these components.** They are not in any manifest, so
`dependency-review` and the dependency graph are blind to them. The register records
them by hand, and `tools/check_supply_chain.py` fails CI if the pinned commit quoted
anywhere in the repository disagrees with what `fetch_kernels.sh` checks out.

**The recipes are the install path.** If upstream moves, renames, force-pushes, or
changes the subpath, nobody can build either two-stream path — and we would normally
find out from a bug report. `tools/verify_fetch.sh` runs the recipe weekly against real
upstream: the pin resolves, the subpath exists, the 18 sources match
`tools/kernel-checksums.txt`, the patch applies, the result parses.

The workflows are a supply chain of their own. A tag like `@v4` is a pointer upstream
can move, and a compromised account moves it silently -- this is how
`tj-actions/changed-files` was used to exfiltrate secrets from thousands of
repositories in March 2025. The actions that generate our SBOM and sign its
attestation are the ones a reader is trusting most, so every action is pinned to a
40-character commit SHA with the human-readable version in a trailing comment, and
`tools/check_action_pins.py` fails CI if a tag comes back.

### Updating an action pin

The SHA comes from asking GitHub what the tag pointed at, at that moment:

```bash
gh api repos/<owner>/<repo>/git/ref/tags/<tag> --jq '.object.sha'
# annotated tag -> one more hop:
gh api repos/<owner>/<repo>/git/tags/<sha> --jq '.object.sha'
```

**A pin freezes a point in time; it does not verify it.** If the tag had already been
moved before the lookup, the pin records the moved commit. So cross-check the SHA
against the release page for the version in the trailing comment before trusting a new
pin, and treat the first pin of an action as the moment you decided to trust it.

What the pin does buy is that nothing changes underneath us afterwards, and that any
later change is a visible diff in a pull request rather than a silent one.

The checksums matter beyond the pin. A pinned commit protects against upstream *moving*;
recorded hashes additionally detect the history being rewritten under the same ref.

## CI

| check | when | fails on |
|---|---|---|
| Pinned-commit drift | PR, push | the recorded pin disagreeing with `fetch_kernels.sh` |
| Action pins | PR, push | a workflow running a GitHub Action from a tag instead of a commit SHA |
| Dependency advisories | PR, push, weekly | a finding with no unexpired exception, or no report from a GravityOCR lock scan (server or Mac) |
| Release advisory gate | PR, push, weekly | the release SBOM's own scan (syft + grype over `git archive HEAD`, every lock in the release tarball including `uv.lock`; `demo/` locks: Dependency advisories) finding something with no exception |
| Fetch recipe | weekly | the recipe or its integrity check failing, or GravityOCR's SGLang patch no longer applying at its pinned commit |
| Published model card | weekly | HF licence or visibility disagreeing with `COMPLIANCE.md` §4b |
| Release SBOM | on release | invalid SBOM, or a finding with no exception |

## Licence policy for new dependencies

Not yet enforced in CI — `actions/dependency-review-action` requires **Settings →
Security → Dependency graph**, which is currently off for this repository, so the check
could not pass and was left out rather than merged red. Once it is enabled, adding the
workflow is a small follow-up.

The policy it will enforce, and which applies to review in the meantime:

| | |
|---|---|
| fail on | severity `high` or above in newly added dependencies |
| deny | `GPL-2.0`, `GPL-3.0`, `AGPL-3.0` — copyleft that would propagate into this Apache-2.0 distribution |
| deny | `SSPL-1.0` and similar source-available licences whose service restrictions do not fit how we distribute |

Note this gate would not see the PolyForm-NC kernels either: they arrive by build-time
fetch, not through the dependency graph. The pin-drift job covers that path.

## Why the scanners do not fail the build directly

Scanners run in report mode and `tools/check_advisories.py` is the gate. That split is
deliberate. The guideline puts it plainly:

> 영구적인 `continue-on-error: true`는 관리가 아니라 무시다.

A scanner that cannot fail trains people to ignore it. A scanner wired straight to
`fail-build` on a project with an unfixable pin fails every run until someone disables
it — same outcome, more steps. So every finding must be fixed or carry an entry in
[`exceptions.md`](exceptions.md) with a reason, a mitigation, an approver and an expiry,
and CI fails when an entry expires.

That last part is the point. It turns an accepted risk from a note that outlives its
own reasoning into a decision that comes back around.

## Supported versions, and why it is a number

[`SECURITY.md`](../../SECURITY.md) supports **the latest release only**. That is the
denominator of the guideline's SBOM-coverage metric -- *releases with a valid SBOM /
supported releases* -- so the older tags that predate this machinery are out of scope
by policy rather than counted as gaps.

Published assets are never overwritten: `release-sbom.yml` fails if the tag already
has any. A corrected SBOM means a patch release, because replacing one in place
rewrites what consumers were told a tag contains and leaves no trace.

## What the release carries

`release-sbom.yml` builds a source tarball of the tag, checksums it, generates SPDX and
CycloneDX from the same scan boundary and syft version, validates both, scans the SPDX
through the exception gate, attests provenance and the SBOM, and uploads the tarball,
both SBOMs and `SHA256SUMS`.

SPDX and CycloneDX are kept for different jobs rather than as duplicates: SPDX for the
licence and audit side, CycloneDX for the security side — and as the place VEX will go,
once the triage in `exceptions.md` has settled. VEX would let a consumer's scanner read
our "not affected, here is why" analysis instead of re-deriving it.

The tarball contains no PolyForm-NC source, because none is committed. The SBOM is
therefore accurate about what we distribute, and the register covers what gets fetched.

## The model is not in this repository

`COMPLIANCE.md` §4b records the weights' licence and the base model's, and
`tools/check_model_card.py` checks weekly that those claims still match what Hugging Face
publishes. The repository cannot fix a wrong model card — it can refuse to go on
describing it incorrectly.

Apache-2.0 on the weights does not make the serving stack permissive: Zoro-1's diffusion and
self-speculative decode paths run §1b kernels that are PolyForm Noncommercial, and that
restriction attaches to whoever runs them. The AR path has no such dependency, and neither
does `inference/gravityocr/`, whose self-speculative path is upstream SGLang plus our
Apache-2.0 patch.

## Known gaps

- **No AI-BOM.** Training configuration and evaluation results are not tracked as
  supply-chain artifacts. Training data provenance is deliberately out of scope —
  it is internal and proprietary, as recorded in `data/DATA_CATALOG.md`.
- **Dependency graph is disabled**, so dependency review and Dependabot security updates
  cannot run. One repository setting.
- **Code-owner review is not enforced.** `.github/CODEOWNERS` exists, but the branch
  ruleset has `require_code_owner_review: false` and `required_approving_review_count: 0`,
  so the file currently documents intent rather than gating anything.
- Dependencies are declared in `requirements.txt`, mostly as ranges; the resolved set lives in
  `requirements-lock.txt` (96 packages) and `inference/zoro-1/requirements-lock.txt` (38).
  GravityOCR's server environment is resolved separately, for Python 3.12, into
  `inference/gravityocr/sglang/requirements-lock.txt` (177, including SGLang's build
  backend) from the `requirements.in`, `overrides.txt` and `validated-freeze.txt` beside
  it, at a fixed `--exclude-newer` date. Regenerate with the command in each file's header
  -- the flags matter, since the resolution is platform-specific. pip-audit reads the declared
  ranges for the first two; the release advisory gate scans the lockfiles themselves, on PRs
  and at release. The GravityOCR lock is scanned as pinned (`pip-audit --no-deps
  --disable-pip`), since it targets Python 3.12 and CI runs 3.11; that mode skips the
  four `+cu128` builds (torchvision, torchaudio, torchao, torchcodec), which PyPI does not
  carry. The GravityOCR Mac engine env (`serve_mac.py`) has its own lock,
  `inference/gravityocr/mac/requirements-lock.txt` (17 packages, Python 3.12 on macOS arm64,
  installed `--no-deps`, wheels only, from PyPI only): the package versions the Gravity app 0.3.4
  bundles, except Pillow, raised to 13.0.0 for its advisories. It is scanned the same way.
  The MLX package's `inference/zoro-1/mlx/uv.lock` (Python 3.11–3.13) has no pip-audit step; the
  release advisory gate covers it and every other lock in the release tarball, because it runs the release's scan on
  each PR, so a new advisory in any lock fails PRs unless that advisory already has an exception
  (`check_advisories.py` matches an exception by advisory id or alias and by package, in any lock
  and at any version). v0.2.0 failed
  at release on that lock (Pillow 12.3.0, filelock 4.0.6, certifi 2026.7.22) before this job
  existed. The release still scans later, against a newer advisory database, so the two can
  still disagree; the weekly run narrows that gap.
- **GravityOCR's Mac engine env is not built in CI.** CI runners are not Apple Silicon Macs.
  `test_gravityocr_mac.py` checks the copied engine (`mac/ocr`) against `mac/VENDORED.sha256` and
  that it imports no torch, torchvision or transformers, but nothing in CI installs the lock or
  runs MLX, so a change to `inference/gravityocr/mac/` needs a manual run on a Mac.
- **GravityOCR's SGLang environment is not built in CI.** The weekly fetch-recipe job
  (`tools/verify_fetch.sh`) checks that the pinned SGLang commit resolves, that the patch
  applies and that the patched sources parse, but no job builds the environment or starts
  the server, so a change to `inference/gravityocr/sglang/` still needs a manual run on a
  GPU host.
