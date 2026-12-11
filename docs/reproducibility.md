# Reproducing the engineering checks

Python 3.12.16, torch 2.12.0+cu130, torchvision 0.27.0+cu130 and timm 1.0.30 were exercised locally. Direct dependency versions are pinned and uv.lock resolves their transitive dependencies for the target platform. The local RTX 5070 Ti has compute capability 12.0. Normal tests run on CPU. GPU access requires a working host driver and device visibility.

## Installed CLI and tests

From a clean checkout with uv on PATH, use a dedicated environment. To preserve this checkout's existing local environment when testing another sync, set UV_PROJECT_ENVIRONMENT to a new path. The commands below assume the normal .venv path.

```bash
uv sync --locked --extra dev
.venv/bin/hsn --help
OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 HF_HUB_OFFLINE=1 .venv/bin/python -m pytest -q
.venv/bin/python -m ruff check src tests scripts
.venv/bin/python -m ruff format --check src tests scripts
smoke_parent=$(mktemp -d)
OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 HF_HUB_OFFLINE=1 .venv/bin/python scripts/synthetic_smoke.py "$smoke_parent/project"
```

The synthetic project contains five distinct PNGs per canonical class. The script exercises the installed command line and leaves checkpoints and reports under the temporary project for inspection. A subsequent evaluation always receives a new directory. The example below reuses that temporary project and its single completed run.

```bash
smoke_root="$smoke_parent/project"
rid=$(basename "$smoke_root"/outputs/runs/*)
.venv/bin/hsn data audit --root "$smoke_root" --dry-run
.venv/bin/hsn train --root "$smoke_root" --dry-run
OMP_NUM_THREADS=2 .venv/bin/hsn predict --root "$smoke_root" --run-id "$rid" --image "$smoke_root/data/licensed/kumra/good/0.png"
OMP_NUM_THREADS=2 .venv/bin/hsn evaluate --root "$smoke_root" --run-id "$rid" --partition val
.venv/bin/hsn classical --root "$smoke_root" --kind color
```

For comparison, pass one or more root-relative evaluation directories to each of `hsn compare --root ROOT --left ... --right ...`. Each side must represent one model configuration with one evaluation per common training seed. Optional CNN error sheets use `hsn errors --root ROOT --run-id ID --limit 8 --cam`. Scans inspect at most eight times the output limit. Unsupported attribution layers fail explicitly.

The native study has a separate ordered manual runbook. [Preprocessing and experiments](preprocessing.md)

## Primary-data dry runs

```bash
.venv/bin/hsn data audit --root . --dry-run --exact-bytes
.venv/bin/hsn data migration --root . --dry-run
```

Audit and split materialization are separate operations. The dry run reports destination and counts without freezing the primary split. The source-directory migration command provides a map only. The phase-two freeze verifies the supplied partition and reproduces the existing development assignments. The migration preview only describes a possible layout. [Primary protocol and exact commands](phase_two.md)

## Checkpoint and data identity

Every data version gets a source snapshot and derived CSV under data/manifests. Split JSON is authoritative and stores assignment, protocol, seed, achieved supports and fingerprint. CSV is its interoperability export. Raw hashes are checked during cache construction. Readers check manifest and split identities, with hard-pinned primary split and holdout fingerprints. Resume additionally checks the full resolved configuration, package source fingerprint, recorded runtime library versions, encoder ID and label mapping. Changing the execution seed always produces a different experiment fingerprint. Each execution has a fresh random suffix.

Evaluation reconstructs the saved model with strict state loading, input/label contracts, inference-library versions and the active prediction code fingerprint. Unrelated files and comments leave evaluation compatibility intact. Run provenance retains the complete source digest and source snapshot.

The model and report trees share the run ID. Metadata records environment, revision when available, tracked diff and untracked-file digest for a Git checkout, task mapping, execution settings, relative checkpoint paths and creation time. Checkpoint roles and SHA-256 digests live in the run's artifact index. best.pt contains model state, identity and selected epoch. last.pt also contains AdamW state, optional scheduler state, Python/NumPy/PyTorch RNG state and history. FP32 and BF16 require no scaler. Restricted weights-only deserialization and strict state loading are mandatory. Use checkpoints generated within the study's trusted artifact storage.

Atomic replacement of last.pt commits an epoch. A pending digest allows recovery if the process stops before the history and best-checkpoint index are published. A per-run writer lock excludes concurrent trainers. Resume uses the exact same resolved experiment and an explicit `--resume ID`. Only an interrupted or failed run with a complete last checkpoint can continue. A job stopped before its first epoch checkpoint must start a new execution. Training history records LR, wall time, loss, accuracy, F1 and sample-level mask fallbacks. Worker generators are reseeded by epoch. Deterministic CPU epoch resume was verified with two loader workers against uninterrupted training. Different hardware, thread settings and kernels can change floating point results.

## Bounded CUDA check

This command runs exactly one optimizer step on a synthetic batch of two 224-pixel images for each of two standard architectures. It exits on an unavailable device or unsupported BF16. The timeout includes startup and warmup.

```bash
timeout -k 5s 180s env OMP_NUM_THREADS=2 CUBLAS_WORKSPACE_CONFIG=:4096:8 .venv/bin/python scripts/gpu_smoke.py
```

The test partition guard and expensive experiment flags are reserved for separately approved research. No model download is needed for any command above.
