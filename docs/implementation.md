# Phase 1 implementation record

The current implementation checklist and validation record are in the [native preprocessing handover](preprocessing.md). This document retains the earlier milestone record.

## Starting point

Clean main at a5e7675, matching local origin/main. Local branch rebuild/phase-one. No notebook in this checkout. The private specification remains at no-upload/plan.md. The user superseded every v1/v2 implementation, training and parity gate. Both architectures are historical references only. No proposed model.

The CSV is data/dataset.csv. Both label roots are directly under data/. Historical config pointed to dataset/. Counts and source inventory precede edits. Disk initially 206 GiB available. Python 3.12.16, local torch 2.12.0+cu130, torchvision 0.27.0+cu130, timm 1.0.30. Sandbox lacks device nodes. Host nvidia-smi identifies an RTX 5070 Ti. Inherited config and cleaning tests passed (32), using the existing local interpreter and PYTHONPATH=src before installation.

## Checklist

- [x] M0 packaging and inventory
- [x] M1 config, vocabulary, CLI
- [x] M2 audit and preprocessing
- [x] M3 protocols and loaders
- [x] M4 baseline registry and heads
- [x] M5 engine and run management
- [x] M6 evaluation and controls
- [x] M7 integration and handover

## Original tracked file inventory

| Path | Disposition and rationale |
|---|---|
| `.gitignore` | Replace in place with Phase 1 contract |
| `1_train.bat` | Retire obsolete launcher, config or duplicate dependency declaration |
| `2_evaluate.bat` | Retire obsolete launcher, config or duplicate dependency declaration |
| `3_verify.bat` | Retire obsolete launcher, config or duplicate dependency declaration |
| `4_status.bat` | Retire obsolete launcher, config or duplicate dependency declaration |
| `LICENSE` | Retain attribution, placeholder or namespace |
| `README.md` | Replace in place with Phase 1 contract |
| `configs/default.yaml` | Replace in place with Phase 1 contract |
| `configs/legacy_random.yaml` | Retire obsolete launcher, config or duplicate dependency declaration |
| `docs/ARCHITECTURE.md` | Replace with lowercase verified documentation |
| `docs/DATASET.md` | Replace with lowercase verified documentation |
| `models/.gitkeep` | Retain attribution, placeholder or namespace |
| `pyproject.toml` | Replace in place with Phase 1 contract |
| `requirements.txt` | Retire obsolete launcher, config or duplicate dependency declaration |
| `scripts/audit_raw_dataset.py` | Retire superseded audit, labeling or orchestration workflow (original in Git) |
| `scripts/audit_segmented_leakage.py` | Retire superseded audit, labeling or orchestration workflow (original in Git) |
| `scripts/build_labeling_queue.py` | Retire superseded audit, labeling or orchestration workflow (original in Git) |
| `scripts/build_segmented_dataset.py` | Retire superseded audit, labeling or orchestration workflow (original in Git) |
| `scripts/compare_eval.py` | Retire superseded audit, labeling or orchestration workflow (original in Git) |
| `scripts/make_segmentation_samples.py` | Retire superseded audit, labeling or orchestration workflow (original in Git) |
| `scripts/manual_labeler_README.md` | Retire superseded audit, labeling or orchestration workflow (original in Git) |
| `scripts/manual_labeler_gui.py` | Retire superseded audit, labeling or orchestration workflow (original in Git) |
| `scripts/segment_seeds.py` | Retire superseded audit, labeling or orchestration workflow (original in Git) |
| `scripts/status.py` | Retire superseded audit, labeling or orchestration workflow (original in Git) |
| `src/hybridseednet/__init__.py` | Replace in place with Phase 1 contract |
| `src/hybridseednet/data/__init__.py` | Retain attribution, placeholder or namespace |
| `src/hybridseednet/data/cleaning.py` | Retire inherited implementation, reference in Git only |
| `src/hybridseednet/data/datasets.py` | Replace in place with Phase 1 contract |
| `src/hybridseednet/data/preprocess.py` | Retire inherited implementation, reference in Git only |
| `src/hybridseednet/data/preprocess_images.py` | Retire inherited implementation, reference in Git only |
| `src/hybridseednet/data/splits.py` | Replace in place with Phase 1 contract |
| `src/hybridseednet/inference/__init__.py` | Retire inherited implementation, reference in Git only |
| `src/hybridseednet/inference/gradcam.py` | Retire inherited implementation, reference in Git only |
| `src/hybridseednet/inference/gradcam_cli.py` | Retire inherited implementation, reference in Git only |
| `src/hybridseednet/inference/predict.py` | Retire inherited implementation, reference in Git only |
| `src/hybridseednet/models/__init__.py` | Retain attribution, placeholder or namespace |
| `src/hybridseednet/models/ablation_model.py` | Retire inherited implementation, reference in Git only |
| `src/hybridseednet/models/baselines.py` | Retire inherited implementation, reference in Git only |
| `src/hybridseednet/models/factory.py` | Retire inherited implementation, reference in Git only |
| `src/hybridseednet/models/hybrid_seed_net.py` | Retire inherited implementation, reference in Git only |
| `src/hybridseednet/models/hybrid_seed_net_v2.py` | Retire inherited implementation, reference in Git only |
| `src/hybridseednet/models/layers.py` | Retire inherited implementation, reference in Git only |
| `src/hybridseednet/training/__init__.py` | Retain attribution, placeholder or namespace |
| `src/hybridseednet/training/ablation.py` | Retire inherited implementation, reference in Git only |
| `src/hybridseednet/training/baselines.py` | Retire inherited implementation, reference in Git only |
| `src/hybridseednet/training/checkpointing.py` | Retire inherited implementation, reference in Git only |
| `src/hybridseednet/training/engine.py` | Replace in place with Phase 1 contract |
| `src/hybridseednet/training/evaluate.py` | Retire inherited implementation, reference in Git only |
| `src/hybridseednet/training/experiment.py` | Retire inherited implementation, reference in Git only |
| `src/hybridseednet/training/metrics.py` | Retire inherited implementation, reference in Git only |
| `src/hybridseednet/training/plots.py` | Retire inherited implementation, reference in Git only |
| `src/hybridseednet/training/reporting.py` | Retire inherited implementation, reference in Git only |
| `src/hybridseednet/training/train.py` | Retire inherited implementation, reference in Git only |
| `src/hybridseednet/utils/__init__.py` | Retire inherited implementation, reference in Git only |
| `src/hybridseednet/utils/config.py` | Retire inherited implementation, reference in Git only |
| `src/hybridseednet/utils/logging_setup.py` | Retire inherited implementation, reference in Git only |
| `src/hybridseednet/utils/seed.py` | Retire inherited implementation, reference in Git only |
| `tests/fixtures.py` | Retire tests of removed interfaces, cover current contracts in milestone tests |
| `tests/test_checkpointing.py` | Retire tests of removed interfaces, cover current contracts in milestone tests |
| `tests/test_cleaning.py` | Retire tests of removed interfaces, cover current contracts in milestone tests |
| `tests/test_config.py` | Replace in place with Phase 1 contract |
| `tests/test_engine.py` | Replace in place with Phase 1 contract |
| `tests/test_evaluate.py` | Retire tests of removed interfaces, cover current contracts in milestone tests |
| `tests/test_metrics.py` | Replace in place with Phase 1 contract |
| `tests/test_models.py` | Replace in place with Phase 1 contract |
| `tests/test_reporting.py` | Retire tests of removed interfaces, cover current contracts in milestone tests |
| `tests/test_splits.py` | Replace in place with Phase 1 contract |
| `tools/dataset_labeler_generic_01.py` | Retire superseded audit, labeling or orchestration workflow (original in Git) |

M0 verified installed CLI help and package import with a project-local Python 3.12 venv. To avoid another 9.5 GiB stack, this checkout links read-only installed dependencies from the working local environment, excluding editable paths and installing this package locally with uv. The portable setup uses pyproject.toml. Offline lock resolution lacked timm metadata. Corrected root-only data/model ignores. git diff --check passed.

M1 config tests passed (9), including strict overrides, schema and installed CLI dry-run. Diff reviewed, whitespace clean. Online uv lock succeeded (75 packages). Stable joint order uses licensed/unlicensed, kumra/usta, good/bad with the last index changing fastest.

M2 audit/representation tests passed (6), including installed HEIF decoder. Installed real audit dry run and bounded eight-image contact sheet succeeded. Size-bucket filtering (exact bytes imply equal size) needed SHA-256 on only 150 files / 419,160,014 bytes. Confirmed 70 cross-label pairs across 70 exact families and zero within-label exact pairs. All 121 DNG extensions had JPEG magic. Full real decode/pixel/pHash audit deferred. No real exclusions were applied. Reviewed diff and whitespace.

M3 split/loader integration and constraint tests passed (2). Mandatory eight-class support, sample/hash coverage and evidence-backed connected groups checked before use. The grouped allocator is a bounded heuristic and fails explicitly when it cannot find coverage. Train subsets are nested within training only. No real partition created. Reviewed diff, git diff --check passed.

M4 tests passed (12, all nine registry entries exercised at 224, batch two, plus three head formulations at 64). First run found MobileNetV3 advertises backbone width 960 but returns pooled head width 1280. Corrected width validation and reran. All gradients finite. No historical adapter or comparison by user override. Reviewed diff and whitespace.

M5 deterministic engine/CLI/matrix tests passed (2). Tiny repeated synthetic training loss fell; epoch-boundary stop/resume matched uninterrupted logits exactly on CPU. Completed runs refused resume, incompatible inputs rejected, no test image accessed. Checkpoint reload, states and matrix duplicate detection verified. Reviewed diff and whitespace. CLI train-to-report gate continues at M6. Checkpoint selection uses earliest tied validation fixed-vocabulary macro-F1. No operational config changes allowed on resume.

M6 metrics/diagnostics/CLI integration passed (4). Generated synthetic reports from the selected validation checkpoint, per-sample outputs, grayscale figures, prediction, CNN Grad-CAM and classical fits. Repeated evaluations had distinct paths and comparison rejected a mismatched view. Reviewed diff and whitespace.

## Final integration and resource record

| Actual check | Outcome |
|---|---|
| Before rebuild, `PYTHONPATH=src ../pearl/.venv/bin/python -m pytest -q -p no:cacheprovider tests/test_config.py tests/test_cleaning.py` | 32 passed |
| M1 through M6 targeted pytest files | config 9, manifest 6, splits 2, models 12, engine 2, metrics 4 passed at their respective gates |
| Final `OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 MPLCONFIGDIR=/tmp/hsn-mpl HF_HUB_OFFLINE=1 .venv/bin/python -m pytest -q` | 40 passed, 0 failed, 0 skipped, 13.81 seconds |
| Same full suite with the non-editable wheel installed into a fresh venv | 40 passed, 0 failed, 0 skipped, 12.31 seconds |
| `.venv/bin/python -m ruff check src tests scripts` and `.venv/bin/python -m ruff format --check src tests scripts` | Clean, 29 Python files formatted |
| `uv lock --check --offline` with the local metadata cache | 75 packages resolved |
| `uv build --wheel --offline --no-build-isolation`, fresh venv CLI and import from /tmp | Installed wheel passed. Imported package path was inside the fresh venv. |
| Synthetic CPU CLI smoke script | Completed one epoch, selected epoch 1, exported predictions for exactly eight validation IDs and ten report files |
| `hsn data audit --root . --dry-run --exact-bytes` and `hsn data migration --root . --dry-run` | 5,190 rows and files, no missing or extra paths, collision-free three-item migration preview |
| `git diff --check`, new-file whitespace check, `git status --short --branch --untracked-files=all` and staged-path check | Clean whitespace, 13 tracked modifications, 50 tracked deletions, 26 new files, empty index diff |

The full-suite count includes additional M7 regressions for decoded-pixel conflicts across encodings, stable IDs, unexpected top-level raw files, corrupted manifest/checkpoint rejection, run failure events and a tiny eight-image overfit. The overfit reached 100% training accuracy on the deliberately repeated synthetic batch within eight CPU optimizer steps. Milestone counts describe separate executions and should not be added to the final suite count.

On the RTX 5070 Ti (compute capability 12.0), the bounded script ran BF16 on two synthetic 224 × 224 images per step. ResNet18 completed one step in 0.974 s with loss 2.610661 and peak allocated memory 296,103,424 bytes. DeiT-Small/16 completed one step in 0.192 s with loss 3.355331 and peak 512,470,016 bytes. These are individual smoke observations. The host command had a 180-second hard timeout covering startup and warmup. Two runs used two optimizer steps in total. No pretrained download, primary-data training, held-out test evaluation or sweep occurred.

The final standalone CPU run was `726f996043ae-d595da6b0057` under `/tmp/tmp.fePI5Y2Ew7/project`. The validation report is `outputs/runs/726f996043ae-d595da6b0057/evaluations/val-5bb1c7b067a7/report.md` relative to that temporary root. The project occupied 36 MiB, including 35 MiB for its synthetic checkpoints. This checkout's data used 11,835,640 KiB allocated, no-upload used 52 KiB, models used 4 KiB (placeholder only), outputs used 52 KiB and the linked venv used approximately 3.3 MiB. The repository filesystem had 204 GiB available at final inspection.

The full dependency sync preview would download 72 packages, including the CUDA stack already installed on this machine. To respect the SSD and download budget, the wheel integration test reused the installed dependency closure in a separate venv. This verifies the wheel, installed CLI and tests. A cold download/install of every locked transitive wheel was deferred. Direct dependencies were pinned to their tested versions. During verification the reused venv initially lacked the Ruff executable in its bin directory. Linking its matching installed binary fixed the documented command.

## Final tree and cleanup

The inventory above covers all 68 originally tracked files. The original license, models placeholder and three empty package namespaces are retained. All listed retirements were removed after the replacement gates passed. The historical labeling scripts remain in Git, including the tool capable of rewriting the supplied CSV. The final package has one entry point. References to historical source paths are confined to the inventory and Git inspection commands. No root launcher, parallel legacy tree or compatibility alias remains. All code, presets and docs listed below are intended to be included when the user elects to commit.

```text
.gitignore  LICENSE  README.md  pyproject.toml  uv.lock
configs/
  default.yaml  experiments/smoke.yaml  models/mobilenet.yaml
src/hybridseednet/
  __init__.py  cli.py  config.py  schema.py
  data/        __init__.py  datasets.py  images.py  manifest.py  splits.py
  models/      __init__.py  classifier.py  registry.py
  training/    __init__.py  engine.py  matrix.py  runs.py
  evaluation/  __init__.py  diagnostics.py  metrics.py  report.py
scripts/       gpu_smoke.py  synthetic_smoke.py
tests/         conftest.py  test_config.py  test_engine.py  test_manifest.py
               test_metrics.py  test_models.py  test_splits.py
docs/          architecture.md  dataset.md  experiments.md  implementation.md
               methodology.md  reproducibility.md
models/        .gitkeep
data/          dataset.csv  licensed/  unlicensed/                (local)
no-upload/     plan.md                                            (local)
outputs/       reports/contact-primary_v1/{sheet.jpg,lineage.json} (local)
```

## Follow-up decisions and limitations

- The primary CSV matches every checked folder label and basename. Zero byte files in the present inventory total zero. Original CSV SHA-256 is `b3b3dec88f02a25a055b78cb5ceb63dbcc69f366cdba3ad05ffa51c2679550f4`. Original plan SHA-256 is `3197e6c3f6736242067688f1303764d28690a7eaec673c33f957a4d573755ac2`. Both matched at handover. No real data was modified, moved, relabeled or excluded in a derived manifest. The real contact sheet and its lineage are the only primary-data-derived outputs.
- Full primary decoding, pixel/pHash matching and agricultural validation of masks and duplicate conflicts remain for a separately budgeted audit. Genuine sensor DNG decoding depends on rawpy and an actual RAW fixture. JPEG-disguised extensions, ordinary raster images and HEIF were tested. A valid foreground mask can still omit a defect.
- Source-relative filenames seed sample IDs. Arbitrary renames need an explicit crosswalk. The conservative resume/evaluation identity includes source and dependency fingerprints. Keep the exact implementation and environment with a study. Deterministic epoch resume was proven only on the tested CPU settings. Weights are trusted local artifacts and synthetic tests do not establish scientific validity.
- Wave, lot, capture and specimen IDs require evidence from the team. The bounded group allocator may reject a difficult feasible problem. Primary split selection, any migration, primary GPU profiling and run budgets remain separate decisions.
- MAC counting, uncertainty intervals, transformer attribution, automated checkpoint pruning and an interactive review GUI are outside the implemented optional diagnostics. The classical reports expose retained IDs and extraction failures. Cross-control comparisons with missing masks require an explicitly matched cohort.
- The user override retires all historical-model implementation, parity, training and GPU-smoke requirements. No new proposed architecture or research hyperparameters were finalized. M8–M11 were not executed. All changes remain local, unstaged and uncommitted.

The README contains the verified synthetic and real-data dry-run command sequences. The reproducibility guide covers environment setup, resume, diagnostics and bounded GPU reproduction.

## Phase two, P0 and import migration

Started at f09a874, rebuild/phase-one, with one user edit protecting the shared .venv symlink. Free SSD 203 GiB. Reconciled the private plan, two superseding specifications, OpenCode audit, Claude engineering review and Gemini literature audit with the actual implementation. The reviewer tables, reproduction code and diagnostic images are private, immutable inputs. No primary split, pilot weights or phase-two source modules were present. Historical paths above describe earlier revisions. The active Python import package is now src, with hsn as the CLI and hybridseednet as the distribution name.

## Phase-two checklist and verification

| Gate | Status | Evidence |
|---|---|---|
| P0 | Passed | Flattened the Python package before architecture work. Offline editable install and out-of-tree CLI succeeded. Original suite passed all 40 tests. |
| P1 | Passed | All 5,190 files reconciled. Immutable assignment reproduced for 3,031 training, 757 validation and 1,262 confirmatory IDs. |
| P2 | Passed | Updated reproducibility, restricted test access, compatible evaluation, pinned pretrained loading, optimizer, cache and matched-cohort reporting. Synthetic workers/resume and ledger regressions passed. |
| P3 | Engineering passed, isolation failed | A6 passed 384/512 deterministic pretrained BF16 checks. An accepted mask selected the frame edge. A complete control patch landed on the excluded seed. Outside-mask color achieved 506/757 exact validation predictions. |
| P4 | Stopped at entry | Zero primary-data neural runs. All twelve planned positions and their disposition appear in the experimental handover. |

Final verification passed 61 CPU tests with 28 Python fork deprecation warnings in 31.52 s. Ruff lint and formatting passed. Two fits produced byte-identical predictions for all six controls on the fixed validation IDs. The handover records the area-resampling correction, audit fingerprints, numerical results, evidence paths and commands. [Phase-two handover](phase_two.md)

## Segmentation benchmark and annotation handover

- [x] Froze 80 tuning and 120 verification cases from distinct development components, with the three previously inspected examples kept separate.
- [x] Ran Sobel, adaptive CIELAB, GrabCut, pretrained SAM 2.1 and hybrid localization/refinement. Verified all 203 bundles against their recorded source and prediction checksums.
- [x] Prepared native color and padded crop examples, aligned masks, conservative background tiles, and explicit full-frame fallback behavior.
- [x] Verified the local reviewer in Chrome on synthetic data. Candidate switching, rejection, undo, polygon correction, draft recovery, keyboard acceptance and progress tracking passed. The corrected reference retained the edited hole.
- [x] Ran the complete offline suite. All 64 tests passed with 28 existing multiprocessing fork deprecation warnings. Ruff lint, format, lock and Git whitespace checks passed.
- [ ] Human review, tuning selection, independent comparative scores and development-wide selected-method cache. Zero human references were present at handover. The test fixture used separate temporary storage.

[Reviewer instructions, example overlays and benchmark results](segmentation.md)
