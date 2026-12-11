# Phase-two implementation and experimental handover

Historical record. The native preprocessing runbook supersedes the master-cache and pilot commands below. [Current manual workflow](preprocessing.md)

11 December 2026 · `rebuild/phase-one` · starting revision `f09a87418855d5508baa185944b67c17bcd0aa70`

**P4 stopped before run 1.** An accepted validation mask isolated a strip of the photographic frame and discarded the entire yellow seed. The actual outside-mask sampler counted a 16×16 square inside that seed as a background patch. This violates the P3 requirement that the control remove the seed and its silhouette. The same error invalidates the intended isolated input for matched neural comparisons. There were zero primary-data neural runs, zero pilot checkpoints and zero confirmatory model evaluations. A6's improvement over A0, A1 or A5 is unmeasured.

## Implementation record

| Gate | Verified outcome |
|---|---|
| P0 | Read the private specifications, engineering and literature reports, evidence tables and reproductions. The checkout contained the completed Phase 1 and a user edit to the environment ignore rule. Migrated to the import package `src` first. Kept the distribution name `hybridseednet` and command `hsn`. Editable install, out-of-tree CLI/import and all 40 existing tests passed before adding the architecture. |
| P1 | Audited all 5,190 raw images against the supplied inventory and duplicate evidence. Quarantined all 140 members of 70 conflicting exact pairs in the manifest. Reconciled 720 reported perceptual pairs, of which 648 have two eligible endpoints. Verified the supplied partition and exact exploratory feature ID set. Reproduced the same split on a second freeze. |
| P2 | Verified deterministic CUDA setup, local checkpoint allowlist/ledger, strict resume, prediction compatibility and paired comparison identities. Added pinned weight loading, stage extraction, master caching, training-only imputation, corrected cross-wave fractions, sample-normalized accumulation, optimizer groups, warmup, clipping, best/last evaluation and paired group-bootstrap intervals. |
| P3 | Implemented SEEDRA and matched baselines. Synthetic tests and two pretrained GPU smokes passed. Six controls completed on all 757 validation images. Independent visual and patch checks failed the isolation requirement. |
| P4 | The P1–P3 prerequisite failed. All twelve positions remain unstarted. |

Raw files, source labels and reviewer evidence remain intact. Local derived artifacts are ignored by Git. Source changes are uncommitted. Historical v1/v2 implementations remain in Git history.

## Cohort and identities

The 5,050 eligible images form 4,670 near-pair components, largest 66. The supplied 1,262 confirmatory IDs remained fixed. Allocating entire development components using seed 20261211 produced 3,031 training and 757 validation images. All eight classes appear in both. Source hashes and label mappings establish file identity. Similarity groups establish neither lot independence nor verified acquisition waves. The exploratory design had access to the development pool.

| Private artifact | SHA-256 |
|---|---|
| Canonical audited manifest | `1b39103641159c9fe449891c50259498bbb2dff06e555ceb591fd6bb0c0c54ab` |
| Supplied partition CSV | `e9f937fd2767c162636f69d2175190faafbbec5e62c760e6f2a90bf4743ddd01` |
| Frozen split fingerprint | `c2c9f8f7999f3386e4de81e03f8eb20eb8dc695618c459a708f96384b445e918` |
| Sorted confirmatory ID fingerprint | `aab93147f2f4a286002c1a063fd1db50492ec0391d61fa787c3bbedce95af98e` |

## Development results

Each logistic regression used the same 3,031 training and 757 validation IDs. Training alone supplied the median imputer, standardization and estimator fit. The target was the eight-way recorded combination. Attribute accuracies decode the joint prediction. The pass/fail columns refer to the mask heuristic. All failed cases remain in the denominator.

| Features | Exact correct | Joint macro-F1 | Exact, passed (709) | Exact, failed (48) | Source acc. | Crop acc. | Quality acc. |
|---|---:|---:|---:|---:|---:|---:|---:|
| Outside-mask patch color | 506/757 (66.84%) | .6281 | 487/709 | 19/48 | .857 | .841 | .804 |
| Format, oriented geometry and EXIF orientation | 392/757 (51.78%) | .4363 | 373/709 | 19/48 | .716 | .793 | .771 |
| Foreground color | 550/757 (72.66%) | .6678 | 550/709 | 0/48 | .925 | .902 | .775 |
| Relative color | 370/757 (48.88%) | .4255 | 370/709 | 0/48 | .822 | .783 | .695 |
| Shape and texture | 359/757 (47.42%) | .4240 | 345/709 | 14/48 | .688 | .686 | .709 |
| Mask pass flag alone | 120/757 (15.85%) | .0563 | 104/709 | 16/48 | .560 | .563 | .596 |

| Joint class | Training | Validation | Mask passed | Mask failed |
|---|---:|---:|---:|---:|
| 0 licensed/kumra/good | 442 | 110 | 104 | 6 |
| 1 licensed/kumra/bad | 384 | 96 | 96 | 0 |
| 2 licensed/usta/good | 452 | 113 | 110 | 3 |
| 3 licensed/usta/bad | 309 | 77 | 76 | 1 |
| 4 unlicensed/kumra/good | 460 | 115 | 99 | 16 |
| 5 unlicensed/kumra/bad | 419 | 105 | 100 | 5 |
| 6 unlicensed/usta/good | 451 | 113 | 99 | 14 |
| 7 unlicensed/usta/bad | 114 | 28 | 25 | 3 |

On the verified false-pass image, the outside-mask classifier predicted unlicensed/kumra/good for a recorded licensed/kumra/good seed. The sampled tile at (272, 272) had mean 8-bit sRGB (250.4, 239.9, 16.5) and all 256 pixels were outside the dilated mask. Another validation image triggered the rival-component rule and correctly went through the full-frame fallback. Across validation, the outside-mask control called 38 recorded unlicensed/kumra/bad images unlicensed/kumra/good. The format/geometry control called 85 licensed/kumra/bad images unlicensed/kumra/bad.

**Interpretation.** The patch score combines signal from the photographic setting with an unknown amount of specimen contamination. Actual masks lack ground truth. The metadata-only result independently shows acquisition information predicts the recorded combinations within this split. Neither score establishes causal dependence of a neural model on those cues. A revised isolation and negative-control protocol needs a development-only verification criterion before neural comparisons resume. The inspected example and failed cases were retained.

**Resampling decision.** The first diagnostic used Pillow's thumbnail resampler for both mask reproduction and color. It produced 508/757 (67.11%) for outside-mask color. The specified color calculation requires area resampling. The final calculation keeps the reviewer's original mask, recomputes thumbnail photometry with OpenCV area resampling, and stores the values alongside existing masters. It uses 4,204,680 additional payload bytes across 3,788 examples. The tables above use the corrected recipe. The immutable earlier bundle remains available.

## Neural screen disposition

Every row has zero optimizer steps and no run ID, checkpoint, validation metric or learning curve. Model 1 is the only backbone whose pretrained artifact was loaded for the synthetic candidate smoke. Other registry entries passed offline forward/backward checks with random initialization.

| Slot | Planned model and representation | Disposition |
|---:|---|---|
| 1 | DINOv3 ConvNeXt-Base, native GAP, isolated 384 | Unstarted, failed P3 gate |
| 2 | ConvNeXt V2-Base, native GAP, isolated 384 | Unstarted |
| 3 | Swin V2-Base, native classifier pooling, isolated 384 | Unstarted |
| 4 | MaxViT-Base, native classifier pooling, isolated 384 | Unstarted |
| 5 | Selected backbone, GAP, full frame 384 | Unstarted, backbone unselected |
| 6 | Selected backbone, GAP, unmasked padded crop 384 | Unstarted |
| 7 | Selected backbone, GAP, grayscale isolated crop 384 | Unstarted |
| 8 | Selected backbone, A1, isolated 384 | Unstarted |
| 9 | Selected backbone, A5, isolated 384 | Unstarted |
| 10 | Selected backbone, A6, isolated 384 | Unstarted |
| 11 | Selected backbone, GAP, isolated 512 | Unstarted |
| 12 | Conditional A6, isolated 512, or approved diagnostic | Unstarted, selection condition unmet |

The dry-run preset specifies full fine-tuning, seed 42, microbatch 4 with eight-step accumulation, equal task CE, AdamW with backbone/head learning rates 0.00005/0.0005, weight decay 0.03, 7.5% warmup then cosine, clipping at 1, BF16 and patience 6 within 20 epochs. It uses horizontal and vertical flips with probability 0.5, zero rotation and the encoder normalization. These values were configuration-checked only.

## Environment and synthetic verification

Linux, Python 3.12.16, torch 2.12.0+cu130, torchvision 0.27.0+cu130, timm 1.0.30, RTX 5070 Ti, driver 595.112.07. The initial disk check reported 203 GiB free. The final development master and descriptor payloads total 12,925,129,272 bytes.

The A6 smoke used the published `convnext_base.dinov3_lvd1689m` safetensors artifact, revision `8e953102486d832f58e073cb4080f04001bb71ca`, SHA-256 `afa69ae6094b5b04a48810de78c52c92d4cbb6d9436462f07bf36defb09e26c1`. The local provenance records the upstream DINOv3 license. Deterministic BF16 forward/backward produced finite gradients and exactly reproduced native pooled features and logits after strict state reload. [Pinned upstream model card](https://huggingface.co/timm/convnext_base.dinov3_lvd1689m/tree/8e953102486d832f58e073cb4080f04001bb71ca)

| Input / batch | Four stage widths | Four grid sides | Synthetic loss | Forward/backward seconds, repeat | Peak allocated bytes |
|---|---|---|---:|---:|---:|
| 384 / 2 | 128, 256, 512, 1024 | 96, 48, 24, 12 | .723198 | 1.182 | 1,495,071,744 |
| 512 / 1 | 128, 256, 512, 1024 | 128, 64, 32, 16 | .679104 | .943 | 1,404,896,768 |

These single synthetic measurements use different batch sizes. They do not estimate full training runtime. The tests cover fake inputs, weighted statistical references, region alignment, invalid tokens, stream gradients, native pooling, checkpoint reload, leakage guards, paired comparisons and deterministic two-worker epoch resume. The complete CPU suite passed 61 tests in 31.52 s with 28 fork deprecation warnings. Ruff lint, format, lock consistency and out-of-tree installed CLI checks passed. The multi-worker tests need working local multiprocessing IPC.

## Repository and local evidence

| Path | Contents |
|---|---|
| `src/data/` | Inventory, audited partitions, access ledger, image masters, sample loading |
| `src/models/` | timm registry, heads, common objective, SEEDRA streams and readouts |
| `src/training/`, `src/evaluation/` | Shared trainer, provenance, checkpoints, paired metrics, development controls |
| `configs/models/seedra.yaml`, `configs/experiments/development.yaml` | Candidate recipe and frozen cohort overlay |
| `scripts/`, `tests/` | Installed-package smokes, pinned weight fetch, validation patch inspection and regression suite |
| `data/manifests/primary_v1/`, `data/splits/development_frozen_v1/` | Private manifest, duplicate evidence, partition and connected components |
| `data/preprocessed/gradient_b_srgb_master512_v1/` | Content-keyed development masters and area-photometry sidecars |
| `outputs/reports/phase_two/` | Private diagnostic predictions, overlays, measurements and confusion plots |
| `outputs/pretrained/`, `models/` | Pinned encoder artifact and separate destination for trained checkpoints |
| `no-upload/` | Private specifications, original agent evidence and review reports |

Classification metrics by class, attribute and mask stratum are in `metrics.json`. A second fit reproduced identical metrics and all six prediction files byte for byte. Extraction and the six fits took 3.53 s on the repeat. [Resolved control settings, library versions, timings and prediction hashes](../outputs/reports/phase_two/controls-c2c9f8f7999f-area_photometry_v1-f4887f2d/protocol.json)

The six sibling CSVs each contain 757 validation IDs, recorded labels, predictions, probabilities and mask status. Pair by sample ID. [Validation metrics](../outputs/reports/phase_two/controls-c2c9f8f7999f-area_photometry_v1/metrics.json) · [Monochrome confusion matrices](../outputs/reports/phase_two/controls-c2c9f8f7999f-area_photometry_v1/validation_confusions.pdf) · [Mask overlays](../outputs/reports/phase_two/verified_masks.jpg) · [Sampled seed patch](../outputs/reports/phase_two/patch-4d8166eb-272-272.png) · [GPU smoke record](../outputs/reports/phase_two/pretrained_smoke-3a807aef.json)

## Reproduction

From the repository root with its private inputs available, install in a Python 3.12 environment. For an existing environment with the locked dependencies, the editable installation also works offline.

```bash
uv sync --locked --extra dev
.venv/bin/hsn --help
OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 HF_HUB_OFFLINE=1 .venv/bin/python -m pytest -q
.venv/bin/ruff check src scripts tests
.venv/bin/ruff format --check src scripts tests
```

On a fresh private worktree, create the immutable manifest once. The current checkout already has it. Repeating the freeze revalidates the reviewed inputs and existing assignments.

```bash
.venv/bin/hsn data audit --root . --workers 8
```

```bash
devcfg=configs/experiments/development.yaml
.venv/bin/hsn data freeze --root . --config "$devcfg"
.venv/bin/hsn data masters --root . --config "$devcfg" --workers 8
OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 MKL_NUM_THREADS=2 .venv/bin/hsn controls --root . --config "$devcfg"
.venv/bin/python scripts/verify_mask_patch.py --root . --val-id-prefix 4d8166eb --xy 272 272
.venv/bin/hsn train --root . --model-preset configs/models/seedra.yaml --config "$devcfg" --dry-run
```

The first GPU reproduction command is needed only when the pinned local weights are absent. The second uses synthetic tensors and records its own report.

```bash
.venv/bin/python scripts/fetch_encoder.py --root . --model convnext_dino --revision 8e953102486d832f58e073cb4080f04001bb71ca
HF_HUB_OFFLINE=1 OMP_NUM_THREADS=2 .venv/bin/python scripts/seedra_smoke.py --root . --weights
```

The access guard requires an explicitly authorized run/checkpoint pair, split and holdout fingerprints, declared intent and a fresh ledger entry. Test IDs were used solely to verify cohort integrity. The confirmatory campaign, collection-level generalization and architecture novelty remain open. The supplied literature review identifies full-text gaps, including FG-MoE. This implementation does not establish a novelty or superiority claim.
