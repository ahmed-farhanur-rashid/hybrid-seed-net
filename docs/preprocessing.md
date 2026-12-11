# Native preprocessing and manual experiment handover

The production choice is open. The five candidate methods have predictions on the same 80 training and 120 validation images. At handover, the review store contains 0 accepted tuning references and 0 accepted verification references. Draft edits are recoverable. Coverage and the three previously inspected challenge images are available now. Population accuracy, the verification decision, final mask failure counts and realized storage require manual execution. [Benchmark and reviewer instructions](segmentation.md)

## Human decision and sample identity

Reviewers work on the oriented source and can compare blinded candidates, reject them, edit outlines or start with an empty mask. Include broken edges, surface defects and attached tissue. Exclude the frame, cast shadow and unrelated structures. Reference masks are explicitly accepted, tied to the source hash and stored separately from machine predictions. An unresolved case stays in its designated cohort.

Score all five methods on the 80 tuning cases. The method lock ranks catastrophic count, background contamination, availability of conservative background, recall, boundary F1 and IoU in that order. Only a locked choice can be scored on the 120 verification cases. Reports include per-case and aggregate IoU, Dice, foreground recall, boundary F1, catastrophic failures, contaminating pixels and tiles, foreground contamination and background coverage. Galleries show source, reference, candidate and sampled background for the lowest IoU, lowest recall, lowest boundary F1, highest contaminated tile count and highest IoU for each method. Read the measured value in the accompanying JSON when ties occur. If the verification screen fails, stop before production. A revised method needs a new independent verification design. The locked screen and boundary tolerance are documented in the [segmentation protocol](segmentation.md).

The audited manifest covers 5,190 source entries. The existing frozen mapping selects all 5,050 eligible IDs, with 3,031 train, 757 validation and 1,262 confirmatory. The writer validates the split fingerprint and complete membership. Its only path to confirmatory pixels is automated processing after protocol freeze. No confirmatory annotations, choice of parameters, galleries or training draws enter this workflow.

## On-disk contract

All paths below are relative to `data/preprocessed/`. `native_v1` identifies the first new recipe. An incompatible preprocessing change requires a new version. The old files are described under *Retiring the previous cache*.

| Path | Contents and coordinates |
|---|---|
| `uncropped/native_v1/<id>.png` | Entire native, oriented, color-managed image |
| `cropped/native_v1/<id>.png` | Rectangle around every selected mask pixel, expanded by 10% of its longest bounding-box side on each edge and clamped to the photo |
| `segmented/native_v1/<id>.png` | Same rectangle and pixels as cropped, with all exterior pixels set to RGB (128,128,128) |
| `masks/native_v1/<id>/support.png` | Native full-frame 1-bit foreground |
| `masks/native_v1/<id>/background.png` | Native full-frame 1-bit conservative background, spatially separate from foreground |
| `masks/native_v1/<id>/regions.png` | 8-bit native categorical map, with exterior 0, boundary 1 and interior 2 |
| `records/native_v1/` | Frozen protocol, one JSON per ID and a complete index published last |

The decoder uses file contents, corrects EXIF orientation, handles HEIF through pillow-heif and uses the first audited frame of multiframe images. Embedded ICC profiles are converted to sRGB with LittleCMS. For supported SDR NCLX encodings, the decoder applies the transfer and primary conversion after libheif decodes RGB. An unspecified primary or transfer is recorded. Untagged input is recorded as assumed sRGB. Unsupported color encodings raise an error with their metadata. Each output RGB PNG declares sRGB. Losslessness is relative to the oriented, decoded, color-managed 8-bit RGB raster. The source bytes remain authoritative for sensor precision, gamut and acquisition metadata. There is no permanent resize, sharpening, denoising or JPEG encoding. [Color conversion equations](https://www.w3.org/TR/css-color-4/#color-conversion-code)

Production uses the locked automatic algorithm and its original comparison coordinates. The common grid has a maximum long side of 1,024 pixels. Sobel internally uses 512. Nearest-neighbor projection restores the predicted support to the native grid. The crop preserves exact color samples at each included pixel, including surface spots. The mask can still miss sub-grid features. The independent boundary and recall measures quantify this limitation. Human corrections are references for scoring. They never replace automatic masks in classification examples.

The region map divides foreground at one quarter of the maximum inner distance to the exterior. Native foreground photometry consists of the means and population standard deviations of scaled Lab and HSV saturation. Relative photometry subtracts the means over the conservative background, with at least 1% native-image coverage. Descriptors describe the source specimen and remain constant under the permitted geometry. Per-sample metadata records native size, exclusive-end crop coordinates, profile policy, failure reason, descriptor validity, raw SHA-256, protocol digest and six PNG digests.

**Mask failure policy.** Keep the ID, labels and partition. Uncropped and cropped both contain the full decoded photo. Segmented is a full-size uniform neutral image, with empty region and background supports and invalid photometry. The segmented classifier therefore receives no specimen evidence on those failures. Predictions on them still count in classification metrics. This avoids reintroducing the acquisition background on the hardest cases. A nonempty false-positive mask requires the human benchmark to detect it.

## Training-time transforms

Training reads the chosen native PNG directly. It applies independent 0.5 horizontal and vertical flips and samples rotation uniformly in ±15°. The rotated extent fits inside the output, including corner specimens. Optional shrinking and translation fit within the remaining canvas. The proposed suite sets both to zero. RGB downsampling uses Lanczos, supports use area averaging, and rotation uses bicubic RGB and bilinear soft supports. All planes share geometry. The square output uses neutral 128 for image padding and zero support in padding. Validation uses deterministic centered letterboxing. No photometric adjustment, grayscale conversion, random erasing, MixUp or CutMix is applied in the study matrix.

The study uses 384 and 512. ConvNeXt-DINO and ConvNeXt V2 also support 224. Swin V2 and MaxViT use their declared 384 presets in this matrix. ImageNet normalization applies to both ConvNeXts and Swin V2. MaxViT uses mean and standard deviation 0.5 for every channel. The indexed cache is shared across these resolutions. Relative color inputs and their validity bit are zeroed unless `data.background_descriptors=true`. Configuration validation forbids background descriptors with segmented images. The cropped relative-color arm intentionally reads full-image conservative background statistics.

## Manual commands in execution order

Run from the repository root with Bash. The installed checkout uses `.venv/bin/python`. A fresh dedicated environment needs `uv sync --locked --extra dev`, followed by `uv pip install --python .venv/bin/python 'transformers==5.17.0'` for the pinned five-method benchmark. This checkout already has the SAM and ConvNeXt-DINO artifacts. Avoid resynchronizing an unrelated shared virtual environment.

**1. Verify the inventory and inspect the plan.** The audit verification hashes source bytes without decoding images. It reuses the existing manifest and split. The two preprocessing dry runs require only metadata.

```bash
py=.venv/bin/python
dev=configs/experiments/development.yaml
exp=configs/experiments/native.yaml
suite=configs/experiments/staged.yaml
"$py" scripts/audit_dataset.py --root . --dry-run
"$py" scripts/audit_dataset.py --root . --verify-existing --workers 2
"$py" scripts/segmentation.py status --root .
"$py" scripts/preprocess.py freeze --root . --config "$dev" --dry-run
"$py" scripts/preprocess.py build --root . --config "$dev" --dry-run
"$py" scripts/experiments.py matrix --root . --spec "$suite" --dry-run
```

**2. Review the existing five-method proposals.** On a fresh artifact store, run the following preparation commands first. Prediction resumes verified completed cases. On this checkout the pre-generated queue can be used immediately.

```bash
"$py" scripts/segmentation.py prepare --root .
"$py" scripts/segmentation.py fetch-sam --root .
HF_HUB_OFFLINE=1 "$py" scripts/segmentation.py predict --root . --device cuda
```

Launch the workstation, or open its existing local session. Use a second terminal for scoring and repeat the variable definitions from step 1 there.

```bash
"$py" tools/annotate.py --root . --port 8765
```

After all 80 tuning cases have been accepted, run the first three commands. After all 120 verification cases have been accepted, run the last two. Inspect `summary`, `selected_on_tune`, `verified` and the example galleries under `outputs/reports/segmentation_v1/`.

```bash
"$py" scripts/segmentation.py score --root . --role tune
"$py" scripts/segmentation.py failures --root . --role tune
"$py" scripts/segmentation.py select --root .
"$py" scripts/segmentation.py score --root . --role verify
"$py" scripts/segmentation.py failures --root . --role verify
```

**3. Freeze, measure disk use, build, then verify.** The freeze revalidates the selection and scored verification. Use CUDA for a SAM-based choice to reproduce the benchmark device. CPU methods ignore the device option. All actual commands in this step are for the operator.

```bash
"$py" scripts/preprocess.py freeze --root . --config "$dev" --device cuda
"$py" scripts/preprocess.py build --root . --config "$dev" --device cuda --workers 1 --sample-per-class 2
df -h data/preprocessed
```

The sample writes 16 deterministic training examples, reports actual encoded bytes per pixel and projects a storage total. Entropy and crop/failure rates on the remaining cases can differ. Confirm sufficient disk space for preprocessing **and** checkpoints before continuing.

```bash
"$py" scripts/preprocess.py build --root . --config "$dev" --device cuda --workers 1
"$py" scripts/verify_dataset.py --root . --config "$dev" --workers 1
```

Build accepts 1–16 workers. Start with 1 for native-sized memory pressure. A single SAM model serves workers, with serialized inference. Each payload is published by atomic hard link on the destination filesystem. Each record commits after its six PNGs. Rerunning the same command reuses matching artifacts and rejects conflicting bytes. The dataset index is published only after complete membership and digests reconcile. The verifier checks all hashes, redecodes originals, verifies crop and segmented pixel equality, profile, mask encoding, aligned geometry and fallback. Training also checks each consumed PNG against its digest. On interruption or a full disk, restore capacity and repeat the build. A conflicting immutable file requires investigating the named ID and restoring its verified bytes from backup or choosing a fresh version. A hard process kill may leave unpublished temporary files.

**4. Approve the matrix and prepare local encoder weights.** The matrix contains 38 proposed development runs. Model pins live under `configs/models/`. These commands fetch missing artifacts for manually approved stages. The fetcher checks the published LFS digest and records provenance. The model loader verifies both the configured commit and the configured weight SHA-256 before initialization. [Exact run matrix](experiment_matrix.md)

```bash
"$py" scripts/fetch_encoder.py --root . --model convnext_dino --revision 8e953102486d832f58e073cb4080f04001bb71ca
"$py" scripts/fetch_encoder.py --root . --model convnext_v2 --revision bea9dc139d5981aff6ce4d6d9690086e45ad8b56
"$py" scripts/fetch_encoder.py --root . --model swinv2_base --revision d03ed83269d552cabb3205adcfb1234907c77fa9
"$py" scripts/fetch_encoder.py --root . --model maxvit_base --revision bcf319b3225471c388bc680440f9fd45db74586d
export HF_HUB_OFFLINE=1 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 CUBLAS_WORKSPACE_CONFIG=:4096:8
"$py" scripts/experiments.py matrix --root . --spec "$suite" --dry-run
```

**5. Manually execute approved stages, one at a time.** The switches below start training. Review each stage before launching the next. A suite restart skips completed matching identities and resumes eligible interrupted checkpoints. A run interrupted before its first committed epoch starts a new execution. The suite allows a maximum of 38 distinct configurations and a seven-day per-invocation time cap.

```bash
"$py" scripts/experiments.py matrix --root . --spec "$suite" --stage representation --execute-approved-spec --allow-weights
"$py" scripts/experiments.py matrix --root . --spec "$suite" --stage backbones --execute-approved-spec --allow-weights
"$py" scripts/experiments.py matrix --root . --spec "$suite" --stage evidence --execute-approved-spec --allow-weights
"$py" scripts/experiments.py matrix --root . --spec "$suite" --stage confirmation --execute-approved-spec --allow-weights
```

For an individual approved configuration, this example is row 22. The suite recognizes its completed fingerprint. Worker count is configurable through `--set training.workers=N` and is recorded in the experiment identity. Apply a shared worker change in the suite overlay before approval.

```bash
"$py" scripts/experiments.py train --root . --config "$exp" --model-preset configs/models/seedra.yaml --dry-run
"$py" scripts/experiments.py train --root . --config "$exp" --model-preset configs/models/seedra.yaml --allow-weights
"$py" scripts/experiments.py status --root .
```

Use the exact run ID printed by status. Resume applies to an interrupted execution with a committed last checkpoint. Evaluation applies to a completed run. Both reconstruct its stored configuration.

```bash
read -r -p 'Run ID from status: ' rid
"$py" scripts/experiments.py resume --root . --run-id "$rid" --dry-run
"$py" scripts/experiments.py resume --root . --run-id "$rid"
"$py" scripts/experiments.py evaluate --root . --run-id "$rid" --partition val --checkpoint best --dry-run
"$py" scripts/experiments.py evaluate --root . --run-id "$rid" --partition val --checkpoint best
```

For paired validation comparisons, enter the root-relative evaluation directories printed by the two completed evaluations. Use the same seed and add only the planned factor. The analogous flags are `--vary size` and `--vary background_descriptors`. Omitting `--vary` enforces matching preprocessing. Comparison requires the same immutable native index, split, IDs and truth in every arm.

```bash
read -r -p 'Left validation evaluation directory: ' left
read -r -p 'Right validation evaluation directory: ' right
"$py" scripts/experiments.py compare --root . --left "$left" --right "$right" --vary view
```

## Storage and retiring the previous cache

The frozen manifest contains 51,765,781,722 native pixels. Uncompressed RGB equivalents are 144.63 GiB for the uncropped view, 262.75 GiB for all images and masks at a mean crop area of 20% of source pixels, and 494.16 GiB if all crops span the full source. The latter two include two packed binary masks and one byte-per-pixel region map. PNG compresses neutral areas and masks strongly. Real photographic texture, filesystem overhead, failed crops, model weights and checkpoints determine required free space. The checkout had about 189 GiB free during handover. The measured storage sample is the operator's first opportunity to estimate actual capacity. As a separate checkpoint planning example, 88 million FP32 parameters require about 1.31 GiB per run for best weights plus last weights and both AdamW moments. Reserve additional space for temporary checkpoint writes, pretrained weights, reports and differences in model size.

The previous pipeline stored development-only 512-pixel masters and photometry sidecars under `data/preprocessed/gradient_b_srgb_master512_v1/` (about 13 GiB on disk). The native pipeline removes that reader and writer and computes supports and descriptors together. Historical preview thumbnails, masks awaiting review, reviewer drafts and references are distinct research artifacts. Preserve them. The old cache remains intact.

For optional retirement after the native verifier succeeds, archive just the obsolete directory to another mounted volume with sufficient space, verify the archive against its source and remove that single directory interactively. The following manual sequence never traverses a wildcard for removal.

```bash
old=gradient_b_srgb_master512_v1
read -r -p 'Existing external backup directory: ' backup_dir
test -d "$backup_dir" && test ! -e "$backup_dir/$old.tar" &&
  tar -C data/preprocessed -cf "$backup_dir/$old.tar" "$old" &&
  tar -C data/preprocessed -df "$backup_dir/$old.tar" &&
  rm -rI -- "data/preprocessed/$old"
```

## Engineering verification

Run the CPU fixture suite and static checks from the checkout. The two-worker resume test requires local multiprocessing IPC.

```bash
env CUDA_VISIBLE_DEVICES= OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 HF_HUB_OFFLINE=1 .venv/bin/python -m pytest -q
.venv/bin/ruff check src tests scripts tools
.venv/bin/ruff format --check src tests scripts tools
git diff --check
```

Synthetic checks exercise interrupted cache publication, immutable restart, source and PNG fidelity, ICC/EXIF and NCLX handling, corrupt payload rejection, fallback retention, aligned tensors, foreground and background validity, reviewed comparison and galleries, checkpoint resume and development/holdout access boundaries. The production index, measured segmentation ranking and neural validation metrics require the manual sequence above.

### Handover checklist

| Item | Verified state on 11 December 2026 |
|---|---|
| Five-method cohort | Existing prediction recipe reproduced. The review store reported 0/80 tuning and 0/120 verification references. |
| Freeze and native cache | Synthetic rejection before freeze, interruption and restart, checksum tampering and pixel-level verification passed. The primary cache awaits human evidence and manual execution. |
| Frozen membership | Metadata-only dry run counted 5,050 IDs and 51,765,781,722 pixels. The storage-sample dry run selected 16 training IDs. |
| Experiment matrix | All 38 dry-run identities were distinct. Stage, encoder, variant, input, resolution, seed and exceptions agreed with the approval table. |
| Complete CPU suite | 69 passed in 32.63 seconds. The two-worker checkpoint tests produced 28 Python multiprocessing fork deprecation warnings. |
| Packaging and static checks | Out-of-tree installed CLI and isolated editable import succeeded. Ruff lint and formatting passed across 53 Python files. The offline lock check and Git whitespace check passed. |
| Primary study artifacts | Existing raw files, split, review work and previous cache preserved. Production is unfrozen. All 38 proposed runs await operator approval and execution. |
