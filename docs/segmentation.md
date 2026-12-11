# Foreground isolation and human review

**The review queue is ready.** All five methods were run on all 200 benchmark images. A separate three-image challenge set reproduces the previously inspected successes and failures. Human review is the remaining dependency for comparing segmentation accuracy and selecting a production preprocessing method.

## Annotation workstation

From the checkout, launch the local tool and open the address it prints. Use the same port and browser to recover the last case. Saved drafts and verified references also live on disk.

```bash
.venv/bin/python tools/annotate.py --root . --port 8765
.venv/bin/hsn segment status --root .
```

Enter a reviewer name. Inspect the green foreground overlay against the original, EXIF-oriented, full-resolution photo. Use zoom and scrolling for fine defects. Include blemishes, damaged tissue and attached fragments. Exclude the photographic frame, shadows, unrelated objects and actual background visible through a hole. Skip a case for adjudication when the boundary remains unclear. It remains in the queue and denominator.

| Action | Control |
|---|---|
| Compare available candidates | Selector or `[` and `]`. A–E are randomized per image. Empty proposals are omitted. |
| Inspect source without overlay | `V` |
| Reject and advance to another candidate | `R` |
| Correct an outline | Choose **Add foreground** or **Erase foreground**, click vertices or drag freehand, then press `C`. Multiple contours and holes are supported. **Manual outline** starts blank. |
| Undo an edit, rejection or candidate change | `Z` |
| Save a checked reference and advance | **Accept as human-verified** or `Enter` outside the name field |
| Skip an image and return later | `N` |

Switching candidates starts from the chosen mask; undo restores the previous edits. The tool retains the active draft in browser storage and autosaves it to the local server. The server publishes each accepted reference atomically. It records the raw-image hash, cohort, reviewer, time, starting method and mask checksum, rejected candidate slots, correction polygons and resulting PNG. The original candidate is preserved separately. Use the tuning queue first. Verification annotations can be collected independently with method identities blinded. The score command releases verification results after the tuning selection is locked.

## Benchmark design

The verified frozen split was read without changing its assignments. Seed 20261212 selected one image per near-pair component. Tuning uses ten training images per joint class (80). Verification uses fifteen validation images per class (120). Within each class the selector cycles across detected file format, orientation and the prior Sobel heuristic pass flag. This deliberately enriches difficult cases. The resulting rates describe the benchmark cohort and should not be extrapolated to natural class prevalence. Three previously inspected components were excluded from selection. The confirmatory cohort supplied no images, features or annotations.

All methods predict on the same oriented image coordinate system. Comparison uses an aspect-preserving grid with long side at most 1,024. The existing Sobel method retains its original 512-pixel internal algorithm. The native photo remains available for editing and crop generation. Embedded profiles are converted to sRGB and untagged RGB is assumed sRGB. Native sRGB crops are saved losslessly alongside the source hash and coordinates. Diagnostic thumbnails use neutral square padding. Production PNGs keep the native rectangle.

| Method | Prompt or localization |
|---|---|
| Sobel | Existing gradient, Otsu and component heuristics, including their original failure behavior |
| Adaptive CIELAB | Robust Lab distance to multiple interior edge strips, per-channel median absolute deviations, Otsu threshold and plausible component selection |
| GrabCut | Five iterations from the same fractional inset rectangle; connected-component filtering |
| SAM 2.1 | Fixed 7×7 point grid; confidence, shape and position rank candidate masks |
| Hybrid | Adaptive Lab component, or a plausible Sobel component on failure, followed by box-prompted SAM refinement and overlap checking |

The SAM runs used public SAM 2.1 Hiera Small weights, revision `ee5bba1d82bb8749febdf90f45e84b687142ba03`, SHA-256 `0a4067b11ce1e23d5229203f11c718a823060d15a4b23fa2372a7d4b77cbbc60`, with Transformers 5.17.0 and local FP32 GPU inference. Neither SAM arm used human prompts. Both use the same weights. [Upstream model](https://huggingface.co/facebook/sam2.1-hiera-small/tree/ee5bba1d82bb8749febdf90f45e84b687142ba03)

## Observed results before human verification

| Tuning images (80) | Nonempty proposal | Full-frame fallback | At least one eligible background tile |
|---|---:|---:|---:|
| Sobel | 44 | 36 | 43 |
| Adaptive CIELAB | 80 | 0 | 78 |
| GrabCut | 80 | 0 | 68 |
| SAM 2.1 | 71 | 9 | 67 |
| Hybrid | 79 | 1 | 78 |

These counts measure availability. GrabCut produced a mask on every tuning image, yet on the known frame challenge it selected a large patch of the photographic surface. Sobel selected the frame itself. Lab, point-prompted SAM and hybrid refinement outlined the visible yellow seed in that example. On the rough red seed, Sobel and GrabCut included the lower cast shadow; the point-prompted SAM proposal showed internal gaps near the pale surface patch. The hybrid visibly retained that patch. On the folded pale specimen, Sobel abstained and all four alternatives returned an outline.

**Provisional recommendation.** Compare the hybrid against adaptive CIELAB first during human review. Lab is the simpler alternative and returned one additional tuning proposal. The hybrid corrected the known frame case and preserved the pale patch on the rough specimen. The shortlist is based on visual examples and coverage. It cannot settle overall boundary accuracy, missed defects, or background contamination. No method has been promoted to classification. All experiment launches are manual. The staged native protocol supersedes the pilot.

## Scoring and selection

After human review, score the 80 tuning cases, lock the method, then score the 120 verification cases. The paired reports retain each image, class and method. Missing references block scoring. Empty predictions contribute zero IoU, Dice, recall and boundary F1 and count as catastrophic.

- **IoU / Dice / foreground recall** use the reviewed binary mask on the common grid. Results are averaged per image.
- **Boundary accuracy** is boundary F1 using a two-grid-pixel Euclidean tolerance. The catastrophic criterion is IoU below 0.25 or foreground recall below 0.50.
- **Background contamination** counts reviewed foreground pixels in the sampled background and 16×16 tiles containing any reviewed foreground. Reports include absolute counts, rates, image coverage and contamination of the proposed foreground. Missing background contributes no invented clean pixels.
- **Conservative background** comprises complete, low-gradient tiles with plausible background color, beyond a margin-expanded specimen box and clear of the outer image edge. A failed detection yields empty foreground and background supports and preserves the full-frame color image.
- **Tuning selection** minimizes catastrophic cases, then contaminated-background cases, then prefers more cases with background, higher foreground recall, boundary F1 and IoU. Verification measures all five methods once against that locked choice. The descriptive engineering screen checks catastrophic rate ≤5%, mean recall ≥0.95, mean boundary F1 ≥0.80, zero images with sampled foreground contamination and background coverage on ≥90% of cases. These are prospective study choices. Production requires a successful screen and an immutable preprocessing protocol.

```bash
.venv/bin/hsn segment score --root . --role tune
.venv/bin/hsn segment select --root .
.venv/bin/hsn segment score --root . --role verify
.venv/bin/hsn segment failures --root . --role verify
.venv/bin/hsn offline freeze --root . --config configs/experiments/development.yaml --device cuda
```

## Reproduction and artifacts

For a clean environment install the project and optional segmentation runtime, then fetch the pinned public model. The current checkout already has verified model and prediction caches.

```bash
uv sync --locked --extra dev
uv pip install --python .venv/bin/python 'transformers==5.17.0'
.venv/bin/hsn segment prepare --root .
.venv/bin/hsn segment fetch-sam --root .
OMP_NUM_THREADS=2 HF_HUB_OFFLINE=1 .venv/bin/hsn segment predict --root . --device cuda
.venv/bin/hsn segment preview --root .
```

Private files live under `outputs/reports/segmentation_v1/`. The cohort fingerprint is `6b6633c96afe8b5e8cdbc82ca2d9b78e95161e8f86c1239a7451cf5d57794688`. The recipe fingerprint is `f1808c7f18f07963e3209008ebccc0200be9c013434f618cba62f7a9c4242a39`.

| Location | Contents |
|---|---|
| `cohort/index.json` | Fixed cases, role, class, group, sampling strata and source hashes |
| `predictions/<recipe>/<id>/` | All five foreground and conservative-background PNG pairs, fallback reasons and checksums. Named comparison overlays are generated for tuning and challenge cases. |
| `preview/<recipe>/` | Tuning coverage and four example images × five methods with native crop, padded RGB, isolated RGB, aligned support, background region and crop coordinates |
| `drafts/`, `references/<id>/` | Autosaved work and separately confirmed references |
| `scores/`, `selection.json` | Human-reference reports and tuning method lock once review is complete |
| `failures/<role>-<score-digest>/` | Per-method reference comparisons with best overlap, worst segmentation metrics and background contamination examples |
| `data/preprocessed/{uncropped,cropped,segmented,masks,records}/native_v1/` | Production artifacts for every frozen ID, after independent verification and manual preprocessing. [Native coordinates and fallback rules](preprocessing.md) |

The original diagnostic preview remains under its recipe ID. A new manual preview uses the native crop and fallback policy under `preview/native-v1-<recipe>/`.

[Coverage counts](../outputs/reports/segmentation_v1/preview/f1808c7f18f07963e3209008ebccc0200be9c013434f618cba62f7a9c4242a39/coverage.json) · [Frame failure](../outputs/reports/segmentation_v1/predictions/f1808c7f18f07963e3209008ebccc0200be9c013434f618cba62f7a9c4242a39/4d8166eb28e85900baae3bf41ea09536/overlay.jpg) · [Surface defects and shadow](../outputs/reports/segmentation_v1/predictions/f1808c7f18f07963e3209008ebccc0200be9c013434f618cba62f7a9c4242a39/0af15ec5d48258de85840e448c150270/overlay.jpg) · [Sobel fallback](../outputs/reports/segmentation_v1/predictions/f1808c7f18f07963e3209008ebccc0200be9c013434f618cba62f7a9c4242a39/74dfcf4aea745ba7a6bb9f023d525585/overlay.jpg)
