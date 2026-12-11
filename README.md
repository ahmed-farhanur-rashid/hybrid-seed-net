# HybridSeedNet research infrastructure

This package supports a primary-image study of recorded seed source category, crop and visible condition. The SEEDRA candidate and its matched baselines are implemented. Development controls exposed a foreground mask that selected a frame edge and treated the seed as background. The neural pilot stopped before training. The frozen cohort has 3,031 training, 757 validation and 1,262 confirmatory images. [Phase-two handover and reproduction](docs/phase_two.md)

**Current workflow.** Review the 80 tuning and 120 verification masks, freeze a method that passes independent verification, then build the three native PNG views. The operator runs all real-data preprocessing, training and evaluation. The proposed 38-run matrix awaits approval. [Ordered commands, storage estimates and methodology](docs/preprocessing.md) · [Exact experiment matrix](docs/experiment_matrix.md) · [Annotation instructions](docs/segmentation.md)

## Quickstart

From this checkout on Linux with Python 3.12 and uv, create a dedicated environment with the locked CUDA 13.0 builds. CPU execution also works with these builds. A fresh sync downloads the ML stack. The existing local checkout already has an installed CLI under `.venv/bin/hsn`.

```bash
uv sync --locked --extra dev
.venv/bin/hsn --help
.venv/bin/hsn config --root . --model-preset configs/models/mobilenet.yaml --config configs/experiments/smoke.yaml --dry-run
OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 HF_HUB_OFFLINE=1 .venv/bin/python -m pytest -q
```

## Reproduce the synthetic workflow

This Linux sequence creates a new temporary project, writes 40 generated images, audits them, creates a synthetic split, trains MobileNetV2 for one CPU epoch, reloads the selected checkpoint, and writes a validation report. The final JSON gives the project, run and evaluation locations. Every invocation gets a fresh directory.

```bash
smoke_parent=$(mktemp -d)
OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 HF_HUB_OFFLINE=1 .venv/bin/python scripts/synthetic_smoke.py "$smoke_parent/project"
```

## Inspect the local primary data

Run both commands from the checkout. The second previews destination collisions and available space. Both leave the source and the research split untouched.

```bash
.venv/bin/hsn data audit --root . --dry-run --exact-bytes
.venv/bin/hsn data migration --root . --dry-run
```

The input manifest is `data/dataset.csv`, with relative paths under `data/licensed/` and `data/unlicensed/`. Configure `data.raw: data/raw` only for a separately prepared layout. All config, manifest, model and run paths resolve against the explicitly passed root. Training and evaluation require audited data and a versioned split.

## Working tree

```text
configs/                 defaults, model presets, frozen development and synthetic protocols
src/
  cli.py config.py schema.py
  data/                  audit, image representations, partitions and datasets
  models/                encoder registry, native heads and SEEDRA evidence readout
  training/              shared engine, run records, checkpointing and matrix
  evaluation/            metrics, reports, comparison and diagnostics
scripts/                 manual audit, segmentation, preparation, verification and experiment entry points
tools/                   local mask-review launcher and browser interface
tests/                   offline fixtures and integration checks
docs/                    dataset, architecture, methodology, experiments and handover
models/<model>/<run>/    local best.pt and last.pt
outputs/runs/<run>/      local metadata, history, validation reports and predictions
outputs/reports/         validation diagnostics, paired predictions and synthetic GPU measurements
data/                    protected primary files, optional manifests, splits and caches
no-upload/               private specifications, reviewer reports and source evidence
```

For the exact test record, historical inventory and limitations, see the implementation handover. CLI examples for prediction, comparison and resume are in the reproducibility guide. [Implementation handover](docs/implementation.md) · [Reproducibility](docs/reproducibility.md) · [Dataset](docs/dataset.md) · [Methodology](docs/methodology.md) · [Architecture](docs/architecture.md) · [Experiments](docs/experiments.md)
