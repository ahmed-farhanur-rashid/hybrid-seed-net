"""Installed command-line interface."""

import argparse
import json
import sys

import yaml

from .config import load, options
from .schema import fingerprint, vocabulary


def parser():
    app = argparse.ArgumentParser(prog="hsn", description="Seed classification infrastructure")
    cmds = app.add_subparsers(dest="command", required=True)
    segment = cmds.add_parser(
        "segment", help="Development-only segmentation benchmark"
    ).add_subparsers(dest="operation", required=True)
    from pathlib import Path

    for name in (
        "prepare",
        "fetch-sam",
        "preview",
        "predict",
        "annotate",
        "status",
        "score",
        "select",
        "cache",
    ):
        item = segment.add_parser(name)
        item.add_argument("--root", required=True, type=Path)
        if name in ("predict", "cache"):
            item.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
        if name == "annotate":
            item.add_argument("--port", type=int, default=8765)
        if name == "score":
            item.add_argument("--role", choices=("tune", "verify"), required=True)
    opts = cmds.add_parser("config", help="Validate and print the resolved configuration")
    options(opts)
    opts.add_argument("--dry-run", action="store_true", help="Validate without writing")
    data = cmds.add_parser("data").add_subparsers(dest="operation", required=True)
    for name in ("audit", "prepare", "migration", "contact-sheet", "split", "freeze", "masters"):
        op = data.add_parser(name)
        options(op)
        op.add_argument("--dry-run", action="store_true")
        if name in ("audit", "masters"):
            op.add_argument("--workers", type=int, default=0 if name == "audit" else 4)
        if name == "audit":
            op.add_argument(
                "--exact-bytes", action="store_true", help="Hash size collisions during dry run"
            )
        if name == "prepare":
            op.add_argument("--sample-id", help="Cache one eligible sample")
    op = cmds.add_parser("train")
    options(op)
    op.add_argument("--dry-run", action="store_true")
    op.add_argument("--resume", metavar="RUN_ID")
    op.add_argument("--allow-weights", action="store_true")
    op.add_argument("--stop-after", type=int, help="Pause after a committed epoch")
    op = cmds.add_parser("matrix")

    op.add_argument("--root", type=Path, required=True)
    op.add_argument("--spec", required=True)
    mode = op.add_mutually_exclusive_group()
    mode.add_argument("--execute-approved-spec", action="store_true")
    mode.add_argument("--dry-run", action="store_true")
    for name in ("evaluate", "predict", "errors", "compare", "classical", "controls"):
        op = cmds.add_parser(name)
        if name == "controls":
            options(op)
            continue
        if name == "classical":
            options(op)
            op.add_argument("--kind", choices=("color", "morphology_texture"), required=True)
            continue
        op.add_argument("--root", type=Path, required=True)
        if name == "compare":
            op.add_argument(
                "--left", nargs="+", required=True, help="Evaluation directories by seed"
            )
            op.add_argument("--right", nargs="+", required=True)
            continue
        op.add_argument("--run-id", required=True)
        if name == "evaluate":
            op.add_argument("--partition", choices=("val", "test"), default="val")
            op.add_argument("--checkpoint", choices=("best", "last"), default="best")
            op.add_argument("--authorize-test", action="store_true")
        elif name == "predict":
            op.add_argument("--image", required=True)
        else:
            op.add_argument("--limit", type=int, default=8)
            op.add_argument("--cam", action="store_true")
    return app


def dispatch(a):
    root = a.root.resolve(strict=True)
    if a.command == "segment":
        from .segmentation.cohort import cohort, fetch_sam

        if a.operation == "fetch-sam":
            return fetch_sam(root)
        if a.operation == "annotate":
            from .segmentation.review import serve

            return serve(root, a.port)
        if a.operation in ("prepare", "status"):
            _, index, base = cohort(root)
            return {
                "directory": str(base),
                "cohort": index["fingerprint"],
                "reviewed": {
                    role: sum(
                        (base / "references" / c["id"] / "review.json").is_file()
                        for c in index["cases"]
                        if c["role"] == role
                    )
                    for role in ("tune", "verify")
                },
                "required": {"tune": 80, "verify": 120},
            }
        from .segmentation.benchmark import cache_selected, evaluate, preview, run, select

        if a.operation == "predict":
            return run(root, a.device)
        if a.operation == "preview":
            return preview(root)
        if a.operation == "score":
            return {
                k: v for k, v in evaluate(root, a.role).items() if k not in ("cases", "references")
            }
        if a.operation == "select":
            return select(root)
        return cache_selected(root, a.device)
    if a.command in ("evaluate", "predict", "errors", "compare"):
        from .evaluation.report import compare, evaluate, predict

        if a.command == "evaluate":
            return evaluate(root, a.run_id, a.partition, a.authorize_test, a.checkpoint)
        if a.command == "predict":
            return predict(root, a.run_id, a.image)
        if a.command == "errors":
            from .evaluation.diagnostics import inspect_errors

            return inspect_errors(root, a.run_id, a.limit, a.cam)
        return compare(root, a.left, a.right)
    if a.command == "matrix":
        from .training.matrix import matrix

        return matrix(root, a.spec, a.execute_approved_spec)
    cfg = load(root, a.model_preset, a.config, a.set)
    if a.command == "controls":
        from .evaluation.controls import controls

        return controls(root, cfg)
    if a.command == "classical":
        from .evaluation.diagnostics import classical

        return classical(root, cfg, a.kind)
    if a.command == "train":
        from .training.engine import train

        return train(
            root,
            cfg,
            dry=a.dry_run,
            resume=a.resume,
            allow_weights=a.allow_weights,
            stop_after=a.stop_after,
        )
    if a.command == "data":
        from .data import manifest
        from .data.images import cached_view

        if a.operation == "masters":
            from .data.evidence import prepare_development

            if a.dry_run:
                from .data.splits import read_split

                _, m, _, _ = read_split(root, cfg)
                return {
                    "samples": sum(p in ("train", "val") for p in m.values()),
                    "destination": "data/preprocessed",
                }
            return prepare_development(root, cfg, a.workers)
        if a.operation == "freeze":
            from .data.holdout import freeze, reconcile

            if a.dry_run:
                return reconcile(root, cfg, root / "no-upload/agent-reviews/results")["fingerprint"]
            return freeze(root, cfg)
        if a.operation == "split":
            from .data.splits import make_split

            return make_split(root, cfg, a.dry_run)
        if a.operation == "migration":
            return manifest.migration(root, cfg)
        if a.operation == "audit":
            if a.dry_run:
                return dict(
                    manifest.inventory(root, cfg, a.exact_bytes),
                    destination=str(manifest.manifest_dir(root, cfg)),
                )
            return manifest.audit(root, cfg, a.workers)
        if a.operation == "contact-sheet":
            from .schema import confined

            target = confined(root, "outputs/reports/contact-" + cfg.data.version)
            if a.dry_run:
                return dict(manifest.inventory(root, cfg), destination=str(target))
            from .data.holdout import SOURCE
            from .schema import file_hash

            if file_hash(root / cfg.data.raw / "dataset.csv") == SOURCE:
                raise ValueError("use development-only diagnostic sheets for primary data")
            return manifest.contact_sheet(root, cfg, target)
        rows, meta = manifest.read_manifest(root, cfg)
        from .data.holdout import SOURCE

        if meta["source_sha256"] == SOURCE:
            from .data.splits import read_split

            _, mapping, _, _ = read_split(root, cfg)
            rows = [r for r in rows if mapping.get(r["sample_id"]) in ("train", "val")]
        eligible = [
            r for r in rows if r["eligible"] and (not a.sample_id or r["sample_id"] == a.sample_id)
        ]
        if not eligible:
            raise ValueError("no matching eligible samples")
        if a.dry_run:
            return {
                "eligible": len(eligible),
                "destination": "data/preprocessed",
                "view": cfg.data.view,
            }
        if not a.sample_id:
            raise ValueError("supply --sample-id for bounded cache creation")
        return str(cached_view(root, eligible[0], cfg))
    values = cfg.model_dump()
    return {
        "configuration": values,
        "fingerprint": fingerprint(values),
        "labels": vocabulary(cfg.model.attributes),
        "root": str(root),
    }


def main(argv=None):
    args = parser().parse_args(argv)
    try:
        print(json.dumps(dispatch(args), indent=2, allow_nan=False))
    except (TypeError, ValueError, OSError, RuntimeError, yaml.YAMLError) as exc:
        print(f"hsn: {exc}", file=sys.stderr)
        return 2
    return 0
