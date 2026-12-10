"""Checkpoint-driven inference and immutable report bundles."""

import json
import time
import uuid
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

from ..data.datasets import loader, tensor_image
from ..data.images import decode
from ..data.manifest import bundle, write_csv
from ..data.splits import read_split
from ..models.classifier import Classifier, probabilities
from ..schema import canonical, confined, file_hash, vocabulary
from ..training import runs
from ..training.engine import initialize
from .metrics import summarize


def restore(root, rid):
    run, meta, cfg = runs.get(root, rid)
    if json.loads(confined(run, "state.json").read_text())["status"] != "completed":
        raise ValueError("completed run required")
    rows, m, manifest, split = read_split(root, cfg)
    if runs.identity(cfg, manifest, split) != meta["identity"]:
        raise ValueError("evaluation identity mismatch")
    initialize(cfg)
    model = Classifier(cfg, restore=True).to(cfg.training.device).eval()
    ck = runs.load_checkpoint(root, meta, "best", model)
    return run, meta, cfg, rows, m, model, ck["epoch"]


def predict_batch(model, x, cfg):
    with torch.autocast(
        cfg.training.device, dtype=torch.bfloat16, enabled=cfg.training.precision == "bf16"
    ):
        out = model(x.to(cfg.training.device))
    probs = probabilities(out, cfg.model.attributes)
    result = []
    for i in range(len(x)):
        result.append(
            {
                "prediction": int(probs["prediction"][i]),
                "derived_attributes": {a: int(v[i]) for a, v in probs["derived"].items()},
                "head_predictions": {a: int(v[i].argmax()) for a, v in probs["heads"].items()},
                "probability": probs["joint"][i].tolist(),
                "marginal": {a: float(v[i]) for a, v in probs["marginal"].items()},
                "heads": {a: v[i].tolist() for a, v in probs["heads"].items()},
                "logits": {a: v[i].float().tolist() for a, v in out.items()},
            }
        )
    return result


def coverage(expected, records):
    actual = [r["sample_id"] for r in records]
    if len(actual) != len(set(actual)) or set(actual) != set(expected):
        raise ValueError("prediction coverage mismatch")


def figures(dest, metrics, names):
    cm = np.array(metrics["joint"]["confusion"])
    fig, ax = plt.subplots(figsize=(7, 6), layout="constrained")
    ax.imshow(cm, cmap="Greys", vmin=0)
    for (i, j), v in np.ndenumerate(cm):
        ax.text(
            j, i, str(v), ha="center", va="center", color="white" if v > cm.max() / 2 else "black"
        )
    ax.set(
        xticks=range(len(names)),
        yticks=range(len(names)),
        xticklabels=names,
        yticklabels=names,
        xlabel="Predicted combination",
        ylabel="Recorded combination",
    )
    plt.setp(ax.get_xticklabels(), rotation=45, ha="right")
    for ext in ("svg", "pdf", "png"):
        fig.savefig(dest / f"confusion.{ext}", dpi=160)
    plt.close(fig)
    fig, ax = plt.subplots(figsize=(4, 4), layout="constrained")
    bins = metrics["joint"]["calibration"]["bins"]
    ax.plot([0, 1], [0, 1], "--", color="0.6")
    ax.plot([b["confidence"] for b in bins], [b["accuracy"] for b in bins], "ko")
    ax.set(xlim=(0, 1), ylim=(0, 1), xlabel="Mean maximum probability", ylabel="Observed accuracy")
    fig.savefig(dest / "reliability.svg")
    plt.close(fig)


def profile(model, x, cfg):
    device = cfg.training.device
    x = x.to(device)

    def sync():
        if device == "cuda":
            torch.cuda.synchronize()

    with (
        torch.inference_mode(),
        torch.autocast(device, dtype=torch.bfloat16, enabled=cfg.training.precision == "bf16"),
    ):
        for _ in range(2):
            model(x)
        sync()
        if device == "cuda":
            torch.cuda.reset_peak_memory_stats()
        start = time.perf_counter()
        for _ in range(5):
            model(x)
        sync()
    return {
        "batch_latency_ms": (time.perf_counter() - start) * 200,
        "warmup": 2,
        "repeats": 5,
        "batch": len(x),
        "resolution": cfg.data.size,
        "dtype": cfg.training.precision,
        "device": device,
        "peak_allocated_bytes": torch.cuda.max_memory_allocated() if device == "cuda" else None,
    }


def evaluate(root, rid, partition="val", authorize_test=False):
    if partition not in ("val", "test") or (partition == "test" and not authorize_test):
        raise ValueError("test evaluation requires explicit authorization")
    run, meta, cfg, rows, m, model, epoch = restore(root, rid)
    dest = confined(run, f"evaluations/{partition}-{uuid.uuid4().hex[:12]}")
    records = []
    started = time.perf_counter()
    with torch.inference_mode():
        for b in loader(root, cfg, rows, m, partition):
            preds = predict_batch(model, b["image"], cfg)
            for i, r in enumerate(preds):
                records.append(
                    dict(
                        r,
                        sample_id=b["sample_id"][i],
                        relative_path=b["path"][i],
                        truth=int(b["joint"][i]),
                        target_attributes={a: int(v[i]) for a, v in b["attributes"].items()},
                        fallback=b["fallback"][i],
                        run_id=rid,
                        partition=partition,
                    )
                )
    seconds = time.perf_counter() - started
    coverage([i for i, p in m.items() if p == partition], records)
    metrics = summarize(records, cfg)
    labels = vocabulary(cfg.model.attributes)
    names = ["/".join(v) for v in labels["joint"]]
    evidence = {
        "run_id": rid,
        "checkpoint_epoch": epoch,
        "split": meta["identity"]["split"],
        "partition": partition,
        "labels": labels,
        "probability_type": "factorized" if cfg.model.mode == "multi_task" else "joint_softmax",
        "best_sha256": file_hash(confined(root, meta["checkpoints"]["best"])),
        "seconds": seconds,
        "parameters": sum(p.numel() for p in model.parameters()),
        "trainable": sum(p.numel() for p in model.parameters() if p.requires_grad),
        "profile": profile(model, b["image"], cfg),
    }
    with bundle(dest) as stage:
        (stage / "metrics.json").write_text(canonical(metrics))
        (stage / "predictions.json").write_text(canonical(records))
        evidence["predictions_sha256"] = file_hash(stage / "predictions.json")
        (stage / "evaluation.json").write_text(canonical(evidence))
        write_csv(
            stage / "predictions.csv",
            [
                {k: canonical(v) if isinstance(v, (list, dict)) else v for k, v in row.items()}
                for row in records
            ],
        )
        per_class = [dict(r, label=names[r["id"]]) for r in metrics["joint"]["per_class"]]
        write_csv(stage / "metrics.csv", per_class)
        lines = [
            f"# {partition.title()} evaluation",
            f"Run `{rid}`, selected epoch {epoch}.",
            f"Exact accuracy {metrics['joint']['accuracy']:.4f}, fixed-class macro-F1 {metrics['joint']['macro_f1_all']:.4f}.",
            "| Recorded combination | Support | Precision | Recall | F1 |",
            "|---|---:|---:|---:|---:|",
        ]
        lines.extend(
            f"| {r['label']} | {r['support']} | {r['precision']:.3f} | {r['recall']:.3f} | {r['f1']:.3f} |"
            for r in per_class
        )
        (stage / "report.md").write_text(
            "\n\n".join(lines[:3]) + "\n\n" + "\n".join(lines[3:]) + "\n"
        )
        figures(stage, metrics, names)
    return {"evaluation": dest.relative_to(root).as_posix(), "samples": len(records)}


def predict(root, rid, image):
    _, _, cfg, _, _, model, _ = restore(root, rid)
    img, _ = decode(Path(image))
    x, reason = tensor_image(img, cfg)
    with torch.inference_mode():
        result = predict_batch(model, x[None], cfg)[0]
    return dict(result, run_id=rid, fallback=reason, labels=vocabulary(cfg.model.attributes))


def comparison_key(ident):
    cfg = ident["config"]
    return [
        ident["implementation"],
        ident["versions"],
        ident["manifest"],
        ident["split"],
        ident["labels"],
        cfg["data"],
        cfg["split"],
        cfg["model"]["pretrained"],
        {k: v for k, v in cfg["training"].items() if k != "seed"},
    ]


def compare(root, left, right):
    def cohort(paths):
        entries = {}
        model = None
        for path in paths:
            dest = confined(root, path)
            e = json.loads((dest / "evaluation.json").read_text())
            run, meta, cfg = runs.get(root, e["run_id"])
            if (
                dest.parent != run / "evaluations"
                or json.loads((run / "state.json").read_text())["status"] != "completed"
                or e["split"] != meta["identity"]["split"]
            ):
                raise ValueError("invalid evaluation provenance")
            seed = cfg.training.seed
            if seed in entries or (model and model != cfg.model.model_dump()):
                raise ValueError("duplicate seed or mixed model in comparison cohort")
            model = cfg.model.model_dump()
            artifact = confined(dest, "predictions.json")
            if file_hash(artifact) != e["predictions_sha256"]:
                raise ValueError("prediction artifact digest mismatch")
            records = json.loads(artifact.read_text())
            if any(r["run_id"] != e["run_id"] or r["partition"] != e["partition"] for r in records):
                raise ValueError("prediction provenance mismatch")
            _, m, _, _ = read_split(root, cfg)
            coverage([i for i, p in m.items() if p == e["partition"]], records)
            entries[seed] = (comparison_key(meta["identity"]), e["partition"], records)
        return entries

    a, b = cohort(left), cohort(right)
    if not a or set(a) != set(b):
        raise ValueError("unmatched comparison seeds")
    deltas = []
    for seed in sorted(a):
        if a[seed][:2] != b[seed][:2] or a[seed][:2] != next(iter(a.values()))[:2]:
            raise ValueError("incomparable protocol or partition")
        aa = {r["sample_id"]: r for r in a[seed][2]}
        bb = {r["sample_id"]: r for r in b[seed][2]}
        if aa.keys() != bb.keys() or any(r["truth"] != bb[i]["truth"] for i, r in aa.items()):
            raise ValueError("unmatched paired samples")
        d = [
            int(bb[i]["prediction"] == r["truth"]) - int(r["prediction"] == r["truth"])
            for i, r in aa.items()
        ]
        deltas.append({"seed": seed, "samples": len(d), "accuracy_delta": float(np.mean(d))})
    values = [r["accuracy_delta"] for r in deltas]
    return {
        "direction": "right minus left",
        "paired": deltas,
        "mean_delta": float(np.mean(values)),
        "across_seed_sd": float(np.std(values, ddof=1)) if len(values) > 1 else None,
    }
