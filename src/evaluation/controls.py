"""Development-only matched-cohort shortcut controls, including failed masks."""

import json
import time
import uuid
from collections import Counter

import numpy as np
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from ..data.manifest import bundle, write_csv
from ..data.offline import load_index, record_dir
from ..data.splits import read_split
from ..schema import ATTRS, canonical, confined, file_hash, fingerprint
from .metrics import classification


def controls(root, cfg):
    if cfg.model.attributes != list(ATTRS):
        raise ValueError("shortcut controls require all three recorded attributes")
    started = time.monotonic()
    rows, m, manifest, split = read_split(root, cfg)
    cohort = [r for r in rows if m.get(r["sample_id"]) in ("train", "val")]
    features = {
        k: []
        for k in (
            "format_geometry",
            "background",
            "foreground",
            "relative",
            "shape_texture",
            "mask_only",
        )
    }
    index = load_index(root, cfg)
    if (index["manifest"], index["split"]) != (manifest, split):
        raise ValueError("control dataset differs from the cached cohort")
    passed = []
    for r in cohort:
        sid = r["sample_id"]
        record = json.loads(
            (record_dir(root, cfg.data.cache_version) / (sid + ".json")).read_text()
        )
        if fingerprint(record) != index["records"][sid]:
            raise ValueError("control record identity mismatch")
        valid = record["color_valid"][0]
        passed.append(valid)
        for name, key, n in (
            ("background", "background", 8),
            ("foreground", "color_abs", 8),
            ("relative", "color_rel", 4),
            ("shape_texture", "shape_texture", 6),
        ):
            x = record[key]
            if (
                x is None
                or (name == "foreground" and not valid)
                or (name == "relative" and not record["color_valid"][1])
            ):
                x = [np.nan] * n
            features[name].append(x)
        features["mask_only"].append([float(valid)])
        h, w = int(r["height"]), int(r["width"])
        features["format_geometry"].append(
            [float(r["format"] == k) for k in ("HEIF", "MPO", "JPEG")]
            + [w, h, w / h, int(r["exif_orientation"])]
        )
    train = np.array([m[r["sample_id"]] == "train" for r in cohort])
    val = ~train
    ids = np.array([r["sample_id"] for r in cohort])
    y = np.array([r["joint"] for r in cohort])
    passed = np.asarray(passed)
    dest = confined(
        root, "outputs/reports/phase_two/controls-" + split[:12] + "-" + cfg.data.cache_version
    )
    if dest.exists():
        dest = dest.with_name(dest.name + "-" + uuid.uuid4().hex[:8])
    summary = {}
    timings = {}
    with bundle(dest) as stage:
        for name, data in features.items():
            arr = np.asarray(data, float)
            clf = make_pipeline(
                SimpleImputer(strategy="median", keep_empty_features=True),
                StandardScaler(),
                LogisticRegression(max_iter=2000, random_state=42),
            )
            fit_started = time.monotonic()
            clf.fit(arr[train], y[train])
            probs = clf.predict_proba(arr[val])
            pred = probs.argmax(1)
            timings[name] = time.monotonic() - fit_started

            def scores(mask, pred=pred):
                a, b = y[val][mask], pred[mask]
                return {
                    "n": len(a),
                    "joint": classification(a, b, 8),
                    "attributes": {
                        k: classification((a >> shift) & 1, (b >> shift) & 1, 2)
                        for k, shift in zip(cfg.model.attributes, (2, 1, 0))
                    },
                }

            summary[name] = {
                k: scores(mask)
                for k, mask in {
                    "all": np.ones(val.sum(), bool),
                    "passed": passed[val],
                    "failed": ~passed[val],
                }.items()
                if mask.any()
            }
            write_csv(
                stage / (name + ".csv"),
                [
                    {
                        "sample_id": i,
                        "truth": int(t),
                        "prediction": int(p),
                        "probability": canonical(v.tolist()),
                        "mask_valid": bool(ok),
                    }
                    for i, t, p, v, ok in zip(ids[val], y[val], pred, probs, passed[val])
                ],
            )
        from ..training.runs import runtime_versions

        (stage / "protocol.json").write_text(
            canonical(
                {
                    "versions": runtime_versions(),
                    "config": cfg.model_dump(),
                    "seed": 42,
                    "imputation": "per-feature training median",
                    "standardization": "training mean and scale",
                    "estimator": LogisticRegression(max_iter=2000, random_state=42).get_params(),
                    "predictions_sha256": {
                        name: file_hash(stage / (name + ".csv")) for name in features
                    },
                    "fit_predict_seconds": timings,
                    "extraction_and_controls_seconds": time.monotonic() - started,
                }
            )
        )
        plot_confusions(stage, summary)
        (stage / "metrics.json").write_text(
            canonical(
                {
                    "manifest": manifest,
                    "photometry": cfg.data.cache_version,
                    "split": split,
                    "train": int(train.sum()),
                    "val": int(val.sum()),
                    "mask_by_class": {
                        str(j): dict(Counter(str(bool(v)) for v in passed[val & (y == j)]))
                        for j in range(8)
                    },
                    "controls": summary,
                }
            )
        )
    return {
        "directory": str(dest),
        "accuracy": {k: v["all"]["joint"]["accuracy"] for k, v in summary.items()},
    }


def plot_confusions(stage, summary):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(2, 3, figsize=(12, 8), layout="constrained")
    for ax, (name, strata) in zip(axes.flat, summary.items()):
        matrix = np.asarray(strata["all"]["joint"]["confusion"])
        ax.imshow(matrix, cmap="Greys", vmin=0, vmax=matrix.max())
        for (i, j), count in np.ndenumerate(matrix):
            if count:
                ax.text(
                    j,
                    i,
                    str(count),
                    ha="center",
                    va="center",
                    fontsize=8,
                    color="white" if count > matrix.max() / 2 else "black",
                )
        ax.set(
            title=name.replace("_", " "),
            xlabel="Predicted joint class",
            ylabel="Recorded joint class",
            xticks=range(8),
            yticks=range(8),
        )
    fig.savefig(stage / "validation_confusions.pdf")
    plt.close(fig)
