"""Fixed-vocabulary scores with explicit denominators."""

import numpy as np
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    confusion_matrix,
    precision_recall_fscore_support,
    roc_auc_score,
)


def classification(y, pred, n):
    if not len(y) or len(y) != len(pred) or any(v not in range(n) for v in [*y, *pred]):
        raise ValueError("invalid labels or prediction length")
    labels = list(range(n))
    p, r, f, s = precision_recall_fscore_support(y, pred, labels=labels, zero_division=0)
    present = s > 0
    return {
        "accuracy": float(accuracy_score(y, pred)),
        "macro_f1_all": float(f.mean()),
        "macro_f1_present": float(f[present].mean()),
        "balanced_accuracy": float(r[present].mean()),
        "worst_present_recall": float(r[present].min()),
        "coverage": int(present.sum()),
        "per_class": [
            {
                "id": k,
                "support": int(s[k]),
                "precision": float(p[k]),
                "recall": float(r[k]),
                "f1": float(f[k]),
            }
            for k in labels
        ],
        "confusion": confusion_matrix(y, pred, labels=labels).tolist(),
    }


def calibration(y, p):
    y = np.asarray(y)
    p = np.asarray(p)
    if (
        p.ndim != 2
        or len(p) != len(y)
        or not np.isfinite(p).all()
        or (p < 0).any()
        or not np.allclose(p.sum(1), 1, atol=1e-5)
    ):
        raise ValueError("invalid probabilities")
    conf = p.max(1)
    correct = p.argmax(1) == y
    bins = []
    ece = 0.0
    for k in range(10):
        selected = np.minimum((conf * 10).astype(int), 9) == k
        if selected.any():
            acc = float(correct[selected].mean())
            avg = float(conf[selected].mean())
            ece += selected.mean() * abs(acc - avg)
            bins.append(
                {"bin": k, "count": int(selected.sum()), "accuracy": acc, "confidence": avg}
            )
    return {
        "nll": float(-np.log(p[np.arange(len(y)), y].clip(1e-15, 1)).mean()),
        "brier": float(((np.eye(p.shape[1])[y] - p) ** 2).sum(1).mean()),
        "ece": float(ece),
        "bins": bins,
    }


def binary(y, pred, scores):
    result = classification(y, pred, 2)
    defined = len(set(y)) == 2
    result.update(
        auroc=float(roc_auc_score(y, scores)) if defined else None,
        auprc=float(average_precision_score(y, scores)) if defined else None,
    )
    return result


def summarize(records, cfg):
    attrs = cfg.model.attributes
    y = [r["truth"] for r in records]
    p = [r["prediction"] for r in records]
    joint = classification(y, p, 2 ** len(attrs))
    joint["calibration"] = calibration(y, [r["probability"] for r in records])
    tasks = {}
    for i, a in enumerate(attrs):
        shift = len(attrs) - 1 - i
        truth = [(v >> shift) & 1 for v in y]
        official = [(v >> shift) & 1 for v in p]
        scores = [r["marginal"][a] for r in records]
        marg = [int(v > 0.5) for v in scores]
        task = {
            "from_joint": binary(truth, official, scores),
            "marginal_argmax": classification(truth, marg, 2),
            "marginal_calibration": calibration(truth, [[1 - v, v] for v in scores]),
        }
        if cfg.model.mode != "joint":
            heads = [r["heads"][a] for r in records]
            task["auxiliary" if cfg.model.mode == "joint_aux" else "binary_head"] = binary(
                truth, [int(np.argmax(v)) for v in heads], [v[1] for v in heads]
            )
        tasks[a] = task
    return {"joint": joint, "attributes": tasks}


def paired_interval(left, right, groups, n, seed):
    """Paired percentile interval, resampling whole fixed near-pair components."""
    groupids = {}
    tables = []
    for i, row in left.items():
        group = groups.get(i, i)
        if group not in groupids:
            groupids[group] = len(tables)
            tables.append(np.zeros((2, n, n), int))
        cells = tables[groupids[group]]
        for k, p in enumerate((row, right[i])):
            cells[k, row["truth"], p["prediction"]] += 1
    tables = np.array(tables)

    def delta(cm):
        tp = np.diagonal(cm, axis1=-2, axis2=-1)
        accuracy = tp.sum(-1) / cm.sum((-1, -2))
        denominator = cm.sum(-1) + cm.sum(-2)
        f1 = (2 * tp / np.maximum(denominator, 1)).mean(-1)
        return np.stack((accuracy[..., 1] - accuracy[..., 0], f1[..., 1] - f1[..., 0]), axis=-1)

    rng = np.random.default_rng(seed)
    obs = delta(tables.sum(0))
    draws = [delta(tables[rng.integers(len(tables), size=len(tables))].sum(0)) for _ in range(1000)]
    ci = np.quantile(draws, [0.025, 0.975], axis=0).T
    return {
        "accuracy_delta": float(obs[0]),
        "macro_f1_delta": float(obs[1]),
        "accuracy_ci95": ci[0].tolist(),
        "macro_f1_ci95": ci[1].tolist(),
        "resampling_groups": len(tables),
        "replicates": 1000,
    }
