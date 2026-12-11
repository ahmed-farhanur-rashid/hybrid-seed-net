"""Deterministic partitioning with indivisible evidence-backed groups."""

import json
import random
from collections import Counter, defaultdict

import numpy as np

from ..schema import canonical, confined, fingerprint, vocabulary
from .manifest import bundle, read_manifest, write_csv

PARTS = ("train", "val", "test")


def components(rows):
    parent = {r["sample_id"]: r["sample_id"] for r in rows}

    def find(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    seen = {}
    for r in rows:
        for key in ("sha256", "pixel_sha256", "lot_id", "capture_id", "specimen_id"):
            v = r.get(key)
            if v:
                if key.endswith("_id") and not r.get("evidence"):
                    raise ValueError("group metadata lacks evidence")
                i = r["sample_id"]
                other = seen.setdefault((key, v), i)
                parent[find(i)] = find(other)
    groups = defaultdict(list)
    for r in rows:
        groups[find(r["sample_id"])].append(r)
    return list(groups.values())


def allocate(groups, names, ratios, seed):
    totals = np.bincount([r["joint"] for g in groups for r in g], minlength=8)
    if np.any(totals < len(names)):
        raise ValueError("insufficient class support for partitions")
    target = np.outer(ratios, totals)
    best = None
    for attempt in range(32):
        rng = random.Random(seed + attempt)
        order = list(groups)
        rng.shuffle(order)
        order.sort(key=len, reverse=True)
        counts = np.zeros_like(target)
        mapping = {}
        for g in order:
            label_counts = np.bincount([r["joint"] for r in g], minlength=8)
            # Reward covering missing classes first. Then minimize normalized squared error.
            delta = (
                (2 * (counts - target) * label_counts + label_counts**2) / np.maximum(target, 1)
            ).sum(axis=1)
            delta -= ((counts == 0) & (label_counts > 0)).sum(axis=1) * 100
            j = int(np.argmin(delta))
            counts[j] += label_counts
            mapping.update({r["sample_id"]: names[j] for r in g})
        score = float(np.sum((counts - target) ** 2 / np.maximum(target, 1)))
        if np.all(counts > 0) and (best is None or score < best[0]):
            best = (score, mapping)
        if best and all(len(g) == 1 for g in groups):
            break
    if not best:
        raise ValueError("group allocation could not achieve required class coverage")
    return best[1]


def validate(rows, mapping):
    eligible = [r for r in rows if r["eligible"]]
    ids = {r["sample_id"] for r in eligible}
    if len({r["sample_id"] for r in rows}) != len(rows) or set(mapping) != ids:
        raise ValueError("split coverage or duplicate ID violation")
    for group in components(eligible):
        if len({mapping[r["sample_id"]] for r in group}) != 1:
            raise ValueError("hash/group intersection")
    counts = {
        p: Counter(r["joint"] for r in eligible if mapping[r["sample_id"]] == p) for p in PARTS
    }
    if any(set(c) != set(range(8)) for c in counts.values()) or set(mapping.values()) != set(PARTS):
        raise ValueError("partition class coverage violation")
    return {p: dict(c) for p, c in counts.items()}


def assign(rows, protocol):
    eligible = sorted((r for r in rows if r["eligible"]), key=lambda r: r["sample_id"])
    groups = components(eligible)
    if protocol.kind == "grouped" and any(
        not any(r.get(k) for k in ("lot_id", "specimen_id", "capture_id")) for r in eligible
    ):
        raise ValueError("grouped protocol requires evidence-backed group IDs for every sample")
    if protocol.kind == "cross_wave":
        waves = {r.get("wave") for r in eligible}
        if (
            len(waves) != 2
            or not all(waves)
            or protocol.holdout_wave not in waves
            or any(not r.get("evidence") for r in eligible)
        ):
            raise ValueError("two verified waves required")
        inner = []
        mapping = {}
        for g in groups:
            if len({r["wave"] for r in g}) != 1:
                raise ValueError("group spans waves")
            if g[0]["wave"] == protocol.holdout_wave:
                mapping.update({r["sample_id"]: "test" for r in g})
            else:
                inner.append(g)
        val = protocol.val
        mapping.update(allocate(inner, PARTS[:2], [1 - val, val], protocol.seed))
    else:
        mapping = allocate(
            groups,
            PARTS,
            [1 - protocol.val - protocol.test, protocol.val, protocol.test],
            protocol.seed,
        )
    validate(rows, mapping)
    return dict(sorted(mapping.items()))


def split_dir(root, cfg):
    return confined(root, "data/splits/" + cfg.data.split_version)


def make_split(root, cfg, dry=False):
    rows, meta = read_manifest(root, cfg)
    from .holdout import SOURCE

    if meta["source_sha256"] == SOURCE or cfg.split.kind == "frozen":
        raise ValueError("use data freeze for the primary collection")
    mapping = assign(rows, cfg.split)
    counts = validate(rows, mapping)
    sizes = Counter(mapping.values())
    result = {
        "algorithm": 1,
        "manifest": meta["sha256"],
        "protocol": cfg.split.model_dump(),
        "labels": vocabulary(),
        "counts": counts,
        "ratios": {k: v / len(mapping) for k, v in sizes.items()},
        "mapping": mapping,
    }
    result["fingerprint"] = fingerprint(result)
    target = split_dir(root, cfg)
    if not dry:
        with bundle(target) as dest:
            (dest / "split.json").write_text(canonical(result))
            write_csv(
                dest / "split.csv",
                ({"sample_id": i, "partition": p} for i, p in mapping.items()),
                ["sample_id", "partition"],
            )
    return {k: v for k, v in dict(result, destination=str(target)).items() if k != "mapping"}


def read_split(root, cfg):
    rows, meta = read_manifest(root, cfg)
    split = json.loads(confined(split_dir(root, cfg), "split.json").read_text())
    from .holdout import PARTITION, SOURCE, VERSION

    primary = meta["source_sha256"] == SOURCE
    if primary and (
        cfg.split.kind != "frozen"
        or cfg.data.split_version != VERSION
        or split.get("partition_sha256") != PARTITION
    ):
        raise ValueError("primary dataset requires verified frozen partition")
    if primary and (
        fingerprint(sorted(i for i, p in split["mapping"].items() if p == "test"))
        != "aab93147f2f4a286002c1a063fd1db50492ec0391d61fa787c3bbedce95af98e"
        or split.get("fingerprint")
        != "c2c9f8f7999f3386e4de81e03f8eb20eb8dc695618c459a708f96384b445e918"
    ):
        raise ValueError("fixed primary holdout or development assignments changed")
    identity = split.pop("fingerprint")
    if (
        fingerprint(split) != identity
        or split["algorithm"] != (2 if primary else 1)
        or split["manifest"] != meta["sha256"]
        or split["protocol"] != cfg.split.model_dump()
        or split["labels"] != vocabulary()
    ):
        raise ValueError("split identity mismatch")
    mapping = split["mapping"]
    counts = validate(rows, mapping)
    if canonical(counts) != canonical(split["counts"]):
        raise ValueError("split counts mismatch")
    if cfg.split.kind == "cross_wave" and any(
        (r["wave"] == cfg.split.holdout_wave) != (mapping[r["sample_id"]] == "test")
        for r in rows
        if r["eligible"]
    ):
        raise ValueError("cross-wave membership mismatch")
    return rows, split["mapping"], meta["sha256"], identity


def train_subset(rows, fraction, seed):
    rng = random.Random(seed)
    classes = defaultdict(list)
    for r in sorted(rows, key=lambda r: r["sample_id"]):
        classes[r["joint"]].append(r)
    subset = []
    for _, group in sorted(classes.items()):
        rng.shuffle(group)
        subset.extend(group[: max(1, round(len(group) * fraction))])
    return subset
