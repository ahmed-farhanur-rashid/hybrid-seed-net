"""Verification and local access policy for the private confirmatory cohort."""

import csv
import json
import os
from collections import Counter, defaultdict
from dataclasses import dataclass
from datetime import UTC, datetime

from filelock import FileLock

from ..schema import canonical, confined, file_hash, fingerprint, vocabulary
from .manifest import bundle, manifest_dir, read_manifest, write_csv

SOURCE = "b3b3dec88f02a25a055b78cb5ceb63dbcc69f366cdba3ad05ffa51c2679550f4"
PARTITION = "e9f937fd2767c162636f69d2175190faafbbec5e62c760e6f2a90bf4743ddd01"
VERSION = "development_frozen_v1"
SEED = 20261211


def table(path):
    with path.open(newline="") as f:
        return list(csv.DictReader(f))


def verify(condition, what):
    if not condition:
        raise ValueError(f"frozen protocol mismatch: {what}")


def reconcile(root, cfg, evidence):
    from .splits import allocate, validate

    rows, meta = read_manifest(root, cfg)
    verify(
        meta["source_sha256"] == SOURCE and file_hash(evidence / "partition.csv") == PARTITION,
        "source or partition",
    )
    index = {r["sample_id"]: r for r in rows}
    audited = table(evidence / "manifest_audit.csv")
    verify(len(audited) == len(rows) == len(index) == 5190, "inventory size")
    verify({r["sample_id"] for r in audited} == index.keys(), "inventory IDs")
    for prior in audited:
        row = index[prior["sample_id"]]
        for k in (
            "relative_path",
            "license_status",
            "crop_type",
            "quality",
            "joint",
            "sha256",
            "pixel_sha256",
            "phash",
            "width",
            "height",
            "format",
            "exif_orientation",
            "bytes",
            "reason",
            "eligible",
        ):
            verify(str(row[k]) == prior[k], k)

    def families(groups, reviewed):
        return sorted(
            (
                g["field"],
                g["hash"],
                g["conflict"],
                sorted(m["sample_id"] if reviewed else m for m in g["members"]),
            )
            for g in groups
        )

    verify(
        families(meta["duplicates"], False)
        == families(json.loads((evidence / "duplicates.json").read_text()), True),
        "duplicate families",
    )

    def pairs(path):
        return sorted((*sorted((r["first"], r["second"])), int(r["distance"])) for r in table(path))

    near = pairs(manifest_dir(root, cfg) / "near_pairs.csv")
    verify(len(near) == 720 and near == pairs(evidence / "near_pairs.csv"), "perceptual pairs")
    partition = table(evidence / "partition.csv")
    byid = {r["sample_id"]: r["partition"] for r in partition}
    verify(
        len(byid) == len(partition) == 5050
        and set(byid) == {i for i, r in index.items() if r["eligible"]},
        "eligible coverage",
    )
    for r in partition:
        verify(
            all(
                str(index[r["sample_id"]][k]) == r[k]
                for k in ("relative_path", "joint", "license_status", "crop_type", "quality")
            ),
            "partition labels",
        )
    dev = {i for i, p in byid.items() if p == "exploratory"}
    test = {i for i, p in byid.items() if p == "confirmatory_holdout"}
    feature_ids = [r["sample_id"] for r in table(evidence / "features.csv")]
    verify(
        len(dev) == len(feature_ids) == 3788 and set(feature_ids) == dev and len(test) == 1262,
        "exploratory feature coverage",
    )
    parent = {i: i for i in byid}

    def find(i):
        while i != parent[i]:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    for a, b, _ in near:
        if a in parent and b in parent:
            verify(byid[a] == byid[b], "near pair crosses supplied partition")
            parent[find(b)] = find(a)
    groups = defaultdict(list)
    for i in sorted(parent):
        groups[find(i)].append(index[i])
    summary = json.loads((evidence / "partition.json").read_text())
    verify(
        len(groups) == summary["components"]
        and max(map(len, groups.values())) == summary["largest_component"],
        "components",
    )
    inner = [g for g in groups.values() if g[0]["sample_id"] in dev]
    mapping = allocate(inner, ("train", "val"), (0.8, 0.2), SEED)
    mapping.update(dict.fromkeys(test, "test"))
    counts = validate(rows, mapping)
    verify(
        all(len({mapping[r["sample_id"]] for r in g}) == 1 for g in groups.values()),
        "split cuts component",
    )
    result = {
        "algorithm": 2,
        "manifest": meta["sha256"],
        "partition_sha256": PARTITION,
        "holdout_sha256": fingerprint(sorted(test)),
        "protocol": cfg.split.model_dump(),
        "labels": vocabulary(),
        "counts": counts,
        "mapping": mapping,
        "groups": {
            r["sample_id"]: min(g, key=lambda v: v["sample_id"])["sample_id"]
            for g in groups.values()
            for r in g
        },
    }
    result["fingerprint"] = fingerprint(result)
    return result


def freeze(root, cfg):
    verify(
        cfg.data.split_version == VERSION
        and cfg.split.kind == "frozen"
        and cfg.split.seed == SEED
        and cfg.split.val == 0.2
        and cfg.split.test == 0.25,
        "fixed development config",
    )
    result = reconcile(root, cfg, confined(root, "no-upload/agent-reviews/results"))
    dest = confined(root, "data/splits/" + VERSION)
    if dest.exists():
        verify(
            json.loads((dest / "split.json").read_text()) == json.loads(canonical(result)),
            "reproduction",
        )
    else:
        with bundle(dest) as stage:
            (stage / "split.json").write_text(canonical(result))
            write_csv(
                stage / "split.csv",
                [
                    {"sample_id": i, "partition": p, "group": result["groups"][i]}
                    for i, p in sorted(result["mapping"].items())
                ],
            )
    return {
        "counts": dict(Counter(result["mapping"].values())),
        "groups": len(set(result["groups"].values())),
        **{k: result[k] for k in ("manifest", "fingerprint", "holdout_sha256", "partition_sha256")},
    }


@dataclass(frozen=True)
class TestAccess:
    holdout: str


def record_access(root, rid, checkpoint, split, holdout):
    base = confined(root, "outputs/confirmatory")
    allow = confined(base, "allowlist.json")
    intent = {
        "run_id": rid,
        "checkpoint_sha256": checkpoint,
        "split": split,
        "holdout": holdout,
        "intent": "final_evaluation",
    }
    if not allow.is_file() or intent not in json.loads(allow.read_text()):
        raise ValueError("no approved confirmatory access for this checkpoint")
    ledger = confined(base, "access.jsonl")
    with FileLock(str(ledger) + ".lock"):
        entries = (
            [json.loads(s) for s in ledger.read_text().splitlines()] if ledger.exists() else []
        )
        if any(all(e[k] == v for k, v in intent.items()) for e in entries):
            raise ValueError("confirmatory access already consumed")
        with ledger.open("a") as stream:
            stream.write(canonical(dict(intent, at=datetime.now(UTC).isoformat())) + "\n")
            stream.flush()
            os.fsync(stream.fileno())
    return TestAccess(holdout)
