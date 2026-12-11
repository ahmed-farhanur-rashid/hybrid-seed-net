"""Immutable development-only cohort and common, oriented comparison grid."""

import csv
import json
import random
from collections import defaultdict

from PIL import Image

from ..config import load
from ..data.evidence import srgb
from ..data.images import decode
from ..data.manifest import bundle
from ..data.splits import read_split, split_dir
from ..schema import canonical, confined, file_hash, fingerprint

BASE = "outputs/reports/segmentation_v1"
SEED = 20261212
GRID = 1024
# Images already inspected in the phase-two report stay out of independent verification.
KNOWN = ("4d8166eb", "0af15ec5", "74dfcf4a")


def development(root):
    cfg = load(root, experiment="configs/experiments/development.yaml")
    rows, mapping, _, split = read_split(root, cfg)
    groups = json.loads((split_dir(root, cfg) / "split.json").read_text())["groups"]
    pool = {
        r["sample_id"]: dict(r, partition=mapping[r["sample_id"]], group=groups[r["sample_id"]])
        for r in rows
        if mapping.get(r["sample_id"]) in ("train", "val")
    }
    return pool, split


def choose(pool, flags):
    rng = random.Random(SEED)
    used = {r["group"] for i, r in pool.items() if i.startswith(KNOWN)}
    cases = []
    for role, partition, count in (("tune", "train", 10), ("verify", "val", 15)):
        for label in range(8):
            buckets = defaultdict(list)
            for i, r in sorted(pool.items()):
                if r["partition"] == partition and r["joint"] == label and r["group"] not in used:
                    aspect = "portrait" if int(r["height"]) > int(r["width"]) else "landscape"
                    buckets[r["format"], aspect, flags[i]].append(i)
            keys = sorted(buckets)
            rng.shuffle(keys)
            for bucket in buckets.values():
                rng.shuffle(bucket)
            chosen = 0
            while chosen < count:
                before = chosen
                for k in keys:
                    candidates = buckets[k]
                    while candidates and pool[candidates[-1]]["group"] in used:
                        candidates.pop()
                    if not candidates:
                        continue
                    i = candidates.pop()
                    used.add(pool[i]["group"])
                    cases.append(
                        {
                            "id": i,
                            "role": role,
                            "group": pool[i]["group"],
                            "joint": label,
                            "raw_sha256": pool[i]["sha256"],
                            "format": k[0],
                            "aspect": k[1],
                            "sobel_pass": k[2],
                        }
                    )
                    chosen += 1
                    if chosen == count:
                        break
                if before == chosen:
                    raise ValueError("insufficient distinct components in class")
    return cases


def cohort(root):
    pool, split = development(root)
    base = confined(root, BASE)
    with (root / "no-upload/agent-reviews/results/features.csv").open(newline="") as f:
        flags = {r["sample_id"]: r["maskB_ok"] for r in csv.DictReader(f)}
    if flags.keys() != pool.keys():
        raise ValueError("reviewer feature IDs differ from verified development pool")
    cases = choose(pool, flags)
    identity = {"seed": SEED, "grid": GRID, "split": split, "cases": cases}
    identity["fingerprint"] = fingerprint(identity)
    target = base / "cohort"
    if target.exists():
        if json.loads((target / "index.json").read_text()) != identity:
            raise ValueError("benchmark cohort has changed")
    else:
        with bundle(target) as tmp:
            (tmp / "index.json").write_text(canonical(identity))
    return pool, identity, base


def oriented(root, row):
    path = confined(root / "data", row["relative_path"])
    if file_hash(path) != row["sha256"]:
        raise ValueError("audited source changed")
    return decode(path)[0]


def comparison_image(original):
    image = srgb(original).copy()
    image.thumbnail((GRID, GRID), Image.Resampling.LANCZOS)
    return image


def fetch_sam(root):
    from huggingface_hub import snapshot_download

    from .methods import REVISION, check_weights

    dest = root / "outputs/pretrained/sam2.1-hiera-small"
    snapshot_download(
        "facebook/sam2.1-hiera-small",
        revision=REVISION,
        token=False,
        local_dir=dest,
        allow_patterns=[
            "model.safetensors",
            "config.json",
            "preprocessor_config.json",
            "processor_config.json",
        ],
    )
    check_weights(dest)
    return str(dest)
