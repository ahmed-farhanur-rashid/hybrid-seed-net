"""Frozen preprocessing protocol, recoverable native PNG publication and verification."""

import hashlib
import io
import json
import random
import shutil
import sys
from collections import defaultdict, deque
from concurrent.futures import ThreadPoolExecutor
from functools import partial
from pathlib import Path
from threading import Lock

import cv2
import numpy as np
from filelock import FileLock
from PIL import Image, PngImagePlugin

from ..schema import confined, file_hash, fingerprint, publish, publish_json
from ..segmentation import benchmark
from ..segmentation.cohort import BASE, comparison_image
from ..segmentation.methods import SamPredictor, background_region, predict
from . import native
from .splits import read_split

KEYS = (*native.VIEWS, "support", "regions", "background")


def base_dir(root):
    return confined(root, "data/preprocessed")


def record_dir(root, version):
    return confined(base_dir(root), f"records/{version}")


def payload(base, version, sid, key):
    name = (
        f"{key}/{version}/{sid}.png" if key in native.VIEWS else f"masks/{version}/{sid}/{key}.png"
    )
    return confined(base, name)


def implementation():
    from importlib.metadata import version

    from . import evidence

    return fingerprint(
        {
            "native": file_hash(Path(native.__file__)),
            "writer": file_hash(Path(__file__)),
            "evidence": file_hash(Path(evidence.__file__)),
            "runtime": {
                k: version(k) for k in ("numpy", "opencv-python-headless", "pillow", "pillow-heif")
            },
        }
    )


def freeze(root, cfg, dry=False, device="cpu"):
    _, _, manifest, split = read_split(root, cfg)
    if dry:
        return {
            "requires": "80 reviewed tuning cases, locked selection, 120 reviewed verification cases passing the screen",
            "destination": str(record_dir(root, cfg.data.cache_version) / "protocol.json"),
        }
    selection = benchmark.select(root)
    verified = benchmark.evaluate(root, "verify")
    if not verified["verified"]:
        raise ValueError(
            "preprocessing cannot freeze: method failed the independent verification screen"
        )
    if selection["method"] in ("sam21", "hybrid"):
        # Historical benchmark receipts predate the device field. Only the documented
        # December GPU cohort is eligible for that provenance inference.
        base = confined(root, BASE) / "predictions" / selection["recipe"]
        historical = (
            selection["recipe"]
            == "f1808c7f18f07963e3209008ebccc0200be9c013434f618cba62f7a9c4242a39"
            and selection["cohort"]
            == "6b6633c96afe8b5e8cdbc82ca2d9b78e95161e8f86c1239a7451cf5d57794688"
        )
        devices = {
            json.loads((base / sid / "meta.json").read_text()).get(
                "sam_device", "cuda" if historical else None
            )
            for sid in verified["references"]
        }
        if devices != {device}:
            raise ValueError("freeze must use the SAM device measured in verification")
    protocol = {
        "schema": 1,
        "version": cfg.data.cache_version,
        "manifest": manifest,
        "split": split,
        "method": selection["method"],
        "inference_device": device if selection["method"] in ("sam21", "hybrid") else "cpu",
        "recipe": selection["recipe"],
        "cohort": selection["cohort"],
        "tune": selection["tune_sha256"],
        "verification": fingerprint(verified),
        "implementation": implementation(),
        "neutral": 128,
        "crop_margin": 0.10,
    }
    publish_json(record_dir(root, cfg.data.cache_version) / "protocol.json", protocol)
    return protocol


def protocol_for(root, cfg, manifest, split):
    p = json.loads((record_dir(root, cfg.data.cache_version) / "protocol.json").read_text())
    if (
        p["schema"] != 1
        or p["version"] != cfg.data.cache_version
        or p["manifest"] != manifest
        or p["split"] != split
        or p["implementation"] != implementation()
        or p["recipe"] != benchmark.recipe()
    ):
        raise ValueError("frozen preprocessing identity mismatch")
    evidence = confined(root, BASE)
    selection = json.loads((evidence / "selection.json").read_text())
    if selection != {
        "method": p["method"],
        "recipe": p["recipe"],
        "cohort": p["cohort"],
        "tune_sha256": p["tune"],
    }:
        raise ValueError("production protocol differs from the tuning selection")
    report = evidence / "scores" / ("verify-" + p["verification"][:16] + ".json")
    verified = json.loads(report.read_text())
    if (
        fingerprint(verified) != p["verification"]
        or verified.get("verified") is not True
        or verified["selected_on_tune"] != p["method"]
        or verified["recipe"] != p["recipe"]
        or verified["cohort"] != p["cohort"]
    ):
        raise ValueError("production protocol differs from independent verification")
    return p


def estimate(rows):
    pixels = sum(int(r["width"]) * int(r["height"]) for r in rows)
    # Raw RGB byte equivalents. PNG size depends on image entropy and mask failures.
    return {
        "images": len(rows),
        "native_pixels": pixels,
        "uncropped_rgb_GiB": round(3 * pixels / 2**30, 2),
        "three_full_size_rgb_plus_masks_GiB": round(10.25 * pixels / 2**30, 2),
        "assumed_20pct_crop_rgb_plus_masks_uncompressed_GiB": round(5.45 * pixels / 2**30, 2),
    }


def check_record(base, version, row, record, identity, partition, deep=True):
    if (
        record["id"] != row["sample_id"]
        or record["raw_sha256"] != row["sha256"]
        or record["partition"] != partition
        or record["protocol"] != identity
        or set(record["files"]) != set(KEYS)
    ):
        raise ValueError("native record identity mismatch")
    for key, digest in record["files"].items():
        path = payload(base, version, row["sample_id"], key)
        if not path.is_file() or (deep and file_hash(path) != digest):
            raise ValueError(f"missing or altered {key} for {row['sample_id']}")
    return fingerprint(record)


def verify_pixels(base, version, sid, record, raw):
    """Reconcile lossless output, crop coordinates and support against the audited source."""
    _, image, profile = native.decode_native(raw)
    rgb = np.asarray(image)

    def plane(key, mode, size):
        with Image.open(payload(base, version, sid, key)) as im:
            if im.format != "PNG" or im.mode != mode or im.size != size:
                raise ValueError(f"invalid PNG geometry or mode: {sid}/{key}")
            if mode == "RGB" and im.info.get("srgb") != 0:
                raise ValueError(f"missing sRGB declaration: {sid}/{key}")
            return np.asarray(im)

    x, y, r, b = record["box"]
    if (
        list(image.size) != record["native_size"]
        or profile != record["color_profile"]
        or not (0 <= x < r <= image.width and 0 <= y < b <= image.height)
    ):
        raise ValueError(f"invalid native geometry or color profile: {sid}")
    if not np.array_equal(rgb, plane("uncropped", "RGB", image.size)):
        raise ValueError(f"native RGB differs from decoded source: {sid}")
    fg = plane("support", "1", image.size)
    bands = plane("regions", "L", image.size)
    bg = plane("background", "1", image.size)
    if (
        (fg & bg).any()
        or bands.max() > 2
        or not np.array_equal(fg, bands != 0)
        or bool(fg.any()) == bool(record["reason"])
        or record["color_valid"][0] != bool(fg.any())
        or fg.sum() != fg[y:b, x:r].sum()
        or (record["reason"] and (bg.any() or [x, y, r, b] != [0, 0, *image.size]))
    ):
        raise ValueError(f"inconsistent foreground, region or background support: {sid}")
    crop = rgb[y:b, x:r]
    size = (r - x, b - y)
    if not np.array_equal(crop, plane("cropped", "RGB", size)) or not np.array_equal(
        np.where(fg[y:b, x:r, None], crop, native.NEUTRAL), plane("segmented", "RGB", size)
    ):
        raise ValueError(f"crop pixels differ from native source or frozen support: {sid}")


def bounded_map(handle, rows, workers):
    """Bound work in flight so a full disk or interruption stops at active samples."""
    source = iter(rows)
    pool = ThreadPoolExecutor(max_workers=workers)
    pending = deque()
    try:
        for _ in range(workers):
            row = next(source, None)
            if row is not None:
                pending.append(pool.submit(handle, row))
        while pending:
            yield pending.popleft().result()
            row = next(source, None)
            if row is not None:
                pending.append(pool.submit(handle, row))
    finally:
        pool.shutdown(wait=True, cancel_futures=True)


def process(root, cfg, operation, workers=1, device="cpu", dry=False, sample_per_class=None):
    if not 1 <= workers <= 16:
        raise ValueError("choose 1–16 workers")
    rows, m, manifest, split = read_split(root, cfg)
    rows = [r for r in rows if r["sample_id"] in m]
    total_pixels = sum(int(r["width"]) * int(r["height"]) for r in rows)
    if sample_per_class is not None:
        if operation != "build" or sample_per_class < 1:
            raise ValueError("storage sampling requires a positive sample per class on build")
        strata = defaultdict(list)
        for row in rows:
            if m[row["sample_id"]] == "train":
                strata[row["joint"]].append(row)
        rng = random.Random(cfg.split.seed)
        rows = []
        for label in sorted(strata):
            candidates = sorted(strata[label], key=lambda r: r["sample_id"])
            if len(candidates) < sample_per_class:
                raise ValueError("storage sample exceeds training class size")
            rows.extend(rng.sample(candidates, sample_per_class))
    if dry:
        return dict(
            estimate(rows),
            operation=operation,
            training_storage_sample=sample_per_class is not None,
            workers=workers,
            free_GiB=round(shutil.disk_usage(root).free / 2**30, 2),
        )
    p = protocol_for(root, cfg, manifest, split)
    version = cfg.data.cache_version
    records = record_dir(root, version)
    base = base_dir(root)
    protocol_sha = fingerprint(p)
    net = None
    inference_lock = Lock()
    cv2.setNumThreads(1)
    if operation == "build" and p["method"] in ("sam21", "hybrid"):
        if device != p["inference_device"]:
            raise ValueError("SAM device differs from the frozen preprocessing protocol")
        net = SamPredictor(root, device)

    def handle(row):
        sid = row["sample_id"]
        meta = records / (sid + ".json")
        part = m[sid]
        path = confined(root / cfg.data.raw, row["relative_path"])
        if file_hash(path) != row["sha256"]:
            raise ValueError(f"raw identity mismatch: {sid}")
        if operation == "build" and not meta.exists():
            raw, image, profile = native.decode_native(path)
            view = comparison_image(raw)
            cached = confined(root, BASE) / "predictions" / p["recipe"] / sid
            method = p["method"]
            if part != "test" and cached.exists():
                info = benchmark.checked_prediction(cached, row["sha256"])
                if (
                    info["id"] != sid
                    or info["cohort"] != p["cohort"]
                    or info["size"] != list(view.size)
                ):
                    raise ValueError("cached prediction provenance differs")
                reason = info["methods"][method]["reason"]
                mask = benchmark.read_mask(cached / (method + ".png")) if not reason else None
                bg = benchmark.read_mask(cached / (method + "-bg.png"))
            else:
                # SAM embeddings and OpenCV GrabCut RNG belong to a single invocation.
                with inference_lock:
                    mask, reason = predict(raw, view, [method], net)[method]
                bg = background_region(np.asarray(view), mask)
            images, details = native.make_views(image, mask, bg, reason)
            files = {}
            srgb_tag = PngImagePlugin.PngInfo()
            srgb_tag.add(b"sRGB", bytes([0]))
            for key, img in images.items():
                dst = payload(base, version, sid, key)
                publish(
                    dst,
                    partial(
                        img.save,
                        format="PNG",
                        compress_level=4,
                        pnginfo=srgb_tag if key in native.VIEWS else None,
                    ),
                )
                files[key] = file_hash(dst)
            publish_json(
                meta,
                dict(
                    details,
                    id=sid,
                    raw_sha256=row["sha256"],
                    partition=part,
                    protocol=protocol_sha,
                    color_profile=profile,
                    files=files,
                ),
            )
        record = json.loads(meta.read_text())
        digest = check_record(base, version, row, record, protocol_sha, part)
        if operation == "verify":
            verify_pixels(base, version, sid, record, path)
        return (
            sid,
            digest,
            bool(record["reason"]),
            meta.stat().st_size + sum(payload(base, version, sid, k).stat().st_size for k in KEYS),
        )

    digests = {}
    failures = 0
    output_bytes = 0
    # One writer per native version. Completed records commit every component.
    with FileLock(str(records / ".work.lock"), timeout=0):
        for i, (sid, digest, failed, size) in enumerate(bounded_map(handle, rows, workers), 1):
            digests[sid] = digest
            failures += failed
            output_bytes += size
            if i % 50 == 0 or i == len(rows):
                print(f"{operation} {i}/{len(rows)}", file=sys.stderr, flush=True)
        if sample_per_class is not None:
            sampled_pixels = sum(int(r["width"]) * int(r["height"]) for r in rows)
            return {
                "training_sample": len(rows),
                "fallbacks": failures,
                "sample_GiB": output_bytes / 2**30,
                "projected_dataset_GiB": round(
                    total_pixels * output_bytes / sampled_pixels / 2**30, 2
                ),
                "assumption": "same encoded bytes per native pixel as the sampled training images",
            }
        index = {"protocol": protocol_sha, "records": digests, "split": split, "manifest": manifest}
        if operation == "build":
            publish_json(records / "index.json", index)
        elif json.loads((records / "index.json").read_text()) != index:
            raise ValueError("native index does not match audited dataset")
    return {
        "images": len(rows),
        "fallbacks": failures,
        "payload_and_record_bytes": output_bytes,
        "index_sha256": fingerprint(index),
    }


def read_sample(root, cfg, row, index):
    version = cfg.data.cache_version
    sid = row["sample_id"]
    record = json.loads((record_dir(root, version) / (sid + ".json")).read_text())
    if record["raw_sha256"] != row["sha256"] or fingerprint(record) != index["records"].get(sid):
        raise ValueError("native sample content identity mismatch")

    def read_png(key):
        blob = payload(base_dir(root), version, sid, key).read_bytes()
        if hashlib.sha256(blob).hexdigest() != record["files"][key]:
            raise ValueError(f"native PNG digest differs: {sid}/{key}")
        with Image.open(io.BytesIO(blob)) as source:
            return source.copy()

    view = cfg.data.view
    img = read_png(view)
    regions = read_png("regions")
    if view != "uncropped":
        regions = regions.crop(record["box"])
    if img.size != regions.size:
        raise ValueError("image and region geometry differ")
    return img, regions, record


def load_index(root, cfg):
    folder = record_dir(root, cfg.data.cache_version)
    index = json.loads((folder / "index.json").read_text())
    protocol = json.loads((folder / "protocol.json").read_text())
    if (
        fingerprint(protocol) != index["protocol"]
        or protocol["split"] != index["split"]
        or protocol["manifest"] != index["manifest"]
        or protocol["version"] != cfg.data.cache_version
    ):
        raise ValueError("cache index and frozen protocol disagree")
    return index
