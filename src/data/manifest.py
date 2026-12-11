"""Read-only source inventory and immutable, content-identified audit bundles."""

import csv
import hashlib
import json
import os
import shutil
import sys
import tempfile
import uuid
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
from contextlib import contextmanager
from itertools import repeat
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

from ..schema import ATTRS, VOCAB, canonical, confined, file_hash, joint_id, vocabulary
from .images import decode, letterbox, phash

META = ("wave", "capture_id", "lot_id", "specimen_id")
EXTENSIONS = {
    "JPEG": {".jpg", ".jpeg"},
    "MPO": {".jpg", ".jpeg", ".mpo"},
    "HEIF": {".heif", ".heic"},
    "DNG": {".dng"},
    "TIFF": {".tif", ".tiff"},
    "PNG": {".png"},
}


@contextmanager
def bundle(target):
    if target.exists():
        raise FileExistsError(f"immutable destination already exists: {target}")
    target.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=target.parent) as tmp:
        stage = Path(tmp) / "bundle"
        stage.mkdir()
        yield stage
        os.rename(stage, target)


def write_csv(path, rows, columns=None):
    with path.open("x", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=columns or list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def source(root, cfg):
    raw = confined(root, cfg.data.raw)
    csvpath = confined(raw, "dataset.csv")
    with csvpath.open(newline="", encoding="utf-8-sig") as f:
        reader = csv.DictReader(f)
        required = {"relative_path", "license_type", "crop_type", "quality"}
        if not required.issubset(reader.fieldnames or []):
            raise ValueError(f"source CSV requires {sorted(required)}")
        listed = {}
        if len(reader.fieldnames) != len(set(reader.fieldnames)):
            raise ValueError("duplicate CSV columns")
        for row in reader:
            if None in row or any(row[k] is None for k in required):
                raise ValueError("malformed source CSV row")
            rel = row["relative_path"]
            if confined(raw, rel).relative_to(raw).as_posix() != rel or rel in listed:
                raise ValueError(f"ambiguous or duplicate CSV path {rel!r}")
            listed[rel] = row
    actual = set()
    derived = {"raw", "manifests", "splits", "preprocessed"} if cfg.data.raw == "data" else set()
    for directory, dirs, names in os.walk(raw, onerror=raise_error):
        parent = Path(directory)
        if parent == raw:
            dirs[:] = [d for d in dirs if d not in derived]
            names = [n for n in names if n != "dataset.csv"]
        for subdir in dirs:
            confined(raw, (parent / subdir).relative_to(raw).as_posix())
        for name in names:
            rel = (parent / name).relative_to(raw).as_posix()
            if not confined(raw, rel).is_file():
                raise ValueError(f"non-regular file: {rel}")
            actual.add(rel)
    paths = set(listed) | actual
    if len({p.casefold() for p in paths}) != len(paths):
        raise ValueError("case-colliding path in inventory")
    return raw, listed, actual


def raise_error(error):
    raise error


def exact_summary(raw, actual):
    sizes = defaultdict(list)
    for rel in sorted(actual):
        sizes[(raw / rel).stat().st_size].append(rel)
    hashes = defaultdict(list)
    candidates = 0
    candidate_bytes = 0
    for size, paths in sizes.items():
        if len(paths) > 1:
            candidates += len(paths)
            candidate_bytes += size * len(paths)
            for rel in paths:
                hashes[file_hash(raw / rel)].append(rel)
    same = cross = families = 0
    for paths in hashes.values():
        if len(paths) > 1:
            families += 1
            counts = Counter(Path(p).parent for p in paths)
            within = sum(n * (n - 1) // 2 for n in counts.values())
            same += within
            cross += len(paths) * (len(paths) - 1) // 2 - within
    return {
        "hashed_files": candidates,
        "hashed_bytes": candidate_bytes,
        "duplicate_families": families,
        "within_class_pairs": same,
        "cross_class_pairs": cross,
    }


def inventory(root, cfg, exact=False):
    raw, listed, actual = source(root, cfg)
    return {
        **({"exact_bytes": exact_summary(raw, actual)} if exact else {}),
        "raw": str(raw),
        "csv_rows": len(listed),
        "files": len(actual),
        "bytes": sum((raw / p).stat().st_size for p in actual),
        "class_paths": dict(Counter("/".join(Path(p).parts[:3]) for p in actual)),
        "extensions": dict(Counter(Path(p).suffix.lower() for p in actual)),
        "missing": sorted(set(listed) - actual),
        "extra": sorted(actual - set(listed)),
    }


def verify_existing(root, cfg, workers=1):
    """Check the frozen inventory and source bytes without decoding images."""
    raw, listed, actual = source(root, cfg)
    rows, meta = read_manifest(root, cfg)
    if (
        set(listed) - actual != set(meta["missing"])
        or actual - set(listed) != set(meta["extra"])
        or actual | set(listed) != {r["relative_path"] for r in rows}
        or file_hash(raw / "dataset.csv") != meta["source_sha256"]
    ):
        raise ValueError("audited inventory differs from the source collection")
    if not 1 <= workers <= 16:
        raise ValueError("choose 1–16 workers")

    def check(row):
        if (
            row["relative_path"] in actual
            and file_hash(confined(raw, row["relative_path"])) != row["sha256"]
        ):
            raise ValueError(f"source digest mismatch: {row['sample_id']}")

    with ThreadPoolExecutor(max_workers=workers) as pool:
        for i, _ in enumerate(pool.map(check, rows), 1):
            if i % 100 == 0 or i == len(rows):
                print(f"audit {i}/{len(rows)}", file=sys.stderr, flush=True)
    return {
        "manifest": meta["sha256"],
        "rows": len(rows),
        "eligible": sum(r["eligible"] for r in rows),
    }


def migration(root, cfg):
    info = inventory(root, cfg)
    if cfg.data.raw == "data/raw":
        raise ValueError("already configured for data/raw")
    pairs = []
    for name in (*VOCAB["license_status"], "dataset.csv"):
        src, dst = confined(root, f"data/{name}"), confined(root, f"data/raw/{name}")
        if not src.exists():
            raise FileNotFoundError(src)
        if dst.exists():
            raise FileExistsError(dst)
        pairs.append([str(src), str(dst)])
    return dict(
        info,
        rename_map=pairs,
        available_bytes=shutil.disk_usage(root).free,
        strategy="preview only; same-filesystem rename",
    )


def inspect_row(raw, rel, record, exists):
    parts = Path(rel).parts
    labels = tuple(record.get(k, "") for k in ("license_type", "crop_type", "quality"))
    valid = all(v in VOCAB[a] for a, v in zip(ATTRS, labels))
    reasons = []
    if not record:
        reasons.append("extra_unlisted")
    if record.get("image_name") and record["image_name"] != parts[-1]:
        reasons.append("image_name_mismatch")
    if not valid or len(parts) != 4 or tuple(parts[:3]) != labels:
        reasons.append("label_path_mismatch")
    result = {
        "sample_id": uuid.uuid5(uuid.NAMESPACE_URL, "hsn-source-v1/" + rel).hex,
        "relative_path": rel,
        **dict(zip(ATTRS, labels)),
        "joint": joint_id(labels) if valid else -1,
        **{k: record.get(k, "") for k in META},
        "evidence": record.get("evidence", ""),
        "sha256": "",
        "pixel_sha256": "",
        "exif_orientation": "",
        "bytes": 0,
        "width": 0,
        "height": 0,
        "format": "",
        "phash": "",
        "extension_mismatch": False,
    }
    if any(result[k] for k in META) and not result["evidence"]:
        reasons.append("unverified_metadata")
    if exists:
        path = confined(raw, rel)
        result["sha256"] = file_hash(path)
        result["bytes"] = path.stat().st_size
        try:
            img, fmt = decode(path)
            if fmt != "DNG":
                with Image.open(path) as header:
                    result["exif_orientation"] = int(header.getexif().get(274, 1))
            digest = hashlib.sha256(f"RGB:{img.size}:".encode())
            digest.update(img.tobytes())
            result.update(
                width=img.width,
                height=img.height,
                format=fmt,
                pixel_sha256=digest.hexdigest(),
                phash=phash(img),
                extension_mismatch=path.suffix.lower()
                not in EXTENSIONS.get(fmt, {"." + fmt.lower()}),
            )
        except (ValueError, OSError, RuntimeError, SyntaxError) as exc:
            reasons.append(f"decode:{type(exc).__name__}")
    else:
        reasons.append("missing")
    return dict(result, reason=",".join(reasons), eligible=not reasons)


def duplicates(rows):
    reports = []
    for field in ("sha256", "pixel_sha256"):
        groups = defaultdict(list)
        for row in rows:
            if row[field]:
                groups[row[field]].append(row)
        for digest, family in sorted(groups.items()):
            if len(family) < 2:
                continue
            conflict = len({r["joint"] for r in family}) > 1
            reports.append(
                {
                    "field": field,
                    "hash": digest,
                    "conflict": conflict,
                    "members": [r["sample_id"] for r in family],
                }
            )
            eligible = [r for r in family if r["eligible"]]
            for row in family if conflict else eligible[1:]:
                reason = "conflicting_duplicate" if conflict else "same_label_copy"
                row["eligible"] = False
                row["reason"] = ",".join(
                    dict.fromkeys(filter(None, [*row["reason"].split(","), reason]))
                )
    return reports


def near_pairs(rows, distance=4):
    usable = [r for r in rows if r["phash"]]
    hashes = np.array([int(r["phash"], 16) for r in usable], dtype=np.uint64)
    for i, h in enumerate(hashes):
        ds = np.bitwise_count(hashes[i + 1 :] ^ h)
        for offset in np.flatnonzero(ds <= distance):
            yield {
                "first": usable[i]["sample_id"],
                "second": usable[i + 1 + offset]["sample_id"],
                "distance": int(ds[offset]),
            }


def manifest_dir(root, cfg):
    return confined(root, "data/manifests/" + cfg.data.version)


def audit(root, cfg, workers=0):
    raw, listed, actual = source(root, cfg)
    target = manifest_dir(root, cfg)
    with bundle(target) as dest:
        if not listed:
            raise ValueError("empty source CSV")
        shutil.copyfile(raw / "dataset.csv", dest / "source.csv")
        paths = sorted(actual | set(listed))
        if workers:
            if workers not in range(1, 17):
                raise ValueError("audit workers must be between zero and sixteen")
            with ProcessPoolExecutor(workers) as pool:
                rows = list(
                    pool.map(
                        inspect_row,
                        repeat(raw),
                        paths,
                        (listed.get(p, {}) for p in paths),
                        (p in actual for p in paths),
                        chunksize=8,
                    )
                )
        else:
            rows = [inspect_row(raw, p, listed.get(p, {}), p in actual) for p in paths]
        groups = duplicates(rows)
        write_csv(dest / "manifest.csv", rows)
        write_csv(dest / "near_pairs.csv", near_pairs(rows), ["first", "second", "distance"])
        metadata = {
            "schema": 1,
            "labels": vocabulary(),
            "fields": list(rows[0]),
            "sample_id_scheme": "uuid5-url-hsn-source-v1/original-relative-path",
            "phash": {"algorithm": "DCT-32-low8", "max_hamming": 4, "use": "diagnostic"},
            "source_sha256": file_hash(dest / "source.csv"),
            "sha256": file_hash(dest / "manifest.csv"),
            "version": cfg.data.version,
            "raw": cfg.data.raw,
            "duplicates": groups,
            "missing": sorted(set(listed) - actual),
            "extra": sorted(actual - set(listed)),
            "counts": {
                key: dict(Counter(str(r[key]) for r in rows))
                for key in ("joint", "wave", "format", "eligible", "reason", "extension_mismatch")
            },
            "sizes": dict(Counter(f"{r['width']}x{r['height']}" for r in rows)),
        }
        (dest / "metadata.json").write_text(canonical(metadata))
    return {"manifest": str(target), "sha256": metadata["sha256"], "counts": metadata["counts"]}


def read_manifest(root, cfg):
    base = manifest_dir(root, cfg)
    meta = json.loads(confined(base, "metadata.json").read_text())
    path = confined(base, "manifest.csv")
    if (
        meta["schema"] != 1
        or meta["version"] != cfg.data.version
        or meta["raw"] != cfg.data.raw
        or meta["labels"] != vocabulary()
        or file_hash(confined(base, "source.csv")) != meta["source_sha256"]
        or file_hash(path) != meta["sha256"]
    ):
        raise ValueError("manifest identity mismatch")
    with path.open(newline="") as f:
        rows = list(csv.DictReader(f))
    for r in rows:
        r["eligible"] = {"True": True, "False": False}[r["eligible"]]
        r["joint"] = int(r["joint"])
    return rows, meta


def contact_sheet(root, cfg, target):
    raw, listed, actual = source(root, cfg)
    selected = {}
    for rel in sorted(set(listed) & actual):
        key = "/".join(Path(rel).parts[:3])
        selected.setdefault(key, rel)
    if len(selected) > 8 or not selected:
        raise ValueError("expected at most eight recorded classes")
    out = Image.new("RGB", (4 * 160, 2 * 186), "white")
    draw = ImageDraw.Draw(out)
    for i, (key, rel) in enumerate(selected.items()):
        img, _ = decode(raw / rel)
        x, y = i % 4 * 160, i // 4 * 186
        out.paste(letterbox(img, 160), (x, y))
        draw.text((x, y + 161), key, fill="black")
    with bundle(target) as dest:
        out.save(dest / "sheet.jpg")
        (dest / "lineage.json").write_text(canonical(selected))
    return str(target)
