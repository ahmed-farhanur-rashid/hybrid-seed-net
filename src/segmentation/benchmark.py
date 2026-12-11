"""Prediction artifacts, reference-based comparison and selected-method cache."""

import json
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw

from ..data.evidence import padded, srgb
from ..data.manifest import bundle
from ..schema import canonical, file_hash, fingerprint
from .cohort import KNOWN, cohort, comparison_image, oriented
from .methods import METHODS, SamPredictor, background_region, bbox, predict, resize_mask


def recipe():
    from importlib.metadata import version

    from ..data import evidence, images
    from . import methods

    return fingerprint(
        {
            "source": [file_hash(Path(m.__file__)) for m in (methods, evidence, images)],
            "grid": 1024,
            "resize": "Pillow_Lanczos",
            "sam_dtype": "fp32",
            "versions": {
                k: version(k)
                for k in (
                    "transformers",
                    "torch",
                    "torchvision",
                    "pillow",
                    "pillow-heif",
                    "numpy",
                    "opencv-python-headless",
                )
            },
        }
    )


def save_mask(path, mask):
    Image.fromarray(mask).save(path)


def read_mask(path):
    with Image.open(path) as im:
        return np.asarray(im.convert("L")) != 0


def overlays(view, results):
    sheet = Image.new("RGB", (3 * 320, 2 * 266), "white")
    raw = np.array(view)
    for n, (name, mask) in enumerate([("Source", None), *results]):
        img = raw.copy()
        if mask is not None:
            contours, _ = cv2.findContours(
                mask.astype("uint8"), cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE
            )
            cv2.drawContours(
                img, contours, -1, (255, 20, 110), max(2, round(max(mask.shape) / 240))
            )
        thumb = Image.fromarray(img)
        thumb.thumbnail((320, 240))
        x, y = (n % 3) * 320, (n // 3) * 266
        sheet.paste(thumb, (x + (320 - thumb.width) // 2, y))
        ImageDraw.Draw(sheet).text((x + 8, y + 241), name, fill="black")
    return sheet


def run(root, device, *, case_ids=None):
    pool, index, base = cohort(root)
    version = recipe()
    dest = base / "predictions" / version
    sam = None
    cv2.setNumThreads(1)
    extra = [{"id": i, "role": "challenge"} for i in pool if i.startswith(KNOWN)]
    cases = [*index["cases"], *extra]
    if case_ids is not None:
        if not set(case_ids) <= {c["id"] for c in cases}:
            raise ValueError("prediction requested outside the frozen benchmark")
        cases = [c for c in cases if c["id"] in case_ids]
    for case in cases:
        sid = case["id"]
        target = dest / sid
        if target.exists():
            checked_prediction(target, pool[sid]["sha256"])
            continue
        if sam is None:
            sam = SamPredictor(root, device)
        raw = oriented(root, pool[sid])
        view = comparison_image(raw)
        rgb = np.array(view)
        values = predict(raw, view, METHODS, sam)
        with bundle(target) as tmp:
            info = {}
            previews = []
            for m, (mask, reason) in values.items():
                bg = background_region(rgb, mask)
                if mask is None:
                    mask = np.zeros(rgb.shape[:2], bool)
                previews.append((m if not reason else m + " (fallback)", mask))
                save_mask(tmp / (m + ".png"), mask)
                save_mask(tmp / (m + "-bg.png"), bg)
                info[m] = {
                    "reason": reason,
                    "pixels": int(mask.sum()),
                    "bg_pixels": int(bg.sum()),
                    "mask_sha": file_hash(tmp / (m + ".png")),
                    "bg_sha": file_hash(tmp / (m + "-bg.png")),
                }
            if case["role"] != "verify":
                overlays(view, previews).save(tmp / "overlay.jpg", quality=94)
            (tmp / "meta.json").write_text(
                canonical(
                    {
                        "id": sid,
                        "sha": pool[sid]["sha256"],
                        "recipe": version,
                        "cohort": index["fingerprint"],
                        "size": view.size,
                        "methods": info,
                    }
                )
            )
        if case == index["cases"][0]:
            print("Five methods completed on the first tuning image.", flush=True)
    return {"cases": len(cases), "directory": str(dest)}


def checked_prediction(directory, sha):
    meta = json.loads((directory / "meta.json").read_text())
    if (
        meta["sha"] != sha
        or meta["recipe"] != directory.parent.name
        or set(meta["methods"]) != set(METHODS)
    ):
        raise ValueError("incompatible prediction record")
    for name, info in meta["methods"].items():
        for suffix, key in ((".png", "mask_sha"), ("-bg.png", "bg_sha")):
            if file_hash(directory / (name + suffix)) != info[key]:
                raise ValueError("prediction digest mismatch")
    return meta


def scores(pred, ref, bg):
    if not ref.any() or pred.shape != ref.shape or bg.shape != ref.shape:
        raise ValueError("reference and prediction must share a nonempty reference grid")
    intersection = int((pred & ref).sum())
    iou = intersection / int((pred | ref).sum())
    recall = intersection / int(ref.sum())

    # Boundary F1 with two grid pixels of Euclidean tolerance.
    def boundary(mask):
        return mask & ~cv2.erode(
            mask.astype("uint8"),
            np.ones((3, 3), np.uint8),
            borderType=cv2.BORDER_CONSTANT,
            borderValue=0,
        ).astype(bool)

    a, b = boundary(pred), boundary(ref)

    def matched(source, other):
        if not source.any() or not other.any():
            return 0.0
        dist = cv2.distanceTransform((~other).astype("uint8"), cv2.DIST_L2, cv2.DIST_MASK_PRECISE)
        return (dist[source] <= 2).mean()

    p, r = matched(a, b), matched(b, a)
    contaminated = bg & ref
    # Tiles originate on a 16-aligned lattice; any overlap contaminates that tile.
    tiles = len(set(zip(*(np.nonzero(contaminated)[i] // 16 for i in (0, 1)))))
    return {
        "iou": iou,
        "dice": 2 * intersection / int(pred.sum() + ref.sum()),
        "recall": recall,
        "background_in_foreground": (int(pred.sum()) - intersection) / int(pred.sum())
        if pred.any()
        else None,
        "boundary_f1": float(2 * p * r / (p + r)) if p + r else 0.0,
        "catastrophic": bool(iou < 0.25 or recall < 0.5),
        "fallback": not bool(pred.any()),
        "bg_pixels": int(bg.sum()),
        "bg_contaminated": int(contaminated.sum()),
        "bg_tiles": int(bg.sum()) // 256,
        "contaminated_tiles": tiles,
        "bg_coverage": float(bg.mean()),
    }


def evaluate(root, role):
    from .review import reference

    pool, index, base = cohort(root)
    version = recipe()
    dest = base / "predictions" / version
    refroot = base / "references"
    lock = base / "selection.json"
    if role == "verify":
        if not lock.is_file():
            raise ValueError(
                "complete tuning reference review and lock the method before verification"
            )
        frozen = json.loads(lock.read_text())
        if frozen["recipe"] != version or frozen["cohort"] != index["fingerprint"]:
            raise ValueError("tuning selection does not match verification recipe")
    cases = [c for c in index["cases"] if c["role"] == role]
    per_case = []
    refs = {}
    for c in cases:
        sid = c["id"]
        mp = dest / sid
        meta = checked_prediction(mp, pool[sid]["sha256"])
        ref, digest = reference(refroot / sid, c, index["fingerprint"], meta["size"])
        refs[sid] = digest
        for m in METHODS:
            s = scores(read_mask(mp / (m + ".png")), ref, read_mask(mp / (m + "-bg.png")))
            per_case.append(dict(id=sid, joint=c["joint"], method=m, **s))
    summary = {}
    for m in METHODS:
        rows = [r for r in per_case if r["method"] == m]
        values = {
            k: float(np.mean([r[k] for r in rows]))
            for k in ("iou", "dice", "recall", "boundary_f1", "bg_coverage")
        }
        sums = {
            k: sum(r[k] for r in rows)
            for k in (
                "catastrophic",
                "fallback",
                "bg_pixels",
                "bg_contaminated",
                "bg_tiles",
                "contaminated_tiles",
            )
        }
        summary[m] = dict(
            **values,
            **sums,
            n=len(rows),
            background_in_foreground=float(
                np.mean([r["background_in_foreground"] for r in rows if not r["fallback"]])
            )
            if not all(r["fallback"] for r in rows)
            else None,
            images_with_bg=sum(r["bg_tiles"] > 0 for r in rows),
            images_with_contamination=sum(r["contaminated_tiles"] > 0 for r in rows),
            pixel_contamination=sums["bg_contaminated"] / sums["bg_pixels"]
            if sums["bg_pixels"]
            else None,
            tile_contamination=sums["contaminated_tiles"] / sums["bg_tiles"]
            if sums["bg_tiles"]
            else None,
        )
    report = {
        "role": role,
        "recipe": version,
        "cohort": index["fingerprint"],
        "references": refs,
        "summary": summary,
        "cases": per_case,
    }
    if role == "verify":
        recommendation = frozen["method"]
        result = summary[recommendation]
        report["selected_on_tune"] = recommendation
        # Explicit engineering criteria set prior to verification. All fallbacks
        # count as catastrophic here even though classification retains them.
        report["verified"] = (
            result["catastrophic"] / len(cases) <= 0.05
            and result["recall"] >= 0.95
            and result["boundary_f1"] >= 0.80
            and result["images_with_contamination"] == 0
            and result["images_with_bg"] / len(cases) >= 0.9
        )
    out = base / "scores" / (role + "-" + fingerprint(report)[:16] + ".json")
    out.parent.mkdir(exist_ok=True)
    if not out.exists():
        with out.open("x") as f:
            f.write(canonical(report))
    return report


def select(root):
    report = evaluate(root, "tune")
    _pool, index, base = cohort(root)
    summary = report["summary"]

    def rank(m):
        s = summary[m]
        return (
            s["catastrophic"],
            s["images_with_contamination"],
            -s["images_with_bg"],
            -s["recall"],
            -s["boundary_f1"],
            -s["iou"],
            m,
        )

    record = {
        "method": min(METHODS, key=rank),
        "recipe": report["recipe"],
        "cohort": index["fingerprint"],
        "tune_sha256": fingerprint(report),
    }
    target = base / "selection.json"
    if target.exists() and json.loads(target.read_text()) != record:
        raise ValueError("existing method lock differs; a new verification protocol is required")
    if not target.exists():
        with target.open("x") as f:
            f.write(canonical(record))
    return record


def cache_view(original, mask, bg):
    """Native color crop and aligned supports plus geometry back to the source."""
    rgb = np.asarray(srgb(original))
    h, w = rgb.shape[:2]
    if mask is None or not mask.any():
        return (
            Image.fromarray(rgb),
            (0, 0, w, h),
            np.zeros(bg.shape, bool),
            np.zeros(bg.shape, bool),
        )
    x0, y0, x1, y1 = bbox(mask)
    sx, sy = w / mask.shape[1], h / mask.shape[0]
    margin = 0.10 * max((x1 - x0) * sx, (y1 - y0) * sy)
    box = (
        max(0, int(np.floor(x0 * sx - margin))),
        max(0, int(np.floor(y0 * sy - margin))),
        min(w, int(np.ceil(x1 * sx + margin))),
        min(h, int(np.ceil(y1 * sy + margin))),
    )
    return Image.fromarray(rgb).crop(box), box, mask, bg


def export_views(directory, original, mask, bg):
    crop, box, mask, bg = cache_view(original, mask, bg)
    crop.save(directory / "crop.png")
    pixels = np.asarray(crop)
    Image.fromarray(padded(pixels, 512, 128)).save(directory / "padded.png")
    # Map the full-view binary support to native source pixels before cropping.
    x0, y0, x1, y1 = box
    support = resize_mask(mask, (original.height, original.width))[y0:y1, x0:x1]
    isolated = np.where(support[:, :, None], pixels, 128).astype("uint8") if mask.any() else pixels
    Image.fromarray(padded(isolated, 512, 128)).save(directory / "isolated.png")
    occupancy = padded(support.astype("uint8") * 255, 512, 0)
    Image.fromarray(occupancy).save(directory / "padded_support.png")
    save_mask(directory / "mask.png", mask)
    save_mask(directory / "background.png", bg)
    return box


def cache_selected(root, device):
    verified = evaluate(root, "verify")
    method = verified["selected_on_tune"]
    pool, index, base = cohort(root)
    version = verified["recipe"]
    dest = root / "data/preprocessed/segmentation_v1" / version / method
    sam = SamPredictor(root, device) if method in ("hybrid", "sam21") else None
    failures = 0
    for sid, row in pool.items():
        target = dest / row["sha256"]
        if not target.exists():
            raw = oriented(root, row)
            view = comparison_image(raw)
            cached = base / "predictions" / version / sid
            if cached.exists():
                record = checked_prediction(cached, row["sha256"])["methods"][method]
                reason = record["reason"]
                mask = read_mask(cached / (method + ".png")) if not reason else None
                bg = read_mask(cached / (method + "-bg.png"))
            else:
                mask, reason = predict(raw, view, [method], sam)[method]
                bg = background_region(np.asarray(view), mask)
            with bundle(target) as tmp:
                box = export_views(tmp, raw, mask, bg)
                (tmp / "geometry.json").write_text(
                    canonical(
                        {
                            "raw_sha256": row["sha256"],
                            "id": sid,
                            "method": method,
                            "recipe": version,
                            "box": box,
                            "native_size": raw.size,
                            "mask_size": view.size,
                            "reason": reason,
                            "files": {p.name: file_hash(p) for p in tmp.iterdir()},
                        }
                    )
                )
        record = json.loads((target / "geometry.json").read_text())
        if record["raw_sha256"] != row["sha256"] or any(
            file_hash(target / k) != v for k, v in record["files"].items()
        ):
            raise ValueError("invalid selected cache")
        failures += bool(record["reason"])
    return {
        "directory": str(dest),
        "samples": len(pool),
        "fallbacks": failures,
        "passed_verification_criteria": verified["verified"],
        "cohort": index["fingerprint"],
    }


def preview(root):
    """Private tuning counts and observed challenge examples; verification stays blinded."""
    pool, index, base = cohort(root)
    version = recipe()
    pred = base / "predictions" / version
    challenge = [sid for sid in pool if sid.startswith(KNOWN)]
    tuning = [c["id"] for c in index["cases"] if c["role"] == "tune"]
    counts = {m: {"proposals": 0, "fallbacks": 0, "with_background": 0} for m in METHODS}
    for sid in tuning:
        meta = checked_prediction(pred / sid, pool[sid]["sha256"])
        for m, stats in meta["methods"].items():
            counts[m]["proposals"] += int(stats["pixels"] > 0)
            counts[m]["fallbacks"] += int(stats["pixels"] == 0)
            counts[m]["with_background"] += int(stats["bg_pixels"] > 0)
    target = base / "preview" / version
    if not target.exists():
        with bundle(target) as tmp:
            for sid in [tuning[0], *challenge]:
                raw = oriented(root, pool[sid])
                for m in METHODS:
                    mask = read_mask(pred / sid / (m + ".png"))
                    bg = read_mask(pred / sid / (m + "-bg.png"))
                    sample = tmp / sid / m
                    sample.mkdir(parents=True)
                    box = export_views(sample, raw, mask, bg)
                    (sample / "geometry.json").write_text(
                        canonical(
                            {
                                "native_box": box,
                                "sample_id": sid,
                                "method": m,
                                "status": "unverified_prediction",
                                "fallback": not mask.any(),
                                "raw_sha256": pool[sid]["sha256"],
                                "recipe": version,
                            }
                        )
                    )
            (tmp / "coverage.json").write_text(
                canonical(
                    {
                        "tuning_images": len(tuning),
                        "methods": counts,
                        "examples": [tuning[0], *challenge],
                        "cohort": index["fingerprint"],
                        "recipe": version,
                    }
                )
            )
    return {"tuning_images": len(tuning), "coverage": counts, "directory": str(target)}
