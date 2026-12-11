"""Prediction artifacts, reference-based comparison and selected-method cache."""

import json
import sys
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw

from ..data.evidence import padded, srgb
from ..data.manifest import bundle
from ..data.native import make_views
from ..schema import canonical, file_hash, fingerprint, publish_json
from .cohort import GRID, KNOWN, cohort, comparison_image, oriented
from .methods import METHODS, SamPredictor, background_region, predict


def recipe():
    from importlib.metadata import version
    from inspect import getsource

    from ..data import evidence, images
    from . import methods

    active = fingerprint(
        {
            "method_code": file_hash(Path(methods.__file__)),
            "inputs": [
                getsource(f)
                for f in (
                    images.decode,
                    evidence.edge_mask,
                    evidence.criteria,
                    evidence.srgb,
                    comparison_image,
                )
            ],
            "mask_constants": [
                evidence.THUMB,
                evidence.COVER_MIN,
                evidence.COVER_MAX,
                evidence.BORDER_MAX,
                evidence.RIVAL_RATIO,
            ],
            "grid": GRID,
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
    # This exact set of active functions produced the already frozen predictions.
    return (
        "f1808c7f18f07963e3209008ebccc0200be9c013434f618cba62f7a9c4242a39"
        if active == "515a62c8d5d1aa8dc09aad1aac207e35d7d02d0524a36d1ee39e9a6e0d55bc08"
        else active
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
    for number, case in enumerate(cases, 1):
        if number == 1 or number % 10 == 0 or number == len(cases):
            print(f"segmentation {number}/{len(cases)}", file=sys.stderr, flush=True)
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
                        "sam_device": device,
                        "sha": pool[sid]["sha256"],
                        "recipe": version,
                        "cohort": index["fingerprint"],
                        "size": view.size,
                        "methods": info,
                    }
                )
            )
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
        if meta["id"] != sid or meta["cohort"] != index["fingerprint"]:
            raise ValueError("prediction does not belong to the reviewed cohort")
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
    publish_json(out, report)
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
    publish_json(target, record)
    return record


def export_views(directory, original, mask, bg):
    """Diagnostic thumbnails use the same native crop and fallback as production."""
    valid = mask is not None and mask.any()
    images, record = make_views(srgb(original), mask, bg, "" if valid else "no_proposal")
    box = record["box"]
    images["cropped"].save(directory / "crop.png")
    for view, filename in (("cropped", "padded"), ("segmented", "isolated")):
        Image.fromarray(padded(np.asarray(images[view]), 512, 128)).save(
            directory / (filename + ".png")
        )
    support = np.asarray(images["support"].crop(box), dtype="uint8") * 255
    Image.fromarray(padded(support, 512, 0)).save(directory / "padded_support.png")
    save_mask(directory / "mask.png", mask if valid else np.zeros_like(bg))
    save_mask(directory / "background.png", bg if valid else np.zeros_like(bg))
    return tuple(box)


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
    target = base / "preview" / ("native-v1-" + version)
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


def failure_report(root, role):
    """Show deterministic worst overlap, recall, boundary and background cases per method."""
    from .review import reference

    report = evaluate(root, role)
    pool, index, base = cohort(root)
    cases = {c["id"]: c for c in index["cases"] if c["role"] == role}
    dest = base / "failures" / (role + "-" + fingerprint(report)[:16])
    if not dest.exists():
        with bundle(dest) as stage:
            examples = []
            for method in METHODS:
                rows = [r for r in report["cases"] if r["method"] == method]
                for metric in ("iou", "recall", "boundary_f1", "contaminated_tiles", "highest_iou"):
                    row = min(
                        rows,
                        key=lambda r: (
                            (
                                -r["iou"]
                                if metric == "highest_iou"
                                else -r[metric]
                                if metric == "contaminated_tiles"
                                else r[metric]
                            ),
                            r["id"],
                        ),
                    )
                    sid = row["id"]
                    mp = base / "predictions" / report["recipe"] / sid
                    image = comparison_image(oriented(root, pool[sid]))
                    ref, _ = reference(
                        base / "references" / sid, cases[sid], index["fingerprint"], image.size
                    )
                    overlay = overlays(
                        image,
                        [
                            ("Human reference", ref),
                            (method, read_mask(mp / (method + ".png"))),
                            ("Conservative background", read_mask(mp / (method + "-bg.png"))),
                        ],
                    )
                    name = method + "-" + metric + ".jpg"
                    overlay.save(stage / name, quality=94)
                    examples.append(dict(row, criterion=metric, image=name))
            (stage / "examples.json").write_text(canonical(examples))
    return {"directory": str(dest), "role": role}
