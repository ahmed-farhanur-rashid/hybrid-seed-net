"""Content decoding and label-independent representations."""

from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageOps
from pillow_heif import register_heif_opener

register_heif_opener()


def decode(path: Path):
    with path.open("rb") as stream:
        magic = stream.read(4)
    if path.suffix.lower() == ".dng" and magic[:2] in (b"II", b"MM"):
        try:
            import rawpy
        except ImportError as exc:
            raise ValueError("TIFF/DNG container requires optional rawpy decoder") from exc
        with rawpy.imread(str(path)) as raw:
            return Image.fromarray(raw.postprocess(use_camera_wb=True)), "DNG"
    with Image.open(path) as source:
        fmt = source.format
        source.load()
        img = ImageOps.exif_transpose(source)
        if img.mode in ("RGBA", "LA") or "transparency" in img.info:
            rgba = img.convert("RGBA")
            img = Image.alpha_composite(Image.new("RGBA", rgba.size, "white"), rgba)
        return img.convert("RGB"), fmt


def foreground(img):
    # Fit background color to the border. Reject masks that consume the border,
    # are tiny, or have multiple comparably large foreground components.
    thumb = img.copy()
    thumb.thumbnail((512, 512))
    lab = cv2.cvtColor(np.asarray(thumb), cv2.COLOR_RGB2LAB).astype(np.float32)
    edge = np.concatenate([lab[0], lab[-1], lab[:, 0], lab[:, -1]])
    distance = np.linalg.norm(lab - np.median(edge, axis=0), axis=2).clip(0, 255).astype("uint8")
    _, mask = cv2.threshold(distance, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8))
    count, components, stats, _ = cv2.connectedComponentsWithStats(mask)
    if count <= 1:
        return None, "no_component"
    order = np.argsort(stats[1:, cv2.CC_STAT_AREA])[::-1] + 1
    chosen = components == order[0]
    border = np.concatenate([chosen[0], chosen[-1], chosen[:, 0], chosen[:, -1]])
    if (
        not 0.015 <= chosen.mean() <= 0.85
        or border.mean() > 0.12
        or (len(order) > 1 and stats[order[1], -1] > 0.25 * stats[order[0], -1])
    ):
        return None, "ambiguous_mask"
    return Image.fromarray(chosen.astype("uint8") * 255).resize(
        img.size, Image.Resampling.NEAREST
    ), ""


def representation(img, view):
    if view == "rgb":
        return img, ""
    if view == "grayscale":
        return ImageOps.grayscale(img).convert("RGB"), ""
    mask, failure = foreground(img)
    if failure:
        return img, failure
    if view == "crop":
        left, top, right, bottom = mask.getbbox()
        margin = max(2, round(0.1 * max(right - left, bottom - top)))
        return img.crop(
            (
                max(0, left - margin),
                max(0, top - margin),
                min(img.width, right + margin),
                min(img.height, bottom + margin),
            )
        ), ""
    if view == "background":
        mask = ImageOps.invert(mask)
    return Image.composite(img, Image.new("RGB", img.size), mask), ""


def letterbox(img, size):
    return ImageOps.pad(img, (size, size), method=Image.Resampling.BILINEAR, color=(0, 0, 0))


def phash(img):
    gray = np.asarray(img.convert("L").resize((32, 32), Image.Resampling.LANCZOS), dtype=np.float32)
    low = cv2.dct(gray)[:8, :8].flatten()
    return np.packbits(low > np.median(low[1:])).tobytes().hex()


def cached_view(root, row, cfg):
    """Optional per-sample immutable derived cache, also recording fallback."""
    import json
    import shutil

    from ..schema import canonical, confined, file_hash, fingerprint
    from .manifest import bundle

    recipe = {
        "algorithm": 1,
        "view": cfg.data.view,
        "size": cfg.data.size,
        "pad": "black",
        "filter": "bilinear",
    }
    target = confined(root, f"data/preprocessed/{fingerprint(recipe)}/{row['sha256']}")
    raw = confined(confined(root, cfg.data.raw), row["relative_path"])
    if file_hash(raw) != row["sha256"]:
        raise ValueError("source content changed")
    if not target.exists():
        if shutil.disk_usage(root).free < 4 * cfg.data.size**2 + 2**20:
            raise OSError("insufficient cache space")
        try:
            with bundle(target) as stage:
                img, _ = decode(raw)
                img, reason = representation(img, cfg.data.view)
                letterbox(img, cfg.data.size).save(stage / "image.png")
                (stage / "lineage.json").write_text(
                    canonical(
                        {
                            "raw": row["sha256"],
                            "recipe": recipe,
                            "output": file_hash(stage / "image.png"),
                            "fallback": reason,
                        }
                    )
                )
        except OSError:
            if not target.is_dir():
                raise
    lineage = json.loads((target / "lineage.json").read_text())
    if (
        lineage["raw"] != row["sha256"]
        or lineage["recipe"] != recipe
        or lineage["output"] != file_hash(target / "image.png")
    ):
        raise ValueError("invalid cached artifact")
    return target
