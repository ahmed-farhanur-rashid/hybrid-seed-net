"""Oriented specimen views, aligned region supports and measured photometry."""

import io
import shutil
from concurrent.futures import ProcessPoolExecutor
from functools import partial

import cv2
import numpy as np
from PIL import ImageCms

from ..schema import confined, file_hash
from .images import decode
from .manifest import bundle

RECIPE = "gradient_b_srgb_master512_v1"
MASTER = 512
COVER_MIN, COVER_MAX, BORDER_MAX, RIVAL_RATIO = 0.015, 0.85, 0.12, 0.25
THUMB = 512
PHOTOMETRY = "area_photometry_v1"


def edge_mask(img):
    """Edge-boundary foreground (method B).

    Color-gradient boundary: Gaussian-blurred RGB -> per-pixel Sobel magnitude
    (max over channels) -> Otsu binary -> morphological close -> flood fill of
    background from the image border through free space -> hole-filled largest
    component. Heavy blur suppresses the textured background that defeats plain
    Canny here. Same post-criteria as method A so success rates compare.
    """
    thumb = img.copy()
    thumb.thumbnail((THUMB, THUMB))
    rgb = np.asarray(thumb).astype(np.float32)
    blur = cv2.GaussianBlur(rgb, (11, 11), 0)
    gx = cv2.Sobel(blur, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(blur, cv2.CV_32F, 0, 1, ksize=3)
    magnitude = np.hypot(gx, gy).max(axis=2)
    magnitude = cv2.normalize(magnitude, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)
    _, edges = cv2.threshold(magnitude, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    closed = cv2.morphologyEx(edges, cv2.MORPH_CLOSE, np.ones((15, 15), np.uint8), iterations=2)
    free = cv2.bitwise_not(closed)
    count, labels = cv2.connectedComponents(free, connectivity=8)
    if count <= 1:
        return None, "no_component"
    touching = set(np.unique(np.concatenate([labels[0], labels[-1], labels[:, 0], labels[:, -1]])))
    touching.discard(0)
    if not touching:
        return None, "no_component"
    fg = ~np.isin(labels, list(touching))
    contours, _ = cv2.findContours(fg.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        return None, "no_component"
    filled = np.zeros(fg.shape, np.uint8)
    cv2.drawContours(filled, contours, -1, 1, -1)
    filled = filled.astype(bool)
    total, components, stats, _ = cv2.connectedComponentsWithStats(filled.astype(np.uint8))
    if total <= 1:
        return None, "no_component"
    order = np.argsort(stats[1:, cv2.CC_STAT_AREA])[::-1] + 1
    chosen = components == order[0]
    reason = criteria(chosen, total, components, stats, order)
    if reason:
        return None, reason
    return chosen, ""


def criteria(chosen, total, components, stats, order):
    border = np.concatenate([chosen[0], chosen[-1], chosen[:, 0], chosen[:, -1]])
    cover = chosen.mean()
    if not COVER_MIN <= cover <= COVER_MAX:
        return "coverage_out_of_range"
    if border.mean() > BORDER_MAX:
        return "border_consumed"
    if (
        len(order) > 1
        and stats[order[1], cv2.CC_STAT_AREA] > RIVAL_RATIO * stats[order[0], cv2.CC_STAT_AREA]
    ):
        return "rival_component"
    return ""


def outside_mask(mask):
    y, x = np.where(mask)
    radius = max(1, round(0.02 * max(np.ptp(x) + 1, np.ptp(y) + 1)))
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * radius + 1,) * 2)
    return cv2.dilate(mask.astype("uint8"), kernel) == 0


def photometry(rgb, mask):
    floats = rgb.astype(np.float32) / 255
    lab = cv2.cvtColor(floats, cv2.COLOR_RGB2LAB) / np.array([100, 128, 128], np.float32)
    channels = np.dstack((lab, cv2.cvtColor(floats, cv2.COLOR_RGB2HSV)[..., 1]))
    valid = mask is not None
    if valid:
        bg = outside_mask(mask)
        fg = channels[mask]
        a = np.r_[fg.mean(0), fg.std(0)]
        rel = bg.mean() >= 0.01
        r = fg.mean(0) - channels[bg].mean(0) if rel else np.zeros(4)
    else:
        bg = np.ones(rgb.shape[:2], bool)
        a, r, rel = np.zeros(8), np.zeros(4), False
    # Corners are the failed-mask fallback. A false foreground selection can
    # contaminate even a complete patch outside the accepted mask.
    side = 16
    patches = []
    h, w = bg.shape
    positions = (
        [(y, x) for y in range(0, h - side + 1, side) for x in range(0, w - side + 1, side)]
        if valid
        else [(0, 0), (0, w - side), (h - side, 0), (h - side, w - side)]
    )
    for y, x in positions:
        if y >= 0 and x >= 0 and bg[y : y + side, x : x + side].all():
            patches.append(channels[y : y + side, x : x + side].reshape(-1, 4))
    patch = np.concatenate(patches) if patches else None
    background = np.r_[patch.mean(0), patch.std(0)] if patch is not None else np.full(8, np.nan)
    return a.astype("float32"), r.astype("float32"), np.array([valid, rel]), background


def padded(array, size, fill):
    h, w = array.shape[:2]
    scale = size / max(h, w)
    rw, rh = max(1, round(w * scale)), max(1, round(h * scale))
    resized = cv2.resize(
        array, (rw, rh), interpolation=cv2.INTER_AREA if scale <= 1 else cv2.INTER_LINEAR
    )
    result = np.full((size, size, *array.shape[2:]), fill, dtype=array.dtype)
    y, x = (size - rh) // 2, (size - rw) // 2
    result[y : y + rh, x : x + rw] = resized
    return result


def srgb(image):
    icc = image.info.get("icc_profile")
    if icc:
        image = ImageCms.profileToProfile(
            image,
            ImageCms.ImageCmsProfile(io.BytesIO(icc)),
            ImageCms.createProfile("sRGB"),
            outputMode="RGB",
        )
    return image


def color_thumbnail(image, area):
    thumb = image.copy()
    thumb.thumbnail((512, 512))
    if area:
        return cv2.resize(np.asarray(image), thumb.size, interpolation=cv2.INTER_AREA)
    return np.asarray(thumb)


def make_master(image, *, area=True):
    mask, reason = edge_mask(image)
    image = srgb(image)
    rgb = color_thumbnail(image, area)
    th, tw = rgb.shape[:2]
    a, r, pvalid, bg = photometry(rgb, mask)
    full = np.asarray(image)
    h, w = full.shape[:2]
    diagnostic = np.full(6, np.nan, dtype=np.float32)
    if mask is None:
        cropped = full
        regional = np.zeros((h, w, 2), np.uint8)
    else:
        dist = cv2.distanceTransform(mask.astype(np.uint8), cv2.DIST_L2, cv2.DIST_MASK_PRECISE)
        band = mask & (dist <= 0.25 * dist.max())
        regs = np.stack([band, mask & ~band], axis=-1).astype(np.uint8) * 255
        rows, cols = np.where(mask)
        x0, y0 = int(cols.min() * w / tw), int(rows.min() * h / th)
        x1, y1 = (
            int(np.ceil((cols.max() + 1) * w / tw)),
            int(np.ceil((rows.max() + 1) * h / th)),
        )
        margin = max(1, round(0.1 * max(x1 - x0, y1 - y0)))
        ys = slice(max(0, y0 - margin), min(h, y1 + margin))
        xs = slice(max(0, x0 - margin), min(w, x1 + margin))
        cropped = full[ys, xs]
        regional = cv2.resize(regs, (w, h), interpolation=cv2.INTER_NEAREST)[ys, xs]
        contours, _ = cv2.findContours(
            mask.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
        )
        c = max(contours, key=cv2.contourArea)
        area = cv2.contourArea(c)
        gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
        diagnostic = np.array(
            [
                mask.mean(),
                (x1 - x0) / max(1, y1 - y0),
                area / max(1, (np.ptp(rows) + 1) * (np.ptp(cols) + 1)),
                4 * np.pi * area / max(1, cv2.arcLength(c, True) ** 2),
                gray[mask].std(),
                cv2.Laplacian(gray, cv2.CV_32F)[mask].var(),
            ]
        )
    isolated = (
        np.where(regional.any(2)[..., None], cropped, 128).astype("uint8")
        if mask is not None
        else cropped
    )

    def content(view):
        return padded(np.ones(view.shape[:2], np.uint8) * 255, MASTER, 0)

    return {
        "full": padded(full, MASTER, 128),
        "crop": padded(cropped, MASTER, 128),
        "isolated": padded(isolated, MASTER, 128),
        "regions": padded(regional, MASTER, 0),
        "content": content(cropped),
        "full_content": content(full),
        "color_abs": a,
        "color_rel": r,
        "color_valid": pvalid,
        "background": bg,
        "shape_texture": diagnostic,
        "reason": np.array(reason),
    }


def cache_dir(root, row):
    return confined(root, f"data/preprocessed/{RECIPE}/{row['sha256']}")


def descriptor_dir(root, row):
    return cache_dir(root, row) / PHOTOMETRY


def prepare_one(row, root, raw):
    target = cache_dir(root, row)
    descriptor = descriptor_dir(root, row)
    if not target.exists() or not descriptor.exists():
        path = confined(raw, row["relative_path"])
        if file_hash(path) != row["sha256"]:
            raise ValueError("raw hash differs from audited bytes")
        image, _ = decode(path)
        if not target.exists():
            with bundle(target) as stage:
                np.savez(stage / "master.npz", **make_master(image, area=False))
                (stage / "sha256").write_text(file_hash(stage / "master.npz"))
        if not descriptor.exists():
            # Reuse immutable RGB planes and masks. Only color measurements
            # need a new version for exact area resampling.
            mask, _ = edge_mask(image)
            a, r, valid, background = photometry(color_thumbnail(srgb(image), True), mask)
            with bundle(descriptor) as stage:
                np.savez(
                    stage / "values.npz",
                    color_abs=a,
                    color_rel=r,
                    color_valid=valid,
                    background=background,
                )
                (stage / "sha256").write_text(file_hash(stage / "values.npz"))
    size = 0
    for directory, name in ((target, "master.npz"), (descriptor, "values.npz")):
        path = directory / name
        if (directory / "sha256").read_text() != file_hash(path):
            raise ValueError("corrupt cached master or descriptor")
        size += path.stat().st_size
    return size


def prepare_development(root, cfg, workers):
    from .splits import read_split

    rows, m, _, _ = read_split(root, cfg)
    selected = [r for r in rows if m.get(r["sample_id"]) in ("train", "val")]
    estimate = len(selected) * MASTER**2 * 14
    if shutil.disk_usage(root).free < estimate:
        raise OSError("insufficient free space for development masters")
    cv2.setNumThreads(1)
    job = partial(prepare_one, root=root, raw=confined(root, cfg.data.raw))
    with ProcessPoolExecutor(max_workers=workers) as pool:
        sizes = list(pool.map(job, selected, chunksize=4))
    return {
        "samples": len(selected),
        "bytes": sum(sizes),
        "recipe": RECIPE,
        "photometry": PHOTOMETRY,
    }
