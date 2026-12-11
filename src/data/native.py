"""Lossless native representations and SEEDRA evidence from the frozen predicted mask."""

import io
import math

import cv2
import numpy as np
from PIL import Image, ImageCms, ImageOps

from ..segmentation.methods import bbox, resize_mask
from .evidence import srgb
from .images import decode

VIEWS = ("uncropped", "cropped", "segmented")
NEUTRAL = 128


def nclx_srgb(image, profile):
    """Convert decoded SDR RGB primaries/transfer. libheif handles YCbCr matrix and range."""
    p = int(profile["color_primaries"])
    t = int(profile["transfer_characteristics"])
    description = f"NCLX primaries={p}, transfer={t}, matrix={profile.get('matrix_coefficients')}, full_range={profile.get('full_range_flag')}"
    if p == 2 or t == 2:
        description += "; unspecified primaries or transfer assumed sRGB"
    # Linear source RGB -> linear sRGB, all D65 white (sRGB, BT.2020, Display P3).
    matrices = {
        9: [
            [1.660491, -0.587641, -0.072850],
            [-0.124550, 1.132900, -0.008350],
            [-0.018151, -0.100579, 1.118730],
        ],
        12: [[1.224940, -0.224940, 0], [-0.042057, 1.042057, 0], [-0.019638, -0.078636, 1.098274]],
    }
    if p not in (1, 2, 9, 12) or t not in (1, 2, 4, 5, 6, 8, 13, 14, 15):
        raise ValueError(
            f"unhandled color encoding requires an explicit sRGB rendering policy: {description}"
        )
    if p in (1, 2) and t in (2, 13):
        return image, description
    rgb = np.asarray(image)
    out = np.empty_like(rgb)
    for y in range(0, image.height, 128):
        encoded = rgb[y : y + 128].astype("float64") / 255
        if t in (2, 13):
            linear = np.where(
                encoded <= 0.04045, encoded / 12.92, ((encoded + 0.055) / 1.055) ** 2.4
            )
        elif t in (1, 6, 14, 15):
            alpha, beta = (1.0993, 0.0181) if t == 15 else (1.099, 0.018)
            linear = np.where(
                encoded < 4.5 * beta, encoded / 4.5, ((encoded + alpha - 1) / alpha) ** (1 / 0.45)
            )
        else:
            linear = encoded ** {4: 2.2, 5: 2.8, 8: 1.0}[t]
        if p in matrices:
            linear = linear @ np.asarray(matrices[p]).T
        linear = np.clip(linear, 0, 1)
        mapped = np.where(linear <= 0.0031308, 12.92 * linear, 1.055 * linear ** (1 / 2.4) - 0.055)
        out[y : y + 128] = np.rint(mapped * 255).astype("uint8")
    return Image.fromarray(out), description + "; converted to sRGB"


def decode_native(path):
    """Return the benchmark decoder output and color-managed, oriented native RGB."""
    original, fmt = decode(path)
    if fmt == "DNG":
        return original, original, "rawpy sRGB output"
    with Image.open(path) as source:
        profile = source.info.get("icc_profile")
        if not profile and source.info.get("nclx_profile"):
            image, description = nclx_srgb(original, source.info["nclx_profile"])
            return original, image, description
        if not profile:
            return original, original, "untagged; assumed sRGB"
        # For RGB/HEIF the audit decoder has already corrected orientation.
        if source.mode in ("RGB", "RGBA", "P"):
            original.info["icc_profile"] = profile
            return original, srgb(original), "embedded ICC converted to sRGB"
        converted = ImageCms.profileToProfile(
            ImageOps.exif_transpose(source),
            ImageCms.ImageCmsProfile(io.BytesIO(profile)),
            ImageCms.createProfile("sRGB"),
            outputMode="RGB",
        )
        return original, converted, "embedded ICC converted to sRGB"


def moments(rgb, fg, bg):
    """Accumulate Lab/S sufficient statistics in bounded memory at native resolution."""
    sums = np.zeros((2, 4))
    squares = np.zeros_like(sums)
    counts = np.zeros(2, np.int64)
    for start in range(0, rgb.shape[0], 128):
        stripe = slice(start, start + 128)
        pixels = rgb[stripe].astype("float32") / 255
        lab = cv2.cvtColor(pixels, cv2.COLOR_RGB2LAB) / np.array([100, 128, 128], np.float32)
        channels = np.dstack((lab, cv2.cvtColor(pixels, cv2.COLOR_RGB2HSV)[..., 1]))
        for j, mask in enumerate((fg, bg)):
            x = channels[mask[stripe]].astype(float)
            sums[j] += x.sum(0)
            squares[j] += (x * x).sum(0)
            counts[j] += len(x)
    mean = sums / np.maximum(1, counts[:, None])
    std = np.sqrt(np.maximum(0, squares / np.maximum(1, counts[:, None]) - mean**2))
    valid = bool(counts[0])
    relative = valid and counts[1] >= 0.01 * fg.size
    return {
        "color_abs": np.r_[mean[0], std[0]].tolist(),
        "color_rel": (mean[0] - mean[1]).tolist() if relative else [0.0] * 4,
        "color_valid": [valid, bool(relative)],
        "background": np.r_[mean[1], std[1]].tolist() if counts[1] else None,
    }


def make_views(image, mask, background, reason):
    rgb = np.asarray(image)
    h, w = rgb.shape[:2]
    ok = mask is not None and mask.any()
    if ok and (mask.shape != background.shape or (mask & background).any()):
        raise ValueError("incompatible foreground and background regions")
    if bool(reason) == bool(ok):
        raise ValueError("mask validity and fallback reason disagree")
    fg = resize_mask(mask, (h, w)) if ok else np.zeros((h, w), bool)
    bg = resize_mask(background, (h, w)) if ok else np.zeros_like(fg)
    box = (0, 0, w, h)
    bands = np.zeros((h, w), np.uint8)
    shape = None
    if ok:
        x, y, r, b = bbox(fg)
        margin = math.ceil(0.1 * max(r - x, b - y))
        box = (max(0, x - margin), max(0, y - margin), min(w, r + margin), min(h, b + margin))
        local = fg[y:b, x:r]
        distance = cv2.distanceTransform(
            np.pad(local.astype("uint8"), 1), cv2.DIST_L2, cv2.DIST_MASK_PRECISE
        )[1:-1, 1:-1]
        bands[y:b, x:r] = np.where(local, np.where(distance <= 0.25 * distance.max(), 1, 2), 0)
        contours, _ = cv2.findContours(
            local.astype("uint8"), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
        )
        contour = max(contours, key=cv2.contourArea)
        area = cv2.contourArea(contour)
        gray = cv2.cvtColor(rgb[y:b, x:r], cv2.COLOR_RGB2GRAY)
        shape = [
            float(fg.mean()),
            (r - x) / (b - y),
            area / local.size,
            4 * np.pi * area / max(1, cv2.arcLength(contour, True) ** 2),
            float(gray[local].std()),
            float(cv2.Laplacian(gray, cv2.CV_32F)[local].var()),
        ]
    x, y, r, b = box
    crop = rgb[y:b, x:r]
    images = {
        "uncropped": Image.fromarray(rgb),
        "cropped": Image.fromarray(crop),
        "segmented": Image.fromarray(np.where(fg[y:b, x:r, None], crop, NEUTRAL).astype("uint8")),
        "support": Image.fromarray(fg),
        "regions": Image.fromarray(bands),
        "background": Image.fromarray(bg),
    }
    features = (
        moments(rgb, fg, bg)
        if ok
        else {
            "color_abs": [0.0] * 8,
            "color_rel": [0.0] * 4,
            "color_valid": [False, False],
            "background": None,
        }
    )
    return images, dict(
        native_size=[w, h], box=list(box), reason=reason, shape_texture=shape, **features
    )
