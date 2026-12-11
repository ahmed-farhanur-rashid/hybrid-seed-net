"""Oriented specimen views, aligned region supports and measured photometry."""

import io

import cv2
import numpy as np
from PIL import ImageCms

COVER_MIN, COVER_MAX, BORDER_MAX, RIVAL_RATIO = 0.015, 0.85, 0.12, 0.25
THUMB = 512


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
