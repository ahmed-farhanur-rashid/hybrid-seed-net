"""One aspect-preserving spatial transform for native RGB and aligned soft supports."""

import math
import random

import numpy as np
import torch
from PIL import Image, ImageOps
from torchvision.transforms.functional import normalize, pil_to_tensor

from ..models.registry import ENCODERS
from .native import NEUTRAL


def tensors(image, regions, record, cfg, train=False):
    data = cfg.data
    w, h = image.size
    if regions.size != image.size:
        raise ValueError("misaligned region map")
    horizontal = train and random.random() < data.flip_h
    vertical = train and random.random() < data.flip_v
    angle = random.uniform(-data.rotation, data.rotation) if train and data.rotation else 0.0
    shrink = random.uniform(1 - data.scale, 1) if train and data.scale else 1.0
    size = data.size
    sine, cosine = abs(math.sin(math.radians(angle))), abs(math.cos(math.radians(angle)))
    limit = size - 4 if angle else size
    ratio = shrink * limit / max(w * cosine + h * sine, w * sine + h * cosine)
    dims = (max(1, round(w * ratio)), max(1, round(h * ratio)))
    dx = random.uniform(-1, 1) * data.translation * size if train and data.translation else 0.0
    dy = random.uniform(-1, 1) * data.translation * size if train and data.translation else 0.0

    def project(plane, rgb=False):
        fill = (NEUTRAL,) * 3 if rgb else 0
        out = plane.resize(dims, Image.Resampling.LANCZOS if rgb else Image.Resampling.BOX)
        if horizontal:
            out = ImageOps.mirror(out)
        if vertical:
            out = ImageOps.flip(out)
        if angle:
            out = out.rotate(
                angle,
                Image.Resampling.BICUBIC if rgb else Image.Resampling.BILINEAR,
                expand=True,
                fillcolor=fill,
            )
        padx, pady = size - out.width, size - out.height
        if min(padx, pady) < 0:
            raise ValueError("augmentation canvas would clip the source")
        left = round(min(padx, max(0, padx / 2 + dx)))
        top = round(min(pady, max(0, pady / 2 + dy)))
        canvas = Image.new(plane.mode, (size, size), fill)
        canvas.paste(out, (left, top))
        return pil_to_tensor(canvas).float() / 255

    rgb = project(image, True)
    labels = np.asarray(regions)
    boundary, interior = [
        project(Image.fromarray((labels == k).astype("uint8") * 255)) for k in (1, 2)
    ]
    content = project(Image.new("L", image.size, 255))
    interior = torch.minimum(interior, (content - boundary).clamp_min(0))
    boundary = torch.minimum(boundary, content)
    spec = ENCODERS[cfg.model.name]
    rel = bool(data.background_descriptors and record["color_valid"][1])
    return {
        "image": normalize(rgb, spec.mean, spec.std),
        "content": content,
        "boundary": boundary,
        "interior": interior,
        "support": boundary + interior,
        "color_abs": torch.tensor(record["color_abs"], dtype=torch.float32),
        "color_rel": torch.tensor(record["color_rel"] if rel else [0.0] * 4, dtype=torch.float32),
        "color_valid": torch.tensor([record["color_valid"][0], rel], dtype=torch.bool),
        "mask_valid": record["color_valid"][0],
        "fallback": record["reason"],
    }
