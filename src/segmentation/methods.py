"""Five frozen, annotation-independent foreground proposals."""

import math

import cv2
import numpy as np

from ..data.evidence import edge_mask
from ..schema import file_hash

METHODS = ("sobel", "lab", "grabcut", "sam21", "hybrid")
REVISION = "ee5bba1d82bb8749febdf90f45e84b687142ba03"
SAM_FILES = {
    "model.safetensors": "0a4067b11ce1e23d5229203f11c718a823060d15a4b23fa2372a7d4b77cbbc60",
    "config.json": "97ff9f65b76d107acda4247885f0a5555d0048850ae3c5f97183df289aaecde9",
    "preprocessor_config.json": "6ebf229ee259368ce4a8d4f2fe893a72b053023710853e257253939e601f583d",
    "processor_config.json": "f8a68e865cfad115c1c2763f3d93eca7b1c622da06da2a9273eb437fb2389b6d",
}


def check_weights(directory):
    for name, digest in SAM_FILES.items():
        if file_hash(directory / name) != digest:
            raise ValueError("SAM model or processor identity mismatch: " + name)


def resize_mask(mask, shape):
    return cv2.resize(
        mask.astype("uint8"), (shape[1], shape[0]), interpolation=cv2.INTER_NEAREST
    ).astype(bool)


def components(binary):
    height, width = binary.shape
    count, labels, stats, centers = cv2.connectedComponentsWithStats(binary.astype("uint8"))
    proposals = []
    for idx in range(1, count):
        x, y, w, h, area = stats[idx]
        fraction = area / (height * width)
        if not 0.002 <= fraction <= 0.72 or min(w, h) / max(w, h) < 0.18:
            continue
        # Pieces intersecting the image boundary are unsafe for isolation.
        if x < 2 or y < 2 or x + w > width - 2 or y + h > height - 2:
            continue
        fill = area / (w * h)
        if fill < 0.22:
            continue
        cx, cy = centers[idx] / [width, height]
        score = (
            math.sqrt(fraction)
            * math.sqrt(fill)
            * math.exp(-2 * ((cx - 0.5) ** 2 + (cy - 0.5) ** 2))
        )
        proposals.append((score, idx))
    if not proposals:
        return None
    return labels == max(proposals)[1]


def appearance(rgb):
    lab = cv2.cvtColor(rgb.astype(np.float32) / 255, cv2.COLOR_RGB2LAB)
    h, w = lab.shape[:2]
    # Interior edge strips avoid using a thin photographic frame as the entire color model.
    strips = [lab[int(h * f), ::4] for f in (0.08, 0.16, 0.84, 0.92)]
    strips += [lab[::4, int(w * f)] for f in (0.08, 0.16, 0.84, 0.92)]
    background = np.concatenate(strips)
    median = np.median(background, axis=0)
    scale = np.maximum(np.median(abs(background - median), axis=0) * 1.4826, [6, 3, 3])
    return np.sqrt(np.square((lab - median) / scale).sum(2))


def lab_mask(rgb):
    distance = appearance(rgb)
    smooth = cv2.GaussianBlur(np.clip(distance * 14, 0, 255).astype("uint8"), (5, 5), 0)
    level, _ = cv2.threshold(smooth, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    initial = (smooth > max(24, 0.85 * level)).astype("uint8")
    closed = cv2.morphologyEx(
        initial, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7))
    )
    selected = components(closed)
    if selected is None:
        return None
    # Interior markings and damaged areas belong to the same object.
    contours, _ = cv2.findContours(
        selected.astype("uint8"), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
    )
    filled = np.zeros_like(initial)
    cv2.drawContours(filled, contours, -1, 1, cv2.FILLED)
    return filled.astype(bool)


def grab_mask(rgb):
    h, w = rgb.shape[:2]
    dx, dy = max(1, w // 9), max(1, h // 9)
    labels = np.zeros((h, w), np.uint8)
    bg, fg = np.zeros((1, 65), float), np.zeros((1, 65), float)
    cv2.setRNGSeed(20261212)
    cv2.grabCut(rgb, labels, (dx, dy, w - 2 * dx, h - 2 * dy), bg, fg, 5, cv2.GC_INIT_WITH_RECT)
    return components((labels & 1) > 0)


def bbox(mask):
    x, y, w, h = cv2.boundingRect(mask.astype("uint8"))
    return x, y, x + w, y + h


def background_region(rgb, mask):
    """Only complete flat 16x16 observed tiles outside a margin-expanded box."""
    result = np.zeros(rgb.shape[:2], bool)
    if mask is None or not mask.any():
        return result
    h, w = result.shape
    x0, y0, x1, y1 = bbox(mask)
    margin = max(16, round(0.20 * max(x1 - x0, y1 - y0)))
    eligible = appearance(rgb) < 2.8
    eligible[max(0, y0 - margin) : y1 + margin, max(0, x0 - margin) : x1 + margin] = False
    # Avoid the outermost frame and mixed/high-gradient tiles.
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY).astype("float32")
    gradient = cv2.magnitude(cv2.Sobel(gray, -1, 1, 0), cv2.Sobel(gray, -1, 0, 1))
    for y in range(16, h - 31, 16):
        for x in range(16, w - 31, 16):
            tile = np.s_[y : y + 16, x : x + 16]
            if eligible[tile].all() and gradient[tile].mean() < 65:
                result[tile] = True
    return result


class SamPredictor:
    def __init__(self, root, device):
        import torch
        from transformers import Sam2Model, Sam2Processor

        directory = root / "outputs/pretrained/sam2.1-hiera-small"
        check_weights(directory)
        self.device = device
        self.processor = Sam2Processor.from_pretrained(directory, local_files_only=True)
        self.model = Sam2Model.from_pretrained(directory, local_files_only=True).to(device).eval()
        self.torch = torch

    def image(self, img):
        self.size = img.size
        data = self.processor(images=img, return_tensors="pt").to(self.device)
        with self.torch.inference_mode():
            self.embeddings = self.model.get_image_embeddings(data.pixel_values)

    def masks(self, **prompts):
        w, h = self.size
        inputs = self.processor(original_sizes=[[h, w]], return_tensors="pt", **prompts).to(
            self.device
        )
        with self.torch.inference_mode():
            outputs = self.model(
                image_embeddings=self.embeddings,
                multimask_output=True,
                **{k: v for k, v in inputs.items() if k.startswith("input_")},
            )
        logits = outputs.pred_masks[0].detach().float().cpu().numpy()
        scores = outputs.iou_scores[0].detach().float().cpu().numpy()
        for plane, score in zip(logits.reshape(-1, *logits.shape[-2:]), scores.flatten()):
            if score < 0.55:
                continue
            # The HF processor resizes the input to a square. Map logits back to its original aspect.
            mask = cv2.resize(plane, (w, h), interpolation=cv2.INTER_LINEAR) > 0
            yield mask, float(score)

    def segment(self, proposal=None):
        w, h = self.size
        if proposal is None:
            points = [
                [[[float(x * w), float(y * h)]] for x in np.linspace(0.12, 0.88, 7)]
                for y in np.linspace(0.12, 0.88, 7)
            ]
            batches = [
                {"input_points": [row], "input_labels": [[[1]] * len(row)]} for row in points
            ]
        else:
            x, y, x1, y1 = bbox(proposal)
            pad = max(4, round(0.12 * max(x1 - x, y1 - y)))
            batches = [
                {
                    "input_boxes": [
                        [[max(0, x - pad), max(0, y - pad), min(w, x1 + pad), min(h, y1 + pad)]]
                    ]
                }
            ]
        best_score, best = -1, None
        for batch in batches:
            for mask, score in self.masks(**batch):
                clean = components(mask)
                if clean is None or clean.sum() < 0.8 * mask.sum():
                    continue
                x, y, x1, y1 = bbox(clean)
                if proposal is None:
                    cx, cy = (x1 + x) / (2 * w), (y1 + y) / (2 * h)
                    score += 0.14 * math.sqrt(clean.mean()) - 0.40 * (
                        (cx - 0.5) ** 2 + (cy - 0.5) ** 2
                    )
                else:
                    iou = (clean & proposal).sum() / (clean | proposal).sum()
                    if iou < 0.25:
                        continue
                    score += 0.5 * iou
                if score > best_score:
                    best_score, best = score, clean
        return best


def predict(original, view, methods, sam=None):
    rgb = np.asarray(view)
    masks = {}
    reasons = {}
    if "sobel" in methods or "hybrid" in methods:
        mask, reason = edge_mask(original)
        masks["sobel"] = resize_mask(mask, rgb.shape) if mask is not None else None
        reasons["sobel"] = reason
    if "lab" in methods or "hybrid" in methods:
        masks["lab"] = lab_mask(rgb)
    if "grabcut" in methods:
        masks["grabcut"] = grab_mask(rgb)
    if any(m in methods for m in ("sam21", "hybrid")):
        sam.image(view)
    if "sam21" in methods:
        masks["sam21"] = sam.segment()
    if "hybrid" in methods:
        proposal = masks["lab"]
        if proposal is None and masks["sobel"] is not None:
            proposal = components(masks["sobel"])
        masks["hybrid"] = sam.segment(proposal) if proposal is not None else None
    return {
        m: (masks[m], reasons.get(m) or ("no_admissible_specimen" if masks[m] is None else ""))
        for m in methods
    }
