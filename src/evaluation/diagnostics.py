"""Bounded diagnostics and classical controls fit exclusively on training rows."""

import uuid

import cv2
import numpy as np
import torch
from PIL import Image, ImageDraw
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from ..data.datasets import Samples
from ..data.images import decode, foreground, letterbox
from ..data.manifest import bundle, write_csv
from ..data.splits import read_split, train_subset
from ..models.registry import ENCODERS
from ..schema import canonical, confined, file_hash, joint_id
from .metrics import classification
from .report import predict_batch, restore


def features(img, kind):
    small = img.copy()
    small.thumbnail((256, 256))
    rgb = np.asarray(small)
    if kind == "color":
        values = []
        for space in (
            rgb,
            cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV),
            cv2.cvtColor(rgb, cv2.COLOR_RGB2LAB),
        ):
            values.extend(np.concatenate([space.mean((0, 1)), space.std((0, 1))]))
        return values, ""
    mask, reason = foreground(small)
    if reason:
        return None, reason
    m = np.asarray(mask)
    contours, _ = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    c = max(contours, key=cv2.contourArea)
    _x, _y, w, h = cv2.boundingRect(c)
    area = cv2.contourArea(c)
    perimeter = cv2.arcLength(c, True)
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    texture = cv2.Laplacian(gray, cv2.CV_32F)[m > 0]
    return [
        area / m.size,
        w / h,
        area / (w * h),
        4 * np.pi * area / max(1, perimeter**2),
        float(gray[m > 0].std()),
        float(texture.var()),
    ], ""


def classical(root, cfg, kind):
    rows, m, manifest, split = read_split(root, cfg)
    train = train_subset(
        [r for r in rows if m.get(r["sample_id"]) == "train"],
        cfg.training.train_fraction,
        cfg.split.seed,
    )
    val = [r for r in rows if m.get(r["sample_id"]) == "val"]
    failures = {}

    def extract(records):
        x, y, ids = [], [], []
        for r in records:
            path = confined(confined(root, cfg.data.raw), r["relative_path"])
            if file_hash(path) != r["sha256"]:
                raise ValueError("source hash mismatch")
            img, _ = decode(path)
            f, reason = features(img, kind)
            if reason:
                failures[r["sample_id"]] = reason
                f = [np.nan] * 6
            x.append(f)
            y.append(joint_id([r[a] for a in cfg.model.attributes], cfg.model.attributes))
            ids.append(r["sample_id"])
        return x, y, ids

    tx, ty, tids = extract(train)
    vx, vy, vids = extract(val)
    if len(set(ty)) != 2 ** len(cfg.model.attributes) or not vids:
        raise ValueError(f"insufficient class coverage after extraction: {failures}")
    pipeline = make_pipeline(
        SimpleImputer(strategy="median", keep_empty_features=True),
        StandardScaler(),
        LogisticRegression(max_iter=500, random_state=cfg.training.seed),
    )
    pipeline.fit(tx, ty)
    pred = pipeline.predict(vx).tolist()
    dest = confined(root, "outputs/reports/" + kind + "-" + uuid.uuid4().hex[:12])
    with bundle(dest) as stage:
        results = {
            "control": kind,
            "attributes": cfg.model.attributes,
            "manifest": manifest,
            "split": split,
            "train_ids": tids,
            "val_ids": vids,
            "failures": failures,
            "config": cfg.model_dump(),
            "scaler_mean": pipeline[1].mean_.tolist(),
            "metrics": classification(vy, pred, 2 ** len(cfg.model.attributes)),
        }
        (stage / "control.json").write_text(canonical(results))
        write_csv(
            stage / "predictions.csv",
            [{"sample_id": i, "truth": t, "prediction": p} for i, t, p in zip(vids, vy, pred)],
        )
    return dest.relative_to(root).as_posix()


def cam_image(model, x, index, layer, batch=None):
    acts = []
    handle = model.encoder.get_submodule(layer).register_forward_hook(
        lambda module, args, out: acts.append(out)
    )
    try:
        outputs = model(x, batch)
        if "joint" in outputs:
            score = outputs["joint"][0, index]
        else:
            logits = list(outputs.values())
            score = sum(
                v.log_softmax(1)[0, (index >> (len(logits) - 1 - i)) & 1]
                for i, v in enumerate(logits)
            )
        grad = torch.autograd.grad(score, acts[0])[0]
        heat = (acts[0] * grad.mean((2, 3), keepdim=True)).sum(1)[0].detach().relu().cpu().numpy()
        heat = heat / max(heat.max(), 1e-12)
        return Image.fromarray((heat * 255).astype("uint8")).resize((x.shape[-1], x.shape[-2]))
    finally:
        handle.remove()


def inspect_errors(root, rid, limit=8, cam=False):
    if not 1 <= limit <= 16:
        raise ValueError("limit must be between 1 and 16")
    run, _, cfg, rows, m, model, _ = restore(root, rid)
    spec = ENCODERS[cfg.model.name]
    if cam and not spec.cam:
        raise ValueError("Grad-CAM unavailable for this encoder")
    dest = confined(run, "diagnostics/" + uuid.uuid4().hex[:12])
    selected = []
    tiles = []
    candidates = sorted(
        (r for r in rows if m.get(r["sample_id"]) == "val"), key=lambda r: r["sample_id"]
    )
    from torch.utils.data import default_collate

    subset = Samples(root, cfg, candidates[: 8 * limit], "val")
    for i, r in enumerate(subset.rows):
        batch = default_collate([subset[i]])
        reason = batch["fallback"][0]
        x = batch["image"].to(cfg.training.device)
        with torch.no_grad():
            pred = predict_batch(model, x, cfg, batch)[0]["prediction"]
        truth = joint_id([r[a] for a in cfg.model.attributes], cfg.model.attributes)
        if pred == truth:
            continue
        shown = (
            x[0].cpu() * torch.tensor(spec.std)[:, None, None]
            + torch.tensor(spec.mean)[:, None, None]
        ).clamp(0, 1)
        tile = Image.fromarray((shown.permute(1, 2, 0).numpy() * 255).astype("uint8"))
        if cam:
            tile = Image.blend(
                tile, cam_image(model, x, pred, spec.cam, batch).convert("RGB"), 0.45
            )
        tiles.append(letterbox(tile, 144))
        selected.append(
            {
                "sample_id": r["sample_id"],
                "relative_path": r["relative_path"],
                "truth": truth,
                "prediction": pred,
                "fallback": reason,
            }
        )
        if len(selected) == limit:
            break
    with bundle(dest) as stage:
        (stage / "samples.json").write_text(canonical(selected))
        if tiles:
            sheet = Image.new(
                "RGB", (min(4, len(tiles)) * 144, ((len(tiles) + 3) // 4) * 168), "white"
            )
            draw = ImageDraw.Draw(sheet)
            for i, tile in enumerate(tiles):
                x, y = i % 4 * 144, i // 4 * 168
                sheet.paste(tile, (x, y))
                r = selected[i]
                draw.text((x, y + 145), f"true {r['truth']}   pred {r['prediction']}", fill="black")
            sheet.save(stage / "errors.png")
    return str(dest)
