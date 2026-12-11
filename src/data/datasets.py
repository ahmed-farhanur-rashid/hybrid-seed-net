"""Manifest-backed tensors, geometric transforms and seeded partition loaders."""

import random
from collections import Counter

import numpy as np
import torch
from PIL import ImageOps
from torch.utils.data import DataLoader, Dataset, WeightedRandomSampler
from torchvision.transforms.functional import normalize, pil_to_tensor

from ..models.registry import ENCODERS
from ..schema import VOCAB, confined, file_hash, fingerprint, joint_id
from .images import decode, letterbox, representation
from .splits import train_subset


def tensor_image(img, cfg, train=False):
    img, reason = representation(img, cfg.data.view)
    img = letterbox(img, cfg.data.size)
    if train:
        if random.random() < cfg.data.flip_h:
            img = ImageOps.mirror(img)
        if random.random() < cfg.data.flip_v:
            img = ImageOps.flip(img)
        if cfg.data.rotation:
            from PIL import Image

            img = img.rotate(
                random.uniform(-cfg.data.rotation, cfg.data.rotation),
                resample=Image.Resampling.BILINEAR,
            )
    x = pil_to_tensor(img).float().div_(255)
    spec = ENCODERS[cfg.model.name]
    return normalize(x, spec.mean, spec.std), reason


class Samples(Dataset):
    def __init__(self, root, cfg, rows, partition, access=None):
        if partition == "test":
            from .holdout import TestAccess

            if not isinstance(access, TestAccess) or access.holdout != fingerprint(
                sorted(r["sample_id"] for r in rows)
            ):
                raise ValueError("test dataset requires logged checkpoint access")
        self.root = root
        self.raw = confined(root, cfg.data.raw)
        self.rows = rows
        self.cfg = cfg
        self.partition = partition
        self.train = partition == "train"

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, i):
        row = self.rows[i]
        if self.cfg.data.view in ("isolated", "isolated_gray", "padded_crop", "full_frame"):
            from .evidence import cache_dir, descriptor_dir, make_master

            if self.partition == "test":
                path = confined(self.raw, row["relative_path"])
                if file_hash(path) != row["sha256"]:
                    raise ValueError("raw identity mismatch")
                image, _ = decode(path)
                inputs = master_tensors(make_master(image), self.cfg)
            else:
                with (
                    np.load(cache_dir(self.root, row) / "master.npz", allow_pickle=False) as master,
                    np.load(
                        descriptor_dir(self.root, row) / "values.npz", allow_pickle=False
                    ) as color,
                ):
                    inputs = master_tensors(master, self.cfg, self.train, color=color)
        else:
            path = confined(self.raw, row["relative_path"])
            if file_hash(path) != row["sha256"]:
                raise ValueError(f"raw identity mismatch: {row['sample_id']}")
            img, _ = decode(path)
            x, reason = tensor_image(img, self.cfg, self.train)
            inputs = {"image": x, "fallback": reason}
        attrs = self.cfg.model.attributes
        return {
            **inputs,
            "sample_id": row["sample_id"],
            "path": row["relative_path"],
            "joint": joint_id([row[a] for a in attrs], attrs),
            "attributes": {a: VOCAB[a].index(row[a]) for a in attrs},
        }


def worker_seed(worker_id):
    seed = torch.initial_seed() % 2**32
    random.seed(seed)
    np.random.seed(seed)


def loader(root, cfg, rows, mapping, partition, epoch=0, *, checkpoint_access=None):
    access = None
    if partition == "test":
        from .holdout import record_access

        if checkpoint_access is None:
            raise ValueError("confirmatory loader requires approved checkpoint")
        rid, checkpoint, split = checkpoint_access
        access = record_access(
            root,
            rid,
            checkpoint,
            split,
            fingerprint(sorted(i for i, part in mapping.items() if part == "test")),
        )
    train = partition == "train"
    subset = [r for r in rows if mapping.get(r["sample_id"]) == partition]
    if train:
        subset = train_subset(subset, cfg.training.train_fraction, cfg.split.seed)
    if not subset:
        raise ValueError(f"empty partition {partition}")
    gen = torch.Generator().manual_seed(cfg.training.seed + epoch)
    sampler = None
    if train and cfg.training.balanced_sampler:
        attrs = cfg.model.attributes
        labels = [tuple(r[a] for a in attrs) for r in subset]
        counts = Counter(labels)
        sampler = WeightedRandomSampler([1 / counts[k] for k in labels], len(labels), generator=gen)
    return DataLoader(
        Samples(root, cfg, subset, partition, access),
        batch_size=cfg.training.batch,
        shuffle=train and sampler is None,
        sampler=sampler,
        num_workers=cfg.training.workers,
        pin_memory=cfg.training.device == "cuda",
        worker_init_fn=worker_seed,
        generator=gen,
    )


def master_tensors(master, cfg, train=False, *, color=None):
    """Apply one shared spatial transform to RGB and all region occupancies."""
    import cv2

    if color is None:
        color = master
    view = cfg.data.view
    crop = view != "full_frame"
    source = "full" if not crop else ("crop" if view == "padded_crop" else "isolated")
    image = master[source]
    if view == "isolated_gray":
        gray = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY)
        image = np.repeat(gray[..., None], 3, axis=2)
    size = cfg.data.size
    image = cv2.resize(image, (size, size), interpolation=cv2.INTER_AREA)
    masks = (
        np.dstack(
            (
                master["regions"] if crop else np.zeros_like(master["regions"]),
                master["content" if crop else "full_content"],
            )
        ).astype(np.float32)
        / 255
    )
    masks = cv2.resize(masks, (size, size), interpolation=cv2.INTER_AREA)
    if train:
        for axis, prob in [(1, cfg.data.flip_h), (0, cfg.data.flip_v)]:
            if random.random() < prob:
                image, masks = np.flip(image, axis), np.flip(masks, axis)
        if cfg.data.rotation:
            angle = random.uniform(-cfg.data.rotation, cfg.data.rotation)
            rotation = cv2.getRotationMatrix2D(((size - 1) / 2, (size - 1) / 2), angle, 1)
            image = cv2.warpAffine(image, rotation, (size, size), borderValue=(128, 128, 128))
            masks = cv2.warpAffine(masks, rotation, (size, size), borderValue=0)
    x = torch.from_numpy(np.ascontiguousarray(image)).permute(2, 0, 1).float() / 255
    b, i, c = torch.from_numpy(np.ascontiguousarray(masks)).permute(2, 0, 1).split(1)
    spec = ENCODERS[cfg.model.name]
    return {
        "image": normalize(x, spec.mean, spec.std),
        "support": b + i,
        "boundary": b,
        "interior": i,
        "content": c,
        "color_abs": torch.from_numpy(color["color_abs"]),
        "color_rel": torch.from_numpy(color["color_rel"]),
        "color_valid": torch.from_numpy(color["color_valid"]),
        "mask_valid": bool(color["color_valid"][0]),
        "fallback": str(master["reason"]),
    }
