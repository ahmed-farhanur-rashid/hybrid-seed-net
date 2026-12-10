"""Manifest-backed tensors, geometric transforms and seeded partition loaders."""

import random
from collections import Counter

import numpy as np
import torch
from PIL import ImageOps
from torch.utils.data import DataLoader, Dataset, WeightedRandomSampler
from torchvision.transforms.functional import normalize, pil_to_tensor

from ..models.registry import ENCODERS
from ..schema import VOCAB, confined, file_hash, joint_id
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
    def __init__(self, root, cfg, rows, partition):
        self.raw = confined(root, cfg.data.raw)
        self.rows = rows
        self.cfg = cfg
        self.train = partition == "train"

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, i):
        row = self.rows[i]
        path = confined(self.raw, row["relative_path"])
        if file_hash(path) != row["sha256"]:
            raise ValueError(f"raw identity mismatch: {row['sample_id']}")
        img, _ = decode(path)
        x, reason = tensor_image(img, self.cfg, self.train)
        attrs = self.cfg.model.attributes
        return {
            "image": x,
            "sample_id": row["sample_id"],
            "path": row["relative_path"],
            "fallback": reason,
            "joint": joint_id([row[a] for a in attrs], attrs),
            "attributes": {a: VOCAB[a].index(row[a]) for a in attrs},
        }


def worker_seed(worker_id):
    seed = torch.initial_seed() % 2**32
    random.seed(seed)
    np.random.seed(seed)


def loader(root, cfg, rows, mapping, partition, epoch=0):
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
        Samples(root, cfg, subset, partition),
        batch_size=cfg.training.batch,
        shuffle=train and sampler is None,
        sampler=sampler,
        num_workers=cfg.training.workers,
        pin_memory=cfg.training.device == "cuda",
        worker_init_fn=worker_seed,
        generator=gen,
    )
