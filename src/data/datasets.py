"""Manifest-backed tensors, geometric transforms and seeded partition loaders."""

import random
from collections import Counter

import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset, WeightedRandomSampler

from ..schema import VOCAB, confined, file_hash, fingerprint, joint_id
from .images import decode, representation
from .native import VIEWS
from .offline import load_index, read_sample
from .splits import train_subset
from .transforms import tensors


def tensor_image(img, cfg, train=False):
    img, reason = representation(img, cfg.data.view)
    from PIL import Image

    blank = {
        "color_abs": [0.0] * 8,
        "color_rel": [0.0] * 4,
        "color_valid": [False, False],
        "reason": reason,
    }
    return tensors(img, Image.new("L", img.size), blank, cfg, train)["image"], reason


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
        self.index = load_index(root, cfg) if cfg.data.view in VIEWS else None

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, i):
        row = self.rows[i]
        if self.index is not None:
            image, regions, record = read_sample(self.root, self.cfg, row, self.index)
            inputs = tensors(image, regions, record, self.cfg, self.train)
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
