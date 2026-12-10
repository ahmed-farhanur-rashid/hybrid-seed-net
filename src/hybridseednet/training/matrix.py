"""Explicit sequential matrix with run and wall-clock caps."""

import time

import yaml
from pydantic import Field, PositiveInt

from ..config import Options, load
from ..schema import confined
from .engine import train


class Entry(Options):
    model_preset: str | None = None
    config: str | None = None
    overrides: list[str] = Field(default_factory=list)


class Matrix(Options):
    entries: list[Entry] = Field(min_length=1)
    seeds: list[int] = Field(min_length=1)
    max_runs: PositiveInt
    max_seconds: PositiveInt


def matrix(root, path, execute=False):
    spec = Matrix.model_validate(yaml.safe_load(confined(root, path).read_text()), strict=True)
    if len(spec.entries) * len(spec.seeds) > spec.max_runs:
        raise ValueError("matrix exceeds run cap")
    jobs = []
    seen = set()
    for entry in spec.entries:
        for seed in spec.seeds:
            cfg = load(
                root, entry.model_preset, entry.config, [*entry.overrides, f"training.seed={seed}"]
            )
            preview = train(root, cfg, dry=True)
            if preview["fingerprint"] in seen:
                raise ValueError("duplicate matrix identity")
            seen.add(preview["fingerprint"])
            jobs.append(
                (cfg, dict(preview, seed=seed, batch=cfg.training.batch, resolution=cfg.data.size))
            )
    if not execute:
        return {"max_seconds": spec.max_seconds, "runs": [p for _, p in jobs]}
    deadline = time.monotonic() + spec.max_seconds
    results = []
    for cfg, _ in jobs:
        if time.monotonic() >= deadline:
            raise TimeoutError("matrix time cap reached")
        results.append(train(root, cfg, deadline=deadline))
    return results
