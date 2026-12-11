"""Explicit sequential experiment suites, previews and checkpoint-aware restart."""

import json
import sys
import time
from collections import defaultdict

import yaml
from filelock import FileLock
from pydantic import Field, PositiveInt

from ..config import Options, load
from ..schema import confined, fingerprint
from . import runs
from .engine import train


class Entry(Options):
    label: str = ""
    stage: str = "main"
    seeds: list[int] | None = Field(None, min_length=1)
    model_preset: str | None = None
    config: str | None = None
    overrides: list[str] = Field(default_factory=list)


class Matrix(Options):
    entries: list[Entry] = Field(min_length=1)
    seeds: list[int] = Field(min_length=1)
    max_runs: PositiveInt
    max_seconds: PositiveInt


def status(root):
    entries = []
    for path in sorted(confined(root, "outputs/runs").glob("*/metadata.json")):
        run, meta, cfg = runs.get(root, path.parent.name)
        state = (
            json.loads((run / "state.json").read_text())
            if (run / "state.json").exists()
            else {"status": "created"}
        )
        hist = (
            json.loads((run / "history.json").read_text())
            if (run / "history.json").exists()
            else []
        )
        entries.append(
            {
                "id": meta["id"],
                "model": cfg.model.name,
                "view": cfg.data.view,
                "seed": cfg.training.seed,
                "epochs": len(hist),
                "status": state["status"],
                "fingerprint": meta["fingerprint"],
                "resumable": confined(root, meta["checkpoints"]["last"]).is_file(),
            }
        )
    return entries


def matrix(root, path, execute=False, allow_weights=False, stage=None):
    spec = Matrix.model_validate(yaml.safe_load(confined(root, path).read_text()), strict=True)
    if sum(len(e.seeds or spec.seeds) for e in spec.entries) > spec.max_runs:
        raise ValueError("matrix exceeds run cap")
    jobs = []
    seen = set()
    for entry in spec.entries:
        if stage and entry.stage != stage:
            continue
        for seed in entry.seeds or spec.seeds:
            cfg = load(
                root, entry.model_preset, entry.config, [*entry.overrides, f"training.seed={seed}"]
            )
            preview = train(root, cfg, dry=True)
            if preview["fingerprint"] in seen:
                raise ValueError("duplicate matrix identity")
            seen.add(preview["fingerprint"])
            jobs.append(
                (
                    cfg,
                    dict(
                        preview,
                        label=entry.label,
                        stage=entry.stage,
                        seed=seed,
                        model=cfg.model.name,
                        variant=cfg.model.variant,
                        view=cfg.data.view,
                        batch=cfg.training.batch,
                        resolution=cfg.data.size,
                    ),
                )
            )
    if not jobs:
        raise ValueError("no matching suite entries")
    if not execute:
        return {"max_seconds": spec.max_seconds, "runs": [p for _, p in jobs]}
    lockdir = confined(root, "outputs/suites")
    lockdir.mkdir(parents=True, exist_ok=True)
    results = []
    with FileLock(str(lockdir / (fingerprint(spec.model_dump()) + ".lock")), timeout=0):
        existing = defaultdict(list)
        for r in status(root):
            existing[r["fingerprint"]].append(r)
        deadline = time.monotonic() + spec.max_seconds
        for i, (cfg, preview) in enumerate(jobs, 1):
            print(
                f"{i}/{len(jobs)} {preview['label']} seed {cfg.training.seed}",
                file=sys.stderr,
                flush=True,
            )
            matches = existing[preview["fingerprint"]]
            done = next((r for r in matches if r["status"] == "completed"), None)
            if done:
                results.append({"id": done["id"], "status": "already completed"})
                continue
            if time.monotonic() >= deadline:
                raise TimeoutError("matrix time cap reached")
            resume = next((r["id"] for r in reversed(matches) if r["resumable"]), None)
            results.append(
                train(root, cfg, resume=resume, allow_weights=allow_weights, deadline=deadline)
            )
    return results
