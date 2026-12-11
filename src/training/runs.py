"""Local run identity, atomic artifacts, restricted checkpoint loading."""

import ast
import hashlib
import importlib.metadata as md
import json
import os
import platform
import random
import re
import subprocess
import tempfile
import uuid
from contextlib import contextmanager
from datetime import UTC, datetime
from pathlib import Path

import numpy as np
import torch
from filelock import FileLock

from ..config import Config
from ..data.native import VIEWS
from ..models.registry import ENCODERS
from ..schema import canonical, confined, file_hash, fingerprint, vocabulary


def utc():
    return datetime.now(UTC).isoformat()


@contextmanager
def atomic(path):
    fd, name = tempfile.mkstemp(dir=path.parent)
    os.close(fd)
    temp = Path(name)
    try:
        yield temp
        os.replace(temp, path)
    finally:
        temp.unlink(missing_ok=True)


def put_json(path, data):
    with atomic(path) as tmp:
        tmp.write_text(canonical(data), encoding="utf-8")


def state(run, status, **detail):
    event = dict(status=status, at=utc(), **detail)
    log = confined(run, "events.json")
    events = json.loads(log.read_text()) if log.exists() else []
    put_json(log, [*events, event])
    put_json(run / "state.json", event)


def rng_state():
    algo, keys, pos, gauss, cached = np.random.get_state()
    return {
        "python": random.getstate(),
        "numpy": [algo, keys.tolist(), pos, gauss, cached],
        "torch": torch.get_rng_state(),
        "cuda": torch.cuda.get_rng_state_all() if torch.cuda.is_initialized() else [],
    }


def restore_rng(s):
    random.setstate(s["python"])
    algo, keys, pos, gauss, cached = s["numpy"]
    np.random.set_state((algo, np.array(keys, dtype=np.uint32), pos, gauss, cached))
    torch.set_rng_state(s["torch"])
    if s["cuda"]:
        torch.cuda.set_rng_state_all(s["cuda"])


def git_info():
    cwd = Path(__file__).resolve().parent

    def git(*args):
        return subprocess.check_output(["git", *args], cwd=cwd, stderr=subprocess.DEVNULL)

    try:
        top = Path(git("rev-parse", "--show-toplevel").decode().strip())
        status = git("status", "--porcelain=v1", "-z")
        digest = hashlib.sha256(git("diff", "--binary", "HEAD"))
        for path in sorted(
            git("ls-files", "--full-name", "--others", "--exclude-standard", "-z", ":/").split(
                b"\0"
            )
        ):
            if path:
                digest.update(path + b"\0" + file_hash(top / os.fsdecode(path)).encode())
        return {
            "revision": git("rev-parse", "HEAD").decode().strip(),
            "dirty": bool(status),
            "changes_sha256": digest.hexdigest(),
        }
    except (OSError, subprocess.CalledProcessError):
        return {"revision": "unavailable"}


def runtime_versions():
    return {
        name: md.version(name)
        for name in (
            "torch",
            "torchvision",
            "timm",
            "numpy",
            "pillow",
            "pillow-heif",
            "pydantic",
            "scikit-learn",
            "opencv-python-headless",
            "matplotlib",
        )
    }


def prediction_abi(source, cfg):
    # Track the active reader/encoder math without coupling predictions to CLI,
    # plotting, extra registered encoders, unrelated source files or comments.
    files = [
        "schema.py",
        "data/images.py",
        "data/datasets.py",
        "data/transforms.py",
        "models/classifier.py",
    ]
    if cfg.data.view in VIEWS:
        files.extend(["data/native.py", "data/offline.py"])
    if cfg.model.variant != "A0":
        files.append("models/seedra.py")
    return fingerprint(
        {p: ast.dump(ast.parse((source / p).read_text()), include_attributes=False) for p in files}
    )


def identity(cfg, manifest, split, root=None, dry=False):
    source = Path(__file__).resolve().parents[1]
    source_hash = fingerprint(
        {p.relative_to(source).as_posix(): file_hash(p) for p in source.rglob("*.py")}
    )
    cache = None
    if cfg.data.view in VIEWS:
        from ..data.offline import load_index, record_dir

        folder = record_dir(root, cfg.data.cache_version)
        if dry and not (folder / "index.json").is_file():
            cache = "pending_manual_preprocessing"
        else:
            index = load_index(root, cfg)
            if index["manifest"] != manifest or index["split"] != split:
                raise ValueError("native cache does not match the training protocol")
            cache = fingerprint(index)
    versions = runtime_versions()
    return {
        "schema": 3,
        "native_cache": cache,
        "prediction_contract": "canonical_named_logits_v1",
        "config": cfg.model_dump(),
        "implementation": source_hash,
        "prediction_abi": prediction_abi(source, cfg),
        "versions": versions,
        "prediction_runtime": {
            k: versions[k]
            for k in (
                "torch",
                "torchvision",
                "timm",
                "numpy",
                "pillow",
                "pillow-heif",
                "opencv-python-headless",
            )
        },
        "protocol_constants": {
            "optimizer": "AdamW",
            "gradient_clip": cfg.training.clip,
            "selection": "val.macro_f1_all",
            "tie": "exact_accuracy_then_earliest",
            "normalization": [
                list(ENCODERS[cfg.model.name].mean),
                list(ENCODERS[cfg.model.name].std),
            ],
            "geometry": "native_png_neutral_v1"
            if cfg.data.view in VIEWS
            else "raw_fixture_neutral_v1",
        },
        "manifest": manifest,
        "split": split,
        "labels": vocabulary(cfg.model.attributes),
        "source_labels": vocabulary(),
        "encoder": ENCODERS[cfg.model.name].weights,
    }


def create(root, cfg, ident):
    rid = f"{fingerprint(ident)[:12]}-{uuid.uuid4().hex[:12]}"
    run = run_path(root, rid)
    run.mkdir(parents=True)
    directory = confined(root, f"models/{cfg.model.name}/{rid}")
    directory.mkdir(parents=True)
    device = cfg.training.device
    meta = {
        "identity": ident,
        "id": rid,
        "created": utc(),
        "fingerprint": fingerprint(ident),
        "checkpoints": {
            role: str((directory / (role + ".pt")).relative_to(root).as_posix())
            for role in ("best", "last")
        },
        "environment": {
            "python": platform.python_version(),
            "platform": platform.platform(),
            "versions": runtime_versions(),
            "device": device,
            "precision": cfg.training.precision,
            "cuda_build": torch.version.cuda,
            "gpu": torch.cuda.get_device_name() if device == "cuda" else None,
            "threads": torch.get_num_threads(),
            "git": git_info(),
        },
    }
    import zipfile

    source = Path(__file__).resolve().parents[1]
    with zipfile.ZipFile(run / "source.zip", "x", zipfile.ZIP_DEFLATED) as snapshot:
        for p in sorted(source.rglob("*.py")):
            snapshot.write(p, p.relative_to(source))
    if cfg.model.pretrained:
        tag = ENCODERS[cfg.model.name].weights
        meta["pretrained"] = json.loads(
            confined(root, f"outputs/pretrained/{tag}/provenance.json").read_text()
        )
    put_json(run / "metadata.json", meta)
    state(run, "created")
    return run, meta


def run_path(root, rid):
    if not re.fullmatch(r"[0-9a-f]{12}-[0-9a-f]{12}", rid):
        raise ValueError("invalid run id")
    return confined(root, "outputs/runs/" + rid)


def get(root, rid):
    run = run_path(root, rid)
    meta = json.loads(confined(run, "metadata.json").read_text())
    ident = meta["identity"]
    if (
        meta["id"] != rid
        or fingerprint(ident) != meta["fingerprint"]
        or not rid.startswith(meta["fingerprint"][:12])
    ):
        raise ValueError("invalid run metadata")
    cfg = Config.model_validate(ident["config"], strict=True)
    if meta["checkpoints"] != {
        role: f"models/{cfg.model.name}/{rid}/{role}.pt" for role in ("last", "best")
    }:
        raise ValueError("invalid checkpoint locations")
    return run, meta, cfg


def lock(run):
    return FileLock(str(run / ".writer.lock"), timeout=0)


def save(root, meta, role, model, **extra):
    path = confined(root, meta["checkpoints"][role])
    payload = dict(
        schema=1,
        id=meta["id"],
        role=role,
        identity=meta["identity"],
        model=model.state_dict(),
        **extra,
    )
    with atomic(path) as tmp:
        torch.save(payload, tmp)
        digest = file_hash(tmp)
        if role == "last":
            put_json(run_path(root, meta["id"]) / "pending_epoch.json", {"last": digest})
    return digest


def verified_checkpoint(root, meta, role, recover=False):
    path = confined(root, meta["checkpoints"][role])
    run = run_path(root, meta["id"])
    allowed = set()
    records = ["artifacts.json"]
    if recover and role == "last":
        records.append("pending_epoch.json")
    for name in records:
        index = confined(run, name)
        if index.exists():
            allowed.add(json.loads(index.read_text()).get(role))
    if file_hash(path) not in allowed:
        raise ValueError("checkpoint digest mismatch")
    return path


def load_checkpoint(root, meta, role, model, recover=False):
    path = verified_checkpoint(root, meta, role, recover)
    value = torch.load(path, map_location="cpu", weights_only=True)
    if (
        value.get("schema") != 1
        or value.get("id") != meta["id"]
        or value.get("role") != role
        or value.get("identity") != meta["identity"]
    ):
        raise ValueError("incompatible checkpoint identity")
    model.load_state_dict(value["model"], strict=True)
    return value
