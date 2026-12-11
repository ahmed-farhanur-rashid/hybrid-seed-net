"""Stable task vocabulary and artifact identities."""

import hashlib
import itertools
import json
import os
import tempfile
from pathlib import Path, PureWindowsPath

ATTRS = ("license_status", "crop_type", "quality")
VOCAB = dict(zip(ATTRS, (("licensed", "unlicensed"), ("kumra", "usta"), ("good", "bad"))))


def vocabulary(attrs=ATTRS):
    return {
        "attributes": list(attrs),
        "values": {a: list(VOCAB[a]) for a in attrs},
        "joint": list(map(list, itertools.product(*(VOCAB[a] for a in attrs)))),
    }


def joint_id(values, attrs=ATTRS):
    return vocabulary(attrs)["joint"].index(list(values))


def canonical(value):
    return json.dumps(
        value, ensure_ascii=False, sort_keys=True, separators=(",", ":"), allow_nan=False
    )


def fingerprint(value):
    return hashlib.sha256(canonical(value).encode()).hexdigest()


def file_hash(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def confined(root, relative):
    p = Path(relative)
    if (
        not p.parts
        or p.is_absolute()
        or PureWindowsPath(relative).drive
        or "\\" in str(relative)
        or ".." in p.parts
    ):
        raise ValueError(f"unsafe relative path {relative!r}")
    path = root / p
    if not path.resolve().is_relative_to(root.resolve()) or any(
        part.is_symlink() for part in (path, *path.parents) if part.is_relative_to(root)
    ):
        raise ValueError(f"symlink or escape: {path}")
    return path


def publish(path, write):
    """Create once with atomic link. Reuse identical orphan payloads after a crash."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=path.parent) as temp:
        write(temp)
        temp.flush()
        os.fsync(temp.fileno())
        try:
            os.link(temp.name, path)
        except FileExistsError:
            if file_hash(Path(temp.name)) != file_hash(path):
                raise ValueError(f"immutable artifact differs: {path}") from None


def publish_json(path, obj):
    publish(path, lambda stream: stream.write(canonical(obj).encode()))
