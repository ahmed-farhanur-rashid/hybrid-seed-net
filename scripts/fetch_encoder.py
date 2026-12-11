"""Fetch a single public encoder at an explicit revision and verify its LFS digest."""

import argparse
from pathlib import Path

import timm
from huggingface_hub import HfApi, hf_hub_download

from src.models.registry import ENCODERS
from src.schema import canonical, file_hash


def fetch(root, name, revision):
    tag = ENCODERS[name].weights
    pretrained = timm.get_pretrained_cfg(tag)
    info = HfApi().model_info(
        pretrained.hf_hub_id, revision=revision, files_metadata=True, token=False
    )
    artifact = next(s for s in info.siblings if s.rfilename == "model.safetensors")
    dest = root / "outputs/pretrained" / tag
    path = Path(
        hf_hub_download(info.id, artifact.rfilename, revision=info.sha, local_dir=dest, token=False)
    )
    sha = file_hash(path)
    if sha != artifact.lfs.sha256:
        raise ValueError("download SHA-256 disagrees with published LFS object")
    provenance = {
        "tag": tag,
        "revision": info.sha,
        "license": pretrained.license,
        "sha256": sha,
        "file": str(path.relative_to(root)),
        "source": "https://huggingface.co/" + info.id,
    }
    (dest / "provenance.json").write_text(canonical(provenance))
    return provenance


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", required=True, type=Path)
    parser.add_argument("--model", required=True, choices=list(ENCODERS))
    parser.add_argument("--revision", required=True)
    args = parser.parse_args()
    print(canonical(fetch(args.root.resolve(), args.model, args.revision)))
