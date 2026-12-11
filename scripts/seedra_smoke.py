"""Bounded synthetic 384/512 stage, gradient and checkpoint verification."""

import argparse
import json
import tempfile
import time
from pathlib import Path

import torch

from src.config import Config
from src.models.classifier import Classifier, objective
from src.models.registry import ENCODERS
from src.training.engine import initialize


def smoke(root, weights, deterministic):
    modelcfg = {"name": "convnext_dino", "variant": "A6", "mode": "multi_task"}
    if weights:
        p = root / "outputs/pretrained" / ENCODERS[modelcfg["name"]].weights / "provenance.json"
        pin = json.loads(p.read_text())
        modelcfg.update(
            pretrained=True, weights_revision=pin["revision"], weights_sha256=pin["sha256"]
        )
    cfg = Config.model_validate(
        {
            "model": modelcfg,
            "data": {"size": 384, "view": "segmented"},
            "training": {"device": "cuda", "precision": "bf16", "deterministic": deterministic},
        }
    )
    initialize(cfg)
    model = Classifier(cfg, root=root, allow_weights=weights).cuda()
    observations = []
    for size, n in [(384, 2), (512, 1)]:
        x = torch.randn(n, 3, size, size, device="cuda")
        support = torch.zeros(n, 1, size, size, device="cuda")
        support[:, :, size // 8 : 7 * size // 8, size // 8 : 7 * size // 8] = 1
        interior = torch.zeros_like(support)
        interior[:, :, size // 4 : 3 * size // 4, size // 4 : 3 * size // 4] = 1
        b = {
            "support": support,
            "boundary": support - interior,
            "interior": interior,
            "content": torch.ones_like(support),
            "mask_valid": torch.ones(n, dtype=torch.bool),
            "color_valid": torch.ones(n, 2, dtype=torch.bool),
            "color_abs": torch.randn(n, 8),
            "color_rel": torch.randn(n, 4),
            "attributes": {a: torch.arange(n) % 2 for a in cfg.model.attributes},
        }
        model.eval()
        with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
            f, stages = model.encoder.forward_intermediates(x)
            expected = [
                (c, size // stride, size // stride)
                for c, stride in zip((128, 256, 512, 1024), (4, 8, 16, 32))
            ]
            assert [tuple(s.shape[1:]) for s in stages] == expected
            assert torch.equal(model.encoder.forward_head(f, pre_logits=True), model.encoder(x))
        del f, stages
        model.train()
        model.zero_grad(set_to_none=True)
        torch.cuda.reset_peak_memory_stats()
        start = time.monotonic()
        with torch.autocast("cuda", dtype=torch.bfloat16):
            out = model(x, b)
            loss = objective(out, b, cfg.model)
        loss.backward()
        assert all(
            p.grad is not None and p.grad.isfinite().all()
            for p in model.parameters()
            if p.requires_grad
        )
        torch.cuda.synchronize()
        observations.append(
            {
                "size": size,
                "batch": n,
                "grids": expected,
                "loss": loss.item(),
                "seconds": time.monotonic() - start,
                "peak_bytes": torch.cuda.max_memory_allocated(),
            }
        )
    model.eval()
    with (
        tempfile.TemporaryDirectory() as directory,
        torch.no_grad(),
        torch.autocast("cuda", dtype=torch.bfloat16),
    ):
        path = Path(directory) / "model.pt"
        ref = model(x, b)
        torch.save(model.state_dict(), path)
        model.load_state_dict(torch.load(path, weights_only=True, map_location="cpu"), strict=True)
        assert all(torch.equal(ref[k], v) for k, v in model(x, b).items())
    return {
        "gpu": torch.cuda.get_device_name(),
        "precision": "bf16",
        "deterministic": deterministic,
        "weights": modelcfg,
        "checkpoint_roundtrip": True,
        "observations": observations,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", required=True, type=Path)
    parser.add_argument("--weights", action="store_true")
    parser.add_argument("--speed-mode", action="store_true")
    args = parser.parse_args()
    result = smoke(args.root.resolve(), args.weights, not args.speed_mode)
    path = (
        args.root
        / "outputs/reports/phase_two"
        / ("pretrained_smoke.json" if args.weights else "synthetic_smoke.json")
    )
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        import uuid

        path = path.with_stem(path.stem + "-" + uuid.uuid4().hex[:8])
    with path.open("x") as f:
        json.dump(result, f, indent=2)
    print(json.dumps(dict(path=str(path), **result)))
