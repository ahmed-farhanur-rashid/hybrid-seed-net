"""Two synthetic CUDA optimizer steps, one per encoder. No filesystem artifacts."""

import json
import time

import torch

from hybridseednet.config import Config
from hybridseednet.models.classifier import Classifier
from hybridseednet.training.engine import epoch_pass, initialize


def main():
    if not torch.cuda.is_available():
        raise SystemExit("CUDA unavailable")
    results = []
    for name in ("resnet18", "deit_small_patch16_224"):
        started = time.monotonic()
        cfg = Config.model_validate(
            {
                "model": {"name": name, "mode": "joint_aux"},
                "training": {"device": "cuda", "precision": "bf16", "batch": 2},
            }
        )
        initialize(cfg)
        model = Classifier(cfg).cuda()
        optimizer = torch.optim.AdamW(model.parameters(), lr=cfg.training.lr)
        batch = {
            "image": torch.randn(2, 3, 224, 224),
            "joint": torch.tensor([0, 7]),
            "attributes": {a: torch.tensor([0, 1]) for a in cfg.model.attributes},
            "sample_id": ["synthetic-a", "synthetic-b"],
            "fallback": ["", ""],
        }
        torch.cuda.reset_peak_memory_stats()
        stats = epoch_pass(model, [batch], cfg, None, optimizer)
        torch.cuda.synchronize()
        results.append(
            {
                "model": name,
                "steps": 1,
                "seconds": time.monotonic() - started,
                "loss": stats["loss"],
                "peak_allocated_bytes": torch.cuda.max_memory_allocated(),
            }
        )
        del model, optimizer
    print(
        json.dumps(
            {
                "device": torch.cuda.get_device_name(),
                "capability": torch.cuda.get_device_capability(),
                "torch": str(torch.__version__),
                "precision": "bf16",
                "runs": results,
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
