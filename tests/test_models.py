import pytest
import torch

from src.config import Config
from src.models.classifier import Classifier, objective, probabilities
from src.models.registry import ENCODERS


@pytest.mark.parametrize("name", list(ENCODERS))
def test_encoder(name):
    size = 224 if 224 in ENCODERS[name].sizes else 384
    cfg = Config.model_validate({"model": {"name": name}, "data": {"size": size}})
    model = Classifier(cfg)
    out = model(torch.randn(2, 3, size, size))
    assert out["joint"].shape == (2, 8)
    out["joint"].mean().backward()
    assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in model.parameters())


@pytest.mark.parametrize("mode", ["joint", "multi_task", "joint_aux"])
def test_formulations(mode):
    attrs = ["crop_type", "quality"]
    c = Config.model_validate(
        {
            "model": {
                "attributes": attrs,
                "mode": mode,
                "task_weights": None if mode == "joint" else [2, 1],
                "aux_scale": 2 if mode == "joint_aux" else 1,
            },
            "data": {"size": 64},
        }
    )
    out = Classifier(c)(torch.randn(2, 3, 64, 64))
    b = {
        "joint": torch.tensor([1, 3]),
        "attributes": {"crop_type": torch.tensor([0, 1]), "quality": torch.tensor([1, 1])},
    }
    ce = torch.nn.functional.cross_entropy
    expected = ce(out["joint"], b["joint"]) if mode != "multi_task" else 0
    if mode != "joint":
        expected += (
            c.model.aux_scale
            * (
                2 * ce(out[attrs[0]], b["attributes"][attrs[0]])
                + ce(out[attrs[1]], b["attributes"][attrs[1]])
            )
            / 3
        )
    loss = objective(out, b, c.model)
    assert torch.allclose(loss, expected)
    loss.backward()
    p = probabilities(out, attrs)
    assert p["joint"].shape == (2, 4) and torch.allclose(p["joint"].sum(1), torch.ones(2))
