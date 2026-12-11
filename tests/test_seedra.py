import numpy as np
import pytest
import torch
from PIL import Image, ImageDraw

from src.config import Config
from src.data.datasets import master_tensors
from src.data.evidence import make_master, photometry
from src.models.classifier import Classifier
from src.models.seedra import EvidenceReadout, local_deviation, moments, tail_mean


def batch(n, size):
    support = torch.ones(n, 1, size, size)
    band = support.clone()
    band[:, :, size // 4 : 3 * size // 4, size // 4 : 3 * size // 4] = 0
    return {
        "support": support,
        "boundary": band,
        "interior": support - band,
        "content": support,
        "mask_valid": torch.ones(n, dtype=torch.bool),
        "color_abs": torch.randn(n, 8),
        "color_rel": torch.randn(n, 4),
        "color_valid": torch.ones(n, 2, dtype=torch.bool),
    }


def config(variant):
    return Config.model_validate(
        {
            "model": {
                "name": "convnext_tiny",
                "mode": "multi_task",
                "width": 16,
                "variant": variant,
                "dropout": 0.0,
            },
            "data": {"view": "isolated", "size": 64},
        }
    )


def test_weighted_math():
    x = torch.tensor([[[[1.0, -2.0, 3.0], [0.0, 9.0, 4.0]]]])
    w = torch.tensor([[[[0.5, 0.0, 0.8], [0.8, 1.0, 0.2]]]])
    r, _v = local_deviation(x, w)
    for h in range(2):
        for k in range(3):
            m = w.sum() - w[0, 0, h, k]
            expected = x[0, 0, h, k] - ((x * w).sum() - w[0, 0, h, k] * x[0, 0, h, k]) / m
            assert torch.allclose(r[0, 0, h, k], expected, atol=2e-6)
    assert torch.allclose(local_deviation(x + 4, w)[0], r, atol=2e-6)
    assert r[0, 0, 1, 1] > 0 and r[0, 0, 0, 0] < 0
    assert torch.equal(local_deviation(-x, w)[0], -r)
    mu = (x * w).sum() / w.sum()
    refstd = (((x - mu).square() * w).sum() / w.sum() + 1e-6).sqrt()
    assert torch.allclose(moments(x, w)[0], torch.stack([mu, refstd])[None])
    z, _ = tail_mean(x, w, 4.0)
    ref = ((torch.exp(4 * x.double()) * w).sum() / w.sum()).log() / 4
    assert abs(z.item() - ref.item()) < 1e-5
    assert torch.equal(
        tail_mean(x.repeat(2, 1, 1, 2), w.repeat(2, 1, 1, 2), 4.0)[0], z.expand(2, 1)
    )
    assert torch.allclose(tail_mean(x, w, 0.005)[0], mu[None, None], atol=0.08)
    assert (
        abs(
            ((torch.exp(1e-8 * x.double()) * w.double()).sum() / w.double().sum()).log().item()
            / 1e-8
            - mu.item()
        )
        < 1e-5
    )
    assert torch.isfinite(tail_mean((x * 1000).bfloat16(), w, 16.0)[0]).all()
    value, ok = tail_mean(x, w * 0, 4.0)
    assert not ok.any() and torch.equal(value, torch.zeros_like(value))


@pytest.mark.parametrize(
    "variant",
    [
        "projected",
        "A1",
        "A2",
        "A3",
        "A4",
        "A5",
        "A6",
        "stage_queries",
        "stage_all",
        "spatial_queries",
        "simam",
    ],
)
def test_streams(variant):
    cfg = config(variant)
    d = cfg.model.width
    reader = EvidenceReadout(cfg.model, [8, 12, 16, 20], 24)
    sizes = [16, 8, 4, 2]
    maps = [torch.randn(2, ch, s, s, requires_grad=True) for ch, s in zip((8, 12, 16, 20), sizes)]
    b = batch(2, 64)
    native = torch.randn(2, 24, requires_grad=True)
    out = reader(maps, native, b)
    assert list(out) == cfg.model.attributes and all(v.shape == (2, 2) for v in out.values())
    sum(v.square().mean() for v in out.values()).backward()
    for name, p in reader.named_parameters():
        assert p.grad is not None and torch.isfinite(p.grad).all() and p.grad.abs().sum() > 0, name
    if variant in ("A5", "A6"):
        b["mask_valid"][:] = False
        g = reader.global_proj(native)
        values, valid = reader.tokens(maps, g, b)
        assert values.shape == (2, 12, d)
        assert valid.nonzero().tolist() == [[0, 8], [0, 9], [1, 8], [1, 9]]
        ref = reader.aggregate(g, values, valid)
        changed = reader.aggregate(g, values.masked_fill(~valid[..., None], float("nan")), valid)
        assert all(torch.equal(ref[k], changed[k]) for k in ref)
        b["mask_valid"][:] = True
        b["support"].zero_()
        b["support"][:, :, 0, 0] = 1
        b["boundary"].zero_()
        b["interior"].zero_()
        assert all(torch.isfinite(v).all() for v in reader(maps, native, b).values())


def test_stage_contract_and_roundtrip(tmp_path):
    model = Classifier(config("A6")).eval()
    x = torch.randn(1, 3, 64, 64)
    b = batch(1, 64)
    calls = []
    handle = model.encoder.stem.register_forward_hook(lambda *args: calls.append(1))
    with torch.no_grad():
        out = model(x, b)
    handle.remove()
    assert calls == [1]
    with torch.no_grad():
        final, stages = model.encoder.forward_intermediates(x)
        assert [s.shape[-1] for s in stages] == [16, 8, 4, 2]
        assert torch.equal(model.encoder(x), model.encoder.forward_head(final, pre_logits=True))
    path = tmp_path / "model.pt"
    torch.save(model.state_dict(), path)
    other = Classifier(config("A6")).eval()
    other.load_state_dict(torch.load(path, weights_only=True))
    assert all(torch.equal(v, other(x, b)[k]) for k, v in out.items())


def test_geometry():
    image = Image.new("RGB", (300, 170), (100, 100, 100))
    ImageDraw.Draw(image).ellipse((50, 42, 95, 116), fill=(240, 50, 30))
    master = make_master(image)
    assert bool(master["color_valid"][0])
    c = config("A6")
    c.data.flip_h = 1.0
    c.data.flip_v = 0.0
    c.data.rotation = 0
    a = master_tensors(master, c)
    b = master_tensors(master, c, True)
    for k in ("image", "support", "boundary", "interior", "content"):
        assert torch.equal(a[k].flip(-1), b[k])
    assert a["content"].min() == 0
    assert torch.equal(a["support"], a["boundary"] + a["interior"])
    assert torch.all(a["support"] <= a["content"] + 1e-5)
    rgb = np.full((100, 100, 3), 100, np.uint8)
    mask = np.zeros((100, 100), bool)
    mask[20:65, 20:65] = True
    rgb[mask] = 200
    abs1, rel, valid, _ = photometry(rgb, mask)
    assert valid.all() and rel[0] > 0 and abs1.shape == (8,)
    # A common additive change in descriptor space cancels algebraically.
    assert np.allclose(abs1[:4] - (abs1[:4] - rel), (abs1[:4] + 0.1) - (abs1[:4] - rel + 0.1))
    failed = master_tensors(make_master(Image.new("RGB", (200, 120), "gray")), c)
    assert not failed["mask_valid"] and failed["support"].sum() == 0 and failed["content"].sum() > 0


def test_area_cached_and_online_inputs_match(tmp_path):
    from src.data.evidence import cache_dir, descriptor_dir, prepare_one
    from src.schema import file_hash

    rgb = np.random.default_rng(42).integers(0, 256, (553, 701, 3), dtype=np.uint8)
    image = Image.fromarray(rgb)
    ImageDraw.Draw(image).ellipse((240, 200, 390, 320), fill=(200, 200, 20))
    path = tmp_path / "fixture.png"
    image.save(path)
    row = {"relative_path": path.name, "sha256": file_hash(path)}
    prepare_one(row, tmp_path, tmp_path)
    cfg = config("A6")
    with (
        np.load(cache_dir(tmp_path, row) / "master.npz") as master,
        np.load(descriptor_dir(tmp_path, row) / "values.npz") as color,
    ):
        cached = master_tensors(master, cfg, color=color)
    online = master_tensors(make_master(image), cfg)
    for key, value in online.items():
        if isinstance(value, torch.Tensor):
            assert torch.equal(value, cached[key]), key
        else:
            assert value == cached[key]
