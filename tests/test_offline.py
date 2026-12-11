import json

import numpy as np
import pytest
from PIL import Image, ImageCms

from src.data import native, offline
from src.data.datasets import Samples
from src.data.manifest import audit, verify_existing
from src.data.splits import make_split, read_split
from src.schema import file_hash


def test_native_decode_and_mask_fidelity(tmp_path):
    rgb = np.random.default_rng(42).integers(0, 256, (52, 80, 3), dtype=np.uint8)
    srgb_profile = ImageCms.ImageCmsProfile(ImageCms.createProfile("sRGB"))
    exif = Image.Exif()
    exif[274] = 6
    path = tmp_path / "oriented.png"
    Image.fromarray(rgb).save(path, exif=exif, icc_profile=srgb_profile.tobytes())
    _, im, profile = native.decode_native(path)
    assert "embedded ICC" in profile and np.array_equal(np.asarray(im), np.rot90(rgb, -1))
    fg = np.zeros((80, 52), bool)
    fg[20:44, 18:39] = True
    fg[19, 18] = True  # attached edge
    fg[21, 38] = False
    bg = np.zeros_like(fg)
    bg[50:65, :10] = True
    imgs, record = native.make_views(im, fg, bg, "")
    x, y, r, b = record["box"]
    original = np.asarray(im)[y:b, x:r]
    assert np.array_equal(imgs["cropped"], original)
    isolated = np.asarray(imgs["segmented"])
    keep = fg[y:b, x:r]
    assert np.array_equal(isolated[keep], original[keep])
    assert (isolated[~keep] == 128).all()
    assert np.array_equal(np.asarray(imgs["regions"]) > 0, fg)
    assert record["color_valid"] == [True, True]


def test_nclx_color_and_explicit_unknowns():
    img = Image.fromarray(np.array([[[200, 100, 40], [128, 128, 128]]], dtype=np.uint8))

    def convert(primaries, transfer):
        return native.nclx_srgb(
            img, {"color_primaries": primaries, "transfer_characteristics": transfer}
        )

    assert convert(1, 13)[0] is img
    assert "assumed" in convert(2, 2)[1]
    mapped = np.asarray(convert(12, 13)[0])
    assert (mapped[0, 1] == [128, 128, 128]).all()
    assert mapped[0, 0, 0] > 200 and mapped[0, 0, 1] < 100
    with pytest.raises(ValueError, match="explicit sRGB"):
        convert(9, 16)


def test_interrupted_native_build_and_verification(project, monkeypatch):
    root, cfg = project
    cfg.data.view = "segmented"
    audit(root, cfg)
    assert verify_existing(root, cfg, 2)["eligible"] == 40
    make_split(root, cfg)
    rows, mapping, _, split = read_split(root, cfg)
    folder = offline.record_dir(root, cfg.data.cache_version)
    assert offline.process(root, cfg, "build", dry=True)["images"] == len(mapping)
    with pytest.raises(FileNotFoundError):
        offline.process(root, cfg, "build")
    assert not folder.exists()
    monkeypatch.setattr(offline.benchmark, "recipe", lambda: "synthetic")
    monkeypatch.setattr(
        offline.benchmark,
        "select",
        lambda root: {
            "method": "lab",
            "recipe": "synthetic",
            "cohort": "synthetic",
            "tune_sha256": "synthetic",
        },
    )
    monkeypatch.setattr(offline.benchmark, "evaluate", lambda root, role: {"verified": False})
    with pytest.raises(ValueError, match="failed the independent verification"):
        offline.freeze(root, cfg)
    assert not folder.exists()
    selection = offline.benchmark.select(root)
    verified = {
        "verified": True,
        "selected_on_tune": "lab",
        "recipe": "synthetic",
        "cohort": "synthetic",
    }
    evidence = root / offline.BASE
    offline.publish_json(evidence / "selection.json", selection)
    receipt = evidence / "scores" / ("verify-" + offline.fingerprint(verified)[:16] + ".json")
    offline.publish_json(receipt, verified)
    monkeypatch.setattr(offline.benchmark, "evaluate", lambda root, role: verified)
    offline.freeze(root, cfg)

    def predictor(raw, view, methods, net):
        img = np.asarray(raw)
        if img[10, 10, 1] == 0:
            return {"lab": (None, "no_admissible_specimen")}
        return {"lab": (img[:, :, 0] != 25, "")}

    monkeypatch.setattr(offline, "predict", predictor)
    with monkeypatch.context() as patch:

        def interrupted(*args):
            raise InterruptedError()

        patch.setattr(offline, "publish_json", interrupted)
        with pytest.raises(InterruptedError):
            offline.process(root, cfg, "build")
    assert not (folder / "index.json").exists()
    orphan = next((root / "data/preprocessed/uncropped").rglob("*.png"))
    before = (orphan.stat().st_ino, file_hash(orphan))
    sampled = offline.process(root, cfg, "build", workers=2, sample_per_class=1)
    assert sampled["training_sample"] == 8 and sampled["projected_dataset_GiB"] >= 0
    assert not (folder / "index.json").exists()
    assert all(
        mapping[path.stem] == "train" for path in folder.glob("*.json") if path.stem != "protocol"
    )
    result = offline.process(root, cfg, "build", workers=2)
    assert before == (orphan.stat().st_ino, file_hash(orphan))
    assert result["images"] == 40 and result["fallbacks"] == 8
    assert offline.process(root, cfg, "verify", workers=2) == result
    assert offline.process(root, cfg, "build") == result
    assert read_split(root, cfg)[3] == split
    idx = offline.load_index(root, cfg)
    assert set(idx["records"]) == set(mapping)
    for row in rows:
        sid = row["sample_id"]
        record = json.loads((folder / f"{sid}.json").read_text())
        assert record["partition"] == mapping[sid]
        if row["relative_path"].endswith("/0.png"):
            img, regions, rec = offline.read_sample(root, cfg, row, idx)
            assert (np.asarray(img) == 128).all() and not np.asarray(regions).any()
            assert rec["color_valid"] == [False, False] and img.size == (48, 32)
    val = [r for r in rows if mapping[r["sample_id"]] == "val"]
    assert Samples(root, cfg, val, "val")[0]["image"].shape == (3, 224, 224)
    target = offline.payload(
        offline.base_dir(root), cfg.data.cache_version, val[0]["sample_id"], "segmented"
    )
    target.write_bytes(b"altered")
    with pytest.raises(ValueError, match="digest differs"):
        offline.read_sample(root, cfg, val[0], idx)
    with pytest.raises(ValueError, match="altered segmented"):
        offline.process(root, cfg, "verify")


@pytest.mark.parametrize("size", [224, 384, 512])
def test_rotated_corner_support_and_photometry(size, monkeypatch):
    from src.config import Config
    from src.data.transforms import tensors
    from src.models.registry import ENCODERS

    cfg = Config.model_validate(
        {
            "data": {
                "size": size,
                "view": "cropped",
                "scale": 0.1,
                "translation": 0.1,
                "background_descriptors": True,
            },
            "model": {"name": "convnext_dino"},
        }
    )
    # Place foreground on four outside corners. Inspect transformed color and occupancy together.
    arr = np.full((179, 421, 3), 128, dtype=np.uint8)
    fg = np.zeros(arr.shape[:2], bool)
    fg[:25, :25] = fg[:25, -25:] = fg[-25:, :25] = fg[-25:, -25:] = True
    arr[fg] = [255, 16, 16]
    bg = ~fg
    views, rec = native.make_views(Image.fromarray(arr), fg, bg, "")
    monkeypatch.setattr("src.data.transforms.random.uniform", lambda lo, hi: hi)
    monkeypatch.setattr("src.data.transforms.random.random", lambda: 0.0)
    sample = tensors(views["cropped"], views["regions"], rec, cfg, True)
    support = sample["support"][0].numpy()
    mean, std = ENCODERS[cfg.model.name].mean, ENCODERS[cfg.model.name].std
    import cv2

    red = sample["image"][0].numpy() * std[0] + mean[0]
    assert cv2.connectedComponents((support > 0.9).astype("uint8"))[0] == 5
    assert ((red > 0.75) == (support > 0.5)).mean() > 0.997
    assert (support <= sample["content"][0].numpy() + 1e-6).all()
    assert np.allclose(sample["color_abs"], rec["color_abs"])
    assert np.allclose(sample["color_rel"], rec["color_rel"]) and sample["color_valid"].all()
    assert (support[0] == 0).all() and (support[:, 0] == 0).all()
