import json

import numpy as np
import pytest

from hybridseednet.cli import main
from hybridseednet.config import Config
from hybridseednet.data.images import decode
from hybridseednet.data.manifest import audit
from hybridseednet.data.splits import make_split, read_split
from hybridseednet.evaluation.diagnostics import classical, features
from hybridseednet.evaluation.metrics import binary, classification, summarize
from hybridseednet.evaluation.report import compare, coverage


def test_hand_calculations():
    m = classification([0, 0, 1], [0, 1, 1], 4)
    assert m["accuracy"] == pytest.approx(2 / 3)
    assert m["macro_f1_all"] == pytest.approx(1 / 3)
    assert m["macro_f1_present"] == pytest.approx(2 / 3)
    assert m["balanced_accuracy"] == 0.75
    assert binary([1], [0], [0.4])["auroc"] is None
    cfg = Config.model_validate({"model": {"attributes": ["crop_type", "quality"]}})
    row = {
        "truth": 2,
        "prediction": 0,
        "probability": [0.34, 0.05, 0.32, 0.29],
        "marginal": {"crop_type": 0.61, "quality": 0.34},
    }
    r = summarize([row], cfg)["attributes"]["crop_type"]
    assert r["from_joint"]["accuracy"] == 0 and r["marginal_argmax"]["accuracy"] == 1
    with pytest.raises(ValueError):
        coverage(["a", "b"], [{"sample_id": "a"}, {"sample_id": "a"}])


@pytest.mark.parametrize("kind", ["color", "morphology_texture"])
def test_classical_train_only(project, kind):
    root, cfg = project
    audit(root, cfg)
    make_split(root, cfg)
    report = json.loads((root / classical(root, cfg, kind) / "control.json").read_text())
    rows, m, _, _ = read_split(root, cfg)
    expected = []
    for r in rows:
        if m[r["sample_id"]] == "train":
            img, _ = decode(root / "data" / r["relative_path"])
            expected.append(features(img, kind)[0])
    assert np.allclose(report["scaler_mean"], np.mean(expected, axis=0))
    assert {m[i] for i in report["val_ids"]} == {"val"}


def test_cli_to_report(project, capsys):
    root, _ = project
    (root / "configs/default.yaml").write_text("data: {size: 64}\nmodel: {name: resnet18}\n")
    common = ["--root", str(root)]

    def cli(*args):
        assert main([*args, *common]) == 0
        return json.loads(capsys.readouterr().out)

    cli("data", "audit")
    cli("data", "split")
    rid = cli("train")["id"]
    e = cli("evaluate", "--run-id", rid)["evaluation"]
    assert main(["evaluate", "--run-id", rid, "--partition", "test", *common]) == 2
    capsys.readouterr()
    assert all(
        (root / e / name).is_file()
        for name in (
            "metrics.json",
            "metrics.csv",
            "predictions.csv",
            "predictions.json",
            "report.md",
            "confusion.svg",
            "confusion.png",
            "confusion.pdf",
            "reliability.svg",
        )
    )
    other = cli("evaluate", "--run-id", rid)["evaluation"]
    assert e != other and compare(root, [e], [other])["mean_delta"] == 0.0
    pred = cli("predict", "--image", str(next((root / "data").rglob("*.png"))), "--run-id", rid)
    assert len(pred["probability"]) == 8
    assert cli("errors", "--run-id", rid, "--limit", "2", "--cam")
    (root / "configs/default.yaml").write_text("data: {size: 64, view: grayscale}")
    r2 = cli("train")["id"]
    diff = cli("evaluate", "--run-id", r2)["evaluation"]
    with pytest.raises(ValueError, match="incomparable"):
        compare(root, [e], [diff])
