import pytest

from hybridseednet.cli import main
from hybridseednet.config import load
from hybridseednet.schema import fingerprint, joint_id, vocabulary


def test_layers(tmp_path, monkeypatch):
    (tmp_path / "configs").mkdir()
    (tmp_path / "configs/default.yaml").write_text("training: {batch: 4}")
    (tmp_path / "m.yaml").write_text("training: {batch: 6, epochs: 3}")
    (tmp_path / "e.yaml").write_text("training: {batch: 8}")
    monkeypatch.chdir("/")
    cfg = load(tmp_path, "m.yaml", "e.yaml", ["training.batch=10"])
    assert (cfg.training.batch, cfg.training.epochs) == (10, 3)
    assert main(["config", "--root", str(tmp_path), "--dry-run"]) == 0
    assert fingerprint({"a": 1, "b": 2}) == fingerprint({"b": 2, "a": 1})
    for i, labels in enumerate(vocabulary()["joint"]):
        assert joint_id(labels) == i


@pytest.mark.parametrize(
    "override",
    [
        "training.device=mps",
        "training.lr=-1",
        "train.lr=1",
        "training.extra=true",
        "model.mode=invalid",
        'training.batch="8"',
        "split.val=0.9",
        "model.attributes=[quality,quality]",
    ],
)
def test_invalid(tmp_path, override):
    (tmp_path / "configs").mkdir()
    (tmp_path / "configs/default.yaml").write_text("{}")
    with pytest.raises(ValueError):
        load(tmp_path, overrides=[override])
