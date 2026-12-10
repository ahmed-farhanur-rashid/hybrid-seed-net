import pytest

from hybridseednet.config import Protocol
from hybridseednet.data.datasets import loader
from hybridseednet.data.manifest import audit
from hybridseednet.data.splits import assign, make_split, read_split, train_subset, validate


def test_integration(project):
    root, c = project
    audit(root, c)
    make_split(root, c)
    rows, m, _, _ = read_split(root, c)
    assert assign(list(reversed(rows)), c.split) == m
    assert set(m.values()) == {"train", "val", "test"}
    val = loader(root, c, rows, m, "val")
    batch = next(iter(val))
    assert batch["image"].shape == (8, 3, 224, 224)
    assert set(batch["sample_id"]) == {i for i in m if m[i] == "val"}
    train = [r for r in rows if m[r["sample_id"]] == "train"]
    small = train_subset(train, 0.3, 42)
    assert {r["sample_id"] for r in small} <= {r["sample_id"] for r in train_subset(train, 0.8, 42)}
    with pytest.raises(ValueError):
        validate(rows, dict(list(m.items())[1:]))
    c.split.seed += 1
    with pytest.raises(ValueError, match="identity"):
        read_split(root, c)


def test_constraints(project):
    root, c = project
    audit(root, c)
    from hybridseednet.data.manifest import read_manifest

    rows, _ = read_manifest(root, c)
    with pytest.raises(ValueError):
        assign(rows, Protocol(kind="grouped"))
    with pytest.raises(ValueError):
        assign(rows, Protocol(kind="cross_wave", holdout_wave="B"))
    for r in rows:
        r.update(
            wave="B" if r["relative_path"].endswith("4.png") else "A",
            evidence="fixture",
            lot_id=r["sample_id"],
        )
    m = assign(rows, Protocol(kind="cross_wave", holdout_wave="B"))
    assert all((m[r["sample_id"]] == "test") == (r["wave"] == "B") for r in rows)
    m = assign(rows, Protocol(kind="grouped"))
    assert validate(rows, m)
    for r in rows:
        r["lot_id"] = "one"
    with pytest.raises(ValueError):
        assign(rows, Protocol(kind="grouped"))
    with pytest.raises(ValueError):
        assign(rows[:2], c.split)
    with pytest.raises(ValueError, match="intersection"):
        validate(rows, m)


def test_manifest_tampering(project):
    root, cfg = project
    audit(root, cfg)
    make_split(root, cfg)
    path = root / "data/manifests" / cfg.data.version / "manifest.csv"
    with path.open("a") as stream:
        stream.write("\n")
    with pytest.raises(ValueError, match="manifest identity"):
        read_split(root, cfg)
