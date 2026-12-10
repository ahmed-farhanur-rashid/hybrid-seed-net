import pytest
from PIL import Image

from hybridseednet.data.images import cached_view, decode, representation
from hybridseednet.data.manifest import audit, inventory, migration, near_pairs, read_manifest
from hybridseednet.schema import file_hash


def test_integrity(project):
    root, c = project
    raw = root / "data"
    folder = raw / "licensed/kumra/good"
    listed = raw / "dataset.csv"
    original = file_hash(listed)
    (folder / "0.png").write_bytes(b"")
    (folder / "1.png").unlink()
    (folder / "2.png").write_bytes((raw / "unlicensed/usta/bad/2.png").read_bytes())
    (folder / "3.png").write_bytes((folder / "4.png").read_bytes())
    Image.new("RGB", (5, 10)).save(folder / "extra.dng", "JPEG", exif=Image.Exif())
    assert decode(folder / "extra.dng")[1] == "JPEG"
    assert migration(root, c)["files"] == 40
    audit(root, c)
    rows, meta = read_manifest(root, c)
    assert meta["missing"] and meta["extra"] and file_hash(listed) == original
    assert sum("conflicting_duplicate" in r["reason"] for r in rows) == 2
    assert sum("same_label_copy" in r["reason"] for r in rows) == 1
    assert any(r["reason"].startswith("decode:") for r in rows)
    assert (
        next(r for r in rows if r["relative_path"].endswith("extra.dng"))["extension_mismatch"]
        == "True"
    )
    eligible = next(r for r in rows if r["eligible"])
    target = cached_view(root, eligible, c)
    assert cached_view(root, eligible, c) == target
    c.data.view = "grayscale"
    assert cached_view(root, eligible, c) != target
    pairs = [(p["first"], p["second"]) for p in near_pairs(rows)]
    assert len(pairs) == len(set(map(frozenset, pairs)))
    with pytest.raises(FileExistsError):
        audit(root, c)


def test_views(project):
    root, _c = project
    img = Image.new("RGB", (8, 16))
    for kind in ("crop", "foreground", "background"):
        assert representation(img, kind)[1] == "no_component"
    exif = Image.Exif()
    exif[274] = 6
    img.save(root / "rotated.jpg", exif=exif)
    assert decode(root / "rotated.jpg")[0].size == (16, 8)
    from pillow_heif import register_heif_opener

    register_heif_opener()
    img.save(root / "check.heic", "HEIF")
    assert decode(root / "check.heic")[0].size == img.size


@pytest.mark.parametrize("bad", ["../escape", "/outside", "case", "symlink"])
def test_paths(project, bad):
    root, c = project
    path = root / "data/licensed/kumra/good/0.png"
    if bad == "case":
        path.with_suffix(".PNG").write_bytes(path.read_bytes())
    elif bad == "symlink":
        path.with_suffix(".link").symlink_to(root / "configs/default.yaml")
    else:
        with (root / "data/dataset.csv").open("a") as f:
            f.write(f"{bad},licensed,kumra,good\n")
    with pytest.raises(ValueError):
        inventory(root, c)


def test_pixel_conflicts_and_stable_ids(project):
    from hybridseednet.data.manifest import exact_summary, source

    root, cfg = project
    raw, _, actual = source(root, cfg)
    left = raw / "licensed/kumra/good/1.png"
    right = raw / "unlicensed/usta/bad/1.png"
    with Image.open(left) as img:
        img.save(right, format="BMP")
    assert file_hash(left) != file_hash(right)
    assert exact_summary(raw, actual)["cross_class_pairs"] == 0
    audit(root, cfg)
    rows, _ = read_manifest(root, cfg)
    conflicts = [r for r in rows if "conflicting_duplicate" in r["reason"]]
    assert len(conflicts) == 2 and all(not r["eligible"] for r in conflicts)
    cfg.data.version = "second"
    audit(root, cfg)
    repeated, _ = read_manifest(root, cfg)
    assert rows == repeated


def test_unlisted_top_level_and_split_export(project):
    root, cfg = project
    img = root / "data" / "unknown.bmp"
    Image.new("RGB", (10, 15)).save(img)
    assert inventory(root, cfg)["extra"] == ["unknown.bmp"]
    audit(root, cfg)
    rows, _ = read_manifest(root, cfg)
    assert not next(r for r in rows if r["relative_path"] == img.name)["eligible"]
    assert inventory(root, cfg)["files"] == 41
