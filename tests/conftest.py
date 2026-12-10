import csv

import numpy as np
import pytest
from PIL import Image

from hybridseednet.config import Config
from hybridseednet.schema import vocabulary


def fixture_project(root, per_class=5):
    (root / "configs").mkdir()
    (root / "configs/default.yaml").write_text("{}")
    rows = []
    for j, (lic, crop, quality) in enumerate(vocabulary()["joint"]):
        for i in range(per_class):
            rel = f"{lic}/{crop}/{quality}/{i}.png"
            path = root / "data" / rel
            path.parent.mkdir(parents=True, exist_ok=True)
            pixels = np.full((32, 48, 3), 25, dtype=np.uint8)
            pixels[6:27, 8:38] = [(220 if v == "unlicensed" else 50) for v in (lic,)] + [
                200 if crop == "usta" else 75,
                195 if quality == "good" else 55,
            ]
            pixels[10, 10] = [j, i, 125]
            Image.fromarray(pixels).save(path)
            rows.append(
                {"relative_path": rel, "license_type": lic, "crop_type": crop, "quality": quality}
            )
    with (root / "data/dataset.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)
    return Config()


@pytest.fixture
def project(tmp_path):
    return tmp_path, fixture_project(tmp_path)
