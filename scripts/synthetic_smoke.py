"""Create a new, small synthetic project and use the installed CLI end to end."""

import argparse
import csv
import json
import os
import subprocess
import sysconfig
from pathlib import Path

from PIL import Image, ImageDraw

from hybridseednet.schema import vocabulary


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("directory", type=Path, help="New directory, must not exist")
    args = p.parse_args()
    root = args.directory.resolve()
    root.mkdir(parents=True, exist_ok=False)
    (root / "configs").mkdir()
    (root / "configs/default.yaml").write_text(
        "data: {size: 64}\nmodel: {name: mobilenetv2_100}\ntraining: {epochs: 1, batch: 8}\n"
    )
    rows = []
    for label_id, (lic, crop, quality) in enumerate(vocabulary()["joint"]):
        for index in range(5):
            rel = f"{lic}/{crop}/{quality}/{index}.png"
            path = root / "data" / rel
            path.parent.mkdir(parents=True, exist_ok=True)
            img = Image.new("RGB", (48, 32), (28, 28, 28))
            draw = ImageDraw.Draw(img)
            draw.ellipse(
                (8, 5, 40, 26),
                fill=(
                    50 + 110 * (lic == "licensed"),
                    60 + 130 * (crop == "usta"),
                    65 + 110 * (quality == "good"),
                ),
            )
            img.putpixel((10, 10), (label_id, index, 0))
            img.save(path)
            rows.append(
                {"relative_path": rel, "license_type": lic, "crop_type": crop, "quality": quality}
            )
    with (root / "data/dataset.csv").open("x", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)
    hsn = Path(sysconfig.get_path("scripts")) / ("hsn.exe" if os.name == "nt" else "hsn")

    def cli(*args):
        return json.loads(subprocess.check_output([hsn, *args, "--root", root], text=True))

    cli("data", "audit")
    cli("data", "split")
    run = cli("train")
    result = cli("evaluate", "--run-id", run["id"])
    print(json.dumps({"root": str(root), "run": run, "validation": result}, indent=2))


if __name__ == "__main__":
    main()
