"""Inspect a development mask and an actual patch used by the color control."""

import argparse
import json
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

from src.config import load
from src.data.evidence import color_thumbnail, edge_mask, outside_mask, srgb
from src.data.images import decode
from src.data.splits import read_split
from src.schema import confined


def inspect(root, sample, x, y):
    cfg = load(root, experiment="configs/experiments/development.yaml")
    rows, mapping, _, split = read_split(root, cfg)
    selected = [
        r
        for r in rows
        if mapping.get(r["sample_id"]) == "val" and r["sample_id"].startswith(sample)
    ]
    if len(selected) != 1:
        raise ValueError("one unambiguous validation sample is required")
    row = selected[0]
    image, _ = decode(confined(root / cfg.data.raw, row["relative_path"]))
    mask, reason = edge_mask(image)
    if mask is None:
        raise ValueError("the outside-mask grid requires a passed mask: " + reason)
    rgb = color_thumbnail(srgb(image), True)
    height, width = mask.shape
    if x % 16 or y % 16 or not (0 <= x <= width - 16 and 0 <= y <= height - 16):
        raise ValueError("choose a complete 16-pixel tile on the control grid")
    allowed = bool(outside_mask(mask)[y : y + 16, x : x + 16].all())
    marked = Image.fromarray(rgb)
    marked_pixels = np.array(marked)
    marked_pixels[mask] = (marked_pixels[mask].astype(float) * 0.5 + [125, 0, 0]).astype("uint8")
    marked = Image.fromarray(marked_pixels)
    ImageDraw.Draw(marked).rectangle((x, y, x + 15, y + 15), outline="white", width=2)
    tile = Image.fromarray(rgb[y : y + 16, x : x + 16]).resize((128, 128), Image.Resampling.NEAREST)
    sheet = Image.new("RGB", (2 * width + 140, height + 30), "white")
    sheet.paste(Image.fromarray(rgb), (0, 0))
    sheet.paste(marked, (width, 0))
    sheet.paste(tile, (2 * width + 6, 0))
    draw = ImageDraw.Draw(sheet)
    draw.text((4, height + 6), "Validation source", fill="black")
    draw.text((width + 4, height + 6), "Accepted mask (red) and sampled tile (white)", fill="black")
    draw.text((2 * width + 6, 130), "Sampled tile (8x)", fill="black")
    dest = root / "outputs/reports/phase_two" / f"patch-{row['sample_id'][:8]}-{x}-{y}.png"
    sheet.save(dest)
    report = {
        "sample_id": row["sample_id"],
        "split": split,
        "partition": "val",
        "grid_xy": [x, y],
        "tile_side": 16,
        "outside_dilated_mask": allowed,
        "tile_mean_srgb": rgb[y : y + 16, x : x + 16].mean((0, 1)).tolist(),
        "image": dest.relative_to(root).as_posix(),
    }
    dest.with_suffix(".json").write_text(json.dumps(report, indent=2))
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--val-id-prefix", required=True)
    parser.add_argument("--xy", type=int, nargs=2, required=True)
    args = parser.parse_args()
    print(json.dumps(inspect(args.root.resolve(), args.val_id_prefix, *args.xy)))
