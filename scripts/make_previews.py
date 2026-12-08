#!/usr/bin/env python3
"""Makes small previews of the outputs so results/ stays under 50 MB.

- Every edge map in --edges is copied to <dst>/images/ with its longest side
  reduced to --max-side. Edge maps are reduced with max-pooling so that
  one-pixel edges stay visible.
- Side-by-side before/after pairs for a few inputs go to
  <dst>/images/before_after_<name>.png.
- Stage images in --stages are reduced the same way into <dst>/stages/.
"""

import argparse
import math
import pathlib
import sys

import numpy as np
from PIL import Image

Image.MAX_IMAGE_PIXELS = None  # 8K inputs are larger than Pillow's default.

# Inputs to show as before/after pairs, if present.
PAIRS = ["sipi_4.2.07", "mosaic_4k_00", "mosaic_8k_00"]


def max_pool(image, max_side):
    """Reduces a gray image so its longest side is <= max_side, keeping the
    brightest pixel of each block (thin edges survive)."""
    factor = math.ceil(max(image.size) / max_side)
    if factor <= 1:
        return image
    data = np.asarray(image.convert("L"))
    h = data.shape[0] // factor * factor
    w = data.shape[1] // factor * factor
    blocks = data[:h, :w].reshape(h // factor, factor, w // factor, factor)
    return Image.fromarray(blocks.max(axis=(1, 3)))


def smooth(image, max_side):
    image = image.copy()
    image.thumbnail((max_side, max_side), Image.LANCZOS)
    return image


def reduce(path, max_side):
    image = Image.open(path)
    sharp = any(s in path.stem for s in ("edges", "nms", "threshold"))
    return max_pool(image, max_side) if sharp else smooth(image, max_side)


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--edges", default="out/edges")
    parser.add_argument("--inputs", default="data")
    parser.add_argument("--stages", default="out/stages")
    parser.add_argument("--dst", default="results")
    parser.add_argument("--max-side", type=int, default=1024)
    args = parser.parse_args()

    edges = pathlib.Path(args.edges)
    inputs = pathlib.Path(args.inputs)
    stages = pathlib.Path(args.stages)
    images_dst = pathlib.Path(args.dst) / "images"
    stages_dst = pathlib.Path(args.dst) / "stages"
    images_dst.mkdir(parents=True, exist_ok=True)

    count = 0
    for path in sorted(edges.glob("*_edges.png")):
        reduce(path, args.max_side).save(images_dst / path.name, optimize=True)
        count += 1
    print(f"[previews] {count} edge map previews in {images_dst}")

    for stem in PAIRS:
        source = inputs / f"{stem}.png"
        edge = edges / f"{stem}_edges.png"
        if not (source.exists() and edge.exists()):
            print(f"[previews] no before/after for {stem} (missing files)")
            continue
        half = 960
        left = smooth(Image.open(source).convert("RGB"), half)
        right = max_pool(Image.open(edge), half).resize(left.size,
                                                        Image.NEAREST)
        pair = Image.new("RGB", (left.width * 2 + 8, left.height), "white")
        pair.paste(left, (0, 0))
        pair.paste(right.convert("RGB"), (left.width + 8, 0))
        out = images_dst / f"before_after_{stem}.png"
        pair.save(out, optimize=True)
        print(f"[previews] wrote {out}")

    if stages.exists():
        stages_dst.mkdir(parents=True, exist_ok=True)
        count = 0
        for path in sorted(stages.glob("*.png")):
            reduce(path, 1600).save(stages_dst / path.name, optimize=True)
            count += 1
        print(f"[previews] {count} stage previews in {stages_dst}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
