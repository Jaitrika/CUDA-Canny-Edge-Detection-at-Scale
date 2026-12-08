#!/usr/bin/env python3
"""Fetches and prepares the input images for the Canny benchmark.

1. Downloads the USC SIPI "Miscellaneous" volume (or reads --zip PATH).
2. Converts its TIFF files to PNG (stb_image cannot read TIFF).
3. Builds large mosaics at 1920x1080, 3840x2160 and 7680x4320 by tiling
   several of those images.
4. If the download fails, generates synthetic test images instead and says
   so in the log.

All PNGs are written directly into the output folder (default data/).
The SIPI originals are not committed to the repository: their copyright
status is mostly unclear.
"""

import argparse
import io
import pathlib
import random
import re
import sys
import urllib.parse
import urllib.request
import zipfile

import numpy as np
from PIL import Image, ImageDraw

SIPI_PAGE = "https://sipi.usc.edu/database/database.php?volume=misc"
USER_AGENT = "Mozilla/5.0 (canny-benchmark data script)"

# (name, width, height, cell size of one tile, default count)
MOSAICS = [
    ("1080p", 1920, 1080, 540, 48),
    ("4k", 3840, 2160, 720, 12),
    ("8k", 7680, 4320, 1080, 4),
]


def log(message):
    print(f"[fetch_data] {message}", flush=True)


def download(url, timeout=60):
    """Returns the bytes at `url`."""
    request = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
    with urllib.request.urlopen(request, timeout=timeout) as response:
        return response.read()


def find_zip_url():
    """Reads the SIPI misc page and returns the absolute URL of its zip."""
    html = download(SIPI_PAGE).decode("utf-8", errors="replace")
    # The page writes the link without quotes: <a href=misc.zip>.
    match = re.search(r"""href=["']?([^"'\s>]*misc[^"'\s>]*\.zip)""", html,
                      re.IGNORECASE)
    if not match:
        raise RuntimeError("no misc zip link found on " + SIPI_PAGE)
    return urllib.parse.urljoin(SIPI_PAGE, match.group(1))


def tiffs_from_zip(zip_bytes):
    """Yields (stem, RGB PIL image) for every TIFF in the zip."""
    with zipfile.ZipFile(io.BytesIO(zip_bytes)) as archive:
        for name in sorted(archive.namelist()):
            if not name.lower().endswith((".tif", ".tiff")):
                continue
            with archive.open(name) as handle:
                image = Image.open(io.BytesIO(handle.read()))
                image.load()
            yield pathlib.Path(name).stem, image.convert("RGB")


def synthetic_images(count, size=512, seed=0):
    """Yields (stem, RGB PIL image) with random shapes plus noise."""
    rng = random.Random(seed)
    np_rng = np.random.default_rng(seed)
    for index in range(count):
        # Smooth gradient background.
        gx = np.linspace(0, 1, size)[None, :]
        gy = np.linspace(0, 1, size)[:, None]
        base = np.stack(
            [(rng.uniform(40, 200) + rng.uniform(-60, 60) * gx +
              rng.uniform(-60, 60) * gy) for _ in range(3)], axis=-1)
        image = Image.fromarray(np.clip(base, 0, 255).astype(np.uint8))
        draw = ImageDraw.Draw(image)
        for _ in range(rng.randint(8, 20)):
            color = tuple(rng.randint(0, 255) for _ in range(3))
            x0, y0 = rng.randint(0, size - 40), rng.randint(0, size - 40)
            x1 = min(size - 1, x0 + rng.randint(20, size // 2))
            y1 = min(size - 1, y0 + rng.randint(20, size // 2))
            shape = rng.choice(["rect", "ellipse", "line", "polygon"])
            if shape == "rect":
                draw.rectangle([x0, y0, x1, y1], fill=color)
            elif shape == "ellipse":
                draw.ellipse([x0, y0, x1, y1], fill=color)
            elif shape == "line":
                draw.line([x0, y0, x1, y1], fill=color,
                          width=rng.randint(2, 8))
            else:
                points = [(rng.randint(0, size - 1), rng.randint(0, size - 1))
                          for _ in range(rng.randint(3, 6))]
                draw.polygon(points, fill=color)
        noisy = np.asarray(image, dtype=np.float32)
        noisy += np_rng.normal(0.0, 8.0, noisy.shape)
        yield (f"synth_{index:02d}",
               Image.fromarray(np.clip(noisy, 0, 255).astype(np.uint8)))


def make_mosaic(sources, width, height, cell, seed):
    """Tiles randomly chosen sources (resized to cell x cell) into a mosaic
    of exactly width x height pixels."""
    rng = random.Random(seed)
    cols = -(-width // cell)
    rows = -(-height // cell)
    canvas = Image.new("RGB", (cols * cell, rows * cell))
    for row in range(rows):
        for col in range(cols):
            tile = rng.choice(sources).resize((cell, cell), Image.LANCZOS)
            if rng.random() < 0.5:
                tile = tile.transpose(Image.FLIP_LEFT_RIGHT)
            canvas.paste(tile, (col * cell, row * cell))
    return canvas.crop((0, 0, width, height))


def save_png(image, path):
    # Low compression: these files are inputs, speed matters more than size.
    image.save(path, compress_level=1)


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--out", default="data", help="output folder")
    parser.add_argument("--zip", help="use a manually downloaded misc.zip")
    parser.add_argument("--synthetic", action="store_true",
                        help="skip SIPI and use synthetic images")
    parser.add_argument("--force", action="store_true",
                        help="rebuild even if the folder already has PNGs")
    for name, _, _, _, count in MOSAICS:
        parser.add_argument(f"--count-{name}", type=int, default=count,
                            help=f"number of {name} mosaics (default {count})")
    args = parser.parse_args()

    out = pathlib.Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    existing = sorted(out.glob("*.png"))
    if existing and not args.force:
        log(f"{out} already has {len(existing)} PNGs; skipping "
            "(use --force to rebuild)")
        return 0

    sources = []
    source_kind = "sipi"
    if not args.synthetic:
        try:
            if args.zip:
                log(f"reading {args.zip}")
                zip_bytes = pathlib.Path(args.zip).read_bytes()
            else:
                url = find_zip_url()
                log(f"downloading {url}")
                zip_bytes = download(url, timeout=300)
            sources = list(tiffs_from_zip(zip_bytes))
            if not sources:
                raise RuntimeError("the zip contains no TIFF files")
            log(f"got {len(sources)} SIPI images")
        except Exception as error:  # pylint: disable=broad-except
            log(f"WARNING: SIPI download failed ({error}); "
                "using SYNTHETIC images instead")
            sources = []
    if not sources:
        source_kind = "synth"
        sources = list(synthetic_images(39))
        log(f"generated {len(sources)} synthetic 512x512 images")

    for stem, image in sources:
        prefix = "sipi_" if source_kind == "sipi" else ""
        save_png(image, out / f"{prefix}{stem}.png")
    log(f"wrote {len(sources)} base images "
        f"({', '.join(sorted({f'{i.width}x{i.height}' for _, i in sources}))})")

    tiles = [image for _, image in sources]
    for name, width, height, cell, default in MOSAICS:
        count = getattr(args, f"count_{name}", default)
        for index in range(count):
            mosaic = make_mosaic(tiles, width, height, cell,
                                 seed=index * 7919 + width)
            save_png(mosaic, out / f"mosaic_{name}_{index:02d}.png")
        log(f"wrote {count} mosaics at {width}x{height}")

    total = len(list(out.glob("*.png")))
    log(f"done: {total} PNGs in {out} (source: {source_kind})")
    return 0


if __name__ == "__main__":
    sys.exit(main())
