"""Derive the landing page's hero band from its Wikimedia Commons source.

    uv run --with pillow --with numpy scripts/wafer.py

Committed so the asset is reproducible rather than a mystery binary, and so the
licence and provenance live next to the thing they apply to.

    Source:  IMaGe 30936R+ HDR - Silicon Wafer 20120926.jpg
    URL:     https://commons.wikimedia.org/wiki/File:IMaGe_30936R%2B_HDR_%E2%80%93_Silicon_Wafer_20120926.jpg
    Author:  .RGB.
    Licence: CC BY 2.0 -- https://creativecommons.org/licenses/by/2.0
             AttributionRequired is set on the file, so the visible credit in
             components/site/Footer.tsx is a licence condition, not a courtesy.

Why this source and not a prettier one: several Commons wafer photographs are
CC BY-SA, which would push share-alike onto this derivative. This one is plain
CC BY -- attribution, no copyleft on the output. A CC0 candidate was tried first
and rejected on sight: it turned out to be a museum display case, complete with
placards and plinths, which pixelates into meaningless blobs.

The output is deliberately tiny -- 110px wide, about 1.2 kB. The browser
enlarges it with `image-rendering: pixelated`, so the chunky pixels are the
design rather than a compression artefact, and there is no large download and
no runtime filter. Regenerating with a different BLOCKS value is the one knob
that changes the look.
"""

import pathlib
import urllib.request

import numpy as np
from PIL import Image, ImageOps

SOURCE = (
    "https://upload.wikimedia.org/wikipedia/commons/thumb/4/40/"
    "IMaGe_30936R%2B_HDR_%E2%80%93_Silicon_Wafer_20120926.jpg/"
    "1920px-IMaGe_30936R%2B_HDR_%E2%80%93_Silicon_Wafer_20120926.jpg"
)
OUT = pathlib.Path(__file__).parent.parent / "public" / "wafer.png"

BLOCKS = 110  # output width in pixels; the pixel size you see on screen
LEVELS = 12  # posterisation steps, so the ramp reads as bands not a gradient
ASPECT = 3.0

# Mapped onto the real palette from app/globals.css rather than left as the
# source's rainbow diffraction, so the band belongs to the design instead of
# sitting on top of it. Weighted dark: only the brightest source pixels are
# allowed to reach the accent.
STOPS = [
    (0.00, "#060908"),  # --color-ink
    (0.30, "#0b1210"),
    (0.58, "#16342a"),
    (0.82, "#2b8a63"),
    (1.00, "#3ecf8e"),  # --color-accent
]


def rgb(value: str) -> np.ndarray:
    value = value.lstrip("#")
    return np.array([int(value[i : i + 2], 16) for i in (0, 2, 4)], float)


def ramp() -> np.ndarray:
    xs = np.linspace(0, 1, 256)
    positions = [p for p, _ in STOPS]
    return np.stack(
        [np.interp(xs, positions, [rgb(c)[i] for _, c in STOPS]) for i in range(3)], axis=1
    )


def main() -> None:
    request = urllib.request.Request(SOURCE, headers={"User-Agent": "fastdiff/1.0"})
    with urllib.request.urlopen(request) as response:
        image = Image.open(response).convert("RGB")

    width, height = image.size
    band = int(width / ASPECT)
    image = image.crop((0, (height - band) // 2, width, (height - band) // 2 + band))

    # BOX, not LANCZOS: each output pixel becomes a true average of its block.
    # The source is a die grid, and a resampling filter with a wider kernel beats
    # that regular pattern against the output grid into visible moire.
    grey = ImageOps.autocontrast(image.convert("L"), cutoff=1)
    rows = round(BLOCKS * image.height / image.width)
    lum = np.asarray(grey.resize((BLOCKS, rows), Image.BOX), float) / 255.0

    # Hold the left third at ink so the headline never sits on texture, and fade
    # the bottom edge out so the band has no hard seam against the page.
    columns = np.linspace(0, 1, BLOCKS)[None, :]
    left = np.clip((columns - 0.34) / 0.5, 0, 1) ** 1.35
    bottom = np.clip((1 - np.linspace(0, 1, rows)[:, None]) * 2.0 + 0.15, 0, 1)
    lum = np.round(lum * left * bottom * (LEVELS - 1)) / (LEVELS - 1)

    out = ramp()[(np.clip(lum, 0, 1) * 255).astype(int)].astype(np.uint8)
    OUT.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(out).save(OUT, optimize=True)
    print(f"{OUT.relative_to(OUT.parent.parent)}: {BLOCKS}x{rows}, {OUT.stat().st_size} B")


if __name__ == "__main__":
    main()
