"""Render the model-card artwork: Atkinson-dithered semiconductor photographs.

    uv run --with pillow --with numpy scripts/dither.py

Writes web/public/models/<variant-id>.png. Cheap to re-run; the sources are
fetched from Wikimedia Commons each time.

Why Atkinson rather than Floyd-Steinberg: it distributes only 6/8 of the
quantisation error to its neighbours and discards the rest, so highlights blow
out to paper white and shadows crush to ink. That is why a Mac Plus looked the
way it did, and why the output reads as a graphic instead of a photograph with
noise on it. Floyd-Steinberg preserves average brightness and gives you a
muddier, more literal picture -- correct for reproduction, wrong for this.

Each card gets a distinct photograph rather than a tint of one image, and the
ink colour follows the variant's precision, so the grid stays legible as a
family while every card still has its own subject.

Output is 320x200 upscaled 2x with NEAREST: the dot pattern is the design, so it
must survive as hard pixels rather than be resampled into grey mush by the
browser. `image-rendering: pixelated` in the card keeps it that way on
high-density displays too.

Licences: every source is public domain, CC0, or plain CC BY -- deliberately no
share-alike, which would otherwise propagate to this project. Credits are shown
in the site footer, which is a condition of the CC BY ones.
"""

from __future__ import annotations

import io
import json
import pathlib
import urllib.parse
import urllib.request

import numpy as np
from PIL import Image, ImageEnhance, ImageOps

API = "https://commons.wikimedia.org/w/api.php"
UA = "fastdiff-artwork/1.0 (https://fastdiff.vercel.app)"
OUT = pathlib.Path(__file__).parent.parent / "public" / "models"

INK = {"fp16": "#2dd4bf", "int8": "#4ade80", "fp8": "#a3e635"}
PAPER = "#060908"

# (variant id, source, crop as fractions l/t/r/b, contrast, gamma)
#
# A source is either a Commons filename or a repo-relative path. bf16-schnell uses
# a real FLUX render kept in the repo rather than a stock photograph: it is the
# one model here whose own output we have, and a sample of the thing itself
# beats a picture of a fab.
PLATES = [
    ("fp16-base", "Silicon wafer researcher.jpg", (0.10, 0.05, 0.85, 0.52), 1.20, 1.00),
    ("int8-base", "Bitfury-Si-HD.jpg", (0.00, 0.00, 1.00, 0.20), 2.00, 1.00),
    ("fp8-base", "Chip testing machine.jpg", (0.05, 0.10, 0.95, 0.70), 1.20, 1.00),
    ("fp16-lora", "Am386 DX-DXL-40 + i387DX 16-33.jpg", (0.05, 0.18, 0.95, 0.78), 1.20, 1.00),
    ("fp8-lora", "Bitfury-flower-HD.jpg", (0.05, 0.10, 0.95, 0.68), 1.20, 0.85),
    ("bf16-schnell", "../flux.jpg", (0.00, 0.16, 1.00, 0.785), 1.15, 1.00),
    # Same FLUX.1 render, a different crop: fp8-schnell is the same model at a
    # lower precision, so sharing the source and changing the framing says that
    # more honestly than giving it an unrelated photograph would.
    ("fp8-schnell", "../flux.jpg", (0.10, 0.30, 0.95, 0.83), 1.20, 1.00),
    # FLUX.2 plates are each model's own output, rendered on the H200 and kept
    # under scripts/plates/ so this stays reproducible without a live GPU.
    ("bf16-flux2-dev", "./scripts/plates/bf16-flux2-dev.jpg", (0.00, 0.10, 1.00, 0.725), 1.15, 1.00),
    ("fp8-flux2-dev", "./scripts/plates/fp8-flux2-dev.jpg", (0.00, 0.10, 1.00, 0.725), 1.15, 1.00),
    # Qwen-Image is announced, not built, so there is no output of its own to
    # use. Chinese movable clay type instead of another fab photograph: the
    # property that makes the model worth building here is that it renders text
    # legibly enough to OCR quantisation damage out of (docs/qwen-image-
    # architecture.md), and type is what the other plates' silicon is not.
    ("qwen-image", "Movable Clay Type (9834293736).jpg", (0.08, 0.22, 0.92, 0.74), 1.30, 1.00),
]

# Announced models have no precision colour: the accent is reserved for engines
# that actually run, so their plate is inked in the neutral foreground instead.
NEUTRAL_INK = "#92a19a"


def atkinson(grey: np.ndarray) -> np.ndarray:
    """`grey` in 0..1 -> a 0/1 mask, by Bill Atkinson's 1984 kernel."""
    work = grey.copy()
    height, width = work.shape
    out = np.zeros((height, width), np.uint8)
    for y in range(height):
        for x in range(width):
            old = work[y, x]
            new = 1.0 if old >= 0.5 else 0.0
            out[y, x] = int(new)
            error = (old - new) / 8.0          # 6/8 spread, 2/8 thrown away
            for dx, dy in ((1, 0), (2, 0), (-1, 1), (0, 1), (1, 1), (0, 2)):
                nx, ny = x + dx, y + dy
                if 0 <= nx < width and 0 <= ny < height:
                    work[ny, nx] += error
    return out


def rgb(value: str) -> np.ndarray:
    value = value.lstrip("#")
    return np.array([int(value[i : i + 2], 16) for i in (0, 2, 4)], np.uint8)


def load(source: str) -> Image.Image:
    """A repo-relative path, or a Commons filename."""
    if source.startswith("."):
        path = pathlib.Path(__file__).parent.parent / source
        return Image.open(path).convert("RGB")
    return fetch(source)


def fetch(title: str) -> Image.Image:
    query = urllib.parse.urlencode({
        "action": "query", "format": "json", "prop": "imageinfo",
        "iiprop": "url|extmetadata", "iiurlwidth": "1600", "titles": f"File:{title}",
    })
    request = urllib.request.Request(f"{API}?{query}", headers={"User-Agent": UA})
    with urllib.request.urlopen(request, timeout=60) as response:
        page = next(iter(json.load(response)["query"]["pages"].values()))
    info = page["imageinfo"][0]
    image = urllib.request.Request(info.get("thumburl") or info["url"], headers={"User-Agent": UA})
    with urllib.request.urlopen(image, timeout=120) as response:
        return Image.open(io.BytesIO(response.read())).convert("RGB")


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    for vid, title, box, contrast, gamma in PLATES:
        source = load(title)
        width, height = source.size
        crop = source.crop((int(box[0] * width), int(box[1] * height),
                            int(box[2] * width), int(box[3] * height)))

        grey = ImageOps.autocontrast(crop.convert("L"), cutoff=1)
        grey = ImageEnhance.Contrast(grey).enhance(contrast)
        levels = (np.asarray(grey, np.float32) / 255.0) ** gamma
        grey = Image.fromarray((levels * 255).astype(np.uint8)).resize((320, 200), Image.LANCZOS)

        mask = atkinson(np.asarray(grey, np.float32) / 255.0)
        ink = INK.get(vid.split("-")[0], NEUTRAL_INK)
        art = np.where(mask[..., None].astype(bool), rgb(ink), rgb(PAPER)).astype(np.uint8)

        path = OUT / f"{vid}.png"
        Image.fromarray(art).resize((640, 400), Image.NEAREST).save(path, optimize=True)
        print(f"  {vid:<12} {title[:38]:<40} {path.stat().st_size // 1024} KB")


if __name__ == "__main__":
    main()
