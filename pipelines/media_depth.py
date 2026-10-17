"""Depth maps for parallax (docs/frontend-rebuild-prompt.md, 18.4.4 and G).

    python pipelines/media_depth.py OUT_DIR IMAGE [IMAGE ...]

Depth Anything V2 **Small** (Apache-2.0; Base and Large are non-commercial and
not allowed), run on a laptop -- Apple's GPU where there is one. Each map is
written as OUT_DIR/<image stem>.png: near is bright, at half the image's
resolution, 8-bit greyscale. 8 bits because browsers decode a PNG to 8 bits a
channel before WebGL samples it; a 16-bit file only costs bytes.
"""

from __future__ import annotations

import sys
from pathlib import Path

MODEL = "depth-anything/Depth-Anything-V2-Small-hf"


def main(out_dir: str, images: list[str]) -> None:
    import numpy
    import torch
    from PIL import Image
    from transformers import pipeline

    device = "mps" if torch.backends.mps.is_available() else ("cuda" if torch.cuda.is_available() else "cpu")
    estimate = pipeline("depth-estimation", model=MODEL, device=device)
    target = Path(out_dir)
    target.mkdir(parents=True, exist_ok=True)
    for path in images:
        image = Image.open(path).convert("RGB")
        depth = estimate(image)["predicted_depth"]
        depth = torch.nn.functional.interpolate(depth[None] if depth.ndim == 3 else depth[None, None],
                                                size=(image.height // 2, image.width // 2), mode="bicubic",
                                                align_corners=False).squeeze().cpu().numpy()
        # Depth Anything predicts relative inverse depth: larger is nearer, as Parallax wants.
        low, high = numpy.percentile(depth, 1), numpy.percentile(depth, 99)
        scaled = numpy.clip((depth - low) / max(high - low, 1e-6), 0, 1)
        out = target / f"{Path(path).stem}.png"
        Image.fromarray((scaled * 255).round().astype(numpy.uint8), "L").save(out, optimize=True)
        print(f"{path} -> {out} ({out.stat().st_size // 1024} KB)")


if __name__ == "__main__":
    if len(sys.argv) < 3:
        sys.exit(__doc__)
    main(sys.argv[1], sys.argv[2:])
