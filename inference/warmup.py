"""Build a container warm-up request from the catalog and the built bundle.

Lives beside the serving code rather than in each Modal app because both FLUX
planes need it and it is the kind of thing that rots silently when duplicated.

The bug it exists to prevent has already shipped once. `modal_flux_app.py` warmed
at a hardcoded 512x512 while its engines were rebuilt at 1024, so every warm-up
began failing the resolution guard and landing in a bare `except`. The container
still started and still reported itself warm; the only symptom was that the first
real request paid a cold start under a claim of warm p95.

FLUX engines are built per resolution -- the image size *is* the transformer's
sequence length, baked into the plan -- so the size is a property of the bundle,
and the bundle's metadata.json is the only honest source for it.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Optional


def warmup_request(catalog_path: str | Path, engine_dir: str | Path,
                   steps: int = 4, guidance: Optional[float] = None) -> Optional[dict]:
    """Return a POST /generate body that matches a bundle actually on disk.

    Returns None -- rather than raising or guessing -- when there is nothing safe
    to warm: no catalog, no variants, or no built bundle for the first one. A
    caller that cannot warm should say so, not fail to start.

    `steps` defaults to 4 regardless of the variant's `defaultSteps`. Warming
    deserialises the plan and loads the text encoder, and every step past the first
    proves nothing more while adding to a cold start that is already minutes long.
    """
    import yaml

    catalog_path, engine_dir = Path(catalog_path), Path(engine_dir)
    if not catalog_path.is_file():
        return None

    catalog = yaml.safe_load(catalog_path.read_text()) or {}
    variants = catalog.get("variants") or []
    if not variants:
        return None

    # The first variant is the baseline the others are measured against. With one
    # resident bundle, warming the baseline means the comparison's reference point
    # is the one that never pays a cold start.
    variant = variants[0]
    engine = (variant.get("serving") or {}).get("engine") or variant.get("id")
    if not engine:
        return None

    meta_path = engine_dir / engine / "metadata.json"
    if not meta_path.is_file():
        return None

    try:
        meta = json.loads(meta_path.read_text())
    except (OSError, ValueError):
        return None

    height = meta.get("resolution")
    if height is None:
        return None
    width = meta.get("width", height)

    body = {
        "prompt": "warmup",
        "variantId": variant["id"],
        "steps": steps,
        "seed": 1,
        "width": width,
        "height": height,
    }
    if guidance is not None:
        body["guidance"] = guidance
    return body
