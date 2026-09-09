#!/usr/bin/env python3
"""warmup_request must match a bundle that exists, or decline to guess."""
from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from warmup import warmup_request  # noqa: E402


def _bundle(tmp_path: Path, engine: str, resolution: int, width: int | None = None):
    d = tmp_path / "engines" / engine
    d.mkdir(parents=True)
    meta = {"resolution": resolution}
    if width is not None:
        meta["width"] = width
    (d / "metadata.json").write_text(json.dumps(meta))
    return tmp_path / "engines"


def _catalog(tmp_path: Path, body: str) -> Path:
    p = tmp_path / "cat.yaml"
    p.write_text(body)
    return p


def test_size_comes_from_the_bundle_not_the_catalog(tmp_path):
    """The bug this exists to prevent: a hardcoded size outliving a rebuild.

    modal_flux_app.py warmed at 512x512 after its engines were rebuilt at 1024, so
    every warm-up failed the resolution guard into a bare except - silently, since
    a skipped warm-up still starts the container.
    """
    engines = _bundle(tmp_path, "bf16-schnell-1024", 1024)
    cat = _catalog(tmp_path, """
architecture: flux
variants:
  - id: bf16-schnell
    serving:
      engine: bf16-schnell-1024
    registry:
      defaultSteps: 4
""")
    body = warmup_request(cat, engines)
    assert body["variantId"] == "bf16-schnell", "warm the catalog id, not the engine"
    assert (body["width"], body["height"]) == (1024, 1024), \
        f"FAIL: warmed at {body['width']}x{body['height']}, engine is 1024x1024"


def test_non_square_and_explicit_width(tmp_path):
    engines = _bundle(tmp_path, "e", 512, width=768)
    cat = _catalog(tmp_path, "variants:\n  - id: v\n    serving:\n      engine: e\n")
    body = warmup_request(cat, engines)
    assert (body["width"], body["height"]) == (768, 512)


def test_declines_rather_than_guessing(tmp_path):
    """None means 'nothing safe to warm'. A caller can report that; a guess
    produces a request that fails and a container that claims to be warm."""
    engines = tmp_path / "engines"
    engines.mkdir()

    # No catalog file at all.
    assert warmup_request(tmp_path / "missing.yaml", engines) is None
    # Catalog with no variants.
    assert warmup_request(_catalog(tmp_path, "architecture: flux\n"), engines) is None
    # Variant whose bundle has not been built.
    cat = _catalog(tmp_path, "variants:\n  - id: v\n    serving:\n      engine: nope\n")
    assert warmup_request(cat, engines) is None
    # Bundle present but metadata carries no resolution (a pre-metadata build).
    d = engines / "old"
    d.mkdir()
    (d / "metadata.json").write_text(json.dumps({"engine": "old"}))
    cat = _catalog(tmp_path, "variants:\n  - id: v\n    serving:\n      engine: old\n")
    assert warmup_request(cat, engines) is None


def test_engine_defaults_to_the_variant_id(tmp_path):
    """serving.engine is optional; Registry defaults it to the variant id."""
    engines = _bundle(tmp_path, "v", 512)
    cat = _catalog(tmp_path, "variants:\n  - id: v\n")
    assert warmup_request(cat, engines)["width"] == 512


def test_steps_and_guidance_are_the_callers_choice(tmp_path):
    engines = _bundle(tmp_path, "e", 512)
    cat = _catalog(tmp_path, "variants:\n  - id: v\n    serving:\n      engine: e\n")
    body = warmup_request(cat, engines, steps=4, guidance=4.0)
    assert body["steps"] == 4 and body["guidance"] == 4.0
    # Omitted for planes where guidance is meaningless (schnell is distilled).
    assert "guidance" not in warmup_request(cat, engines)


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-q"]))
