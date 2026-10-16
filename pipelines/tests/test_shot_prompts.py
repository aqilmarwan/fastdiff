#!/usr/bin/env python3
"""Every SDXL prompt in the shot list fits CLIP's 77-token window
(docs/frontend-rebuild-prompt.md, 18.3): the text encoders silently drop the
rest, so a long prompt renders as a shorter one and nobody is told.

Counts with the real tokenizer (openai/clip-vit-large-patch14, the one SDXL's
first encoder uses); skipped where it cannot be loaded.
"""
from __future__ import annotations

import json
from pathlib import Path

import pytest

SHOTS = Path(__file__).resolve().parents[2] / "web" / "scripts" / "media" / "shots.json"
LIMIT = 75  # 77 minus the start and end tokens


def _sdxl_prompts():
    data = json.loads(SHOTS.read_text())
    for shot in data["shots"]:
        if shot["mode"] == "sharp":
            continue  # FLUX reads 256 tokens through T5
        for prompt in shot.get("keys") or [shot["prompt"]]:
            yield shot["id"], prompt


def test_every_sdxl_prompt_fits_clip():
    transformers = pytest.importorskip("transformers")
    try:
        tokenizer = transformers.CLIPTokenizer.from_pretrained("openai/clip-vit-large-patch14")
    except Exception as exc:  # offline, no cache
        pytest.skip(f"CLIP tokenizer unavailable: {exc}")
    over = [(shot, len(tokenizer(prompt).input_ids)) for shot, prompt in _sdxl_prompts()
            if len(tokenizer(prompt).input_ids) > LIMIT + 2]
    assert not over, f"prompts CLIP would truncate: {over}"
