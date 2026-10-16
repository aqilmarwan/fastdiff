#!/usr/bin/env python3
"""Local (CPU) tests for the INT8 recipes and the prompt-adherence gate.

The gate and the recipes decide which engine customers get, and neither can be
checked cheaply on a GPU, so their logic is pinned here:
  1. the cross-attention recipes keep exactly the text-reading projections FP16,
  2. calibration batches are spread across every captured prompt,
  3. the gate fails a candidate that loses the subject, even when its mean holds.

Run:  python -m pytest pipelines/tests/test_adherence.py
Needs: torch + diffusers (CPU) for the tiny SDXL-shaped UNet.
"""
from __future__ import annotations

import sys
from fnmatch import fnmatch
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import adherence  # noqa: E402
from build_engines import CROSS_ATTN_KV, INT8_RECIPES, KEEP_FP16, _spread  # noqa: E402
from capture_calib import PROMPTS as CALIBRATION_PROMPTS  # noqa: E402
from test_quant_logic import tiny_sdxl_unet  # noqa: E402


def _kept_fp16(recipe: str) -> set[str]:
    """Linear/Conv layers a recipe excludes, matched the way ModelOpt matches its
    "*<name>*" wildcards against quantizer names."""
    extra = INT8_RECIPES[recipe][2]
    unet = tiny_sdxl_unet()
    return {
        name for name, module in unet.named_modules()
        if isinstance(module, (torch.nn.Linear, torch.nn.Conv2d))
        and any(fnmatch(f"{name}.input_quantizer", f"*{sub}*") for sub in KEEP_FP16 + extra)
    }


def test_xattn_recipes_keep_only_text_projections_fp16():
    extra = _kept_fp16("max-xattn16") - _kept_fp16("max")
    assert extra, "the cross-attention recipe kept nothing extra in FP16"
    assert all(name.endswith(("attn2.to_k", "attn2.to_v")) for name in extra), sorted(extra)[:4]
    # Self-attention and the query side still quantize: the speed has to come from somewhere.
    assert not any(name.endswith(("attn1.to_k", "attn2.to_q")) for name in _kept_fp16("max-xattn16"))
    assert INT8_RECIPES["smoothquant-xattn16"][2] == CROSS_ATTN_KV


def test_calibration_spreads_across_prompts():
    # capture_calib writes 10 timesteps per prompt, prompt after prompt.
    files = [f"p{p:02d}-t{t}" for p in range(30) for t in range(10)]
    picked = _spread(files, 64)
    assert len(picked) == 64 and len(set(picked)) == 64
    assert {name[:3] for name in picked} == {f"p{p:02d}" for p in range(30)}
    assert _spread(files[:5], 64) == files[:5]


def test_eval_prompts_are_held_out():
    assert not set(adherence.EVAL_PROMPTS) & set(CALIBRATION_PROMPTS)
    assert len(set(adherence.EVAL_PROMPTS)) == len(adherence.EVAL_PROMPTS)


def test_gate_passes_noise_and_fails_lost_subjects():
    prompts = [f"p{i}" for i in range(8)]
    reference = [32.0] * 8
    assert adherence.judge(prompts, reference, [31.6] * 8).passed

    # Two subjects lost outright, the rest slightly better: the mean barely moves,
    # but this is exactly the failure that shipped. It must not pass.
    lost = [26.0, 26.5] + [33.4] * 6
    verdict = adherence.judge(prompts, reference, lost)
    assert verdict.mean_drop <= adherence.MAX_MEAN_DROP
    assert verdict.misses == ["p0", "p1"] and not verdict.passed

    # A broad slide with no single miss fails on the mean.
    assert not adherence.judge(prompts, reference, [30.5] * 8).passed

    # One noisy prompt is tolerated: near-identical images can swing ~4 points.
    assert adherence.judge(prompts, reference, [27.5] + [32.0] * 7).passed


def test_gate_fails_an_engine_slower_than_fp16():
    prompts = [f"p{i}" for i in range(4)]
    same = [30.0] * 4
    assert adherence.judge(prompts, same, same, reference_ms=1500, candidate_ms=1100).passed
    slow = adherence.judge(prompts, same, same, reference_ms=1500, candidate_ms=1700)
    assert not slow.passed and "0.88x" in slow.summary()
    # The PyTorch recipe probe measures no speed; that is not a failure.
    assert adherence.judge(prompts, same, same).passed


def test_rebuild_may_match_the_reference_speed_but_not_lose_it():
    prompts = [f"p{i}" for i in range(4)]
    same = [30.0] * 4
    assert adherence.judge(prompts, same, same, reference_ms=1800, candidate_ms=1840, speed_rule="no-slower").passed
    assert not adherence.judge(prompts, same, same, reference_ms=1800, candidate_ms=1900, speed_rule="no-slower").passed
    # A quantized engine that is merely as fast as fp16 has no reason to ship.
    assert not adherence.judge(prompts, same, same, reference_ms=1800, candidate_ms=1800).passed


def test_miss_tolerance_scales_with_how_many_images_are_judged():
    square = [f"p{i}" for i in range(16)]
    assert adherence.judge(square, [30.0] * 16, [30.0] * 16).max_misses == adherence.MAX_MISSES
    # 16 square plus 18 wide (6 prompts x 3 shapes) is twice the evidence.
    both = square + [f"w{i}" for i in range(18)]
    assert adherence.judge(both, [30.0] * 34, [30.0] * 34).max_misses == 2 * adherence.MAX_MISSES


if __name__ == "__main__":
    test_xattn_recipes_keep_only_text_projections_fp16()
    test_calibration_spreads_across_prompts()
    test_eval_prompts_are_held_out()
    test_gate_passes_noise_and_fails_lost_subjects()
    test_gate_fails_an_engine_slower_than_fp16()
    test_rebuild_may_match_the_reference_speed_but_not_lose_it()
    test_miss_tolerance_scales_with_how_many_images_are_judged()
    print("ALL ADHERENCE TESTS PASSED")
