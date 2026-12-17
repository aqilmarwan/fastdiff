#!/usr/bin/env python3
"""The FP8 keep-list must match the modules it claims, and only those.

This is the highest-stakes cheap test in the FLUX work. ModelOpt 0.29 ships no
diffusion filter_func, so the list of layers held out of FP8 is hand-written -- and
both ways of getting it wrong are silent:

  * matches nothing -> the embeddings and AdaLN modulators are quantised, the
    engine builds and runs, and the image is noise
  * matches everything -> nothing is quantised, the engine is bf16 wearing an FP8
    label, and the benchmark reports a speedup that is not there

Neither fails at build time. Both cost an hour on a 12B model to discover.

Run:  python pipelines/tests/test_flux_filter.py
Needs: torch + diffusers (CPU); runs in ci-pipelines.yml.
"""
from __future__ import annotations

import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from flux_engines import (  # noqa: E402
    FLUX_KEEP_CONTAINS,
    FLUX_KEEP_EXACT,
    PACKED_FEATURES,
    disable_fp8_on_fragile_layers,
    keep_list_param_share,
)


class FakeQuantizer:
    def __init__(self):
        self.enabled = True

    def disable(self):
        self.enabled = False


def tiny_flux(num_layers=2, num_single_layers=2):
    from diffusers import FluxTransformer2DModel

    return FluxTransformer2DModel(
        patch_size=1, in_channels=PACKED_FEATURES, num_layers=num_layers,
        num_single_layers=num_single_layers, attention_head_dim=16,
        num_attention_heads=2, joint_attention_dim=32, pooled_projection_dim=8,
        guidance_embeds=False, axes_dims_rope=(4, 6, 6),
    ).eval()


def attach_fake_quantizers(model):
    """Stand in for ModelOpt: every Linear gets quantizers, as mtq.quantize does."""
    n = 0
    for m in model.modules():
        if isinstance(m, torch.nn.Linear):
            m.input_quantizer = FakeQuantizer()
            m.weight_quantizer = FakeQuantizer()
            n += 1
    return n


def test_keep_list_matches_real_modules_and_spares_the_hot_path():
    model = tiny_flux()
    total = attach_fake_quantizers(model)
    assert total > 0, "FAIL: fixture attached no quantizers"

    kept = disable_fp8_on_fragile_layers(model)
    assert kept > 0, "FAIL: keep-list matched nothing"

    disabled, enabled = [], []
    for name, m in model.named_modules():
        q = getattr(m, "input_quantizer", None)
        if q is None:
            continue
        (disabled if not q.enabled else enabled).append(name)

    print(f"\n[filter] {total} quantised Linears: {len(disabled)} held in high "
          f"precision, {len(enabled)} left for FP8")

    # Every name in the list must actually appear, or it is dead weight that reads
    # as protection.
    for needle in FLUX_KEEP_EXACT:
        assert needle in disabled, f"FAIL: exact match '{needle}' protected nothing"
        print(f"[filter]   OK exact    {needle:22s}")
    for needle in FLUX_KEEP_CONTAINS:
        hits = [n for n in disabled if needle in n]
        assert hits, f"FAIL: '{needle}' protected nothing -- stale name for this diffusers version"
        print(f"[filter]   OK contains {needle:22s} -> {len(hits)}, e.g. {hits[0]}")

    # The per-block projections are ordinary compute and must stay quantisable:
    # matching `proj_out` as a substring would hold 38 of them out of FP8.
    block_proj = [n for n in disabled if "blocks." in n and n.endswith("proj_out")]
    assert not block_proj, (
        f"FAIL: per-block proj_out held in high precision ({block_proj[:2]}); that is "
        f"hot-path compute and hands back most of what FP8 buys"
    )
    print(f"[filter]   OK per-block proj_out left quantisable "
          f"({len([n for n in enabled if n.endswith('proj_out')])} of them)")

    # The bulk of the compute must still be quantised, or FP8 buys nothing.
    attn = [n for n in enabled if ".attn." in n and n.endswith(("to_q", "to_k", "to_v"))]
    ff = [n for n in enabled if ".ff." in n or "proj_mlp" in n]
    assert attn, "FAIL: no attention projections left for FP8 -- the filter is too broad"
    assert ff, "FAIL: no feed-forward layers left for FP8 -- the filter is too broad"
    assert len(enabled) > len(disabled), (
        f"FAIL: more layers protected ({len(disabled)}) than quantised ({len(enabled)}); "
        f"that is a bf16 engine wearing an FP8 label"
    )
    print(f"[filter]   OK {len(attn)} attention projections and {len(ff)} feed-forward "
          f"layers remain quantisable")


def test_raises_when_it_matches_nothing():
    """The guard itself must work: silence here is the expensive outcome."""
    model = tiny_flux()
    attach_fake_quantizers(model)
    try:
        disable_fp8_on_fragile_layers(model, exact=("conv_in",),
                                      contains=("time_emb_proj", "add_embedding"))
    except RuntimeError as exc:
        assert "matched 0 quantised modules" in str(exc)
        print("[filter]   OK the SDXL keep-list raises here rather than silently "
              "quantising everything")
        return
    raise AssertionError("FAIL: an SDXL keep-list on a DiT must raise, not pass")


def test_raises_when_it_matches_too_few():
    """Partial matches are the real danger, and zero-checking cannot see them.

    Reusing FLUX.1's keep-list against FLUX.2 matches four of its seven patterns:
    x_embedder, context_embedder, proj_out and norm_out.linear all exist there,
    while time_text_embed is renamed and the two norm1 modulators are gone. A
    non-zero guard calls that success. Only an expected count catches it.
    """
    model = tiny_flux()
    attach_fake_quantizers(model)
    full = disable_fp8_on_fragile_layers(model)

    model = tiny_flux()
    attach_fake_quantizers(model)
    try:
        disable_fp8_on_fragile_layers(
            model,
            exact=("x_embedder",),               # a real but incomplete subset
            contains=(),
            min_expected=full,
        )
    except RuntimeError as exc:
        assert "expected at least" in str(exc)
        print(f"[filter]   OK a partial match (1 of {full}) raises rather than passing")
        return
    raise AssertionError("FAIL: an incomplete keep-list must raise when a count is given")


def test_flux2_spec_keeps_what_flux1_would_miss():
    """The FLUX.2 keep-list must name modules FLUX.1's patterns do not reach."""
    from flux_engines import FLUX1_SCHNELL, FLUX2_DEV

    only_f2 = set(FLUX2_DEV.keep_contains) - set(FLUX1_SCHNELL.keep_contains)
    assert "time_guidance_embed" in only_f2, \
        "FAIL: FLUX.2 renamed time_text_embed; the spec must say so"
    assert any("modulation" in k for k in only_f2), \
        "FAIL: FLUX.2 hoisted the norm1 modulators to shared *_modulation modules"
    # And the reverse: FLUX.1's per-block modulators must not be carried over.
    assert "norm1.linear" not in FLUX2_DEV.keep_contains, \
        "FAIL: transformer_blocks.N.norm1 has no .linear child in FLUX.2"
    print(f"[filter]   OK the FLUX.2 keep-list adds {sorted(only_f2)} "
          "and drops FLUX.1's per-block modulators")


def test_scales_with_depth():
    """Per-block modulators must be caught in every block, not just the first."""
    shallow, deep = tiny_flux(1, 1), tiny_flux(4, 4)
    attach_fake_quantizers(shallow)
    attach_fake_quantizers(deep)
    n_shallow = disable_fp8_on_fragile_layers(shallow)
    n_deep = disable_fp8_on_fragile_layers(deep)
    assert n_deep > n_shallow, f"FAIL: {n_deep} protected at depth 4 vs {n_shallow} at depth 1"
    print(f"[filter]   OK protection scales with depth ({n_shallow} -> {n_deep})")


def test_param_share_is_reported_and_is_not_the_module_count():
    """The module count and the weight share answer different questions.

    FLUX.1 matches 115 modules holding 18.5% of the weight and lost to bf16;
    FLUX.2 matches 4 holding 2.5% and beat it by 1.35x. A build that only logs
    the count cannot tell those two apart, which is the whole reason the share
    is computed at build time and not just in Phase 0.
    """
    model = tiny_flux(4, 4)
    report = keep_list_param_share(model, exact=FLUX_KEEP_EXACT,
                                   contains=FLUX_KEEP_CONTAINS)
    share = report["kept_by_keeplist_share"]
    assert 0.0 < share < 1.0, f"FAIL: implausible keep-list share {share}"
    # The three buckets must account for every parameter exactly once.
    assert report["quantised_params"] + report["kept_by_keeplist_params"] \
        + report["not_quantisable_params"] == report["total_params"], \
        "FAIL: the parameter buckets do not sum to the model"
    # And the share must be driven by the per-block modulators, as on the real model.
    biggest = next(iter(report["kept_modules"]))
    assert "norm1" in biggest or "time_text_embed" in biggest, \
        f"FAIL: the keep-list's weight is in {biggest}, not the modulators"
    print(f"[filter]   OK keep-list holds {share:.1%} of parameters, "
          f"largest {biggest}")


def test_share_guard_fires_on_a_keep_list_that_swallows_the_model():
    """The silent failure: a keep-list so wide the engine is bf16 in an FP8 label.

    disable_fp8_on_fragile_layers must not raise on it -- a heavy keep-list is
    sometimes deliberate, and Hunyuan's conservative option is predicted to land
    at 33% on purpose -- but it must say so.
    """
    from model_probe import keep_list_warning

    model = tiny_flux(4, 4)
    attach_fake_quantizers(model)
    # "to_" catches every attention projection: the hot path itself.
    wide = keep_list_param_share(model, contains=("to_", "ff.net", "norm1"))
    assert wide["kept_by_keeplist_share"] > 0.20, \
        f"FAIL: fixture keep-list only holds {wide['kept_by_keeplist_share']:.1%}"
    assert keep_list_warning(wide), "FAIL: the guard stayed silent on a wide keep-list"
    narrow = keep_list_param_share(model, exact=("proj_out",))
    assert keep_list_warning(narrow) is None, \
        "FAIL: the guard fired on a keep-list holding almost nothing"
    print(f"[filter]   OK the guard fires at {wide['kept_by_keeplist_share']:.1%} "
          f"and stays quiet at {narrow['kept_by_keeplist_share']:.1%}")


if __name__ == "__main__":
    test_keep_list_matches_real_modules_and_spares_the_hot_path()
    test_raises_when_it_matches_nothing()
    test_raises_when_it_matches_too_few()
    test_flux2_spec_keeps_what_flux1_would_miss()
    test_scales_with_depth()
    test_param_share_is_reported_and_is_not_the_module_count()
    test_share_guard_fires_on_a_keep_list_that_swallows_the_model()
    print("\nALL FLUX FP8 FILTER TESTS PASSED")
