#!/usr/bin/env python3
"""The FP8 prediction has to be computable before the build, and has to be wrong
in the right places.

pipelines/model_probe.py claims it can tell FLUX.1's regime from FLUX.2's by
parameter share alone, without a GPU. These tests hold it to that on synthetic
models whose answer is known by construction, and pin the two traps that have
already cost this repo a bring-up each: a `contains` pattern that swallows the
hot path, and a keep-list big enough to make FP8 pointless while looking like it
worked.

Run:  python pipelines/tests/test_model_probe.py
CPU only, no torch needed.
"""
from __future__ import annotations

import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import model_probe as mp  # noqa: E402

from model_probe import (  # noqa: E402
    ANCHOR_FLUX1,
    ANCHOR_TOLERANCE,
    largest_parameters,
    ANCHOR_FLUX2,
    collapse_module_names,
    fp8_outlook,
    keep_list_warning,
    looks_like_modulation,
    matches_keep_list,
    modulation_report,
    predicted_plan_ratio,
    quantised_param_share,
)

D = 3072


def _flux1_like(blocks: int = 57) -> list[tuple[str, int, bool]]:
    """Per-block modulation: a d -> 6d Linear in every block, as FLUX.1 has."""
    rows = [("x_embedder", 64 * D, True), ("proj_out", D * 64, True)]
    for i in range(blocks):
        rows += [
            (f"transformer_blocks.{i}.norm1.linear", D * 6 * D, True),
            (f"transformer_blocks.{i}.attn.to_q", D * D, True),
            (f"transformer_blocks.{i}.attn.to_out.0", D * D, True),
            (f"transformer_blocks.{i}.ff.net.0.proj", D * 4 * D, True),
            (f"transformer_blocks.{i}.norm1.norm", D, False),
        ]
    return rows


def _flux2_like(blocks: int = 57) -> list[tuple[str, int, bool]]:
    """Shared modulation: the same d -> 6d matrix, once, at the top level."""
    rows = [("x_embedder", 64 * D, True), ("proj_out", D * 64, True),
            ("single_stream_modulation.linear", D * 6 * D, True)]
    for i in range(blocks):
        rows += [
            (f"transformer_blocks.{i}.attn.to_q", D * D, True),
            (f"transformer_blocks.{i}.attn.to_out.0", D * D, True),
            (f"transformer_blocks.{i}.ff.net.0.proj", D * 4 * D, True),
            (f"transformer_blocks.{i}.norm1.norm", D, False),
        ]
    return rows


FLUX1_KEEP = {"exact": ("x_embedder", "proj_out"),
              "contains": ("norm1.linear",)}
FLUX2_KEEP = {"exact": ("x_embedder", "proj_out"),
              "contains": ("single_stream_modulation.linear",)}


def test_collapse_folds_indices_but_not_other_numbers():
    names = ["transformer_blocks.0.attn.to_q", "transformer_blocks.41.attn.to_q",
             "blocks.3.ff.net.0.proj", "time_embed.linear_1"]
    out = collapse_module_names(names)
    assert "transformer_blocks.N.attn.to_q" in out
    assert len([n for n in out if "attn.to_q" in n]) == 1, \
        f"FAIL: 57 blocks must collapse to one shape, got {out}"
    # linear_1 is a name, not an index: there is no dot before the digit.
    assert "time_embed.linear_1" in out, f"FAIL: suffix digit eaten: {out}"
    print("[probe] OK indices collapse, name suffixes survive")


def test_contains_swallows_the_hot_path_and_exact_does_not():
    """The trap flux_engines.py documents: `proj_out` as a substring is the model."""
    block = "single_transformer_blocks.12.proj_out"
    assert matches_keep_list(block, contains=("proj_out",)), \
        "FAIL: contains must match the block's own proj_out, that is the hazard"
    assert not matches_keep_list(block, exact=("proj_out",)), \
        "FAIL: exact must not match a block's proj_out"
    assert matches_keep_list("proj_out", exact=("proj_out",))
    print("[probe] OK exact vs contains distinction holds")


def test_per_block_modulation_is_a_different_regime_from_shared():
    """The whole claim: the same safety rationale costs 30x more weight per block."""
    one = quantised_param_share(_flux1_like(), **FLUX1_KEEP)
    two = quantised_param_share(_flux2_like(), **FLUX2_KEEP)
    assert one["kept_by_keeplist_share"] > 0.30, \
        f"FAIL: per-block modulation should dominate, got {one['kept_by_keeplist_share']:.1%}"
    assert two["kept_by_keeplist_share"] < 0.02, \
        f"FAIL: shared modulation should be negligible, got {two['kept_by_keeplist_share']:.1%}"
    assert two["quantised_share"] - one["quantised_share"] > 0.30, \
        "FAIL: the two regimes must be far apart in share, or the metric is useless"
    print(f"[probe] OK per-block keeps {one['kept_by_keeplist_share']:.1%} of weight, "
          f"shared keeps {two['kept_by_keeplist_share']:.2%}")


def test_the_warning_fires_on_the_regime_that_wasted_a_bring_up():
    one = quantised_param_share(_flux1_like(), **FLUX1_KEEP)
    two = quantised_param_share(_flux2_like(), **FLUX2_KEEP)
    warned = keep_list_warning(one)
    assert warned and "mostly unquantised" in warned, \
        f"FAIL: FLUX.1's regime must warn, got {warned!r}"
    assert "norm1.linear" in warned, "FAIL: the warning must name the culprit"
    assert keep_list_warning(two) is None, \
        "FAIL: shared modulation must not warn, it is the good case"
    print(f"[probe] OK warning fires only on the per-block regime: {warned[:60]}...")


def test_predicted_ratio_is_a_floor_under_both_measured_ratios():
    """A floor, not an estimate. If a real plan came in under it, the model is wrong."""
    assert predicted_plan_ratio(0.0) == 1.0
    assert predicted_plan_ratio(1.0) == 0.5
    one = quantised_param_share(_flux1_like(), **FLUX1_KEEP)
    two = quantised_param_share(_flux2_like(), **FLUX2_KEEP)
    assert predicted_plan_ratio(one["quantised_share"]) <= ANCHOR_FLUX1["plan_ratio"], \
        "FAIL: the floor must not exceed FLUX.1's measured 0.82"
    assert predicted_plan_ratio(two["quantised_share"]) <= ANCHOR_FLUX2["plan_ratio"], \
        "FAIL: the floor must not exceed FLUX.2's measured 0.51"
    print("[probe] OK predicted floors sit under both measured plan ratios")


def test_outlook_picks_the_nearest_measured_architecture_and_says_how_near():
    anchors = [dict(ANCHOR_FLUX1, quantised_share=0.37),
               dict(ANCHOR_FLUX2, quantised_share=0.97)]
    slow = fp8_outlook(0.40, anchors)
    fast = fp8_outlook(0.95, anchors)
    assert slow["nearest_measured"] == "FLUX.1-schnell" and "slower" in slow["prediction"]
    assert fast["nearest_measured"] == "FLUX.2-dev" and "faster" in fast["prediction"]
    middle = fp8_outlook(0.67, anchors)
    assert "untested" in middle["confidence"], \
        "FAIL: a share between the anchors must not be reported as confident"
    print("[probe] OK outlook ranks by share and flags the untested middle")


def test_it_refuses_to_guess():
    for bad, call in (("empty model", lambda: quantised_param_share([])),
                      ("share > 1", lambda: predicted_plan_ratio(1.4)),
                      ("no anchors", lambda: fp8_outlook(0.5, []))):
        try:
            call()
        except ValueError:
            continue
        raise AssertionError(f"FAIL: {bad} must raise, not return a number")
    print("[probe] OK refuses to produce a number it cannot support")



def test_modulation_regime_is_counted_not_eyeballed():
    """The one answer that sets the prediction, so it must be arithmetic.

    An earlier session assumed FLUX.2's modulation was per-block and scaled its
    keep-list expectation by block depth; the check then fired wrongly against
    the real 32B model. Counting parameter mass is what stops that recurring.
    """
    one = modulation_report(_flux1_like())
    two = modulation_report(_flux2_like())
    assert one["regime"] == "per-block", f"FAIL: got {one['regime']}"
    assert two["regime"] == "shared", f"FAIL: got {two['regime']}"
    assert "likely to lose" in one["fp8_reading"]
    assert "likely to pay" in two["fp8_reading"]
    assert one["modulation_share_of_total"] > 10 * two["modulation_share_of_total"], \
        "FAIL: the regimes must differ by an order of magnitude in weight"
    print(f"[probe] OK modulation regimes: per-block "
          f"{one['modulation_share_of_total']:.1%} of weight vs shared "
          f"{two['modulation_share_of_total']:.1%}")


def test_modulation_matcher_takes_the_names_every_architecture_actually_uses():
    for name in ("transformer_blocks.3.img_mod.1", "blocks.3.modulation",
                 "transformer_blocks.0.norm1.linear", "time_projection.1",
                 "single_stream_modulation.linear", "time_guidance_embed.linear_1",
                 # Wan 2.2's two, read off the checkpoint: a shared projection
                 # named time_proj, and a bare per-block parameter.
                 "condition_embedder.time_proj.weight",
                 "blocks.17.scale_shift_table"):
        assert looks_like_modulation(name), f"FAIL: missed {name}"
    for name in ("model.layers.0.self_attn.q_proj", "transformer_blocks.0.attn.to_q",
                 "transformer_blocks.0.ff.net.0.proj", "x_embedder"):
        assert not looks_like_modulation(name), f"FAIL: false positive on {name}"
    print("[probe] OK modulation matcher covers FLUX.1/FLUX.2/Qwen/Wan naming")


def test_a_model_with_no_modulation_says_so_instead_of_predicting():
    out = modulation_report([("attn.to_q", 100, True)])
    assert out["regime"] == "none-found"
    assert "Read the forward pass" in out["fp8_reading"], \
        "FAIL: an unrecognised architecture must send you to the source"
    print("[probe] OK unrecognised naming refuses to predict")


def _wan_like(blocks: int = 40) -> list[tuple[str, str, int, bool]]:
    """Wan 2.2's shape: modulation as a bare nn.Parameter on each block.

    A bare parameter has no module of its own, so its owner is the block. Read
    the owner alone and a 14B model reports no modulation at all, which is
    exactly what the first run of this probe said about Wan 2.2.
    """
    dim = 5120
    rows = [("patch_embedding", "patch_embedding.weight", 327680, True),
            ("proj_out", "proj_out.weight", 327680, True),
            # Shared across all blocks, the only modulation Linear in the model.
            ("condition_embedder.time_proj", "condition_embedder.time_proj.weight",
             dim * 6 * dim, True)]
    for i in range(blocks):
        rows += [
            # The bare parameter: tiny, and not a Linear, so ModelOpt cannot
            # quantise it whatever the keep-list says.
            (f"blocks.{i}", f"blocks.{i}.scale_shift_table", 6 * dim, False),
            (f"blocks.{i}.attn1.to_q", f"blocks.{i}.attn1.to_q.weight", dim * dim, True),
            (f"blocks.{i}.ffn.net.0.proj", f"blocks.{i}.ffn.net.0.proj.weight",
             dim * 4 * dim, True),
        ]
    return rows


def test_modulation_carried_as_a_bare_parameter_is_still_found():
    """The Wan 2.2 case. Owner-name matching reports none-found; that is the bug."""
    out = modulation_report(_wan_like())
    assert out["regime"] != "none-found", \
        "FAIL: a bare scale_shift_table parameter must be recognised as modulation"
    assert out["regime"] == "shared", (
        f"FAIL: Wan's only modulation Linear is shared, so the regime is shared, "
        f"got {out['regime']}")
    assert any("scale_shift_table" in n for n in out["per_block_modules"]), \
        f"FAIL: the per-block parameter must be listed: {out['per_block_modules']}"
    assert any("time_proj" in n for n in out["shared_modules"]), \
        f"FAIL: the shared time projection must be listed: {out['shared_modules']}"
    assert "likely to pay" in out["fp8_reading"]
    print(f"[probe] OK bare-parameter modulation found: "
          f"{out['regime']}, {out['modulation_share_of_total']:.1%} of weight")


def test_rows_may_be_short_or_long_but_not_wrong():
    assert quantised_param_share([("a", 10, True)])["total_params"] == 10
    assert quantised_param_share([("a", "a.weight", 10, True)])["total_params"] == 10
    try:
        quantised_param_share([("a", 10)])
    except ValueError as exc:
        assert "3 or 4" in str(exc)
    else:
        raise AssertionError("FAIL: a malformed row must raise, not be guessed at")
    print("[probe] OK rows accept both forms and reject malformed ones")


def test_largest_parameters_puts_the_cost_where_it_is():
    """The line that would have shortened both FLUX bring-ups."""
    top = largest_parameters(_flux1_like(), limit=3)
    first = next(iter(top))
    assert first == "transformer_blocks.N.norm1.linear", \
        f"FAIL: per-block modulation is the largest line item, got {first}"
    wan = largest_parameters(_wan_like(), limit=3)
    assert "scale_shift_table" not in str(list(wan)[:1]), \
        "FAIL: Wan's modulation is tiny and must not top the list"
    print(f"[probe] OK largest parameters: FLUX.1-like tops out at {first}")


def test_the_measured_anchors_tell_the_documented_story():
    """Pins the two shares the probe computed, against the outcome each produced.

    These are the numbers every video prediction is read against, so they are
    worth a test of their own. The relationship is the whole claim of
    docs/fp8-when-it-pays.md: the architecture that held 18.5% of its weight out
    of FP8 lost, the one that held 2.5% won, and nothing about the card appears
    in either number. flux_anchors() recomputes both live and refuses to run if
    they have drifted past ANCHOR_TOLERANCE.
    """
    assert ANCHOR_FLUX1["quantised_share"] < ANCHOR_FLUX2["quantised_share"], \
        "FAIL: FLUX.1 is the less-quantised of the two, that is the point"
    assert ANCHOR_FLUX1["plan_ratio"] > ANCHOR_FLUX2["plan_ratio"], \
        "FAIL: less quantised must mean a larger plan ratio"
    assert "slower" in ANCHOR_FLUX1["verdict"] and "faster" in ANCHOR_FLUX2["verdict"]
    # Plan sizes are recorded to 0.1 GB (33.0 / 64.5), so a measured ratio
    # carries about +/-0.002. Comparing to more digits than that is comparing to
    # rounding: FLUX.2's floor of 0.5125 against a measured 0.5116 is agreement,
    # not a violation, and saying otherwise would be false precision.
    precision = 0.01
    for anchor in (ANCHOR_FLUX1, ANCHOR_FLUX2):
        floor = predicted_plan_ratio(anchor["quantised_share"])
        assert floor <= anchor["plan_ratio"] + precision, (
            f"FAIL: {anchor['name']} floor {floor:.3f} exceeds its measured "
            f"ratio {anchor['plan_ratio']} by more than the {precision} the "
            f"plan sizes are quoted to; the floor model is wrong")
    # FLUX.2's measured ratio sits *on* its floor, within that precision, which
    # means essentially all of its quantisable weight really did end up in FP8.
    # FLUX.1's sits 0.23 above its floor, which does not: its real engine is far
    # less quantised than its keep-list alone accounts for, and nothing in
    # docs/fp8-when-it-pays.md explains the remainder yet. Hold both, because the
    # gap is the open question.
    gap1 = ANCHOR_FLUX1["plan_ratio"] - predicted_plan_ratio(ANCHOR_FLUX1["quantised_share"])
    gap2 = ANCHOR_FLUX2["plan_ratio"] - predicted_plan_ratio(ANCHOR_FLUX2["quantised_share"])
    assert gap1 > 0.15 and abs(gap2) < precision, (
        f"FAIL: the documented gap is FLUX.1 {gap1:.3f} vs FLUX.2 {gap2:.3f}; "
        f"if that has changed, docs/fp8-when-it-pays.md needs rewriting")
    assert 0 < ANCHOR_TOLERANCE < 0.1
    print(f"[probe] OK anchors hold: floor-to-measured gap FLUX.1 {gap1:.3f}, "
          f"FLUX.2 {gap2:.3f}")

if __name__ == "__main__":
    for name, fn in sorted(globals().items()):
        if name.startswith("test_"):
            fn()
    print("\n[probe] all probe tests passed")


# ---------------------------------------------------------------------------
# Mixture-of-experts timestep split


def test_unshifted_schedule_reproduces_the_prediction_the_doc_got_wrong():
    """At shift 1 the threshold is the boundary itself: 12.5% of the trajectory.

    docs/wan22-architecture.md predicted 12% of the work on the high-noise
    expert. This pins down *why* that was wrong rather than just that it was:
    12.5% is the right answer for a schedule with no flow shift, and Wan's
    scheduler config records `flow_shift: 3.0`.
    """
    assert mp.high_noise_sigma_threshold(0.875, 1.0) == pytest.approx(0.875)
    assert mp.high_noise_step_share(0.875, 1.0) == pytest.approx(0.125)


def test_the_real_shift_puts_two_and_a_half_times_more_work_on_the_high_expert():
    """Wan 2.2's own `flow_shift: 3.0` gives 30%, not 12.5%.

    This is the continuous limit. The measured split is a point higher, at
    32.5%, because the boundary step lands exactly on the boundary timestep -
    see `test_the_boundary_is_decided_in_integer_timesteps_not_in_sigma_space`.
    """
    assert mp.high_noise_sigma_threshold(0.875, 3.0) == pytest.approx(0.70)
    assert mp.high_noise_step_share(0.875, 3.0) == pytest.approx(0.30)


def test_closed_form_matches_the_measured_eight_step_render():
    """The 480p smoke render logged 6 high-noise and 10 low-noise calls.

    That is the only direct measurement of the split, so it is the one the
    closed form has to reproduce exactly.
    """
    split = mp.expert_step_split(steps=8, boundary_ratio=0.875, shift=3.0)
    assert split["high_noise_calls_cfg"] == 6
    assert split["low_noise_calls_cfg"] == 10
    assert split["high_noise_steps"] == 3


@pytest.mark.parametrize("steps,expected_high", [(40, 13), (50, 16)])
def test_the_share_is_stable_once_the_grid_is_fine_enough(steps, expected_high):
    """About 32% of the trajectory, whatever the step count - 13 steps of 40.

    The doc's "about 5 steps of 40" was wrong by a factor of 2.6, and the error
    compounds: at 12% a swap strategy pays for itself, at 32% it does not.
    """
    split = mp.expert_step_split(steps, boundary_ratio=0.875, shift=3.0)
    assert split["high_noise_steps"] == expected_high
    assert split["high_noise_share"] == pytest.approx(0.32, abs=0.01)


def test_the_boundary_is_decided_in_integer_timesteps_not_in_sigma_space():
    """The one-step miss that only a second measurement could catch.

    At 40 steps the boundary step's sigma is 0.875156, which the scheduler
    truncates to timestep 875 - exactly `boundary_ratio * 1000`, so
    `t >= boundary_timestep` selects the high-noise expert. Comparing sigmas
    against 0.875 in continuous space put it on the other side and predicted 12
    steps where the render measured 13.
    """
    timesteps = mp.flow_timesteps(40, shift=3.0)
    assert timesteps[12] == 875.0
    assert timesteps[11] == 887.0 and timesteps[13] == 861.0


def test_the_sigma_ladder_matches_the_live_scheduler():
    """Spot values pulled from UniPCMultistepScheduler on the real repo config.

    These are the numbers the reconstruction is only useful if it reproduces;
    without them the closed form is an assertion about diffusers, untested.
    """
    sigmas = mp.flow_sigmas(40, shift=3.0)
    for index, value in ((1, 0.99153405), (11, 0.88789248),
                         (12, 0.87515622), (15, 0.83355546)):
        assert sigmas[index] == pytest.approx(value, abs=2e-6)


def test_the_measured_forty_step_render_is_reproduced_exactly():
    """The 720p envelope render logged 26 high-noise and 54 low-noise calls."""
    split = mp.expert_step_split(steps=40, boundary_ratio=0.875, shift=3.0)
    assert split["high_noise_calls_cfg"] == 26
    assert split["low_noise_calls_cfg"] == 54


def test_sigma_schedule_descends_from_one_and_stays_in_range():
    sigmas = mp.flow_sigmas(steps=20, shift=3.0)
    assert len(sigmas) == 20
    assert sigmas[0] == pytest.approx(1.0, abs=1e-3)
    assert all(sigmas[i] > sigmas[i + 1] for i in range(len(sigmas) - 1))
    assert sigmas.min() > 0.0 and sigmas.max() <= 1.0


def test_a_bigger_shift_hands_the_high_noise_expert_more_work():
    shares = [mp.high_noise_step_share(0.875, s) for s in (1.0, 3.0, 5.0, 12.0)]
    assert shares == sorted(shares)
    assert shares[2] == pytest.approx(0.4167, abs=1e-3)


@pytest.mark.parametrize("boundary,shift", [(0.0, 3.0), (1.0, 3.0), (0.875, 0.5)])
def test_impossible_schedules_are_refused_rather_than_silently_wrong(boundary, shift):
    with pytest.raises(ValueError):
        mp.high_noise_sigma_threshold(boundary, shift)


# ---------------------------------------------------------------------------
# FLOPs against measured latency


def test_flops_reproduce_hunyuan_parameters_applied_per_video_token():
    """2.72B of 8.33B, which is what makes the modulation share affordable.

    54 layers at dim 2048 with mlp_ratio 4. The other 5.6B are the text stream,
    which runs over a few hundred tokens, and modulation, which runs once per
    block rather than once per token.
    """
    f = mp.transformer_flops(tokens=111_600, dim=2048, layers=54, ffn_dim=8192)
    assert f["params_per_token"] == pytest.approx(2.718e9, rel=0.01)


def test_flops_reproduce_wan_parameters_applied_per_video_token():
    """11.95B, 4.4x Hunyuan's, from a wider model with cross-attention."""
    f = mp.transformer_flops(tokens=75_600, dim=5120, layers=40, ffn_dim=13824,
                             extra_proj_per_layer=2)
    assert f["params_per_token"] == pytest.approx(11.95e9, rel=0.01)


def test_the_two_models_do_the_same_arithmetic_at_the_envelope():
    """Within 6%, which is the finding: the 3x latency gap is not FLOPs."""
    hy = mp.transformer_flops(111_600, dim=2048, layers=54, ffn_dim=8192)
    wan = mp.transformer_flops(75_600, dim=5120, layers=40, ffn_dim=13824,
                               extra_proj_per_layer=2)
    assert hy["total"] / wan["total"] == pytest.approx(0.94, abs=0.03)
    # And both are attention-dominated, so neither is a weight-bound workload.
    assert hy["attention_share"] > 0.85
    assert wan["attention_share"] > 0.70


def test_utilisation_separates_more_work_from_worse_hardware_use():
    """The measured calls: 17% of an H200 against 54%."""
    hy = mp.transformer_flops(111_600, dim=2048, layers=54, ffn_dim=8192)
    wan = mp.transformer_flops(75_600, dim=5120, layers=40, ffn_dim=13824,
                               extra_proj_per_layer=2)
    hy_u = mp.achieved_tflops(hy["total"], 36.176)
    wan_u = mp.achieved_tflops(wan["total"], 12.106)
    assert hy_u["utilisation"] == pytest.approx(0.17, abs=0.02)
    assert wan_u["utilisation"] == pytest.approx(0.54, abs=0.02)
    assert wan_u["achieved_tflops"] / hy_u["achieved_tflops"] > 3.0


def test_attention_grows_quadratically_and_linear_work_does_not():
    small = mp.transformer_flops(1000, dim=512, layers=2, ffn_dim=2048)
    big = mp.transformer_flops(2000, dim=512, layers=2, ffn_dim=2048)
    assert big["attention"] / small["attention"] == pytest.approx(4.0)
    assert big["linear"] / small["linear"] == pytest.approx(2.0)


@pytest.mark.parametrize("kwargs", [
    {"tokens": 0, "dim": 512, "layers": 2, "ffn_dim": 2048},
    {"tokens": 10, "dim": 0, "layers": 2, "ffn_dim": 2048},
    {"tokens": 10, "dim": 512, "layers": 0, "ffn_dim": 2048},
])
def test_degenerate_shapes_are_refused(kwargs):
    with pytest.raises(ValueError):
        mp.transformer_flops(**kwargs)


def test_zero_seconds_is_refused_rather_than_reported_as_infinite_speed():
    with pytest.raises(ValueError):
        mp.achieved_tflops(1e15, 0.0)
