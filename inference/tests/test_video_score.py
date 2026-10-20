#!/usr/bin/env python3
"""The harness has to see what a per-frame metric cannot, and has to refuse to
call noise a result.

Two claims are worth testing and the rest follows from them:

  * **Warp residual discounts motion and keeps flicker.** A clip that moves and a
    clip that flickers look equally different frame to frame; only one of them is
    damage. If the residual cannot separate those two, the whole metric is a
    frame difference with extra steps.
  * **A delta inside the noise floor is not a finding.** Attention kernels and
    tiled VAE decode are not bit-deterministic. Both FLUX catalogs reported FP8
    quality without bounding that spread, which is the specific mistake this
    module exists to prevent.

Run:  python inference/tests/test_video_score.py
CPU only, numpy only, no model weights.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import video_score as vs  # noqa: E402

from video_score import (  # noqa: E402
    CALIBRATION_PROMPTS,
    METRICS,
    SCORING_PROMPTS,
    STATIC_CONTROL_INDEX,
    assert_disjoint,
    embedding_drift,
    flicker,
    jerk,
    MIN_REFERENCE_RUNS,
    judge,
    mean_pixel_delta,
    per_frame_adherence,
    reference_profile,
    score_clip,
    warp_forward,
    warp_residual,
)

H = W = 64
T = 8
RNG = np.random.default_rng(20261019)


def _texture(h: int = H + 32, w: int = W + 32) -> np.ndarray:
    """A still with structure at every scale, so a warp has something to match."""
    ys, xs = np.meshgrid(np.arange(h), np.arange(w), indexing="ij")
    base = (80 + 60 * np.sin(xs / 3.0) + 50 * np.cos(ys / 5.0)
            + 30 * np.sin((xs + ys) / 8.0))
    noise = RNG.normal(0, 8, size=(h, w))
    return np.clip(base + noise, 0, 255)[..., None].repeat(3, axis=-1)


def _moving_clip(dx: int = 3, dy: int = 2):
    """Pure translation: every frame is the last one, shifted. No damage at all.

    The window slides down and right across the texture, so the *content* slides
    up and left, and the flow is negative. Getting this sign backwards makes the
    warp twice as wrong as no warp at all, so it is worth stating rather than
    inferring.
    """
    big = _texture()
    frames = np.stack([big[dy * t: dy * t + H, dx * t: dx * t + W]
                       for t in range(T)])
    flow = np.zeros((H, W, 2), dtype=np.float32)
    flow[..., 0], flow[..., 1] = -dx, -dy
    return frames, [flow.copy() for _ in range(T - 1)]


def _flickering_clip(amplitude: float = 12.0):
    """No motion at all, just a brightness that will not sit still."""
    still = _texture()[:H, :W]
    frames = np.stack([np.clip(still + amplitude * (-1) ** t, 0, 255)
                       for t in range(T)])
    flow = np.zeros((H, W, 2), dtype=np.float32)
    return frames, [flow.copy() for _ in range(T - 1)]


def _naive_frame_difference(frames) -> float:
    """What a metric with no notion of motion would report."""
    arr = np.asarray(frames, dtype=np.float32)
    return float(np.abs(arr[1:] - arr[:-1]).mean())


def test_the_prompt_sets_are_disjoint_and_have_a_static_control():
    assert_disjoint()
    assert len(SCORING_PROMPTS) >= 12 and len(CALIBRATION_PROMPTS) >= 8
    control = SCORING_PROMPTS[STATIC_CONTROL_INDEX]
    assert "no movement" in control, f"FAIL: the control must be static: {control}"
    try:
        assert_disjoint(("a shared prompt",), ("a shared prompt",))
    except ValueError as exc:
        assert "both" in str(exc)
    else:
        raise AssertionError("FAIL: an overlapping pair of sets must raise")
    try:
        assert_disjoint(("dup", "dup"), CALIBRATION_PROMPTS)
    except ValueError as exc:
        assert "duplicates" in str(exc)
    else:
        raise AssertionError("FAIL: duplicates must raise")
    print(f"[vid] OK {len(SCORING_PROMPTS)} scoring and "
          f"{len(CALIBRATION_PROMPTS)} calibration prompts, disjoint")


def test_warp_is_exact_for_a_known_translation():
    frames, flows = _moving_clip(dx=3, dy=2)
    warped = warp_forward(frames[0], flows[0])
    # Away from the edges the warp should reproduce the next frame exactly: it is
    # an integer shift and the bilinear weights collapse to 1 and 0.
    inner = (slice(8, -8), slice(8, -8))
    err = np.abs(warped[inner] - frames[1][inner]).max()
    assert err < 1e-3, f"FAIL: integer-shift warp is off by up to {err}"
    print("[vid] OK warp reproduces an integer translation exactly")


def test_warp_residual_discounts_motion_but_not_flicker():
    """The claim the whole metric rests on."""
    moving, moving_flows = _moving_clip()
    flickering, still_flows = _flickering_clip()

    naive_moving = _naive_frame_difference(moving)
    naive_flicker = _naive_frame_difference(flickering)
    # Both clips look about equally unstable to a metric with no flow.
    assert naive_moving > 10 and naive_flicker > 10, \
        f"FAIL: the fixtures must both move a lot: {naive_moving}, {naive_flicker}"

    res_moving = warp_residual(moving, moving_flows)
    res_flicker = warp_residual(flickering, still_flows)
    assert res_moving < 1.0, \
        f"FAIL: explained motion must leave almost nothing: {res_moving}"
    assert res_flicker > 10 * max(res_moving, 0.1), (
        f"FAIL: flicker must survive the warp. residual was {res_flicker} for "
        f"flicker against {res_moving} for motion")
    print(f"[vid] OK warp residual: motion {res_moving:.3f}, flicker "
          f"{res_flicker:.3f}, while a naive frame difference calls them "
          f"{naive_moving:.1f} and {naive_flicker:.1f}")


def test_flicker_is_measured_where_the_flow_says_nothing_moved():
    """A moving subject on a flickering background, which is the realistic case."""
    still = _texture()[:H, :W]
    frames, flows = [], []
    for t in range(T):
        frame = np.clip(still + 6.0 * (-1) ** t, 0, 255).copy()
        frame[20:36, 10 + 4 * t: 26 + 4 * t] = 255.0        # a bright moving block
        frames.append(frame)
    frames = np.stack(frames)
    for _ in range(T - 1):
        flow = np.zeros((H, W, 2), dtype=np.float32)
        flow[20:36, :, 0] = 4.0                             # only that band moves
        flows.append(flow)

    masked = flicker(frames, flows)
    whole = flicker(frames)
    assert masked < whole, (
        f"FAIL: masking the moving band must lower the flicker figure, "
        f"got {masked} masked vs {whole} whole-frame")
    assert masked > 5.0, f"FAIL: a 6-level background flicker must register: {masked}"
    print(f"[vid] OK flicker in static regions {masked:.2f} vs whole-frame "
          f"{whole:.2f}")


def test_flicker_reports_nan_rather_than_zero_when_everything_moved():
    """Zero would read as 'no flicker', which is the opposite of what happened."""
    frames, _ = _moving_clip()
    fast = [np.full((H, W, 2), 9.0, dtype=np.float32) for _ in range(T - 1)]
    out = flicker(frames, fast)
    assert np.isnan(out), f"FAIL: no static pixels must give nan, got {out}"
    print("[vid] OK a fully moving clip reports nan, not a reassuring zero")


def test_jerk_is_zero_for_constant_flow_and_large_for_stutter():
    _, steady = _moving_clip()
    assert jerk(steady) < 1e-6, "FAIL: constant flow has no jerk"
    stutter = [np.full((H, W, 2), 4.0 if i % 2 else 0.0, dtype=np.float32)
               for i in range(T - 1)]
    assert jerk(stutter) > 1.0, "FAIL: alternating flow must show as jerk"
    try:
        jerk(steady[:1])
    except ValueError:
        pass
    else:
        raise AssertionError("FAIL: jerk needs two flows to difference")
    print("[vid] OK jerk separates steady motion from stutter")


def test_embedding_drift_catches_slow_drift_that_hides_frame_to_frame():
    """Identity collapse over five seconds is slow. That is what makes it hard."""
    base = RNG.normal(size=512)
    other = RNG.normal(size=512)
    # Each step is a 2% rotation towards a different image: tiny per step, large
    # across the clip. This is the shape of the failure, not an invented one.
    drifting = [base * (1 - 0.02 * t) + other * (0.02 * t) for t in range(16)]
    from_first, consecutive = embedding_drift(drifting)
    assert from_first > 8 * consecutive, (
        f"FAIL: drift must be visible against the first frame "
        f"({from_first:.4f}) and nearly invisible frame to frame "
        f"({consecutive:.4f})")
    same = [base.copy() for _ in range(4)]
    assert embedding_drift(same) == (0.0, 0.0) or \
        max(embedding_drift(same)) < 1e-6, "FAIL: identical frames must not drift"
    print(f"[vid] OK drift from first {from_first:.4f} vs consecutive "
          f"{consecutive:.4f}")


def test_adherence_reports_the_worst_frame_not_just_the_mean():
    mean, worst = per_frame_adherence([31.0, 31.2, 30.8, 18.0, 31.1])
    assert abs(mean - 28.42) < 0.01 and worst == 18.0, \
        f"FAIL: got mean {mean}, min {worst}"
    print("[vid] OK a single collapsed frame survives the mean")


def test_a_report_omits_what_it_could_not_measure():
    frames, flows = _moving_clip()
    full = score_clip(frames, flows=flows, frame_clip_scores=[30.0, 29.0],
                      reference_frames=frames, backends={"flow": "test"})
    assert full["pixel_delta"] == 0.0
    for key in ("warp_residual", "flicker", "jerk", "clip_mean", "clip_min"):
        assert key in full, f"FAIL: {key} missing from a full report"
    assert "embedding_drift" not in full, \
        "FAIL: an unmeasured metric must be absent, not defaulted to zero"
    bare = score_clip(frames)
    assert bare["backends"]["flow"] == "none" and "warp_residual" not in bare
    print("[vid] OK reports carry only what was measured, and name the backend")


def test_the_floor_needs_enough_runs_to_estimate_a_spread():
    """Two runs is not a spread. An earlier version allowed it and clean reruns
    failed, because the range of two samples is a biased-low estimate."""
    frames, flows = _moving_clip()
    one = score_clip(frames, flows=flows, backends={"flow": "test"})
    for n in (1, 2, 3):
        try:
            reference_profile([dict(one, warp_residual=0.4 + 0.01 * i)
                               for i in range(n)])
        except ValueError as exc:
            assert "at least" in str(exc), str(exc)
        else:
            raise AssertionError(f"FAIL: a floor from {n} run(s) must raise")
    assert MIN_REFERENCE_RUNS == 4

    runs = [dict(one, warp_residual=v, flicker=0.5)
            for v in (0.40, 0.46, 0.43, 0.43)]
    expected, floor = reference_profile(runs)
    assert abs(expected["warp_residual"] - 0.43) < 1e-9, \
        f"FAIL: the expected value is the mean, got {expected['warp_residual']}"
    # Worked by hand: s = 0.0244949 over four runs, t(df=3) at 99% two-sided is
    # 5.841, and one new observation against a mean of four carries sqrt(1 + 1/4).
    want = 5.841 * 0.024494897 * (1.25) ** 0.5
    assert abs(floor["warp_residual"] - want) < 1e-5, \
        f"FAIL: tolerance should be {want:.5f}, got {floor['warp_residual']:.5f}"
    # A flat three sigma would have been 0.0822, half as wide, and was measured
    # to reject 3 clean reruns in 30.
    assert floor["warp_residual"] > 3.0 * 0.024494897 * 1.25 ** 0.5
    assert floor["flicker"] == 0.0, "FAIL: a metric that never moved has no slack"
    print(f"[vid] OK profile over 4 runs: mean "
          f"{expected['warp_residual']:.3f} +/- {floor['warp_residual']:.3f}")


def test_a_metric_with_too_few_samples_is_left_unfloored():
    """pixel_delta only has n-1 samples, so it is the one this protects."""
    runs = [{"backends": {}, "warp_residual": 0.4 + 0.01 * i, "flicker": 1.0,
             "jerk": 0.1} for i in range(4)]
    runs[0].pop("flicker")
    runs[1].pop("flicker")                      # leaves two samples, not three
    expected, floor = reference_profile(runs)
    assert "warp_residual" in floor and "flicker" not in floor, \
        f"FAIL: floor was {floor}"
    verdict = judge(expected, dict(runs[0], flicker=1.0, warp_residual=0.42), floor)
    assert not verdict.passed and "flicker" in verdict.unfloored, \
        f"FAIL: {verdict.summary()}"
    print("[vid] OK a metric with too few samples fails loudly instead of passing")


def test_reference_runs_on_different_backends_are_not_a_noise_floor():
    base = {"warp_residual": 0.4, "flicker": 1.0}
    runs = [dict(base, backends={"flow": "raft"}),
            dict(base, backends={"flow": "farneback"}),
            dict(base, backends={"flow": "raft"}),
            dict(base, backends={"flow": "raft"})]
    try:
        reference_profile(runs)
    except ValueError as exc:
        assert "not a noise floor" in str(exc)
    else:
        raise AssertionError("FAIL: mixed backends must not become a floor")
    print("[vid] OK a floor cannot be assembled from mixed backends")


def test_a_delta_inside_the_noise_floor_is_not_a_finding():
    """The mistake both FLUX catalogs made, encoded as a test."""
    ref = {"backends": {"flow": "test"}, "warp_residual": 0.40,
           "flicker": 1.00, "clip_mean": 31.0}
    floor = {"warp_residual": 0.06, "flicker": 0.10, "clip_mean": 0.5}

    quiet = dict(ref, warp_residual=0.44, clip_mean=30.7)
    verdict = judge(ref, quiet, floor)
    assert verdict.passed, f"FAIL: {verdict.summary()}"
    assert "warp_residual" in verdict.inside_noise

    damaged = dict(ref, warp_residual=0.70)
    verdict = judge(ref, damaged, floor)
    assert not verdict.passed and "warp_residual" in verdict.worse, \
        f"FAIL: {verdict.summary()}"
    assert "beyond the noise floor" in verdict.summary()
    print(f"[vid] OK {verdict.summary()[:88]}")


def test_direction_follows_the_metric_not_the_sign():
    """clip_mean rising is good; warp_residual rising is not. Get this backwards
    and every verdict is inverted."""
    ref = {"backends": {}, "clip_mean": 31.0, "warp_residual": 0.40}
    floor = {"clip_mean": 0.2, "warp_residual": 0.02}
    better = judge(ref, dict(ref, clip_mean=32.0, warp_residual=0.30), floor)
    assert better.passed and set(better.better) == {"clip_mean", "warp_residual"}, \
        f"FAIL: {better.summary()}"
    worse = judge(ref, dict(ref, clip_mean=29.0, warp_residual=0.50), floor)
    assert set(worse.worse) == {"clip_mean", "warp_residual"}, f"FAIL: {worse.summary()}"
    assert not METRICS["clip_mean"].lower_is_better
    assert METRICS["warp_residual"].lower_is_better
    print("[vid] OK each metric is judged in its own direction")


def test_a_metric_with_no_floor_fails_rather_than_passing_by_omission():
    ref = {"backends": {}, "warp_residual": 0.40}
    verdict = judge(ref, dict(ref, warp_residual=0.41), floor={})
    assert not verdict.passed and "warp_residual" in verdict.unfloored, \
        f"FAIL: {verdict.summary()}"
    assert "no noise floor measured" in verdict.summary()
    print("[vid] OK an unfloored metric cannot clear a bar it does not have")


def test_mismatched_backends_refuse_to_be_compared():
    ref = {"backends": {"flow": "raft"}, "warp_residual": 0.4}
    cand = {"backends": {"flow": "farneback"}, "warp_residual": 0.4}
    try:
        judge(ref, cand, {"warp_residual": 0.1})
    except ValueError as exc:
        assert "not comparable" in str(exc)
    else:
        raise AssertionError("FAIL: two flow backends must not be compared")
    print("[vid] OK a backend change blocks the comparison instead of skewing it")


def test_malformed_clips_raise():
    for bad, call in (
        ("a single frame", lambda: mean_pixel_delta(np.zeros((1, 8, 8, 3)),
                                                    np.zeros((1, 8, 8, 3)))),
        ("mismatched shapes", lambda: mean_pixel_delta(np.zeros((4, 8, 8, 3)),
                                                       np.zeros((4, 9, 8, 3)))),
        ("not a clip", lambda: flicker(np.zeros((8, 8)))),
        ("wrong flow count", lambda: warp_residual(np.zeros((4, 8, 8, 3)),
                                                   [np.zeros((8, 8, 2))])),
    ):
        try:
            call()
        except ValueError:
            continue
        raise AssertionError(f"FAIL: {bad} must raise")
    print("[vid] OK malformed input raises instead of scoring")


if __name__ == "__main__":
    for name, fn in sorted(globals().items()):
        if name.startswith("test_"):
            fn()
    print("\n[vid] all video-score tests passed")


# ---------------------------------------------------------------------------
# Motion energy: context, never a verdict


def _flow_field(dx: float, dy: float, n: int = 4, size: int = 8):
    return [np.full((size, size, 2), (dx, dy), dtype=np.float32) for _ in range(n)]


def test_motion_energy_reads_the_flow_magnitude():
    assert vs.motion_energy(_flow_field(3.0, 4.0)) == pytest.approx(5.0)
    assert vs.motion_energy(_flow_field(0.0, 0.0)) == pytest.approx(0.0)


def test_motion_energy_refuses_an_empty_clip_rather_than_returning_zero():
    """Zero motion and no measurement are different claims."""
    with pytest.raises(ValueError):
        vs.motion_energy([])


def test_a_stiller_clip_wins_on_every_temporal_metric_which_is_why_this_exists():
    """The confound, demonstrated: less motion scores better on flicker and jerk.

    Without motion energy alongside them, a candidate that simply froze would
    pass the gate as an improvement.
    """
    still = vs.score_clip(np.zeros((6, 48, 48, 3), dtype=np.uint8),
                          flows=_flow_field(0.0, 0.0, n=5, size=48),
                          backends={"flow": "fixture"})
    moving = vs.score_clip(np.zeros((6, 48, 48, 3), dtype=np.uint8),
                           flows=[np.full((48, 48, 2), (i, 0), dtype=np.float32)
                                  for i in range(5)],
                           backends={"flow": "fixture"})
    assert still["jerk"] < moving["jerk"]
    assert still["motion_energy"] < moving["motion_energy"]


def test_judge_reports_motion_as_context_and_never_as_pass_or_fail():
    """A large motion change must not alter the verdict in either direction."""
    reference = {"backends": {}, "warp_residual": 1.0, "motion_energy": 10.0}
    candidate = {"backends": {}, "warp_residual": 1.0, "motion_energy": 2.0}
    verdict = vs.judge(reference, candidate, {"warp_residual": 0.1})
    assert verdict.passed
    assert verdict.diagnostic["motion_energy"] == pytest.approx(-8.0)
    assert "motion_energy" not in verdict.better
    assert "motion_energy" not in verdict.worse
    assert "motion_energy" not in verdict.unfloored
    assert "context: motion_energy -8" in verdict.summary()


def test_an_unfloored_diagnostic_does_not_fail_the_gate():
    """`unfloored` fails closed, but a metric nobody scores has no floor to miss."""
    reference = {"backends": {}, "warp_residual": 1.0, "motion_energy": 10.0}
    candidate = {"backends": {}, "warp_residual": 1.0, "motion_energy": 99.0}
    verdict = vs.judge(reference, candidate, {"warp_residual": 0.1})
    assert verdict.passed


def test_a_border_wider_than_the_frame_is_an_error_not_a_nan():
    """Silently returning nan here would remove the metric from the gate.

    An absent metric reads as "not measured" in a verdict, so a frame too small
    for the default border would quietly drop warp residual - the one metric the
    harness exists for - instead of complaining.
    """
    frames = np.zeros((3, 12, 12, 3), dtype=np.uint8)
    flows = _flow_field(0.0, 0.0, n=2, size=12)
    with pytest.raises(ValueError, match="leaves no pixels"):
        vs.warp_residual(frames, flows, border=6)
    # Comfortably inside the frame, so it still measures.
    assert vs.warp_residual(frames, flows, border=2) == pytest.approx(0.0)


# ---------------------------------------------------------------------------
# A zero noise floor, and where tolerance comes from instead


def test_a_zero_floor_fails_everything_which_is_why_widen_floor_exists():
    """Four byte-identical runs give tolerance 0.0 on every metric.

    This is the measured situation, not a hypothetical: bf16 HunyuanVideo 1.5
    on an H200 is deterministic. The gate is unusable until the floor comes
    from somewhere else.
    """
    runs = [{"backends": {}, "warp_residual": 16.5721, "flicker": 9.9963,
             "jerk": 6.9103, "pixel_delta": 0.0} for _ in range(4)]
    expected, tolerance = vs.reference_profile(runs)
    assert all(t == 0.0 for t in tolerance.values())
    nudged = dict(expected, warp_residual=16.5722)
    assert not vs.judge(expected, nudged, tolerance).passed


def test_widen_floor_takes_its_tolerance_from_an_irrelevant_change():
    reference = {"backends": {}, "warp_residual": 16.0, "flicker": 10.0}
    benchmark = {"backends": {}, "warp_residual": 16.2, "flicker": 9.7}
    widened, applied = vs.widen_floor({"warp_residual": 0.0, "flicker": 0.0},
                                      reference, benchmark)
    assert widened["warp_residual"] == pytest.approx(0.2)
    assert widened["flicker"] == pytest.approx(0.3)
    assert applied["flicker"] == pytest.approx(0.3)
    # A candidate inside that band now passes, and one outside it still fails.
    inside = {"backends": {}, "warp_residual": 16.15, "flicker": 10.2}
    assert vs.judge(reference, inside, widened).passed
    outside = {"backends": {}, "warp_residual": 16.9, "flicker": 10.0}
    assert not vs.judge(reference, outside, widened).passed


def test_widening_never_narrows_a_floor_that_was_already_wider():
    """A measured spread larger than the benchmark's movement wins."""
    reference = {"backends": {}, "warp_residual": 16.0}
    benchmark = {"backends": {}, "warp_residual": 16.1, "flicker": 9.0}
    widened, applied = vs.widen_floor({"warp_residual": 5.0, "flicker": 0.0},
                                      dict(reference, flicker=10.0), benchmark)
    assert widened["warp_residual"] == pytest.approx(5.0)
    assert "warp_residual" not in applied


def test_a_benchmark_that_changed_nothing_cannot_set_a_floor():
    """Silently returning a zero floor would hide a broken benchmark render."""
    same = {"backends": {}, "warp_residual": 16.0}
    with pytest.raises(ValueError, match="moved no metric"):
        vs.widen_floor({"warp_residual": 0.0}, same, dict(same))


def test_widening_ignores_diagnostics_because_they_are_never_judged():
    reference = {"backends": {}, "warp_residual": 16.0, "motion_energy": 7.0}
    benchmark = {"backends": {}, "warp_residual": 16.2, "motion_energy": 2.0}
    widened, applied = vs.widen_floor({"warp_residual": 0.0}, reference, benchmark)
    assert "motion_energy" not in widened
    assert "motion_energy" not in applied


# ---------------------------------------------------------------------------
# Tile seams: narrow and periodic, which is what tells them from content


def _textured(h=180, w=320, seed=0):
    rng = np.random.default_rng(seed)
    base = rng.integers(60, 180, (h, w, 3)).astype(np.uint8)
    base[40:90, 60:160] = 230          # a broad content edge to compete with
    return base


def test_an_injected_tile_grid_is_found_and_reads_as_periodic():
    clean = _textured()
    tiled = clean.copy().astype(np.int16)
    for x in range(64, tiled.shape[1], 64):     # a seam every 64 columns
        tiled[:, x] = np.clip(tiled[:, x] + 40, 0, 255)
    found = vs.seam_spikes(clean, tiled.astype(np.uint8))
    assert found["column"]["positions"], "an injected seam grid was missed"
    assert vs.looks_periodic(found["column"]["gaps"])
    assert set(found["column"]["positions"]) <= {64, 128, 192, 256}


def test_content_differences_are_not_mistaken_for_seams():
    """The measured case: a diff concentrated on the subject, not on a grid."""
    clean = _textured()
    noisy = clean.astype(np.int16)
    noisy[40:90, 60:160] += 25          # disagree only where the content is
    found = vs.seam_spikes(clean, np.clip(noisy, 0, 255).astype(np.uint8))
    assert not vs.looks_periodic(found["column"]["gaps"])
    assert not vs.looks_periodic(found["row"]["gaps"])


def test_identical_frames_report_no_spikes_rather_than_dividing_by_zero():
    clean = _textured()
    found = vs.seam_spikes(clean, clean.copy())
    assert found["mean_abs_diff"] == 0.0
    assert found["column"]["positions"] == []
    assert found["row"]["positions"] == []


def test_the_measured_tiling_gaps_do_not_read_as_a_grid():
    """The real numbers from HunyuanVideo 1.5 at 720p, tiling on.

    Columns 625-627 and 970-971; rows 203-204 and 632-633. Adjacent-pixel gaps
    of 1 are collapsed, leaving 343 and 428 - two different spacings, so no grid.
    """
    assert not vs.looks_periodic([1, 1, 343, 1])
    assert not vs.looks_periodic([1, 428, 1])
    # And a genuine grid still reads as one through the same collapsing.
    assert vs.looks_periodic([1, 64, 1, 64, 1, 64])


def test_mismatched_frames_are_refused():
    with pytest.raises(ValueError, match="differ in shape"):
        vs.seam_spikes(_textured(), _textured(h=100))


def test_a_diagnostic_gets_an_expected_value_but_never_a_tolerance():
    """Motion energy is context for reading the gate, not a bar in it."""
    runs = [{"backends": {}, "warp_residual": 16.0 + i * 0.01,
             "motion_energy": 6.9 + i * 0.01} for i in range(4)]
    expected, tolerance = vs.reference_profile(runs)
    assert "motion_energy" in expected
    assert "motion_energy" not in tolerance
    assert "warp_residual" in tolerance


# ---------------------------------------------------------------------------
# Pixel delta is a tripwire, not a bar; and bimodal spread must be visible


def test_pixel_delta_is_reported_but_never_fails_a_candidate():
    """A provably identical attention moved it 4.27%. It cannot be a gate.

    See docs/video-amplification.md: trimming padded keys is exact to 8.87e-06
    relative, 450x below bf16 epsilon, and the finished clip differs by 10.89
    of 255 because the denoising trajectory amplifies everything.
    """
    reference = {"backends": {}, "warp_residual": 16.0, "pixel_delta": 0.0}
    candidate = {"backends": {}, "warp_residual": 16.0, "pixel_delta": 10.89}
    verdict = vs.judge(reference, candidate, {"warp_residual": 0.1})
    assert verdict.passed
    assert verdict.diagnostic["pixel_delta"] == pytest.approx(10.89)
    assert "pixel_delta" not in verdict.worse


def test_a_bimodal_spread_is_reported_beside_its_interval():
    """Wan across containers: usually exact, occasionally 9.885 away.

    The t-interval assumes roughly normal values and blows up to +/- 65 on a
    mean of 3.3. The observed range makes that visible rather than leaving a
    reader to assume a wide interval means wide, ordinary scatter.
    """
    runs = [{"backends": {}, "warp_residual": v}
            for v in (10.0079, 10.0112, 10.0079, 10.0079)]
    expected, tolerance = vs.reference_profile(runs)
    spread = expected["observed_spread"]["warp_residual"]
    assert spread["n"] == 4
    assert spread["range"] == pytest.approx(0.0033, abs=1e-4)
    # The interval is several times the range, which is the tell.
    assert spread["interval_over_range"] > 2.0


def test_identical_runs_report_a_zero_range_without_dividing_by_it():
    runs = [{"backends": {}, "warp_residual": 16.5721} for _ in range(4)]
    expected, _ = vs.reference_profile(runs)
    spread = expected["observed_spread"]["warp_residual"]
    assert spread["range"] == 0.0
    assert spread["interval_over_range"] is None


def test_observed_spread_does_not_leak_into_the_metric_comparison():
    """`expected` gained a key; `judge` must still only look at metrics."""
    runs = [{"backends": {}, "warp_residual": 16.0 + i * 0.01} for i in range(4)]
    expected, tolerance = vs.reference_profile(runs)
    candidate = {"backends": {}, "warp_residual": 16.015}
    verdict = vs.judge(expected, candidate, tolerance)
    assert verdict.passed
    assert "observed_spread" not in verdict.unmeasured
