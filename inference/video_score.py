"""Does a quantised video engine still move the way the reference did?

Phase 1 of docs/video-engines-prompt.md, and the reason it comes before any FP8
engine rather than after.

The image path's quality metric has saturated. bf16 and FP8 FLUX.2 both score
CLIP 100, so the only number separating them is mean pixel delta, which is
sensitive to everything and interpretable as nothing. On video that is worse than
unhelpful, because the damage quantisation does to a clip is *temporal*: flicker,
colour drift, a subject that loses its identity over five seconds. Every one of
those leaves each individual frame defensible, so a per-frame metric cannot see
any of them.

So this module measures the motion, not the frames. Four layers:

1. **Pixel delta** against the reference clip, carried over from the image path.
   Cheap, sensitive, uninterpretable alone.
2. **Per-frame prompt adherence**, reported as mean *and minimum*. The minimum is
   the useful one: adherence collapse starts in a few frames.
3. **Warp residual.** Estimate optical flow between consecutive frames, warp
   frame t forward onto t+1, and measure what is left over. Real motion is
   explained by the flow and cancels; flicker does not. This is the detector the
   image path has no analogue for.
4. **Temporal structure**: flicker in the regions the flow says are static, jerk
   as the second difference of the flow field, and embedding drift across the
   clip.

And the part that matters more than any of them: **the noise floor.** Attention
kernels and tiled VAE decode are not bit-deterministic, so two bf16 runs of the
same prompt and seed do not produce the same clip. `reference_profile` measures
that spread first, and `judge` refuses to call anything inside it a result. Both FLUX
catalogs skipped this step, which is why their FP8 quality claims rest on a
number nobody bounded.

The metrics and the verdict are plain numpy so they run on a laptop. Optical flow
and CLIP are injected, because they need weights and a GPU.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable, Sequence

import numpy as np

# --------------------------------------------------------------------------- #
# Prompt sets
# --------------------------------------------------------------------------- #

#: Held out from calibration. In both FLUX catalogs the calibration and scoring
#: prompt sets overlap, which flatters FP8: a quantiser tuned on the activations
#: a prompt produces is then graded on that prompt. `assert_disjoint` is called
#: by the tests so that cannot happen again by accident here.
#:
#: Motion-bearing on purpose, and split by what kind of motion, because the
#: failure modes differ. Subject motion stresses temporal coherence of a moving
#: thing; camera motion stresses global flow; the static control exists so that a
#: model which simply stops moving under quantisation is distinguishable from one
#: that stays faithful, which a motion-smoothness metric alone would reward.
SCORING_PROMPTS: tuple[str, ...] = (
    # subject motion
    "a golden retriever running through shallow surf, water spraying, side view",
    "a potter's hands shaping a tall vase on a spinning wheel, clay glistening",
    "a hummingbird hovering at a red flower, wings blurred, garden background",
    "a cyclist pedalling along a coastal road at sunset, tracking from behind",
    # camera motion
    "slow dolly forward down a rain-soaked neon alley at night, puddles reflecting",
    "aerial orbit around a lighthouse on a rocky headland, waves below",
    "handheld pan across a crowded night market, lanterns and steam",
    # both
    "a chef tossing vegetables in a flaming wok, camera pushing in, restaurant kitchen",
    "a skateboarder landing a trick in an empty concrete bowl, camera tracking",
    # hard cases for temporal coherence: a held face, repeating texture, rigid rotation
    "close-up of a woman's face as she turns to look at the camera and smiles",
    "a brick wall sliding past as the camera tracks sideways, even daylight",
    "a chrome sphere rotating slowly on a white pedestal, studio lighting",
    # the static control
    "a still life of lemons in a ceramic bowl on a windowsill, no movement, soft daylight",
)

#: What FP8 calibration may see. Disjoint from SCORING_PROMPTS by construction,
#: and spread across the same kinds of motion so the calibration set is not
#: narrower than the thing it is calibrating for.
CALIBRATION_PROMPTS: tuple[str, ...] = (
    "a horse galloping across an open field, dust rising, side view",
    "hands kneading dough on a floured wooden counter, overhead",
    "a kite surfer cutting across choppy water, spray behind the board",
    "a train pulling into a rural station, steam and movement on the platform",
    "slow crane up over a terraced hillside at dawn, mist in the valleys",
    "tracking shot along a row of parked bicycles in a university courtyard",
    "a barista pouring milk into a flat white, latte art forming, close-up",
    "a flock of starlings wheeling over a winter field at dusk",
    "a woodworker running a plane along an oak board, shavings curling",
    "an empty wooden jetty on a flat calm lake, almost no movement, grey morning",
)

#: The static control's index in SCORING_PROMPTS, so a caller can treat it
#: differently without string matching.
STATIC_CONTROL_INDEX = len(SCORING_PROMPTS) - 1


def assert_disjoint(scoring: Sequence[str] = SCORING_PROMPTS,
                    calibration: Sequence[str] = CALIBRATION_PROMPTS) -> None:
    """Raise if any prompt is in both sets, or if either has duplicates."""
    overlap = set(scoring) & set(calibration)
    if overlap:
        raise ValueError(f"{len(overlap)} prompt(s) in both the scoring and "
                         f"calibration sets: {sorted(overlap)[:3]}")
    for name, group in (("scoring", scoring), ("calibration", calibration)):
        if len(set(group)) != len(group):
            raise ValueError(f"the {name} set has duplicates")


# --------------------------------------------------------------------------- #
# Metric registry
# --------------------------------------------------------------------------- #

@dataclass(frozen=True)
class Metric:
    """What a metric means, so a verdict can be computed without a lookup table.

    `lower_is_better` is not cosmetic: the verdict flips on it, and a metric added
    without it would be silently judged backwards.
    """

    name: str
    lower_is_better: bool
    description: str
    # Some measurements describe the clip without ranking it. Motion energy is
    # the case that forced this: a clip that barely moves scores better on
    # flicker and jerk than one that moves well, so reporting motion as a
    # quality metric would reward stillness. It is context for reading the
    # others, and `judge` must never turn it into a verdict.
    judged: bool = True


METRICS: dict[str, Metric] = {
    m.name: m for m in (
        # Reported, never judged. A change 450x below bf16 resolution - a
        # provably identical attention, differing only in reduction order -
        # moves this by 4.27%, because the denoising trajectory amplifies
        # anything. See docs/video-amplification.md. It is a useful tripwire
        # for gross failure, a black clip or a shape mismatch, and it is
        # meaningless as a quality bar.
        Metric("pixel_delta", True,
               "mean absolute difference from the reference clip, 0-255",
               judged=False),
        Metric("clip_mean", False, "mean per-frame CLIP score against the prompt"),
        Metric("clip_min", False,
               "worst single frame's CLIP score, where adherence collapse starts"),
        Metric("warp_residual", True,
               "what optical flow cannot explain between consecutive frames"),
        Metric("flicker", True,
               "mean absolute frame difference where the flow says nothing moved"),
        Metric("jerk", True,
               "mean magnitude of the second difference of the flow field"),
        Metric("motion_energy", True,
               "mean optical flow magnitude, in pixels per frame",
               judged=False),
        Metric("embedding_drift", True,
               "1 - cosine between the first frame's embedding and each later one"),
        Metric("frame_to_frame_drift", True,
               "1 - cosine between consecutive frames' embeddings"),
    )
}


# --------------------------------------------------------------------------- #
# Pure metrics
# --------------------------------------------------------------------------- #

def _as_float(frames) -> np.ndarray:
    """[T, H, W, C] float32 in 0-255, whatever came in."""
    arr = np.asarray(frames)
    if arr.ndim != 4 or arr.shape[-1] not in (1, 3):
        raise ValueError(f"expected [T, H, W, C] frames, got shape {arr.shape}")
    if arr.shape[0] < 2:
        raise ValueError(f"temporal metrics need at least 2 frames, got {arr.shape[0]}")
    out = arr.astype(np.float32)
    return out * 255.0 if out.max() <= 1.0 else out


def _frame_as_float(frame) -> np.ndarray:
    """[H, W, C] float32 in 0-255. The single-frame counterpart to `_as_float`.

    Seam checking compares one frame against one frame, so it cannot reuse
    `_as_float`, which requires at least two frames because every other metric
    here is temporal.
    """
    arr = np.asarray(frame)
    if arr.ndim != 3 or arr.shape[-1] not in (1, 3):
        raise ValueError(f"expected a single [H, W, C] frame, got {arr.shape}")
    out = arr.astype(np.float32)
    return out * 255.0 if out.max() <= 1.0 else out


def mean_pixel_delta(reference, candidate) -> float:
    """Mean absolute difference between two clips, on a 0-255 scale."""
    a, b = _as_float(reference), _as_float(candidate)
    if a.shape != b.shape:
        raise ValueError(f"clips differ in shape: {a.shape} vs {b.shape}")
    return float(np.abs(a - b).mean())


def warp_forward(frame: np.ndarray, flow: np.ndarray) -> np.ndarray:
    """Sample `frame` at each pixel's source position under `flow`, bilinearly.

    `flow[y, x] = (dx, dy)` is the displacement of the content at (y, x) from
    this frame to the next, so the next frame's pixel at (y, x) came from
    (y - dy, x - dx) here. Content drifting left has a negative dx. Reversing
    that sign makes the warp worse than not warping at all, and still returns a
    number, so the convention is pinned by a test.
    """
    img = np.asarray(frame, dtype=np.float32)
    flo = np.asarray(flow, dtype=np.float32)
    h, w = img.shape[:2]
    if flo.shape[:2] != (h, w) or flo.shape[-1] != 2:
        raise ValueError(f"flow {flo.shape} does not match frame {img.shape[:2]}")
    ys, xs = np.meshgrid(np.arange(h, dtype=np.float32),
                         np.arange(w, dtype=np.float32), indexing="ij")
    src_x = np.clip(xs - flo[..., 0], 0, w - 1)
    src_y = np.clip(ys - flo[..., 1], 0, h - 1)
    x0, y0 = np.floor(src_x).astype(np.int32), np.floor(src_y).astype(np.int32)
    x1, y1 = np.minimum(x0 + 1, w - 1), np.minimum(y0 + 1, h - 1)
    wx, wy = (src_x - x0)[..., None], (src_y - y0)[..., None]
    return (img[y0, x0] * (1 - wx) * (1 - wy) + img[y0, x1] * wx * (1 - wy)
            + img[y1, x0] * (1 - wx) * wy + img[y1, x1] * wx * wy)


def warp_residual(frames, flows: Sequence[np.ndarray],
                  distance: Callable[[np.ndarray, np.ndarray], float] | None = None,
                  border: int = 8) -> float:
    """What the flow cannot explain, averaged over consecutive pairs.

    Real motion is accounted for by the warp and cancels. Flicker, colour drift
    and newly quantised noise do not, so they are what is left. `border` trims
    the frame edge, where flow has nothing to point at and the residual is
    dominated by content leaving the frame rather than by anything the model did.
    """
    arr = _as_float(frames)
    if len(flows) != len(arr) - 1:
        raise ValueError(f"need one flow per consecutive pair: "
                         f"{len(flows)} flows for {len(arr)} frames")
    # A border wider than half the frame leaves nothing to measure, and numpy's
    # mean of an empty slice is a warning plus a nan. A nan propagates into the
    # noise floor as an absent metric, which `judge` then reports as unmeasured -
    # so the mistake would surface as a missing gate rather than as an error.
    height, width = arr.shape[1], arr.shape[2]
    if border and 2 * border >= min(height, width):
        raise ValueError(
            f"border {border} leaves no pixels in a {height}x{width} frame; "
            f"use border < {min(height, width) // 2}")
    dist = distance or (lambda a, b: float(np.abs(a - b).mean()))
    b = border
    total = 0.0
    for i, flow in enumerate(flows):
        warped = warp_forward(arr[i], flow)
        nxt = arr[i + 1]
        if b:
            warped, nxt = warped[b:-b, b:-b], nxt[b:-b, b:-b]
        total += dist(warped, nxt)
    return total / len(flows)


def flicker(frames, flows: Sequence[np.ndarray] | None = None,
            static_threshold: float = 0.5) -> float:
    """Frame-to-frame change in the places nothing is moving.

    With flows, only pixels whose flow magnitude is below `static_threshold`
    count, which is what makes this different from a plain frame difference: a
    clip that changes because the camera moved is not flickering. Without flows
    it degrades to the whole-frame difference, and says so by being a different
    number, so do not mix the two in one comparison.
    """
    arr = _as_float(frames)
    diffs = np.abs(arr[1:] - arr[:-1]).mean(axis=-1)          # [T-1, H, W]
    if flows is None:
        return float(diffs.mean())
    if len(flows) != len(arr) - 1:
        raise ValueError("need one flow per consecutive pair")
    total, counted = 0.0, 0
    for i, flow in enumerate(flows):
        mag = np.linalg.norm(np.asarray(flow, dtype=np.float32), axis=-1)
        mask = mag < static_threshold
        if not mask.any():
            continue
        total += float(diffs[i][mask].mean())
        counted += 1
    if counted == 0:
        # Everything moved in every pair. Reporting 0.0 would read as "no
        # flicker", which is the opposite of what happened.
        return float("nan")
    return total / counted


def jerk(flows: Sequence[np.ndarray]) -> float:
    """Mean magnitude of the second difference of the flow field.

    Smooth motion has a smoothly varying flow. Quantisation damage that shows up
    as stutter rather than as per-frame noise appears here and nowhere else.
    """
    if len(flows) < 2:
        raise ValueError(f"jerk needs at least 2 flows, got {len(flows)}")
    stack = np.stack([np.asarray(f, dtype=np.float32) for f in flows])
    second = stack[1:] - stack[:-1]
    return float(np.linalg.norm(second, axis=-1).mean())


def motion_energy(flows: Sequence[np.ndarray]) -> float:
    """Mean optical flow magnitude: how much the clip actually moves.

    This is not a quality metric and `judge` does not score it. It exists because
    every temporal metric here is confounded by motion in the same direction: a
    clip that moves less has less to flicker and less to stutter, so it wins on
    flicker, jerk and warp residual at once. Comparing two clips whose flicker
    differs is meaningless until you know whether their motion does.

    The confound is not hypothetical. Comparing HunyuanVideo 1.5 at shift 7.0
    against shift 9.0, the shift 7.0 clip scored better on all three temporal
    metrics - which is either a better clip or a stiller one, and nothing in the
    harness could tell the two apart.
    """
    if not flows:
        raise ValueError("motion energy needs at least one flow field")
    stack = np.stack([np.asarray(f, dtype=np.float32) for f in flows])
    return float(np.linalg.norm(stack, axis=-1).mean())


def _cosine(a: np.ndarray, b: np.ndarray) -> float:
    na, nb = np.linalg.norm(a), np.linalg.norm(b)
    if na == 0 or nb == 0:
        raise ValueError("zero-length embedding")
    return float(np.dot(a, b) / (na * nb))


def embedding_drift(embeddings: Sequence[np.ndarray]) -> tuple[float, float]:
    """(drift from the first frame, drift between consecutive frames).

    Identity collapse over five seconds is slow, so it shows up against the first
    frame and hides from a frame-to-frame measure. Both are reported because they
    fail differently: the first catches drift, the second catches stutter.
    """
    embs = [np.asarray(e, dtype=np.float32).ravel() for e in embeddings]
    if len(embs) < 2:
        raise ValueError(f"need at least 2 embeddings, got {len(embs)}")
    from_first = [1.0 - _cosine(embs[0], e) for e in embs[1:]]
    consecutive = [1.0 - _cosine(a, b) for a, b in zip(embs[:-1], embs[1:])]
    return float(np.mean(from_first)), float(np.mean(consecutive))


def per_frame_adherence(scores: Sequence[float]) -> tuple[float, float]:
    """(mean, minimum) per-frame CLIP score."""
    vals = [float(s) for s in scores]
    if not vals:
        raise ValueError("no per-frame scores")
    return float(np.mean(vals)), float(min(vals))


# --------------------------------------------------------------------------- #
# Assembling a report
# --------------------------------------------------------------------------- #

def score_clip(frames, flows: Sequence[np.ndarray] | None = None,
               frame_clip_scores: Sequence[float] | None = None,
               frame_embeddings: Sequence[np.ndarray] | None = None,
               reference_frames=None,
               backends: dict[str, str] | None = None) -> dict:
    """Every metric the inputs allow, plus a record of how it was measured.

    Metrics that need flow or CLIP are simply absent when those are not supplied,
    rather than defaulted: a missing metric is visible, and a defaulted one is a
    silent zero in a comparison.

    `backends` names the flow estimator and the perceptual distance used. It is
    carried into the report because the absolute values are not comparable across
    backends, and `judge` refuses to compare two reports that disagree about it.
    """
    report: dict = {"frames": int(len(_as_float(frames))),
                    "backends": dict(backends or {})}
    if reference_frames is not None:
        report["pixel_delta"] = mean_pixel_delta(reference_frames, frames)
    if flows is not None:
        report["warp_residual"] = warp_residual(frames, flows)
        report["flicker"] = flicker(frames, flows)
        report["motion_energy"] = motion_energy(flows)
        if len(flows) >= 2:
            report["jerk"] = jerk(flows)
    else:
        report["flicker"] = flicker(frames)
        report["backends"].setdefault("flow", "none")
    if frame_clip_scores is not None:
        report["clip_mean"], report["clip_min"] = per_frame_adherence(frame_clip_scores)
    if frame_embeddings is not None:
        report["embedding_drift"], report["frame_to_frame_drift"] = \
            embedding_drift(frame_embeddings)
    return report


# --------------------------------------------------------------------------- #
# The noise floor, and the verdict
# --------------------------------------------------------------------------- #

#: Two-sided Student t quantiles by degrees of freedom, for the prediction
#: interval below. A table rather than scipy, because this module's whole point
#: is that it runs anywhere with numpy.
_T_TABLE: dict[float, dict[int, float]] = {
    0.95: {2: 4.303, 3: 3.182, 4: 2.776, 5: 2.571, 6: 2.447, 7: 2.365, 8: 2.306,
           9: 2.262, 10: 2.228, 12: 2.179, 15: 2.131, 20: 2.086, 25: 2.060,
           30: 2.042},
    0.99: {2: 9.925, 3: 5.841, 4: 4.604, 5: 4.032, 6: 3.707, 7: 3.499, 8: 3.355,
           9: 3.250, 10: 3.169, 12: 3.055, 15: 2.947, 20: 2.845, 25: 2.787,
           30: 2.750},
}
_T_LARGE = {0.95: 1.960, 0.99: 2.576}

#: How often a clean rerun is allowed to be called a change. 99% rather than 95%
#: because a false alarm here is expensive in the wrong way: it sends someone
#: hunting for quality damage in an engine that is fine, and the honest finding
#: of this harness is more often "no measurable difference" than "regression".
DEFAULT_CONFIDENCE = 0.99

#: Four, not three, and the reason is pixel_delta. Every delta is taken against
#: the first run, so n runs yield only n-1 samples of it, and a t interval needs
#: three. A metric with fewer samples than that is left unfloored, which makes
#: the verdict fail loudly rather than pass by omission.
MIN_REFERENCE_RUNS = 4
MIN_SAMPLES_PER_METRIC = 3


def _t_quantile(confidence: float, df: int) -> float:
    """Conservative t: round the degrees of freedom down to the tabulated value."""
    if confidence not in _T_TABLE:
        raise ValueError(f"confidence must be one of {sorted(_T_TABLE)}, "
                         f"got {confidence}")
    table = _T_TABLE[confidence]
    if df < 2:
        raise ValueError(f"need at least 3 runs for a t interval, df={df}")
    usable = [k for k in sorted(table) if k <= df]
    return table[usable[-1]] if df <= max(table) else _T_LARGE[confidence]


def reference_profile(reports: Sequence[dict],
                      confidence: float = DEFAULT_CONFIDENCE
                      ) -> tuple[dict, dict[str, float]]:
    """(the reference's expected metrics, the tolerance around each).

    Feed it repeated reference runs: the same prompt and seed more than once, and
    adjacent seeds. Attention kernels and tiled VAE decode are not
    bit-deterministic, so the answer is not zero, and anything a candidate moves
    by less than this is not a result.

    Two deliberate choices, both of which an earlier version of this module got
    wrong and a test caught:

    * **The candidate is compared against the reference mean, not against one
      run.** Comparing one draw against another draw carries both runs' noise;
      against the mean of n it carries `s * sqrt(1 + 1/n)`, which is what the
      tolerance uses.
    * **The tolerance is a prediction interval, not a fixed number of sigmas.**
      Both of the obvious choices are wrong and were measured to be wrong on
      synthetic clips. The observed *range* of a few runs is a biased-low
      estimate of the spread and rejected clean reruns outright. A flat 3 sigma
      is better and still rejected 3 clean reruns in 30, because with four runs
      the sample standard deviation itself carries about 36% error. Predicting
      where one new observation will fall from n samples is what a t-based
      prediction interval is for: `t(n-1) * s * sqrt(1 + 1/n)`.

    Sensitivity does not suffer from the wider interval. Measured on synthetic
    clips across 30 seeds, with four, six and eight reference runs: **no clean
    rerun was called a change, and no injected flicker was missed**, down to an
    amplitude equal to the simulated run-to-run noise. Real damage moves these
    metrics by multiples of the reference spread rather than by a fraction of it,
    which is why the interval can be generous and still catch everything.
    """
    if len(reports) < MIN_REFERENCE_RUNS:
        raise ValueError(
            f"a noise floor needs at least {MIN_REFERENCE_RUNS} reference runs, "
            f"got {len(reports)}. With fewer, the spread estimate is so wide that "
            f"a clean rerun fails as often as a damaged one.")
    expected: dict = {"backends": reports[0].get("backends", {})}
    tolerance: dict[str, float] = {}
    observed: dict[str, dict] = {}
    for report in reports[1:]:
        if report.get("backends", {}) != expected["backends"]:
            raise ValueError("reference runs used different backends; their "
                             "spread is not a noise floor")
    for name in METRICS:
        values = [r[name] for r in reports
                  if name in r and not np.isnan(r[name])]
        if not values:
            continue
        n = len(values)
        # The expected value is recorded even when the tolerance cannot be, so a
        # metric the reference measured but could not floor comes out of `judge`
        # as unfloored and fails, rather than as unmeasured and disappearing.
        expected[name] = float(np.mean(values))
        if n < MIN_SAMPLES_PER_METRIC:
            continue
        # A diagnostic is never judged, so a tolerance for it would appear in
        # the gate's table meaning nothing. Its expected value is still
        # recorded, because reading the judged metrics depends on it.
        if not METRICS[name].judged:
            continue
        spread = float(np.std(values, ddof=1))
        tolerance[name] = (_t_quantile(confidence, n - 1) * spread
                           * float(np.sqrt(1.0 + 1.0 / n)))
        # The interval assumes the values are roughly normal around their mean.
        # Wan 2.2 across containers is not: it reproduces exactly most of the
        # time and occasionally diverges, so three samples of (9.885, 0, 0)
        # give a t-interval of +/- 65 on a mean of 3.3. Recording the observed
        # range beside the interval makes that visible instead of letting a
        # bimodal sample masquerade as a wide-but-ordinary one.
        observed[name] = {
            "n": n, "std": spread,
            "min": float(np.min(values)), "max": float(np.max(values)),
            "range": float(np.max(values) - np.min(values)),
            "interval_over_range": (
                tolerance[name] / (np.max(values) - np.min(values))
                if np.max(values) > np.min(values) else None)}
    if not tolerance:
        raise ValueError(f"no metric appeared in {MIN_SAMPLES_PER_METRIC} or "
                         f"more runs, so nothing can be floored")
    expected["observed_spread"] = observed
    return expected, tolerance


@dataclass
class VideoVerdict:
    """Per-metric movement, classified against the noise floor."""

    worse: dict[str, float] = field(default_factory=dict)
    better: dict[str, float] = field(default_factory=dict)
    inside_noise: dict[str, float] = field(default_factory=dict)
    unmeasured: list[str] = field(default_factory=list)
    #: Metrics with no floor, so movement cannot be judged either way.
    unfloored: dict[str, float] = field(default_factory=dict)
    #: Descriptive measurements that are reported but never scored, because
    #: "better" is not defined for them. Motion energy is the only one so far.
    diagnostic: dict[str, float] = field(default_factory=dict)

    @property
    def passed(self) -> bool:
        """No metric moved the wrong way by more than the noise floor.

        Deliberately strict about `unfloored`: a metric with no measured floor
        cannot clear a bar it does not have, so it fails rather than passing by
        omission.
        """
        return not self.worse and not self.unfloored

    def summary(self) -> str:
        state = "PASS" if self.passed else "FAIL"
        parts = [f"{state}:"]
        if self.worse:
            parts.append("worse beyond the noise floor: " + ", ".join(
                f"{k} {v:+.4g}" for k, v in sorted(self.worse.items())))
        if self.unfloored:
            parts.append("no noise floor measured for: " + ", ".join(
                sorted(self.unfloored)))
        if self.better:
            parts.append("better: " + ", ".join(
                f"{k} {v:+.4g}" for k, v in sorted(self.better.items())))
        if self.inside_noise:
            parts.append(f"{len(self.inside_noise)} metric(s) inside the noise floor")
        if self.diagnostic:
            # Printed alongside the verdict, never folded into it: a reader
            # comparing flicker needs to see whether motion moved too.
            parts.append("context: " + ", ".join(
                f"{k} {v:+.4g}" for k, v in sorted(self.diagnostic.items())))
        if self.unmeasured:
            parts.append("not measured: " + ", ".join(sorted(self.unmeasured)))
        return parts[0] + " " + "; ".join(parts[1:])


def seam_spikes(reference, candidate, border: int = 4, window: int = 21,
                z_threshold: float = 5.0) -> dict:
    """Locate narrow, regularly spaced differences: the signature of tiled decode.

    Tiled VAE decode splits the latent, decodes each tile and blends the seams.
    When the blend is wrong the result is a grid of thin lines, and a mean pixel
    difference will not show it: the lines are a handful of columns out of 1280,
    so they vanish into an average that content edges already dominate.

    Two things separate a seam from ordinary numerical disagreement. A seam is
    **narrow** - one to three pixels against a locally smooth background, which a
    z-score against a moving average finds. And a seam is **periodic**, because
    tiles are a fixed size, which the gaps between detections show. Content edges
    are neither: they are broad and they land wherever the subject is.

    Returns the detections per axis and their gaps, so the caller can see the
    evidence rather than trust a boolean. Checked against HunyuanVideo 1.5 at
    720p with tiling on: 5 column and 4 row detections, in 2-3 pixel clusters
    343 and 428 apart, sitting on the water splash and the dog's ear. Irregular
    and on content, so not seams.
    """
    a, b = _frame_as_float(reference), _frame_as_float(candidate)
    if a.shape != b.shape:
        raise ValueError(f"frames differ in shape: {a.shape} vs {b.shape}")
    diff = np.abs(a - b).mean(axis=-1)
    if border:
        if 2 * border >= min(diff.shape):
            raise ValueError(f"border {border} leaves no pixels in {diff.shape}")
        diff = diff[border:-border, border:-border]
    out: dict = {"mean_abs_diff": float(diff.mean()),
                 "max_abs_diff": float(diff.max())}
    half = window // 2
    for axis, label in ((0, "column"), (1, "row")):
        profile = diff.mean(axis=axis)
        local = profile - np.convolve(profile, np.ones(window) / window,
                                      mode="same")
        spread = float(local.std())
        if spread == 0.0:
            out[label] = {"positions": [], "gaps": [], "max_z": 0.0}
            continue
        z = local / spread
        # The moving average is unreliable within half a window of each end, and
        # a frame edge is not a seam.
        inner = z[half:-half] if len(z) > window else z
        hits = (np.where(inner > z_threshold)[0] + half + border).tolist()
        out[label] = {"positions": hits,
                      "gaps": np.diff(hits).tolist() if len(hits) > 1 else [],
                      "max_z": float(inner.max())}
    return out


def looks_periodic(gaps: Sequence[int], minimum: int = 8,
                   tolerance: float = 0.1) -> bool:
    """Do these gaps repeat at one spacing, as tile boundaries would?

    Clusters of adjacent pixels are collapsed first, because a seam two pixels
    wide reports a gap of 1 that says nothing about tile size. What is left has
    to repeat: a constant spacing within `tolerance`, over at least three
    boundaries, is a grid. Anything else is content.
    """
    wide = [g for g in gaps if g >= minimum]
    if len(wide) < 2:
        return False
    mean = float(np.mean(wide))
    return mean > 0 and all(abs(g - mean) <= tolerance * mean for g in wide)


def widen_floor(floor: dict[str, float], reference: dict, benchmark: dict,
                label: str = "a change known not to matter",
                ) -> tuple[dict[str, float], dict[str, float]]:
    """Raise every tolerance to at least what an irrelevant change moves.

    Repeated bf16 HunyuanVideo 1.5 runs on an H200 are byte-identical, so the
    measured noise floor is exactly 0.0 on every metric. That is a real
    measurement and a good one - it means an FP8 difference is attributable to
    the quantisation and nothing else - but a tolerance of zero makes the gate
    infinitely strict, failing a candidate that differs in the last bit of one
    pixel. Widening it by an arbitrary epsilon would be inventing a number.

    So the tolerance comes from a second measurement instead: render the same
    prompt and seed with a change that is known not to affect quality, and take
    the movement it causes as the smallest difference worth calling a
    regression. VAE tiling is the case this was built for - a memory
    optimisation with no claim to better output, which nevertheless changes the
    decoder's arithmetic.

    Returns the widened floor and, separately, the amount each metric was
    widened by, because a gate whose tolerance came from somewhere other than
    its own reference runs has to say so.
    """
    widened = dict(floor)
    applied: dict[str, float] = {}
    for name, metric in METRICS.items():
        if not metric.judged or name not in reference or name not in benchmark:
            continue
        ref, bench = reference[name], benchmark[name]
        if np.isnan(ref) or np.isnan(bench):
            continue
        moved = abs(bench - ref)
        if moved > widened.get(name, 0.0):
            applied[name] = moved - widened.get(name, 0.0)
            widened[name] = moved
    if not applied:
        raise ValueError(
            f"{label} moved no metric beyond the existing floor, so it cannot "
            f"set one. Either the benchmark render was identical to the "
            f"reference, or it is not measuring what you think it is.")
    return widened, applied


def judge(reference: dict, candidate: dict, floor: dict[str, float]) -> VideoVerdict:
    """Compare a candidate clip against the reference profile, tolerance-aware.

    `reference` is what `reference_profile` returned, not a single run. The
    tolerance is the whole point: a 2% change in warp residual is a finding if
    repeated bf16 runs agree to 0.1% and noise if they disagree by 5%, and
    without it there is no way to tell which. Both FLUX catalogs reported FP8
    quality without one.
    """
    if reference.get("backends") != candidate.get("backends"):
        raise ValueError(
            f"backends differ: reference {reference.get('backends')} vs candidate "
            f"{candidate.get('backends')}. Absolute values are not comparable "
            f"across flow estimators or perceptual distances.")
    verdict = VideoVerdict()
    for name, metric in METRICS.items():
        if name not in reference or name not in candidate:
            verdict.unmeasured.append(name)
            continue
        ref, cand = reference[name], candidate[name]
        if np.isnan(ref) or np.isnan(cand):
            verdict.unmeasured.append(name)
            continue
        delta = cand - ref
        if not metric.judged:
            verdict.diagnostic[name] = delta
            continue
        if name not in floor:
            verdict.unfloored[name] = delta
            continue
        if abs(delta) <= floor[name]:
            verdict.inside_noise[name] = delta
            continue
        hurt = delta > 0 if metric.lower_is_better else delta < 0
        (verdict.worse if hurt else verdict.better)[name] = delta
    return verdict
