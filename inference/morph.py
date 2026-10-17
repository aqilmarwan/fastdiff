"""Even pacing for concept morphs (docs/frontend-rebuild-prompt.md, 18.4.3).

Media production only (serverless/modal_media.py); nothing here serves traffic.

A morph moves the prompt conditioning linearly from one keyframe prompt to the
next, but the picture does not follow linearly: SDXL holds a scene, then swings
to the next one over a few percent of the blend, and evenly spaced blend
weights turn that swing into a jump cut (round 1, 2026-10-17: a tree that cuts
to snow, a skyline that cuts from day to night). So the morph is rendered
densely where frames jump, and its frames are then chosen at equal visual
distance, which spreads every change across the transition.

Blend position `u` runs over [0, K) for K keys: key k sits at u = k, and the
transition from key k to key k + 1 (cyclically) is u in [k, k + 1). The
functions are pure, so they are tested without a GPU (tests/test_morph.py).
"""

from __future__ import annotations

import statistics


def widest_gap(points: list[float], gaps: list[float], period: int, min_spacing: float,
               settle: float = 1.5) -> int | None:
    """Index i of the gap to split next: the visually widest from points[i] to
    points[i + 1] (cyclic), as long as it is still wider than `settle` times the
    median gap and its blend interval is wider than `min_spacing`. None when no
    gap is worth another render."""
    typical = statistics.median(gaps)
    order = sorted(range(len(points)), key=lambda i: gaps[i], reverse=True)
    for i in order:
        if gaps[i] <= settle * typical:
            return None
        span = (points[(i + 1) % len(points)] - points[i]) % period
        if span > min_spacing:
            return i
    return None


def midpoint(points: list[float], i: int, period: int) -> float:
    """The blend position halfway along gap i (cyclic)."""
    span = (points[(i + 1) % len(points)] - points[i]) % period
    return (points[i] + span / 2) % period


def even_by_distance(points: list[float], gaps: list[float], period: int, per_segment: int) -> list[int]:
    """Indices into `points` (sorted, starting at 0, containing every integer
    key) giving `per_segment` frames per transition at equal visual distance.

    Each transition starts on its key, so keys land at 0, per_segment,
    2 * per_segment, ... in the output, where a morph holds them. A transition
    with a jump nothing could split repeats the frame before it rather than
    hurrying everywhere else.
    """
    chosen: list[int] = []
    for key in range(period):
        start = points.index(float(key))
        # The run of points in [key, key + 1), then the next key closing it.
        run = [start]
        j = start
        while points[(j + 1) % len(points)] != float((key + 1) % period):
            j = (j + 1) % len(points)
            run.append(j)
        travelled = [0.0]
        for i in run:
            travelled.append(travelled[-1] + gaps[i])
        total = travelled[-1]
        for n in range(per_segment):
            target = total * n / per_segment
            # The point nearest the target, the earliest on a tie: a stretch where
            # nothing moves then starts on its first frame, the key included.
            pick = min(range(len(run)), key=lambda m: (abs(travelled[m] - target), m))
            chosen.append(run[pick])
    return chosen
