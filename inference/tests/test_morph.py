"""Concept-morph pacing (inference/morph.py): renders go where the picture
jumps, and frames come out at equal visual distance with keys in place."""

from __future__ import annotations

import morph


def _scene(u: float) -> float:
    """A one-number picture for each blend position: two keys, each holding
    until a steep swing at u = 0.6 (and back at 1.6)."""
    frac = u % 1
    swing = min(1.0, max(0.0, (frac - 0.6) / 0.04))
    return (u // 1 + swing) % 2


def _gaps(points: list[float]) -> list[float]:
    values = [_scene(u) for u in points]
    return [min(abs(values[(i + 1) % len(values)] - values[i]), 2 - abs(values[(i + 1) % len(values)] - values[i]))
            for i in range(len(values))]


def test_renders_gather_where_the_picture_jumps():
    points = [k / 8 for k in range(16)]
    for _ in range(16):
        gaps = _gaps(points)
        i = morph.widest_gap(points, gaps, period=2, min_spacing=1 / 256)
        if i is None:
            break
        points = sorted(points + [morph.midpoint(points, i, 2)])
    inside_swing = [u for u in points if 0.55 < u % 1 < 0.7]
    assert len(inside_swing) >= 8, points


def test_frames_come_out_evenly_paced_with_keys_in_place():
    points = sorted([k / 8 for k in range(16)] + [0.6 + k * 0.005 for k in range(1, 8)] + [1.6 + k * 0.005 for k in range(1, 8)])
    gaps = _gaps(points)
    chosen = morph.even_by_distance(points, gaps, period=2, per_segment=12)
    assert len(chosen) == 24
    assert points[chosen[0]] == 0.0 and points[chosen[12]] == 1.0
    # Evenly paced: the swing (a quarter of the blend's width at most) gets
    # most of the frames, not the 1 or 2 a uniform grid would give it.
    in_swing = [i for i in chosen[:12] if 0.6 <= points[i] <= 0.64]
    assert len(in_swing) >= 6, [points[i] for i in chosen[:12]]


def test_nothing_left_to_split_once_the_gaps_are_even():
    points = [k / 16 for k in range(32)]
    gaps = [1.0] * 32
    assert morph.widest_gap(points, gaps, period=2, min_spacing=1 / 256) is None
