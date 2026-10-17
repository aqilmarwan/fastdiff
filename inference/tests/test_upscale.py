"""Upscale's tile layout and blending (inference/upscale.py): every pixel is
covered, every seam overlaps, and the feathered weights add up to one -- the
parts that, if wrong, show as seams or holes in a customer's image."""

from __future__ import annotations

import pytest

import upscale


def test_tiles_cover_every_pixel_with_overlapping_seams():
    for length in (1024, 1280, 2048, 3072, 2688, 1536):
        starts = upscale.tile_starts(length)
        assert starts[0] == 0 and starts[-1] + upscale.TILE == length or length <= upscale.TILE
        for a, b in zip(starts, starts[1:]):
            assert b - a <= upscale.TILE - upscale.OVERLAP, (length, starts)


def test_the_shapes_we_sell_tile_as_expected():
    # 1024 square to 2048: 3x3; 21:9 1536x640 to 3072x1280: 4x2.
    assert len(upscale.layout(2048, 2048)) == 9
    assert len(upscale.layout(3072, 1280)) == 8


def test_feathered_weights_blend_to_one_everywhere():
    # The only test here that needs a tensor. inference/upscale.py imports torch
    # lazily inside its functions so the demo plane stays torch-free, and
    # ci-inference.yml installs that plane -- so importing torch at module scope
    # failed collection for this whole file, taking the two pure layout tests
    # above down with it. Skipping just this one keeps those two running where
    # they can.
    torch = pytest.importorskip("torch")

    for width, height in ((2048, 2048), (3072, 1280), (1536, 2688)):
        total = torch.zeros(height, width)
        for left, top in upscale.layout(width, height):
            wy = upscale.feather(upscale.TILE, top, height)
            wx = upscale.feather(upscale.TILE, left, width)
            total[top:top + upscale.TILE, left:left + upscale.TILE] += wy[:, None] * wx[None, :]
        # Linear ramps of equal length cross-fade to exactly one where they meet;
        # where seams overlap by more than the ramp, weights exceed one, and the
        # blend divides by the total, so only zero (a hole) would be wrong.
        assert total.min() > 0.99, (width, height, float(total.min()))


def test_the_vendored_network_is_the_one_the_pinned_weights_fit():
    # inference/esrgan.py vendors RRDBNet instead of installing basicsr; a
    # transcription slip would only surface as a strict-load failure at build
    # time on a GPU. The x2plus state dict has 702 tensors, and the first conv
    # takes the 2x2 pixel-unshuffled input: 12 channels.
    pytest.importorskip("torch")
    import esrgan

    state = esrgan.build_model().state_dict()
    assert len(state) == 702
    assert tuple(state["conv_first.weight"].shape) == (64, 12, 3, 3)
    assert tuple(state["conv_last.weight"].shape) == (3, 64, 3, 3)
    assert "body.22.rdb3.conv5.weight" in state
