"""Live previews (inference/previews.py): when they fire, and that the vendored
TAESD decoder has exactly the published layout, so its weights load strictly."""

from __future__ import annotations

import pytest

import previews


def test_previews_fire_every_few_steps_but_never_on_the_last():
    fired = [step for step in range(1, 31) if previews.wants_preview(step, 30)]
    assert fired == list(range(previews.EVERY, 30, previews.EVERY))
    assert 30 not in fired  # the real VAE decodes the last step


def test_decoder_matches_the_published_state_dict_layout():
    # previews.py imports torch lazily inside _decoder(), so this module imports
    # fine on the torch-free demo plane that ci-inference.yml installs, but this
    # one test cannot run there. The other two in this file do.
    pytest.importorskip("torch")

    keys = set(previews._decoder().state_dict())
    # The first conv, a block's inner conv, the three bias-free upsample convs
    # and the output conv of madebyollin/taesd's Sequential decoder; the
    # published taesdxl_decoder.pth holds exactly these 67 tensors.
    for key in ("1.weight", "1.bias", "3.conv.0.weight", "7.weight", "12.weight", "17.weight", "19.weight", "19.bias"):
        assert key in keys, key
    assert "7.bias" not in keys
    assert len(keys) == 67


def test_no_weights_means_no_previews(tmp_path, monkeypatch):
    monkeypatch.setattr(previews, "WEIGHTS", tmp_path / "missing.pth")
    monkeypatch.setattr(previews, "_previewer", None)
    assert previews.previewer() is None
