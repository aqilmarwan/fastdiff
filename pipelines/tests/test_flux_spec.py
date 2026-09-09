#!/usr/bin/env python3
"""FluxSpec must reproduce FLUX.1 exactly and FLUX.2 as measured.

The spec refactor's whole risk is that it quietly changes FLUX.1, which is live.
So the FLUX.1 half of this file is a pin: every value the module constants used to
hold, asserted against what the spec now derives. The FLUX.2 half pins the values
read off the real checkpoint in docs/flux2-architecture.md, so a later edit that
"tidies" one of them has to argue with a test.

Run:  python pipelines/tests/test_flux_spec.py
CPU only, no torch needed.
"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from flux_engines import (  # noqa: E402
    FLUX1_SCHNELL,
    FLUX2_DEV,
    LATENT_CHANNELS,
    PACKED_FEATURES,
    PATCH,
    TRANSFORMER_INPUTS,
    VAE_DOWNSAMPLE,
    seq_len_for,
    transformer_profiles,
)


def test_flux1_spec_reproduces_the_old_constants():
    """The values that were module constants before the refactor, unchanged."""
    assert PATCH == 2 and VAE_DOWNSAMPLE == 8 and LATENT_CHANNELS == 16
    assert PACKED_FEATURES == 64, f"FAIL: packed features {PACKED_FEATURES}, was 64"
    assert TRANSFORMER_INPUTS == ("hidden_states", "timestep", "encoder_hidden_states",
                                 "pooled_projections", "img_ids", "txt_ids")
    assert FLUX1_SCHNELL.pixels_per_token == 16
    assert seq_len_for(1024, 1024) == 4096 and seq_len_for(512, 512) == 1024
    assert FLUX1_SCHNELL.id_rank == 2 and FLUX1_SCHNELL.id_columns == 3
    assert FLUX1_SCHNELL.txt_len == 256
    print("[spec]  OK FLUX.1 constants unchanged by the refactor")


def test_flux2_spec_matches_the_checkpoint():
    """Read from FLUX.2-dev's own config; see docs/flux2-architecture.md."""
    assert FLUX2_DEV.latent_channels == 32, "vae/config.json latent_channels"
    assert FLUX2_DEV.vae_patch == 2, "vae/config.json patch_size [2,2]"
    assert FLUX2_DEV.transformer_patch == 1, "transformer/config.json patch_size"
    # in_channels 128 = 32 latent channels x the VAE's own 2x2.
    assert FLUX2_DEV.packed_features == 128, \
        f"FAIL: {FLUX2_DEV.packed_features} != transformer in_channels 128"
    assert FLUX2_DEV.id_columns == 4, "axes_dims_rope has four entries"
    assert FLUX2_DEV.id_rank == 3, "_prepare_latent_ids returns [B, S, 4]"
    assert FLUX2_DEV.txt_len == 512
    print("[spec]  OK FLUX.2 spec matches the values read off the checkpoint")


def test_both_generations_are_16_pixels_per_token():
    """Same token count, reached differently - worth pinning because it looks
    like a coincidence and is instead two different factorisations of 16."""
    assert FLUX1_SCHNELL.pixels_per_token == FLUX2_DEV.pixels_per_token == 16
    # FLUX.1: 8x in the VAE, 2x2 in the loop. FLUX.2: 8x and 2x2 both in the VAE.
    assert (FLUX1_SCHNELL.vae_patch, FLUX1_SCHNELL.transformer_patch) == (1, 2)
    assert (FLUX2_DEV.vae_patch, FLUX2_DEV.transformer_patch) == (2, 1)
    for size, tokens in ((512, 1024), (1024, 4096)):
        assert FLUX2_DEV.seq_len_for(size, size) == tokens, \
            f"FAIL: {size}px -> {FLUX2_DEV.seq_len_for(size, size)} tokens, expected {tokens}"
    print("[spec]  OK both are 16 px/token by different routes; 1024 and 4096 tokens")


def test_flux2_swaps_pooled_projections_for_guidance():
    """The binding-set change. Getting it wrong builds an engine with wrong inputs."""
    assert "pooled_projections" in FLUX1_SCHNELL.transformer_inputs
    assert "guidance" not in FLUX1_SCHNELL.transformer_inputs, \
        "FAIL: schnell is guidance-distilled and takes no guidance input"
    assert "pooled_projections" not in FLUX2_DEV.transformer_inputs, \
        "FAIL: FLUX.2 has no CLIP and no pooled vector"
    assert "guidance" in FLUX2_DEV.transformer_inputs, \
        "FAIL: Flux2Pipeline always passes guidance"
    assert len(FLUX2_DEV.transformer_inputs) == len(set(FLUX2_DEV.transformer_inputs))
    print("[spec]  OK FLUX.2 trades pooled_projections for guidance")


def test_profiles_cover_every_declared_input():
    """_add_explicit_profile raises KeyError on a network input with no profile,
    so the table must cover the spec's inputs exactly - for both generations."""
    for spec, pooled in ((FLUX1_SCHNELL, 768), (FLUX2_DEV, None)):
        seq = spec.seq_len_for(512, 512)
        prof = transformer_profiles(spec.txt_len, 4096, pooled, seq, spec=spec)
        assert set(prof) == set(spec.transformer_inputs), (
            f"FAIL: {spec.name} profile keys {sorted(prof)} != "
            f"inputs {sorted(spec.transformer_inputs)}")
        for name, triple in prof.items():
            assert len(triple) == 3 and len(set(triple)) == 1, \
                f"FAIL: {spec.name}/{name} profile is not static"
        assert prof["hidden_states"][0] == (1, seq, spec.packed_features)
        ids_shape = prof["img_ids"][0]
        assert len(ids_shape) == spec.id_rank and ids_shape[-1] == spec.id_columns
        print(f"[spec]  OK {spec.name} profiles cover {len(prof)} inputs, "
              f"img_ids {ids_shape}")


def test_export_passes_the_spec_all_the_way_to_the_wrapper():
    """Regression: export_transformer built its wrapper with the default spec.

    Every other part of the call was spec-aware -- the dummies, the input names,
    the profile table -- so the ONNX would have carried FLUX.2's names while the
    traced module still called the model with `pooled_projections`. It fails at
    trace time rather than silently, but only on a real diffusers model, which is
    a Modal round-trip away. This catches it locally with a fake.
    """
    import torch

    from flux_engines import FLUX2_DEV, export_transformer

    seen = {}

    class _Fake(torch.nn.Module):
        """Accepts anything, records what it was called with."""

        def __init__(self):
            super().__init__()
            self.p = torch.nn.Parameter(torch.zeros(1))

        def forward(self, **kwargs):
            # return_dict is the wrapper's own, not an engine input.
            seen["kwargs"] = sorted(k for k in kwargs if k != "return_dict")
            return (torch.zeros(1),)

    captured = {}

    def _fake_export(model, args, path, **kw):
        captured["input_names"] = kw.get("input_names")
        model(*args)                      # drives the wrapper exactly as the tracer would

    real_export = torch.onnx.export
    torch.onnx.export = _fake_export
    try:
        export_transformer(_Fake(), Path("/tmp"), seq_len=8, txt_len=4, joint_dim=16,
                           spec=FLUX2_DEV)
    finally:
        torch.onnx.export = real_export

    assert captured["input_names"] == list(FLUX2_DEV.transformer_inputs), \
        f"FAIL: ONNX input names {captured['input_names']}"
    assert seen["kwargs"] == sorted(FLUX2_DEV.transformer_inputs), \
        (f"FAIL: the traced module was called with {seen['kwargs']}, but the graph "
         f"is labelled {captured['input_names']} -- the wrapper used the wrong spec")
    assert "guidance" in seen["kwargs"] and "pooled_projections" not in seen["kwargs"]
    print("[spec]  OK export_transformer threads the spec into the wrapper too")


if __name__ == "__main__":
    test_flux1_spec_reproduces_the_old_constants()
    test_flux2_spec_matches_the_checkpoint()
    test_both_generations_are_16_pixels_per_token()
    test_flux2_swaps_pooled_projections_for_guidance()
    test_profiles_cover_every_declared_input()
    test_export_passes_the_spec_all_the_way_to_the_wrapper()
    print("\nALL FLUX SPEC TESTS PASSED")
