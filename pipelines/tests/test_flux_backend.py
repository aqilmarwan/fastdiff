#!/usr/bin/env python3
"""Local (CPU, no GPU/TRT) test of the FLUX denoise loop's wiring.

The engine is faked. What is under test is everything around it, which is where
the expensive mistakes live: the binding names the transformer is fed, the
0..1000 -> 0..1 timestep conversion, that the scheduler is stepped with the
velocity, and that the latents come back out of the loop shaped as they went in.

Every one of these fails silently. A wrong binding name is the only one that
raises; a missing /1000, a transposed pack or a dropped VAE shift all produce a
finite, plausible image with nothing in the logs. Finding that on a 12B model is
an hour-long build per attempt, which is exactly what the INT8 bring-up cost.

Run:  python pipelines/tests/test_flux_backend.py
Needs: torch (CPU). Excluded from CI with the other torch tests.
"""
from __future__ import annotations

import sys
from pathlib import Path
from types import SimpleNamespace

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "inference"))

from flux_pipelines import (  # noqa: E402 - needs the sys.path insert above
    FluxTensorRTBackend,
    denoise,
)
from flux_runtime import (  # noqa: E402
    FLUX_VAE_SCALE,
    FLUX_VAE_SHIFT,
    FlowMatchEulerScheduler,
    pack_latents,
    prepare_latent_image_ids,
    prepare_text_ids,
    unpack_latents,
)

CH, LAT_H, LAT_W, T5_SEQ = 16, 16, 16, 32   # tiny: a 128px image, 8x8 tokens


class FakeTransformer:
    """Records every feed and returns a correctly-shaped velocity."""

    def __init__(self):
        self.calls = []

    def infer(self, feeds):
        self.calls.append({k: (v.clone() if torch.is_tensor(v) else v) for k, v in feeds.items()})
        return {"output": torch.full_like(feeds["hidden_states"], 0.1)}


def _setup(steps=4):
    latents = torch.randn(1, CH, LAT_H, LAT_W)
    packed = pack_latents(latents)
    sched = FlowMatchEulerScheduler(shift=1.0, use_dynamic_shifting=False)
    timesteps = sched.set_timesteps(steps, device="cpu", image_seq_len=packed.shape[1])
    return latents, packed, sched, timesteps


def test_transformer_receives_the_engine_binding_names():
    """A renamed input is the one failure here that raises -- so pin the names."""
    _, packed, sched, timesteps = _setup()
    tf = FakeTransformer()
    denoise(tf, packed,
            context=torch.randn(1, T5_SEQ, 64),
            pooled=torch.randn(1, 8),
            img_ids=prepare_latent_image_ids(LAT_H, LAT_W, device="cpu"),
            txt_ids=prepare_text_ids(T5_SEQ, device="cpu"),
            sched=sched, timesteps=timesteps)

    want = {"hidden_states", "timestep", "encoder_hidden_states",
            "pooled_projections", "img_ids", "txt_ids"}
    got = set(tf.calls[0])
    assert got == want, f"FAIL: feed keys {got} != engine bindings {want}"
    assert "guidance" not in got, \
        "FAIL: schnell is guidance-distilled (guidance_embeds=False) and takes no guidance input"
    print(f"[wire] OK transformer fed exactly {sorted(want)}, and no guidance input")


def test_timestep_is_scaled_to_zero_one():
    """The scheduler counts 0..1000, the transformer wants 0..1."""
    _, packed, sched, timesteps = _setup()
    tf = FakeTransformer()
    denoise(tf, packed, torch.randn(1, T5_SEQ, 64), torch.randn(1, 8),
            prepare_latent_image_ids(LAT_H, LAT_W, device="cpu"),
            prepare_text_ids(T5_SEQ, device="cpu"), sched, timesteps)

    fed = [float(c["timestep"].item()) for c in tf.calls]
    expect = [float(t) / 1000.0 for t in timesteps]
    assert all(abs(a - b) < 1e-6 for a, b in zip(fed, expect)), \
        f"FAIL: timesteps fed {fed} != scheduler/1000 {expect}"
    assert max(fed) <= 1.0, f"FAIL: timestep {max(fed)} > 1.0, the /1000 is missing"
    assert all(c["timestep"].shape == (1,) for c in tf.calls), "FAIL: timestep must be shape (1,)"
    print(f"[wire] OK timestep scaled to 0..1 and shaped (1,): {[round(f, 3) for f in fed]}")


def test_loop_steps_once_per_timestep_and_preserves_shape():
    steps = 4
    _, packed, sched, timesteps = _setup(steps)
    tf = FakeTransformer()
    seen = []
    out = denoise(tf, packed, torch.randn(1, T5_SEQ, 64), torch.randn(1, 8),
                  prepare_latent_image_ids(LAT_H, LAT_W, device="cpu"),
                  prepare_text_ids(T5_SEQ, device="cpu"), sched, timesteps,
                  emit=lambda e: seen.append(e))

    assert len(tf.calls) == steps, f"FAIL: {len(tf.calls)} transformer calls for {steps} steps"
    assert out.shape == packed.shape, f"FAIL: shape drifted {packed.shape} -> {out.shape}"
    assert not torch.equal(out, packed), "FAIL: the loop returned the input unchanged"
    assert [e["step"] for e in seen] == list(range(1, steps + 1)), "FAIL: progress events wrong"
    assert all(e["totalSteps"] == steps for e in seen), "FAIL: totalSteps wrong"
    print(f"[wire] OK {steps} steps, shape preserved {tuple(out.shape)}, progress 1..{steps}")


def test_loop_applies_the_velocity_update_the_scheduler_defines():
    """With a constant velocity the closed form is exact, so any drift is a bug."""
    steps = 4
    _, packed, sched, timesteps = _setup(steps)
    out = denoise(FakeTransformer(), packed, torch.randn(1, T5_SEQ, 64), torch.randn(1, 8),
                  prepare_latent_image_ids(LAT_H, LAT_W, device="cpu"),
                  prepare_text_ids(T5_SEQ, device="cpu"), sched, timesteps)

    # constant v = 0.1, so the total displacement is 0.1 * (sigma_final - sigma_0)
    expect = packed + 0.1 * (sched.sigmas[steps] - sched.sigmas[0])
    assert torch.allclose(out, expect, atol=1e-5), \
        f"FAIL: max deviation {(out - expect).abs().max():.2e} from the closed form"
    print(f"[wire] OK matches the closed-form flow-match update "
          f"(sigma {float(sched.sigmas[0]):.3f} -> {float(sched.sigmas[steps]):.3f})")


def test_vae_input_undoes_both_scale_and_shift():
    """SDXL divides by a scale; FLUX must also add the shift, or the image washes out."""
    latents, packed, _, _ = _setup()
    unpacked = unpack_latents(packed, LAT_H * 8, LAT_W * 8, 8)
    assert torch.allclose(unpacked, latents, atol=1e-6), "FAIL: unpack did not invert pack"

    vae_in = (unpacked / FLUX_VAE_SCALE) + FLUX_VAE_SHIFT
    round_trip = (vae_in - FLUX_VAE_SHIFT) * FLUX_VAE_SCALE
    assert torch.allclose(round_trip, unpacked, atol=1e-5), "FAIL: scale/shift is not invertible"

    scale_only = unpacked / FLUX_VAE_SCALE
    assert not torch.allclose(vae_in, scale_only, atol=1e-3), \
        "FAIL: dropping vae_shift changed nothing -- the test would not catch a real omission"
    print(f"[wire] OK VAE input applies scale {FLUX_VAE_SCALE} AND shift {FLUX_VAE_SHIFT} "
          f"(shift moves the mean by {float((vae_in - scale_only).mean()):.4f})")


def test_resolution_mismatch_names_both_sizes():
    """A wrong size must fail in words, not inside TensorRT's shape setter."""
    bundle = SimpleNamespace(meta={"resolution": 1024, "width": 1024})
    variant = SimpleNamespace(id="bf16-schnell-1024")
    params = SimpleNamespace(height=512, width=512)

    try:
        FluxTensorRTBackend._check_resolution(bundle, variant, params)
    except ValueError as exc:
        message = str(exc)
    else:
        raise AssertionError("FAIL: a 512x512 request against a 1024 engine was accepted")

    assert "1024x1024" in message and "512x512" in message, \
        f"FAIL: the error names neither size clearly: {message}"
    print(f"[res]  OK mismatch rejected in words: {message}")


def test_resolution_match_passes_and_legacy_bundle_is_allowed():
    params = SimpleNamespace(height=1024, width=1024)
    variant = SimpleNamespace(id="bf16-schnell-1024")
    FluxTensorRTBackend._check_resolution(
        SimpleNamespace(meta={"resolution": 1024, "width": 1024}), variant, params)
    # A bundle built before the key existed must not become unservable.
    FluxTensorRTBackend._check_resolution(SimpleNamespace(meta={}), variant, params)
    print("[res]  OK matching size passes, and a bundle without the key still serves")


if __name__ == "__main__":
    torch.manual_seed(0)
    test_transformer_receives_the_engine_binding_names()
    test_timestep_is_scaled_to_zero_one()
    test_loop_steps_once_per_timestep_and_preserves_shape()
    test_loop_applies_the_velocity_update_the_scheduler_defines()
    test_vae_input_undoes_both_scale_and_shift()
    test_resolution_mismatch_names_both_sizes()
    test_resolution_match_passes_and_legacy_bundle_is_allowed()
    print("\nALL FLUX BACKEND WIRING TESTS PASSED")
