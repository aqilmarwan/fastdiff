#!/usr/bin/env python3
"""Local (CPU, no GPU/TRT) tests for inference/flux_runtime.py.

FLUX's two silent-failure modes are the reason this file exists. Get the
flow-matching schedule wrong, or transpose the latent packing, and you still get
a finite, plausible-looking image -- no exception, no NaN, nothing in the logs.
The INT8 bring-up showed how expensive that class of bug is to localise on a GPU
three hours into a build, so both are pinned here against diffusers' own
implementation, on CPU, in under a second.

The scheduler is compared to diffusers' FlowMatchEulerDiscreteScheduler directly.
The packing helpers are compared to the reference bodies from
diffusers/pipelines/flux/pipeline_flux.py, inlined because FluxPipeline itself
will not import under transformers 5.x.

Run:  python pipelines/tests/test_flux_logic.py
Needs: torch + diffusers (CPU). Excluded from CI for the same reason as
test_quant_logic.py -- see the note in .github/workflows/ci-python.yml.
"""
from __future__ import annotations

import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "inference"))

from flux_runtime import (  # noqa: E402 - needs the sys.path insert above
    FLUX_VAE_DOWNSAMPLE,
    FlowMatchEulerScheduler,
    calculate_shift,
    pack_latents,
    prepare_latent_image_ids,
    unpack_latents,
)

# --- reference bodies, verbatim from diffusers/pipelines/flux/pipeline_flux.py ---


def ref_pack(latents, batch_size, num_channels_latents, height, width):
    latents = latents.view(batch_size, num_channels_latents, height // 2, 2, width // 2, 2)
    latents = latents.permute(0, 2, 4, 1, 3, 5)
    return latents.reshape(batch_size, (height // 2) * (width // 2), num_channels_latents * 4)


def ref_unpack(latents, height, width, vae_scale_factor):
    batch_size, num_patches, channels = latents.shape
    height = height // vae_scale_factor
    width = width // vae_scale_factor
    latents = latents.view(batch_size, height, width, channels // 4, 2, 2)
    latents = latents.permute(0, 3, 1, 4, 2, 5)
    return latents.reshape(batch_size, channels // (2 * 2), height * 2, width * 2)


def ref_image_ids(height, width):
    ids = torch.zeros(height // 2, width // 2, 3)
    ids[..., 1] = ids[..., 1] + torch.arange(height // 2)[:, None]
    ids[..., 2] = ids[..., 2] + torch.arange(width // 2)[None, :]
    h, w, c = ids.shape
    return ids.reshape(h * w, c)


def test_scheduler_matches_diffusers_static_shift():
    """FLUX.1-schnell's configuration: a fixed shift, dynamic shifting off."""
    from diffusers import FlowMatchEulerDiscreteScheduler

    for shift in (1.0, 3.0):
        ref = FlowMatchEulerDiscreteScheduler(num_train_timesteps=1000, shift=shift,
                                              use_dynamic_shifting=False)
        ref.set_timesteps(num_inference_steps=4, device="cpu")
        ours = FlowMatchEulerScheduler(num_train_timesteps=1000, shift=shift,
                                       use_dynamic_shifting=False)
        ours.set_timesteps(4, device="cpu")

        assert torch.allclose(ours.sigmas, ref.sigmas, atol=1e-6), \
            f"FAIL: sigmas differ at shift={shift}\n ours={ours.sigmas}\n ref ={ref.sigmas}"
        assert torch.allclose(ours.timesteps, ref.timesteps, atol=1e-4), \
            f"FAIL: timesteps differ at shift={shift}\n ours={ours.timesteps}\n ref ={ref.timesteps}"
        print(f"[sched] OK shift={shift}: sigmas+timesteps match diffusers "
              f"(t={[round(float(t), 1) for t in ours.timesteps]})")


def test_scheduler_matches_diffusers_dynamic_shift():
    """FLUX.1-dev's configuration: shift depends on the packed sequence length."""
    from diffusers import FlowMatchEulerDiscreteScheduler

    seq_len = (1024 // 16) * (1024 // 16)  # 1024px -> 64x64 tokens = 4096
    mu = calculate_shift(seq_len)
    ref = FlowMatchEulerDiscreteScheduler(num_train_timesteps=1000, use_dynamic_shifting=True,
                                          base_shift=0.5, max_shift=1.15)
    ref.set_timesteps(num_inference_steps=28, device="cpu", mu=mu)
    ours = FlowMatchEulerScheduler(num_train_timesteps=1000, use_dynamic_shifting=True,
                                   base_shift=0.5, max_shift=1.15)
    ours.set_timesteps(28, device="cpu", image_seq_len=seq_len)

    assert torch.allclose(ours.sigmas, ref.sigmas, atol=1e-6), "FAIL: dynamic-shift sigmas differ"
    assert torch.allclose(ours.timesteps, ref.timesteps, atol=1e-4), "FAIL: dynamic-shift timesteps differ"
    print(f"[sched] OK dynamic shift: mu={mu:.4f}, sigmas+timesteps match diffusers")


def test_scheduler_step_matches_diffusers():
    """The velocity update, and the SDXL differences that would silently corrupt."""
    from diffusers import FlowMatchEulerDiscreteScheduler

    ref = FlowMatchEulerDiscreteScheduler(num_train_timesteps=1000, shift=1.0,
                                          use_dynamic_shifting=False)
    ref.set_timesteps(num_inference_steps=4, device="cpu")
    ours = FlowMatchEulerScheduler(shift=1.0)
    ours.set_timesteps(4, device="cpu")

    torch.manual_seed(0)
    sample = torch.randn(1, 16, 8, 8)
    velocity = torch.randn(1, 16, 8, 8)

    s = sample.clone()
    for i, t in enumerate(ref.timesteps):
        s = ref.step(velocity, t, s).prev_sample
    o = sample.clone()
    for i in range(len(ours.timesteps)):
        o = ours.step(velocity, i, o)

    assert torch.allclose(o, s, atol=1e-5), f"FAIL: step diverges, max {(o - s).abs().max():.2e}"
    print(f"[sched] OK step matches diffusers over 4 steps (max diff {(o - s).abs().max():.1e})")

    # The two SDXL habits that must NOT leak in.
    assert ours.init_noise_sigma == 1.0, "FAIL: flow matching starts at sigma 1.0"
    x = torch.randn(1, 16, 8, 8)
    assert torch.equal(ours.scale_model_input(x, 0), x), \
        "FAIL: scale_model_input must be the identity (SDXL divides by sqrt(sigma^2+1))"
    print("[sched] OK init_noise_sigma == 1.0 and scale_model_input is the identity")


def test_pack_unpack_round_trip_and_reference():
    """Packing is a pure reshape/permute; a transposition is a scrambled image."""
    torch.manual_seed(0)
    B, C, H, W = 1, 16, 64, 64          # 64 latent cells = a 512px image (64 * 8)
    latents = torch.randn(B, C, H, W)

    packed = pack_latents(latents)
    assert packed.shape == (B, (H // 2) * (W // 2), C * 4), f"FAIL: packed shape {packed.shape}"

    ref = ref_pack(latents.clone(), B, C, H, W)
    assert torch.equal(packed, ref), "FAIL: pack_latents differs from the diffusers reference"

    px_h, px_w = H * FLUX_VAE_DOWNSAMPLE, W * FLUX_VAE_DOWNSAMPLE
    back = unpack_latents(packed, px_h, px_w)
    assert back.shape == latents.shape, f"FAIL: unpacked shape {back.shape} != {latents.shape}"
    assert torch.equal(back, latents), "FAIL: unpack(pack(x)) != x"

    # NOTE diffusers' `vae_scale_factor` for FLUX is 16, not the VAE's 8: FluxPipeline
    # computes 2 ** len(block_out_channels) (not len - 1 as SDXL does), so the 2x2 patch
    # is already folded in. Passing 8 here is a shape error; passing 8 somewhere that
    # only reshapes would be a scrambled image. unpack_latents takes the VAE factor and
    # multiplies by the patch itself, so its argument is the 8.
    ref_back = ref_unpack(packed.clone(), px_h, px_w, FLUX_VAE_DOWNSAMPLE * 2)
    assert torch.equal(back, ref_back), "FAIL: unpack_latents differs from the diffusers reference"
    print(f"[pack] OK {tuple(latents.shape)} -> {tuple(packed.shape)} -> round trip exact, "
          f"and both directions match diffusers")


def test_image_ids_shape_and_reference():
    """`img_ids` is rank 2 in diffusers 0.31; the rank moved between versions."""
    H, W = 64, 64
    ids = prepare_latent_image_ids(H, W, device="cpu")
    assert ids.ndim == 2, f"FAIL: img_ids must be rank 2 [S,3], got {tuple(ids.shape)}"
    assert ids.shape == ((H // 2) * (W // 2), 3), f"FAIL: img_ids shape {tuple(ids.shape)}"
    assert torch.equal(ids, ref_image_ids(H, W)), "FAIL: img_ids differ from the diffusers reference"
    # channel 0 unused, 1 is the row index, 2 the column index
    assert ids[:, 0].abs().sum() == 0, "FAIL: img_ids channel 0 should be all zeros"
    assert int(ids[:, 1].max()) == H // 2 - 1 and int(ids[:, 2].max()) == W // 2 - 1, \
        "FAIL: img_ids row/col ranges are wrong"
    print(f"[ids]  OK img_ids {tuple(ids.shape)} rank 2, matches diffusers, row/col ranges correct")


if __name__ == "__main__":
    test_scheduler_matches_diffusers_static_shift()
    test_scheduler_matches_diffusers_dynamic_shift()
    test_scheduler_step_matches_diffusers()
    test_pack_unpack_round_trip_and_reference()
    test_image_ids_shape_and_reference()
    print("\nALL FLUX LOGIC TESTS PASSED")
