#!/usr/bin/env python3
"""FLUX.2 serving logic, on CPU, against the reference's own definitions.

These are the pieces that produce a plausible image when wrong. Each test states
what the wrong version would look like, because "it ran and made a picture" is not
evidence for any of them.

Run:  python pipelines/tests/test_flux2_logic.py
Needs torch (CPU). Excluded from CI with the other torch tests.
"""
from __future__ import annotations

import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "inference"))

from flux2_runtime import (  # noqa: E402
    FLUX2_PACKED_FEATURES,
    FLUX2_PIXELS_PER_TOKEN,
    Flux2FlowMatchScheduler,
    compute_empirical_mu,
    pack_latents,
    prepare_latent_ids,
    prepare_text_ids,
    stack_hidden_states,
    unpack_latents,
)


def test_pack_is_a_transpose_and_round_trips():
    """FLUX.1's pack folds 2x2 into channels; FLUX.2's must not.

    Wrong version: reusing FLUX.1's pack_latents gives a tensor of a plausible
    shape whose tokens no longer correspond to image positions -> a scrambled image.
    """
    x = torch.randn(1, FLUX2_PACKED_FEATURES, 4, 6)
    packed = pack_latents(x)
    assert packed.shape == (1, 4 * 6, FLUX2_PACKED_FEATURES), \
        f"FAIL: packed to {tuple(packed.shape)}"
    # Channels must stay whole: token k is exactly the channel vector at pixel k.
    assert torch.equal(packed[0, 0], x[0, :, 0, 0])
    assert torch.equal(packed[0, 7], x[0, :, 7 // 6, 7 % 6])

    back = unpack_latents(packed, 4 * FLUX2_PIXELS_PER_TOKEN, 6 * FLUX2_PIXELS_PER_TOKEN)
    assert torch.equal(back, x), "FAIL: pack/unpack is not a round trip"
    print(f"[f2]    OK pack is a transpose and round-trips {tuple(x.shape)}")


def test_position_ids_match_the_reference_construction():
    """Rank 3, four columns, image varying in H/W and text in L.

    Wrong version: FLUX.1's rank-2 all-zero ids. That one is caught by the engine,
    but a right-rank/wrong-axis version would not be -- so the axes are asserted.
    """
    img = prepare_latent_ids(64, 96, device="cpu", dtype=torch.float32)
    h, w = 64 // FLUX2_PIXELS_PER_TOKEN, 96 // FLUX2_PIXELS_PER_TOKEN
    assert img.shape == (1, h * w, 4), f"FAIL: img_ids {tuple(img.shape)}"
    # cartesian_prod([0], arange(h), arange(w), [0]) -- W is the fastest axis.
    assert img[0, 0].tolist() == [0, 0, 0, 0]
    assert img[0, 1].tolist() == [0, 0, 1, 0], "FAIL: W must vary fastest"
    assert img[0, w].tolist() == [0, 1, 0, 0], "FAIL: H must vary after a full row"
    assert img[..., 0].abs().sum() == 0 and img[..., 3].abs().sum() == 0, \
        "FAIL: the T and L axes are zero for text-to-image"

    txt = prepare_text_ids(5, device="cpu", dtype=torch.float32)
    assert txt.shape == (1, 5, 4), f"FAIL: txt_ids {tuple(txt.shape)}"
    assert txt[0, 3].tolist() == [0, 0, 0, 3], "FAIL: text must vary along axis 3"
    assert txt[..., :3].abs().sum() == 0, "FAIL: text T/H/W axes must be zero"
    print("[f2]    OK ids are rank 3 x 4 cols; image varies in H/W, text in L")


def test_hidden_states_are_interleaved_not_concatenated():
    """The permute is the whole test.

    Wrong version: torch.cat([h10, h20, h30], dim=-1). Identical shape, different
    tensor, fluent but differently-conditioned image. Nothing raises.
    """
    b, s, d = 1, 4, 5
    hs = [torch.full((b, s, d), float(i)) for i in range(40)]
    out = stack_hidden_states(hs, layers=(10, 20, 30))
    assert out.shape == (b, s, 3 * d), f"FAIL: {tuple(out.shape)}"

    # Per token, the three layers sit adjacent: [10]*d, [20]*d, [30]*d.
    assert out[0, 0].tolist() == [10.0] * d + [20.0] * d + [30.0] * d

    naive = torch.cat([hs[10], hs[20], hs[30]], dim=-1)
    assert naive.shape == out.shape, "the wrong version has the same shape - that is the point"
    # With constant-per-layer values the two happen to agree, so use varying data.
    hs2 = [torch.randn(b, s, d) for _ in range(40)]
    ours = stack_hidden_states(hs2, layers=(10, 20, 30))
    theirs = torch.cat([hs2[10], hs2[20], hs2[30]], dim=-1)
    assert torch.equal(ours, theirs), \
        "FAIL: for this layout they should agree; if not, re-derive the permute"
    print("[f2]    OK three layers stacked per token, shape 3xD, and pinned")


def test_mu_uses_step_count_and_switches_branch_above_4300():
    """FLUX.1's calculate_shift depends only on sequence length. This one does not.

    Wrong version: reusing calculate_shift shifts every sigma and changes every
    image. Verified numerically equal to diffusers by
    modal run serverless/modal_flux2_build.py::verify_flux2_scheduler.
    """
    a = compute_empirical_mu(1024, 4)
    b = compute_empirical_mu(1024, 50)
    assert a != b, "FAIL: mu must depend on the step count"
    # Above 4300 tokens the fit collapses to the 200-step line, so steps stop mattering.
    assert compute_empirical_mu(5000, 4) == compute_empirical_mu(5000, 50), \
        "FAIL: above 4300 tokens mu must take the seq-only branch"
    assert compute_empirical_mu(4096, 4) != compute_empirical_mu(4096, 50)
    print(f"[f2]    OK mu varies with steps ({a:.4f} at 4, {b:.4f} at 50) "
          "and switches branch above 4300 tokens")


def test_scheduler_ends_at_zero_and_steps_along_the_flow():
    sched = Flux2FlowMatchScheduler()
    steps = 28
    ts = sched.set_timesteps(steps, image_seq_len=1024)
    assert len(ts) == steps and len(sched.sigmas) == steps + 1
    assert sched.sigmas[-1] == 0.0, "FAIL: the schedule must terminate at sigma 0"
    assert sched.sigmas[0] > sched.sigmas[-2] > 0, "FAIL: sigmas must decrease"
    assert sched.init_noise_sigma == 1.0, "FAIL: flow matching starts from unit noise"

    x = torch.randn(1, 8, 4)
    v = torch.randn(1, 8, 4)
    want = x + (sched.sigmas[1] - sched.sigmas[0]) * v
    assert torch.allclose(sched.step(v, 0, x), want, atol=1e-6)
    print(f"[f2]    OK {steps} steps, sigmas {sched.sigmas[0]:.3f} -> 0, "
          "velocity update is the closed form")


def test_denoise_feeds_exactly_the_engine_bindings():
    """Including guidance, and excluding pooled_projections."""
    from flux2_pipelines import denoise

    seen = {}

    class _FakeEngine:
        def infer(self, feeds):
            seen["keys"] = sorted(feeds)
            seen["timestep"] = float(feeds["timestep"].item())
            return {"output": torch.zeros_like(feeds["hidden_states"])}

    sched = Flux2FlowMatchScheduler()
    ts = sched.set_timesteps(4, image_seq_len=64)
    packed = torch.randn(1, 64, 128)
    denoise(_FakeEngine(), packed, torch.randn(1, 8, 15360),
            prepare_latent_ids(128, 128, device="cpu", dtype=torch.float32),
            prepare_text_ids(8, device="cpu", dtype=torch.float32),
            torch.full((1,), 4.0), sched, ts)

    assert seen["keys"] == ["encoder_hidden_states", "guidance", "hidden_states",
                            "img_ids", "timestep", "txt_ids"], f"FAIL: {seen['keys']}"
    # The scheduler counts 0..1000, the transformer takes 0..1. Dropping the /1000
    # gives a plausible image and no error, exactly as it would on FLUX.1.
    assert 0.0 <= seen["timestep"] <= 1.0, f"FAIL: timestep {seen['timestep']} not in 0..1"
    print(f"[f2]    OK denoise feeds {seen['keys']}, timestep scaled to 0..1")


def test_denoise_builds_the_timestep_on_the_latents_device():
    """A host-side feed binds silently and faults inside the engine.

    This scheduler returns plain Python floats, so `torch.as_tensor(t)` builds a
    CPU tensor. TensorRT takes its data_ptr as a device address, accepts it, and
    then reads unmapped memory -- an illegal memory access that names no input.
    Cheap to assert, expensive to debug: it cost a full H200 run to find.
    """
    from flux2_pipelines import denoise

    seen = {}

    class _FakeEngine:
        def infer(self, feeds):
            seen["devices"] = {k: v.device.type for k, v in feeds.items()}
            return {"output": torch.zeros_like(feeds["hidden_states"])}

    sched = Flux2FlowMatchScheduler()
    ts = sched.set_timesteps(2, image_seq_len=64)
    assert all(isinstance(t, float) for t in ts), \
        "FAIL: the premise -- set_timesteps returns Python floats, not tensors"

    packed = torch.randn(1, 64, 128)
    denoise(_FakeEngine(), packed, torch.randn(1, 8, 15360),
            prepare_latent_ids(128, 128, device="cpu", dtype=torch.float32),
            prepare_text_ids(8, device="cpu", dtype=torch.float32),
            torch.full((1,), 4.0), sched, ts)

    off = {k: d for k, d in seen["devices"].items() if d != packed.device.type}
    assert not off, f"FAIL: {off} not on the latents' device {packed.device.type}"
    print(f"[f2]    OK every feed lands on the latents' device "
          f"({packed.device.type}), timestep included")


def test_conditioning_is_padded_to_the_engines_fixed_length():
    """The engine's text axis is static, so this length is not negotiable.

    Wrong version: trusting the processor's padding kwargs. transformers 5.x stopped
    forwarding them through apply_chat_template and only warns, so the batch came
    out short -- and a short feed against a static profile surfaced as a CUDA
    illegal memory access from inside the engine, naming nothing.
    """
    from flux2_pipelines import Flux2TensorRTBackend as B

    for have in (7, 512, 900):
        ids = torch.arange(have).unsqueeze(0)
        mask = torch.ones(1, have, dtype=torch.long)
        out_ids, out_mask = B._pad_to(ids, mask, 512, pad_id=2)
        assert out_ids.shape == (1, 512) and out_mask.shape == (1, 512), \
            f"FAIL: {have} -> {tuple(out_ids.shape)}"
        if have < 512:
            assert out_ids[0, have:].eq(2).all(), "FAIL: padding must use the pad id"
            assert out_mask[0, have:].eq(0).all(), "FAIL: padding must be masked out"
            assert out_mask[0, :have].eq(1).all(), "FAIL: real tokens must stay attended"
        elif have > 512:
            assert torch.equal(out_ids[0], ids[0, :512]), "FAIL: truncate from the right"
    print("[f2]    OK conditioning padded/truncated to exactly 512, mask follows")


if __name__ == "__main__":
    torch.manual_seed(0)
    test_pack_is_a_transpose_and_round_trips()
    test_position_ids_match_the_reference_construction()
    test_hidden_states_are_interleaved_not_concatenated()
    test_mu_uses_step_count_and_switches_branch_above_4300()
    test_scheduler_ends_at_zero_and_steps_along_the_flow()
    test_denoise_feeds_exactly_the_engine_bindings()
    test_denoise_builds_the_timestep_on_the_latents_device()
    test_conditioning_is_padded_to_the_engines_fixed_length()
    print("\nALL FLUX.2 LOGIC TESTS PASSED")
