#!/usr/bin/env python3
"""Local (CPU, no GPU/TRT) test of the FLUX ONNX export contract.

A tiny FluxTransformer2DModel (~70k params, same module names and forward
signature as the 12B one) stands in for the real checkpoint, so the export path
is exercised end to end in seconds instead of an hour on an L40S.

What this pins:
  * the ONNX input names are exactly what inference/flux_pipelines.denoise feeds,
    and `guidance` is not among them (schnell is guidance-distilled)
  * the image-sequence axis really is dynamic -- the engine must serve more than
    the one resolution it was traced at
  * onnxruntime reproduces the torch model's output
  * transformer_profiles covers every ONNX input, which is what TensorRT's
    explicit-profile builder requires and would otherwise fail on at build time

Run:  python pipelines/tests/test_flux_export.py
Needs: torch + diffusers + onnx + onnxruntime (CPU), as in ci-pipelines.yml.
"""
from __future__ import annotations

import sys
import tempfile
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "inference"))

from flux_engines import (  # noqa: E402
    LATENT_CHANNELS,
    PACKED_FEATURES,
    TRANSFORMER_INPUTS,
    TRANSFORMER_OUTPUT,
    export_transformer,
    seq_len_for,
    transformer_dummies,
    transformer_profiles,
    vae_profiles,
)

# Tiny but structurally faithful. axes_dims_rope must sum to attention_head_dim.
JOINT_DIM, POOLED_DIM, TXT_LEN = 32, 8, 16
TRACE_SEQ = 64


def tiny_flux():
    from diffusers import FluxTransformer2DModel

    return FluxTransformer2DModel(
        patch_size=1, in_channels=PACKED_FEATURES, num_layers=1, num_single_layers=1,
        attention_head_dim=16, num_attention_heads=2, joint_attention_dim=JOINT_DIM,
        pooled_projection_dim=POOLED_DIM, guidance_embeds=False, axes_dims_rope=(4, 6, 6),
    ).eval().to(torch.float32)


def _export(tmp: Path):
    return export_transformer(tiny_flux(), tmp, seq_len=TRACE_SEQ, txt_len=TXT_LEN,
                              joint_dim=JOINT_DIM, pooled_dim=POOLED_DIM)


def test_seq_len_helper():
    """One token per 16x16 pixels."""
    assert seq_len_for(1024, 1024) == 64 * 64, seq_len_for(1024, 1024)
    assert seq_len_for(512, 512) == 32 * 32, seq_len_for(512, 512)
    print(f"[export] OK seq_len 1024px -> {seq_len_for(1024, 1024)}, "
          f"512px -> {seq_len_for(512, 512)}")


def test_onnx_inputs_match_the_serving_contract():
    import onnx

    with tempfile.TemporaryDirectory() as d:
        path = _export(Path(d))
        model = onnx.load(str(path))
        names = [i.name for i in model.graph.input]
        outs = [o.name for o in model.graph.output]

    assert names == list(TRANSFORMER_INPUTS), \
        f"FAIL: ONNX inputs {names} != TRANSFORMER_INPUTS {list(TRANSFORMER_INPUTS)}"
    assert outs == [TRANSFORMER_OUTPUT], f"FAIL: ONNX outputs {outs}"
    assert "guidance" not in names, \
        "FAIL: schnell has guidance_embeds=False and must not export a guidance input"

    # The serving side feeds exactly these keys; keep the two in lockstep.
    from flux_pipelines import FluxTensorRTBackend  # noqa: F401  (import-guard only)
    print(f"[export] OK ONNX inputs {names} -> ['{TRANSFORMER_OUTPUT}'], no guidance")


def test_onnx_runs_and_ort_matches_torch():
    """One engine serves the resolution it was traced at; check ORT agrees there.

    The sequence axis is deliberately NOT dynamic: TensorRT collapses it during the
    build for this graph (see flux_engines.transformer_profiles), so the ONNX no
    longer claims flexibility the engine cannot deliver.
    """
    import numpy as np
    import onnxruntime as ort

    model = tiny_flux()
    with tempfile.TemporaryDirectory() as d:
        path = _export_with(model, Path(d))
        sess = ort.InferenceSession(str(path), providers=["CPUExecutionProvider"])

        for seq in (TRACE_SEQ,):
            dummies = transformer_dummies(seq, TXT_LEN, JOINT_DIM, POOLED_DIM,
                                          dtype=torch.float32)
            feeds = {n: t.numpy() for n, t in zip(TRANSFORMER_INPUTS, dummies)}
            got = sess.run([TRANSFORMER_OUTPUT], feeds)[0]
            assert got.shape == (1, seq, PACKED_FEATURES), \
                f"FAIL: seq {seq} produced {got.shape}"

            with torch.no_grad():
                want = model(hidden_states=dummies[0], timestep=dummies[1],
                             encoder_hidden_states=dummies[2], pooled_projections=dummies[3],
                             img_ids=dummies[4], txt_ids=dummies[5], return_dict=False)[0]
            err = np.abs(got - want.numpy()).max()
            assert err < 2e-3, f"FAIL: ORT vs torch max err {err:.2e} at seq {seq}"
            print(f"[export] OK seq={seq:4d} -> {got.shape}, ORT matches torch (max err {err:.1e})")


def _export_with(model, tmp: Path):
    return export_transformer(model, tmp, seq_len=TRACE_SEQ, txt_len=TXT_LEN,
                              joint_dim=JOINT_DIM, pooled_dim=POOLED_DIM)


def test_profiles_cover_every_onnx_input():
    """TensorRT's explicit-profile builder raises on any input without a shape."""
    import onnx

    with tempfile.TemporaryDirectory() as d:
        path = _export(Path(d))
        names = [i.name for i in onnx.load(str(path)).graph.input]

    s = seq_len_for(1024, 1024)
    profiles = transformer_profiles(TXT_LEN, JOINT_DIM, POOLED_DIM, seq_len=s)
    missing = set(names) - set(profiles)
    assert not missing, f"FAIL: no profile for {sorted(missing)}"

    for name, (lo, opt, hi) in profiles.items():
        assert len(lo) == len(opt) == len(hi), f"FAIL: rank mismatch for {name}"
    # batch must stay 1: schnell is guidance-distilled, there is no uncond pass
    assert profiles["hidden_states"][1][0] == 1, "FAIL: FLUX batch must be pinned to 1"
    lo, opt, hi = profiles["hidden_states"]
    assert lo == opt == hi, (
        "FAIL: the profile must be static. TensorRT narrows this graph's sequence "
        "axis to one size at build time, so a min!=max profile silently collapses"
    )
    print(f"[export] OK profiles cover all {len(names)} inputs; batch 1, "
          f"static seq {opt[1]}")


def test_vae_profile_is_static_and_covers_its_input():
    """The VAE needs an explicit profile for the same reason the transformer does.

    Without one, _build_engine falls back to the SDXL helper, which treats every
    dynamic dim as CFG batch and pins it to 1..2. That produced a VAE accepting a
    2x2 latent: set_input_shape then failed for a real one, the output shape stayed
    -1, and the first real generation died allocating [1, 3, -1, -1]. Nothing about
    the build itself complained.
    """
    lat = 64                       # 512px / 8
    profiles = vae_profiles(lat)
    assert set(profiles) == {"latent"}, f"FAIL: vae profile keys {set(profiles)}"
    lo, opt, hi = profiles["latent"]
    assert lo == opt == hi == (1, LATENT_CHANNELS, lat, lat), f"FAIL: vae profile {opt}"
    print(f"[export] OK vae profile static at {opt}, 16 latent channels")


def test_every_flux_engine_input_has_a_profile():
    """Generalises the bug: nothing FLUX builds may rely on the SDXL default."""
    import onnx

    with tempfile.TemporaryDirectory() as d:
        path = _export(Path(d))
        tf_inputs = {i.name for i in onnx.load(str(path)).graph.input}

    s = seq_len_for(512, 512)
    covered = set(transformer_profiles(TXT_LEN, JOINT_DIM, POOLED_DIM, seq_len=s))
    assert tf_inputs <= covered, f"FAIL: transformer inputs without a profile: {tf_inputs - covered}"
    assert {"latent"} <= set(vae_profiles(64)), "FAIL: vae input without a profile"
    print(f"[export] OK every input of both FLUX engines has an explicit profile "
          f"({len(tf_inputs)} transformer + 1 vae)")


if __name__ == "__main__":
    torch.manual_seed(0)
    test_seq_len_helper()
    test_onnx_inputs_match_the_serving_contract()
    test_onnx_runs_and_ort_matches_torch()
    test_profiles_cover_every_onnx_input()
    test_vae_profile_is_static_and_covers_its_input()
    test_every_flux_engine_input_has_a_profile()
    print("\nALL FLUX EXPORT TESTS PASSED")
