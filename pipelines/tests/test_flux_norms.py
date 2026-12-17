#!/usr/bin/env python3
"""The RMSNorm export patch must not change the numbers.

FLUX normalises Q and K with RMSNorm. diffusers 0.32+ implements it as
`F.rms_norm`, which torch's legacy ONNX exporter cannot lower (`aten::rms_norm`,
UnsupportedOperatorError), so pipelines/flux_engines.patch_norms_for_export swaps
in a decomposed body before tracing.

Swapping a module's forward to make an exporter happy is exactly the kind of
change that can quietly alter output. This asserts it does not, against whatever
diffusers version is installed -- which is the point, since the failure only
appears on 0.32+ while development happens against whatever is local.

Run:  python pipelines/tests/test_flux_norms.py
Needs: torch + diffusers (CPU); runs in ci-pipelines.yml.
"""
from __future__ import annotations

import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from flux_engines import patch_norms_for_export  # noqa: E402


def test_patch_is_numerically_identical():
    from diffusers.models.normalization import RMSNorm

    torch.manual_seed(0)
    for dtype in (torch.float32, torch.bfloat16):
        norm = RMSNorm(dim=64, eps=1e-6, elementwise_affine=True).to(dtype).eval()
        with torch.no_grad():
            if norm.weight is not None:
                norm.weight.normal_(1.0, 0.05)

        x = (torch.randn(2, 17, 64) * 3.0).to(dtype)
        with torch.no_grad():
            before = norm(x).clone()
            n = patch_norms_for_export(norm)
            after = norm(x)

        assert n == 1, f"FAIL: patched {n} modules, expected 1"
        err = (before.float() - after.float()).abs().max().item()
        tol = 1e-6 if dtype == torch.float32 else 8e-3   # bf16 has ~3 decimal digits
        assert err < tol, f"FAIL: patch changed {dtype} output by {err:.2e} (tol {tol})"
        assert torch.isfinite(after).all(), f"FAIL: non-finite output in {dtype}"
        print(f"[norm] OK {str(dtype):16s} max diff {err:.2e} (tol {tol:.0e})")


def test_patch_finds_every_rmsnorm_in_a_flux_transformer():
    """A patch that silently matches nothing is the dangerous outcome: the export
    then fails an hour into a 12B build rather than here."""
    from diffusers import FluxTransformer2DModel

    m = FluxTransformer2DModel(
        patch_size=1, in_channels=64, num_layers=1, num_single_layers=1,
        attention_head_dim=16, num_attention_heads=2, joint_attention_dim=32,
        pooled_projection_dim=8, guidance_embeds=False, axes_dims_rope=(4, 6, 6),
    ).eval()

    expected = sum(1 for mod in m.modules() if type(mod).__name__.endswith("RMSNorm"))
    assert expected > 0, "FAIL: the tiny FLUX has no RMSNorm -- the fixture is wrong"

    dummies = dict(
        hidden_states=torch.randn(1, 32, 64), encoder_hidden_states=torch.randn(1, 8, 32),
        pooled_projections=torch.randn(1, 8), timestep=torch.tensor([0.5]),
        img_ids=torch.zeros(32, 3), txt_ids=torch.zeros(8, 3), return_dict=False,
    )
    with torch.no_grad():
        before = m(**dummies)[0].clone()
        n = patch_norms_for_export(m)
        after = m(**dummies)[0]

    assert n == expected, f"FAIL: patched {n} of {expected} RMSNorm modules"
    err = (before - after).abs().max().item()
    assert err < 1e-5, f"FAIL: whole-model output moved by {err:.2e}"
    print(f"[norm] OK patched all {n} RMSNorm in a FLUX transformer; "
          f"model output unchanged (max diff {err:.1e})")


if __name__ == "__main__":
    test_patch_is_numerically_identical()
    test_patch_finds_every_rmsnorm_in_a_flux_transformer()
    print("\nALL FLUX NORM PATCH TESTS PASSED")
