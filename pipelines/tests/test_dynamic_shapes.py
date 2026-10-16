#!/usr/bin/env python3
"""Local (CPU) checks that one SDXL engine can serve every shape we sell
(docs/frontend-rebuild-prompt.md, decision 21), before a GPU build spends an
hour finding out otherwise:

  1. the TensorRT profile's (min, opt, max) covers every size in SDXL_SIZES,
     with 1024x1024 as the optimum;
  2. the UNet exports to ONNX with dynamic height and width and runs at a
     square and a wide latent, matching PyTorch -- on a tiny SDXL-shaped UNet
     whose module structure is the real one's.

Run: python -m pytest pipelines/tests/test_dynamic_shapes.py
"""
from __future__ import annotations

import sys
from pathlib import Path

import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from build_engines import SDXL_SIZES, _export_unet, _sdxl_profiles  # noqa: E402
from test_quant_logic import tiny_sdxl_unet  # noqa: E402


def test_profile_covers_every_served_size():
    profiles = _sdxl_profiles()
    lo, opt, hi = profiles["unet"]["sample"]
    assert opt[2:] == (128, 128), "optimised for 1024x1024"
    for width, height in SDXL_SIZES:
        h, w = height // 8, width // 8
        assert lo[2] <= h <= hi[2] and lo[3] <= w <= hi[3], (width, height)
    vae_lo, _, vae_hi = profiles["vae_decoder"]["latent"]
    assert vae_lo[2:] == lo[2:] and vae_hi[2:] == hi[2:]
    # CFG runs uncond and cond together: the UNet's optimum and maximum batch is 2.
    assert opt[0] == hi[0] == 2


# diffusers asserts on channel counts while tracing; harmless constants for this export.
@pytest.mark.filterwarnings("ignore::torch.jit.TracerWarning")
def test_unet_exports_with_dynamic_height_and_width(tmp_path):
    """The export declares dynamic H and W (checked in build_engines' own source),
    and an export with exactly those axes runs at a square and a wide latent,
    matching PyTorch -- so the GPU build is not the first to find out."""
    import inspect

    import build_engines

    ort = pytest.importorskip("onnxruntime")
    source = inspect.getsource(build_engines._export_unet)
    assert '"sample": {0: "B", 2: "H", 3: "W"}' in source, "the export no longer declares dynamic height and width"
    assert '"noise_pred": {0: "B", 2: "H", 3: "W"}' in source

    unet = tiny_sdxl_unet().eval()
    config = unet.config
    pooled = config.projection_class_embeddings_input_dim - 6 * config.addition_time_embed_dim

    class Wrap(torch.nn.Module):
        def __init__(self, m):
            super().__init__()
            self.m = m

        def forward(self, sample, timestep, encoder_hidden_states, text_embeds, time_ids):
            return self.m(sample, timestep, encoder_hidden_states,
                          added_cond_kwargs={"text_embeds": text_embeds, "time_ids": time_ids}).sample

    def inputs(h, w):
        torch.manual_seed(h * 100 + w)
        return (torch.randn(1, 4, h, w), torch.tensor([500.0]), torch.randn(1, 77, config.cross_attention_dim),
                torch.randn(1, pooled), torch.randn(1, 6))

    path = tmp_path / "unet.onnx"
    torch.onnx.export(
        Wrap(unet), inputs(8, 8), str(path),
        input_names=["sample", "timestep", "encoder_hidden_states", "text_embeds", "time_ids"],
        output_names=["noise_pred"],
        dynamic_axes={
            **{k: {0: "B"} for k in ["timestep", "encoder_hidden_states", "text_embeds", "time_ids"]},
            "sample": {0: "B", 2: "H", 3: "W"},
            "noise_pred": {0: "B", 2: "H", 3: "W"},
        },
        opset_version=18,
    )
    session = ort.InferenceSession(str(path), providers=["CPUExecutionProvider"])
    names = [i.name for i in session.get_inputs()]
    for h, w in ((8, 8), (8, 16)):  # square, and a 2:1 wide latent
        args = inputs(h, w)
        (got,) = session.run(None, {name: arg.numpy() for name, arg in zip(names, args)})
        with torch.no_grad():
            want = Wrap(unet)(*args).numpy()
        assert got.shape[2:] == (h, w)
        assert abs(got - want).max() < 1e-3, (h, w)
