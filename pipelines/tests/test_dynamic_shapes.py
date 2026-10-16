#!/usr/bin/env python3
"""Local (CPU) checks that one SDXL engine can serve every shape we sell
(docs/frontend-rebuild-prompt.md, decision 21), before a GPU build spends an
hour finding out otherwise:

  1. there is one static TensorRT profile per size in SDXL_SIZES, square first;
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


def test_one_static_profile_per_served_size_square_first():
    profiles = _sdxl_profiles()
    assert len(profiles["unet"]) == len(profiles["vae_decoder"]) == len(SDXL_SIZES)
    for (width, height), unet, vae in zip(SDXL_SIZES, profiles["unet"], profiles["vae_decoder"]):
        lo, opt, hi = unet["sample"]
        # Static in height and width: the kernels a static build would pick.
        assert lo[2:] == opt[2:] == hi[2:] == (height // 8, width // 8)
        # CFG runs uncond and cond together: optimum and maximum batch 2.
        assert opt[0] == hi[0] == 2 and lo[0] == 1
        assert vae["latent"][0][2:] == (height // 8, width // 8)
    assert SDXL_SIZES[0] == (1024, 1024), "profile 0 is the default, and square is the common case"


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


def test_serving_knows_the_sizes_the_build_makes():
    """inference/config.py offers the shapes pipelines/build_engines.py builds."""
    sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "inference"))
    import config as serving_config

    assert tuple(serving_config.SDXL_SIZES) == tuple(SDXL_SIZES)
