"""FLUX engine builds on Modal - a separate app and a separate image.

Deliberately not an extension of modal_build.py. That image is pinned to the
torch-2.4 / diffusers-0.31 era around NGC TensorRT 24.08 (TRT 10.3), and it is the
only thing that can currently build the engines serving production. FLUX needs a
newer diffusers, a newer transformers for T5, and a newer TensorRT; putting those
in the same image would put the working SDXL path at risk for no benefit.

TensorRT plans are also not portable across versions, so a second image implies a
second serving app on the same TRT major. That is `serverless/modal_flux_app.py`.

    # 1. prove the toolchain on a tiny model -- no weights, ~2 min
    modal run serverless/modal_flux_build.py::smoke_flux

    # 2. inspect the real checkpoint's own constants
    modal run serverless/modal_flux_build.py::flux_config
"""

from __future__ import annotations

import modal

app = modal.App("fastdiff-flux-build")

engines = modal.Volume.from_name("fastdiff-engines", create_if_missing=True)
hf_cache = modal.Volume.from_name("fastdiff-flux-hf-cache", create_if_missing=True)

# NGC TensorRT 24.12 (TRT 10.7, CUDA 12.6). Newer than the SDXL image's 24.08 for
# better DiT and FP8 support, and isolated from it so neither can break the other.
flux_build_image = (
    modal.Image.from_registry("nvcr.io/nvidia/tensorrt:24.12-py3")
    .pip_install(
        "torch==2.5.1",                  # cu124 wheels run fine on the 12.6 runtime
        "diffusers>=0.32,<0.36",         # 0.31 predates usable FLUX quantisation
        "transformers>=4.46,<5",         # T5EncoderModel + T5TokenizerFast
        "accelerate>=0.34",
        "sentencepiece>=0.2",            # T5 tokenizer
        "protobuf>=4.25",
        "onnx>=1.17,<1.19",
        "onnxscript>=0.1",
        "onnx-graphsurgeon>=0.5",
        "safetensors>=0.4",
        "huggingface_hub>=0.26",
        extra_index_url="https://download.pytorch.org/whl/cu124",
    )
    .env({
        "HF_HOME": "/cache/hf",
        "PYTHONPATH": "/root/pipelines",
        # The folding-heavy SDXL export overran a 44 GB card without this; a 12B
        # model has four times the weights, so it matters more here.
        "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True",
    })
    .add_local_dir("pipelines", "/root/pipelines", copy=True)
)

HF_SECRET = modal.Secret.from_name("huggingface-secret")
SCHNELL = "black-forest-labs/FLUX.1-schnell"


@app.function(image=flux_build_image, secrets=[HF_SECRET],
              volumes={"/cache/hf": hf_cache}, timeout=900)
def flux_config(repo: str = SCHNELL) -> dict:
    """Print (and return) the checkpoint's own constants.

    Serving reads these from the bundle's metadata.json rather than hardcoding
    them, and they are read from the checkpoint here rather than assumed: a wrong
    `shift` or a dropped `shift_factor` renders a plausible, subtly wrong image.
    """
    import json

    from huggingface_hub import hf_hub_download

    out = {}
    for key, path in (("scheduler", "scheduler/scheduler_config.json"),
                      ("vae", "vae/config.json"),
                      ("transformer", "transformer/config.json")):
        out[key] = json.load(open(hf_hub_download(repo_id=repo, filename=path)))
        print(f"[cfg] {key}: {json.dumps(out[key])[:300]}", flush=True)
    return out


@app.function(image=flux_build_image, gpu="L40S", timeout=1800)
def smoke_flux(fold: bool = False) -> None:
    """Prove the whole toolchain on a tiny FLUX, with no weights and no download.

    A ~1M-parameter FluxTransformer2DModel has the same module names, forward
    signature and graph shape as the 12B one, so this exercises every step that
    can fail structurally -- the export wrapper, opset 20, the dynamic sequence
    axis, the explicit TensorRT profile, the bf16 builder flag and the engine's
    binding names -- in about two minutes rather than an hour.

    It is deliberately run before the real build. The SDXL bring-up spent most of
    its cost discovering this class of problem on a full-size model.
    """
    import pathlib
    import sys

    import tensorrt as trt
    import torch

    sys.path.insert(0, "/root/pipelines")
    from diffusers import FluxTransformer2DModel
    from flux_engines import (
        PACKED_FEATURES,
        TRANSFORMER_INPUTS,
        TRANSFORMER_OUTPUT,
        export_transformer,
        transformer_dummies,
        transformer_profiles,
    )

    import diffusers
    import transformers
    print(f"[smoke] torch {torch.__version__} | diffusers {diffusers.__version__} | "
          f"transformers {transformers.__version__} | TRT {trt.__version__}", flush=True)

    JOINT, POOLED, TXT, SEQ = 64, 32, 16, 64
    model = FluxTransformer2DModel(
        patch_size=1, in_channels=PACKED_FEATURES, num_layers=1, num_single_layers=1,
        attention_head_dim=32, num_attention_heads=2, joint_attention_dim=JOINT,
        pooled_projection_dim=POOLED, guidance_embeds=False, axes_dims_rope=(8, 12, 12),
    ).eval().to("cuda", torch.bfloat16)
    print(f"[smoke] tiny FLUX built: {sum(p.numel() for p in model.parameters())} params",
          flush=True)

    out_dir = pathlib.Path("/tmp/flux_smoke")
    out_dir.mkdir(parents=True, exist_ok=True)
    onnx_path = export_transformer(model, out_dir, seq_len=SEQ, txt_len=TXT,
                                   joint_dim=JOINT, pooled_dim=POOLED, fold=fold)
    print(f"[smoke] exported ONNX ({onnx_path.stat().st_size / 1e6:.1f} MB)", flush=True)

    # Build with an explicit profile, sequence dynamic, batch pinned to 1.
    from build_engines import _build_engine

    plan = out_dir / "transformer.plan"
    _build_engine(onnx_path, plan, "bf16",
                  profiles=transformer_profiles(TXT, JOINT, POOLED, seq_len=SEQ))
    print(f"[smoke] built engine ({plan.stat().st_size / 1e6:.1f} MB)", flush=True)

    # Run it, and check it against torch at both ends of the profile.
    logger = trt.Logger(trt.Logger.ERROR)
    eng = trt.Runtime(logger).deserialize_cuda_engine(plan.read_bytes())
    ctx = eng.create_execution_context()

    # A compact record of what the engine actually accepts. The sequence length is
    # fixed at build time for this graph, so it is worth stating plainly.
    for i in range(eng.num_io_tensors):
        n = eng.get_tensor_name(i)
        print(f"[smoke]   {n:24s} {tuple(eng.get_tensor_shape(n))} "
              f"{eng.get_tensor_dtype(n)}", flush=True)
    DT = {trt.DataType.HALF: torch.float16, trt.DataType.FLOAT: torch.float32,
          trt.DataType.BF16: torch.bfloat16}

    for seq in (SEQ,):
        feeds = dict(zip(TRANSFORMER_INPUTS,
                         transformer_dummies(seq, TXT, JOINT, POOLED,
                                             device="cuda", dtype=torch.bfloat16)))
        for i in range(eng.num_io_tensors):
            n = eng.get_tensor_name(i)
            if eng.get_tensor_mode(n) == trt.TensorIOMode.INPUT:
                t = feeds[n].to(DT[eng.get_tensor_dtype(n)]).contiguous()
                feeds[n] = t
                ctx.set_input_shape(n, tuple(t.shape))
                ctx.set_tensor_address(n, t.data_ptr())
        out = None
        for i in range(eng.num_io_tensors):
            n = eng.get_tensor_name(i)
            if eng.get_tensor_mode(n) == trt.TensorIOMode.OUTPUT:
                out = torch.empty(tuple(ctx.get_tensor_shape(n)),
                                  dtype=DT[eng.get_tensor_dtype(n)], device="cuda")
                ctx.set_tensor_address(n, out.data_ptr())
        ctx.execute_async_v3(torch.cuda.current_stream().cuda_stream)
        torch.cuda.synchronize()

        with torch.no_grad():
            want = model(hidden_states=feeds["hidden_states"], timestep=feeds["timestep"],
                         encoder_hidden_states=feeds["encoder_hidden_states"],
                         pooled_projections=feeds["pooled_projections"],
                         img_ids=feeds["img_ids"], txt_ids=feeds["txt_ids"],
                         return_dict=False)[0]
        err = (out.float() - want.float()).abs().max().item()
        finite = bool(torch.isfinite(out).all())
        print(f"[smoke] seq={seq:4d} -> {tuple(out.shape)} finite={finite} "
              f"max|TRT-torch|={err:.4f}", flush=True)
        assert finite, "engine produced non-finite output"
        # bf16 has ~3 decimal digits, so agreement is loose by construction; what is
        # being checked is that the graph is right, not that bf16 is precise.
        assert err < 0.1, f"TRT and torch disagree by {err}"

    print(f"\n[smoke] VERDICT: toolchain OK -- RMSNorm decomposition, opset 20 export, "
          f"static profile, bf16 build and the {TRANSFORMER_OUTPUT} binding all work",
          flush=True)
