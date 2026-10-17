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
# ONNX is device-agnostic and expensive to produce; the .plan is neither. Keeping
# the exports on their own volume means an engine can be rebuilt -- a different
# precision, a different builder setting -- without paying for the export again,
# which is what makes a kernel-tuning sweep affordable on a 12B model.
onnx_cache = modal.Volume.from_name("fastdiff-flux-onnx", create_if_missing=True)

# NGC TensorRT 24.12 (TRT 10.7, CUDA 12.6). Newer than the SDXL image's 24.08 for
# better DiT and FP8 support, and isolated from it so neither can break the other.
flux_build_image = (
    modal.Image.from_registry("nvcr.io/nvidia/tensorrt:24.12-py3")
    .pip_install(
        "torch==2.5.1",                  # cu124 wheels run fine on the 12.6 runtime
        "diffusers>=0.32,<0.36",         # 0.31 predates usable FLUX quantisation
        # Capped below 4.52: ModelOpt's transformers plugin imports
        # transformers.modeling_utils.Conv1D, which 4.5x stopped re-exporting, and
        # `import modelopt.torch.quantization` then dies with AttributeError. Only
        # the BUILD image is pinned -- the serving image has no ModelOpt and stays
        # on a current transformers.
        "transformers>=4.46,<4.52",      # T5EncoderModel + T5TokenizerFast
        "accelerate>=0.34",
        "sentencepiece>=0.2",            # T5 tokenizer
        "protobuf>=4.25",
        "onnx>=1.17,<1.19",
        "onnxscript>=0.1",
        "onnx-graphsurgeon>=0.5",
        "safetensors>=0.4",
        "huggingface_hub>=0.26",
        # NVIDIA's own PTQ. The FP8 path uses their quantiser and their FLUX layer
        # filter rather than a hand-rolled one -- re-earning that scar tissue is
        # exactly what docs/int8-sdxl-tensorrt-notes.md warns against.
        "nvidia-modelopt[torch]>=0.23,<0.31",
        "pulp",
        # For quality scoring: the score is computed by driving the real serving
        # backend, so the build image needs what inference/ imports.
        "pydantic>=2.7",
        "pyyaml>=6.0",
        "pillow>=10.3",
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
    # Mounted so scoring runs the actual FluxTensorRTBackend rather than a
    # reimplementation of the denoise loop -- a quality number from a parallel
    # implementation measures the wrong thing.
    .add_local_dir("inference", "/root/inference", copy=True)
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


# The text encoders are shared by every FLUX variant, so they live once under the
# engine volume rather than being copied into each bundle: T5-XXL is ~9.5 GB in
# bf16 and there is no reason to pay that per precision.
ENCODERS_DIR = "_flux-encoders"


@app.function(image=flux_build_image, gpu="L40S", secrets=[HF_SECRET],
              volumes={"/engines": engines, "/cache/hf": hf_cache}, timeout=3600)
def stage_encoders(repo: str = SCHNELL) -> None:
    """Put CLIP, T5 and both tokenizers on the engine volume, once.

    Serving loads these with local_files_only=True, so a cold start never depends
    on the Hub -- which matters more than usual here, since the FLUX repos are
    gated and a silent re-fetch would fail in production rather than in the build.
    """
    import pathlib
    import shutil

    import torch
    from transformers import CLIPTextModel, CLIPTokenizer, T5EncoderModel, T5TokenizerFast

    dest = pathlib.Path("/engines") / ENCODERS_DIR
    if (dest / "text_encoder_2").is_dir():
        print(f"[stage] {dest} already present -- nothing to do", flush=True)
        return
    tmp = pathlib.Path("/tmp/encoders")
    if tmp.exists():
        shutil.rmtree(tmp)

    for name, cls, sub in (("tokenizer", CLIPTokenizer, "tokenizer"),
                           ("tokenizer_2", T5TokenizerFast, "tokenizer_2"),
                           ("text_encoder", CLIPTextModel, "text_encoder"),
                           ("text_encoder_2", T5EncoderModel, "text_encoder_2")):
        kw = {"torch_dtype": torch.bfloat16} if "text_encoder" in name else {}
        obj = cls.from_pretrained(repo, subfolder=sub, **kw)
        obj.save_pretrained(tmp / name)
        print(f"[stage] {name} saved", flush=True)
        del obj

    dest.parent.mkdir(parents=True, exist_ok=True)
    shutil.copytree(tmp, dest, dirs_exist_ok=True)
    engines.commit()
    total = sum(f.stat().st_size for f in dest.rglob("*") if f.is_file())
    print(f"[stage] staged encoders into {dest} ({total / 1e9:.1f} GB)", flush=True)



CALIB_PROMPTS = [
    "a lighthouse at dusk, dramatic sky",
    "portrait of an elderly fisherman, weathered face, natural light",
    "a bustling tokyo street at night, neon signs, rain reflections",
    "a red fox in a snowy forest, wildlife photography",
    "an oil painting of a sunflower field, impressionist style",
    "a futuristic humanoid robot in a laboratory, highly detailed",
    "a plate of colourful macarons on white marble",
    "a mountain peak at sunrise, alpine glow, dramatic clouds",
]


def _capture_flux_calibration(repo, height, width, out_dir, steps=4):
    """Record real transformer inputs from actual denoising runs.

    Random tensors give meaningless FP8 scales -- that is what made SDXL's first
    INT8 attempt a fallback rather than a result. The pipeline is run with CPU
    offload so a 12B transformer and a 4.7B T5 can take turns on the card.
    """
    import torch
    from diffusers import FluxPipeline

    out_dir.mkdir(parents=True, exist_ok=True)
    pipe = FluxPipeline.from_pretrained(repo, torch_dtype=torch.bfloat16)
    pipe.enable_model_cpu_offload()
    pipe.set_progress_bar_config(disable=True)

    saved = {"n": 0}

    def hook(_module, args, kwargs):
        keys = ("hidden_states", "encoder_hidden_states", "pooled_projections",
                "timestep", "img_ids", "txt_ids")
        batch = {}
        for k in keys:
            v = kwargs.get(k)
            if v is None:
                return
            batch[k] = v.detach().to("cpu")
        # nosemgrep: trailofbits.python.pickles-in-pytorch.pickles-in-pytorch -- plain tensors, read back with weights_only=True
        torch.save(batch, out_dir / f"batch_{saved['n']:05d}.pt")
        saved["n"] += 1

    handle = pipe.transformer.register_forward_pre_hook(hook, with_kwargs=True)
    try:
        for i, prompt in enumerate(CALIB_PROMPTS):
            gen = torch.Generator(device="cpu").manual_seed(1000 + i)
            with torch.inference_mode():
                pipe(prompt=prompt, num_inference_steps=steps, guidance_scale=0.0,
                     height=height, width=width, generator=gen, output_type="latent",
                     max_sequence_length=256)
            print(f"[calib] {i + 1}/{len(CALIB_PROMPTS)} -> {saved['n']} batches", flush=True)
    finally:
        handle.remove()

    del pipe
    torch.cuda.empty_cache()
    return saved["n"]


@app.function(image=flux_build_image, gpu="H200", secrets=[HF_SECRET],
              volumes={"/cache/hf": hf_cache, "/onnx": onnx_cache},
              timeout=10800)
def export_flux_onnx(precision: str = "bf16", height: int = 512, width: int = 512,
                     repo: str = SCHNELL, force_export: bool = False) -> str:
    """Quantise (for FP8) and export the ONNX. Returns the export directory.

    Split from the engine build and run on a larger card on purpose. ONNX is
    device-agnostic; a TensorRT plan is not, and an H100 (SM90) plan will not
    deserialise on an L40S (SM89), so a bigger GPU is only usable for this half.

    The split is what makes FP8 possible at all here: bf16 export fits on an L40S at
    24.4 GB of weights, but tracing through fake-quant ops adds roughly 19 GB more
    and OOMs at 44 GB. It also means a rebuild -- another precision, another builder
    setting -- costs minutes rather than repeating this.

    Runs on an H200 because of 1024x1024. The ONNX tracer keeps every intermediate
    alive for the whole forward pass, so export memory scales with sequence length:
    4352 tokens at 1024x1024 against 1280 at 512x512. FP8 at 1024 exhausted an
    80 GB H100 inside `apply_rotary_emb`, which upcasts q/k to fp32 in all 57
    blocks. 512x512 fits on an H100 and 1024x1024 does not, and since this step is
    cached on the onnx volume and rarely rerun, one card that covers both beats a
    size-dependent GPU choice.

    The sequence length is fixed at build time for this graph, so resolution is a
    build parameter rather than a request parameter, and each size needs its own
    export and its own engine.

    The export is cached on the onnx volume and skipped if present, so a rebuild at
    a different precision or builder setting costs minutes rather than the export.
    """
    import json
    import pathlib
    import sys

    import torch

    sys.path.insert(0, "/root/pipelines")
    from diffusers import AutoencoderKL, FluxTransformer2DModel
    from flux_engines import export_transformer, export_vae_decoder, seq_len_for
    from huggingface_hub import hf_hub_download

    def vram(tag):
        free, total = torch.cuda.mem_get_info()
        print(f"[flux] {tag}: {(total - free) / 1e9:.1f} GB used of {total / 1e9:.1f}",
              flush=True)

    cfgs = {k: json.load(open(hf_hub_download(repo_id=repo, filename=f)))
            for k, f in (("scheduler", "scheduler/scheduler_config.json"),
                         ("vae", "vae/config.json"),
                         ("transformer", "transformer/config.json"))}
    joint_dim = cfgs["transformer"]["joint_attention_dim"]      # T5 width, 4096
    pooled_dim = cfgs["transformer"]["pooled_projection_dim"]   # CLIP pooled, 768
    txt_len = 256          # schnell's documented sequence length (the tokenizer allows 512)
    seq = seq_len_for(height, width)
    latent_hw = height // 8
    print(f"[flux] {repo} at {height}x{width} -> {seq} tokens, txt {txt_len}, "
          f"joint {joint_dim}, pooled {pooled_dim}", flush=True)

    # Keyed by precision as well as size: an FP8 export carries Q/DQ nodes and is a
    # different graph from the bf16 one, so they must not share a cache entry.
    onnx_dir = pathlib.Path("/onnx") / f"{repo.split('/')[-1]}-{height}x{width}-{precision}"
    onnx_dir.mkdir(parents=True, exist_ok=True)
    # The VAE export takes seconds, so it is always redone; only the transformer
    # -- minutes, and ~24 GB of ONNX -- is worth caching.
    vae = AutoencoderKL.from_pretrained(repo, subfolder="vae",
                                        torch_dtype=torch.bfloat16).to("cuda").eval()
    vram("vae loaded")
    export_vae_decoder(vae, onnx_dir, latent_hw=latent_hw)
    print("[flux] vae_decoder.onnx written", flush=True)
    del vae
    torch.cuda.empty_cache()

    if (onnx_dir / "transformer.onnx").exists() and not force_export:
        print(f"[flux] reusing cached transformer ONNX in {onnx_dir}", flush=True)
    else:
        # Component-wise, never via FluxPipeline: T5 is ~9.5 GB and CLIP another
        # 250 MB, and neither is needed to export the transformer. Keeping them off
        # the device is the single biggest memory win in a 12B export.
        if precision == "fp8":
            # Calibrate first, while the transformer is still a torch module.
            calib_dir = pathlib.Path("/tmp/flux_calib")
            n_batches = _capture_flux_calibration(repo, height, width, calib_dir)
            print(f"[flux] captured {n_batches} calibration batches", flush=True)

        tf = FluxTransformer2DModel.from_pretrained(
            repo, subfolder="transformer", torch_dtype=torch.bfloat16).to("cuda").eval()
        vram("transformer loaded")

        if precision == "fp8":
            import modelopt.torch.quantization as mtq

            from flux_engines import (
                convert_fp8_zero_points,
                disable_fp8_on_fragile_layers,
                prepare_fp8_export,
            )

            batches = sorted(calib_dir.glob("batch_*.pt"))
            print(f"[flux] FP8 PTQ over {len(batches)} batches ...", flush=True)

            def forward_loop(model):
                for i, f in enumerate(batches):
                    # nosemgrep: trailofbits.python.pickles-in-pytorch.pickles-in-pytorch -- our own calibration batches; weights_only=True loads tensors only, never pickled code
                    b = torch.load(f, map_location="cuda", weights_only=True)
                    with torch.no_grad():
                        model(hidden_states=b["hidden_states"],
                              timestep=b["timestep"],
                              encoder_hidden_states=b["encoder_hidden_states"],
                              pooled_projections=b["pooled_projections"],
                              img_ids=b["img_ids"], txt_ids=b["txt_ids"],
                              return_dict=False)
                    if (i + 1) % 8 == 0:
                        print(f"[flux]   calib {i + 1}/{len(batches)}", flush=True)

            mtq.quantize(tf, mtq.FP8_DEFAULT_CFG, forward_loop)
            n_keep = disable_fp8_on_fragile_layers(tf)   # raises if it matches nothing
            n_prep = prepare_fp8_export(tf)
            print(f"[flux] quantised; {n_keep} modules held in high precision, "
                  f"{n_prep} quantizers prepared for export", flush=True)
            vram("after quantise")

        export_transformer(tf, onnx_dir, seq_len=seq, txt_len=txt_len,
                           joint_dim=joint_dim, pooled_dim=pooled_dim)

        if precision == "fp8":
            n_zp = convert_fp8_zero_points(onnx_dir / "transformer.onnx")
            print(f"[flux] rewrote {n_zp} zero-points to E4M3", flush=True)
            if not n_zp:
                raise RuntimeError(
                    "no Q/DQ zero-points converted -- TensorRT would build INT8, not "
                    "FP8, and nothing downstream would say so"
                )
        size = sum(f.stat().st_size for f in onnx_dir.glob("transformer.onnx*"))
        print(f"[flux] transformer.onnx written ({size / 1e9:.1f} GB)", flush=True)
        del tf
        torch.cuda.empty_cache()
        onnx_cache.commit()
    vram("after export")
    onnx_cache.commit()
    return str(onnx_dir)


@app.function(image=flux_build_image, gpu="L40S", secrets=[HF_SECRET],
              volumes={"/engines": engines, "/cache/hf": hf_cache, "/onnx": onnx_cache},
              timeout=10800)
def build_flux_engine(engine: str = "bf16-schnell", precision: str = "bf16",
                      height: int = 512, width: int = 512, repo: str = SCHNELL,
                      opt_level: int = -1) -> None:
    """Build the TensorRT plans from a previously exported ONNX, on the serving GPU.

    Must run on the same GPU architecture that serves, since plans are SM-specific.
    """
    import json
    import pathlib
    import shutil
    import sys

    sys.path.insert(0, "/root/pipelines")
    from build_engines import _build_engine
    from flux_engines import (
        scheduler_params_from_config,
        seq_len_for,
        transformer_profiles,
        vae_profiles,
        write_metadata,
    )
    from huggingface_hub import hf_hub_download

    cfgs = {k: json.load(open(hf_hub_download(repo_id=repo, filename=f)))
            for k, f in (("scheduler", "scheduler/scheduler_config.json"),
                         ("vae", "vae/config.json"),
                         ("transformer", "transformer/config.json"))}
    joint_dim = cfgs["transformer"]["joint_attention_dim"]
    pooled_dim = cfgs["transformer"]["pooled_projection_dim"]
    txt_len = 256
    seq = seq_len_for(height, width)
    latent_hw = height // 8

    onnx_dir = pathlib.Path("/onnx") / f"{repo.split('/')[-1]}-{height}x{width}-{precision}"
    if not (onnx_dir / "transformer.onnx").exists():
        raise FileNotFoundError(
            f"no export at {onnx_dir}; run export_flux_onnx for this precision first"
        )

    bundle = pathlib.Path("/tmp/out") / engine
    bundle.mkdir(parents=True, exist_ok=True)

    _build_engine(onnx_dir / "vae_decoder.onnx", bundle / "vae_decoder.plan", "bf16",
                  profiles=vae_profiles(latent_hw))
    print("[flux] vae_decoder.plan built", flush=True)
    _build_engine(onnx_dir / "transformer.onnx", bundle / "transformer.plan", precision,
                  profiles=transformer_profiles(txt_len, joint_dim, pooled_dim, seq_len=seq),
                  opt_level=None if opt_level < 0 else opt_level)
    print("[flux] transformer.plan built", flush=True)

    write_metadata(bundle, engine=engine, precision=precision, base_model=repo,
                   height=height, width=width, vae_cfg=cfgs["vae"],
                   scheduler_cfg=scheduler_params_from_config(cfgs["scheduler"]),
                   max_sequence_length=txt_len)
    meta = json.loads((bundle / "metadata.json").read_text())
    meta["encoders_dir"] = ENCODERS_DIR
    meta["seq_len"] = seq
    (bundle / "metadata.json").write_text(json.dumps(meta, indent=2))

    dest = pathlib.Path("/engines") / engine
    if dest.exists():
        shutil.rmtree(dest)
    shutil.copytree(bundle, dest)
    engines.commit()
    plans = {p.name: round(p.stat().st_size / 1e9, 2) for p in dest.glob("*.plan")}
    print(f"[flux] wrote {engine} into the serving volume: {plans}", flush=True)


@app.function(image=flux_build_image, gpu="L40S", timeout=1800)
def smoke_flux_fp8() -> None:
    """Prove the FP8 toolchain on a tiny FLUX before spending an hour on 12B.

    The bf16 smoke earned its cost twice over (it found the RMSNorm export failure
    and the collapsing shape profile), and FP8 adds three more things that can only
    fail on a GPU: ModelOpt's quantiser, the Q/DQ ONNX export, and a strongly-typed
    TensorRT build -- which, unlike INT8, has no weakly-typed fallback.

    Reports what ModelOpt actually offers for FLUX rather than assuming: the layer
    filter matters more here than anywhere, because a filter that matches nothing
    quantises the embeddings and produces a valid engine that renders noise.
    """
    import pathlib
    import sys

    import tensorrt as trt
    import torch

    sys.path.insert(0, "/root/pipelines")
    import modelopt
    import modelopt.torch.quantization as mtq
    from diffusers import FluxTransformer2DModel
    from flux_engines import (
        PACKED_FEATURES,
        TRANSFORMER_INPUTS,
        TRANSFORMER_OUTPUT,
        convert_fp8_zero_points,
        export_transformer,
        prepare_fp8_export,
        transformer_dummies,
        transformer_profiles,
    )

    print(f"[fp8] modelopt {modelopt.__version__} | TRT {trt.__version__}", flush=True)

    # Does ModelOpt ship a diffusion-aware filter we should be using instead of a
    # hand-written name list?
    try:
        from modelopt.torch.quantization.utils import filter_func  # noqa: F401
        print("[fp8] modelopt exposes quantization.utils.filter_func", flush=True)
    except Exception as exc:
        print(f"[fp8] no filter_func in this modelopt ({type(exc).__name__})", flush=True)

    JOINT, POOLED, TXT, SEQ = 64, 32, 16, 64
    model = FluxTransformer2DModel(
        patch_size=1, in_channels=PACKED_FEATURES, num_layers=1, num_single_layers=1,
        attention_head_dim=32, num_attention_heads=2, joint_attention_dim=JOINT,
        pooled_projection_dim=POOLED, guidance_embeds=False, axes_dims_rope=(8, 12, 12),
    ).eval().to("cuda", torch.bfloat16)

    def batch():
        return dict(zip(TRANSFORMER_INPUTS,
                        transformer_dummies(SEQ, TXT, JOINT, POOLED,
                                            device="cuda", dtype=torch.bfloat16)))

    def fwd(m):
        b = batch()
        with torch.no_grad():
            m(hidden_states=b["hidden_states"], timestep=b["timestep"],
              encoder_hidden_states=b["encoder_hidden_states"],
              pooled_projections=b["pooled_projections"],
              img_ids=b["img_ids"], txt_ids=b["txt_ids"], return_dict=False)

    b0 = batch()
    with torch.no_grad():
        ref = model(hidden_states=b0["hidden_states"], timestep=b0["timestep"],
                    encoder_hidden_states=b0["encoder_hidden_states"],
                    pooled_projections=b0["pooled_projections"],
                    img_ids=b0["img_ids"], txt_ids=b0["txt_ids"], return_dict=False)[0]
    print(f"[fp8] bf16 reference: finite={bool(torch.isfinite(ref).all())} "
          f"absmax={ref.float().abs().max():.3f}", flush=True)

    mtq.quantize(model, mtq.FP8_DEFAULT_CFG, fwd)
    n_q = sum(1 for _, m in model.named_modules() if hasattr(m, "input_quantizer"))
    print(f"[fp8] mtq.quantize done -- {n_q} modules carry quantizers", flush=True)

    with torch.no_grad():
        fake = model(hidden_states=b0["hidden_states"], timestep=b0["timestep"],
                     encoder_hidden_states=b0["encoder_hidden_states"],
                     pooled_projections=b0["pooled_projections"],
                     img_ids=b0["img_ids"], txt_ids=b0["txt_ids"], return_dict=False)[0]
    err = (fake.float() - ref.float()).abs().max().item()
    print(f"[fp8] fake-quant: finite={bool(torch.isfinite(fake).all())} "
          f"max|fp8-bf16|={err:.4f}", flush=True)
    assert torch.isfinite(fake).all(), "fake-quant output is not finite"

    n_prep = prepare_fp8_export(model)
    print(f"[fp8] prepared {n_prep} quantizers for export", flush=True)
    assert n_prep, "prepare_fp8_export matched nothing -- the export would be plain bf16"

    out_dir = pathlib.Path("/tmp/fp8_smoke")
    out_dir.mkdir(parents=True, exist_ok=True)
    onnx_path = export_transformer(model, out_dir, seq_len=SEQ, txt_len=TXT,
                                   joint_dim=JOINT, pooled_dim=POOLED)
    print(f"[fp8] exported Q/DQ ONNX ({onnx_path.stat().st_size / 1e6:.1f} MB)", flush=True)

    import onnx
    ops = {}
    for node in onnx.load(str(onnx_path)).graph.node:
        ops[node.op_type] = ops.get(node.op_type, 0) + 1
    print(f"[fp8] QuantizeLinear={ops.get('QuantizeLinear', 0)} "
          f"DequantizeLinear={ops.get('DequantizeLinear', 0)}", flush=True)
    assert ops.get("QuantizeLinear"), "no Q/DQ nodes in the export -- nothing was quantised"

    n_zp = convert_fp8_zero_points(onnx_path)
    print(f"[fp8] rewrote {n_zp} zero-points to E4M3", flush=True)
    assert n_zp, "no zero-points converted -- TensorRT would build INT8, not FP8"

    from build_engines import _build_engine

    plan = out_dir / "transformer.plan"
    _build_engine(onnx_path, plan, "fp8",
                  profiles=transformer_profiles(TXT, JOINT, POOLED, seq_len=SEQ))
    print(f"[fp8] built strongly-typed engine ({plan.stat().st_size / 1e6:.1f} MB)", flush=True)

    logger = trt.Logger(trt.Logger.ERROR)
    eng = trt.Runtime(logger).deserialize_cuda_engine(plan.read_bytes())
    ctx = eng.create_execution_context()
    DT = {trt.DataType.HALF: torch.float16, trt.DataType.FLOAT: torch.float32,
          trt.DataType.BF16: torch.bfloat16}
    feeds = dict(b0)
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

    finite = bool(torch.isfinite(out).all())
    eerr = (out.float() - ref.float()).abs().max().item()
    print(f"[fp8] engine out {tuple(out.shape)} finite={finite} "
          f"max|TRT_fp8 - bf16_torch|={eerr:.4f}", flush=True)
    assert finite, "FP8 engine produced non-finite output"

    # The property that actually matters, not a proxy for it. The first version of
    # this smoke asserted only that the engine ran, and passed happily on an engine
    # TensorRT had built as INT8 -- which is exactly what shipped to the 12B run.
    import json as _json
    from collections import Counter as _Counter

    insp = eng.create_engine_inspector()
    seen = _Counter()
    for i in range(eng.num_layers):
        try:
            rec = _json.loads(insp.get_layer_information(i, trt.LayerInformationFormat.JSON))
        except Exception:
            continue
        for io in ("Inputs", "Outputs"):
            for t in rec.get(io) or []:
                if isinstance(t, dict) and "Format/Datatype" in t:
                    seen[t["Format/Datatype"]] += 1
    fp8_tensors = sum(v for k, v in seen.items() if "FP8" in k.upper() or "E4M3" in k.upper())
    print(f"[fp8] engine tensor dtypes: {dict(seen.most_common(6))}", flush=True)
    assert fp8_tensors, (
        f"the engine contains no FP8 tensors ({dict(seen)}). TensorRT built this in "
        f"another precision, so any speedup measured against it would be mislabelled."
    )
    print(f"[fp8] {fp8_tensors} FP8 tensors in the engine", flush=True)

    print(f"\n[fp8] VERDICT: FP8 toolchain OK -- ModelOpt PTQ, Q/DQ export, "
          f"strongly-typed build and {TRANSFORMER_OUTPUT} all work", flush=True)


@app.local_entrypoint()
def build(engine: str = "bf16-schnell", precision: str = "bf16",
          height: int = 512, width: int = 512, force_export: bool = False):
    """Export on a big card, build the plan on the serving card.

        modal run serverless/modal_flux_build.py::build \
            --engine fp8-schnell --precision fp8
    """
    where = export_flux_onnx.remote(precision=precision, height=height, width=width,
                                    force_export=force_export)
    print(f"[build] ONNX ready at {where}", flush=True)
    build_flux_engine.remote(engine=engine, precision=precision,
                             height=height, width=width)
    print(f"[build] {engine} built", flush=True)


@app.function(image=flux_build_image, gpu="L40S",
              volumes={"/engines": engines}, timeout=1200)
def inspect_engine(engine: str = "fp8-schnell", plan: str = "transformer") -> None:
    """Report what precision the engine's layers actually ended up in.

    An "FP8 engine" that is only fractionally FP8 looks identical from outside to
    one that is not: it builds, it runs, it renders. The only difference is that the
    latency number you publish means something. TensorRT's EngineInspector is the
    ground truth, so this counts layers by precision rather than inferring it from
    the plan's size.
    """
    import json
    import pathlib
    from collections import Counter

    import tensorrt as trt

    path = pathlib.Path("/engines") / engine / f"{plan}.plan"
    logger = trt.Logger(trt.Logger.ERROR)
    eng = trt.Runtime(logger).deserialize_cuda_engine(path.read_bytes())
    insp = eng.create_engine_inspector()

    n_layers = getattr(eng, "num_layers", 0)
    print(f"[insp] engine reports num_layers={n_layers}", flush=True)

    info = insp.get_engine_information(trt.LayerInformationFormat.JSON)
    print(f"[insp] engine_information: {len(info)} chars, head: {info[:300]!r}", flush=True)

    # Per-layer, not the engine summary: the summary is names only, and precision
    # lives in the per-layer records (and only when the plan was built with
    # DETAILED profiling verbosity).
    layers = []
    for i in range(n_layers):
        raw = insp.get_layer_information(i, trt.LayerInformationFormat.JSON)
        try:
            rec = json.loads(raw)
        except json.JSONDecodeError:
            continue
        if isinstance(rec, dict):
            layers.append(rec)
    print(f"[insp] parsed {len(layers)} per-layer records", flush=True)
    if layers:
        print(f"[insp] sample keys: {sorted(layers[0])[:14]}", flush=True)

    # Precision is not a top-level field: it lives on each layer's input and output
    # tensor descriptors, so aggregate the datatypes actually flowing through.
    sample = next((lay for lay in layers if lay.get("Outputs")), None)
    if sample:
        print(f"[insp] sample output descriptor: "
              f"{json.dumps(sample['Outputs'][0])[:300]}", flush=True)

    kinds = Counter()
    dtypes = Counter()
    for lay in layers:
        kinds[str(lay.get("LayerType", "?"))] += 1
        for io in ("Inputs", "Outputs"):
            for t in lay.get(io) or []:
                if not isinstance(t, dict):
                    continue
                for key in ("Format/Datatype", "Datatype", "Format", "dtype"):
                    if key in t:
                        dtypes[f"{io[:-1].lower()}:{t[key]}"] += 1
                        break

    total = len(layers)
    print(f"[insp] {engine}/{plan}.plan -- {total} layers, "
          f"{path.stat().st_size / 1e9:.2f} GB", flush=True)
    print("[insp] layer types:", flush=True)
    for k, n in kinds.most_common(8):
        print(f"[insp]   {k:24s} {n:5d}  ({100 * n / max(total, 1):.1f}%)", flush=True)
    print("[insp] tensor datatypes seen:", flush=True)
    for k, n in dtypes.most_common(14):
        print(f"[insp]   {k:34s} {n:6d}", flush=True)

    fp8 = sum(n for k, n in dtypes.items() if "FP8" in k.upper() or "E4M3" in k.upper())
    allt = sum(dtypes.values()) or 1
    print(f"[insp] FP8/E4M3 tensors: {fp8} of {allt} ({100 * fp8 / allt:.1f}%)", flush=True)


@app.function(image=flux_build_image, volumes={"/onnx": onnx_cache}, timeout=1800)
def inspect_onnx(repo: str = SCHNELL, height: int = 512, width: int = 512,
                 precision: str = "fp8") -> None:
    """What is actually in a cached export: Q/DQ counts and zero-point dtypes.

    The engine inspector reports what TensorRT built; this reports what it was
    given. An INT8-typed zero-point here is the difference between an FP8 engine
    and an INT8 one wearing the label.
    """
    import pathlib
    from collections import Counter

    import onnx

    d = pathlib.Path("/onnx") / f"{repo.split('/')[-1]}-{height}x{width}-{precision}"
    print(f"[onnx] {d} exists={d.is_dir()}", flush=True)
    if not d.is_dir():
        print(f"[onnx] siblings: {[p.name for p in pathlib.Path('/onnx').iterdir()]}",
              flush=True)
        return
    for f in sorted(d.iterdir()):
        print(f"[onnx]   {f.name}  {f.stat().st_size / 1e9:.2f} GB", flush=True)

    path = d / "transformer.onnx"
    model = onnx.load(str(path), load_external_data=False)
    ops = Counter(n.op_type for n in model.graph.node)
    print(f"[onnx] QuantizeLinear={ops.get('QuantizeLinear', 0)} "
          f"DequantizeLinear={ops.get('DequantizeLinear', 0)} "
          f"total_nodes={sum(ops.values())}", flush=True)

    # Zero-point dtype is what decides INT8 vs FP8 for the builder.
    DT = {v: k for k, v in onnx.TensorProto.DataType.items()}
    zp_names = {n.input[2] for n in model.graph.node
                if n.op_type == "QuantizeLinear" and len(n.input) > 2}
    from_const, from_init = Counter(), Counter()
    for node in model.graph.node:
        if node.output and node.output[0] in zp_names and node.op_type == "Constant":
            from_const[DT.get(node.attribute[0].t.data_type, "?")] += 1
    for init in model.graph.initializer:
        if init.name in zp_names:
            from_init[DT.get(init.data_type, "?")] += 1
    print(f"[onnx] zero-points via Constant nodes: {dict(from_const)}", flush=True)
    print(f"[onnx] zero-points via initializers:   {dict(from_init)}", flush=True)
    print(f"[onnx] total zero-point tensors referenced: {len(zp_names)}", flush=True)

    # Where do they actually come from? convert_fp8_zero_points only rewrites
    # Constant nodes, so anything else is silently left as INT8 -- which is the
    # difference between an FP8 engine and an INT8 one.
    producers = Counter()
    for node in model.graph.node:
        for o in node.output:
            if o in zp_names:
                producers[node.op_type] += 1
    init_names = {i.name for i in model.graph.initializer}
    print(f"[onnx] zero-point producers: {dict(producers)}", flush=True)
    print(f"[onnx] zp names that are initializers: "
          f"{len(zp_names & init_names)} of {len(zp_names)}", flush=True)
    example = sorted(zp_names)[:3]
    print(f"[onnx] example zp names: {example}", flush=True)
    # and what dtype does the scale use, for contrast
    scale_names = {n.input[1] for n in model.graph.node
                   if n.op_type == "QuantizeLinear" and len(n.input) > 1}
    sc = Counter()
    for init in model.graph.initializer:
        if init.name in scale_names:
            sc[DT.get(init.data_type, "?")] += 1
    print(f"[onnx] scale dtypes (initializers): {dict(sc)}", flush=True)


@app.function(image=flux_build_image, gpu="L40S", timeout=1200)
def probe_qdq() -> None:
    """Dump the exact Q/DQ subgraph shape around a zero-point on a tiny FLUX.

    Rewriting the Cast's `to` to FP8 makes TensorRT reject the node, so the fix has
    to match how the exporter actually wires zero-points rather than assume.
    """
    import pathlib
    import sys

    import torch

    sys.path.insert(0, "/root/pipelines")
    import modelopt.torch.quantization as mtq
    import onnx
    from diffusers import FluxTransformer2DModel
    from flux_engines import (
        PACKED_FEATURES,
        TRANSFORMER_INPUTS,
        export_transformer,
        prepare_fp8_export,
        transformer_dummies,
    )

    JOINT, POOLED, TXT, SEQ = 64, 32, 16, 64
    m = FluxTransformer2DModel(
        patch_size=1, in_channels=PACKED_FEATURES, num_layers=1, num_single_layers=1,
        attention_head_dim=32, num_attention_heads=2, joint_attention_dim=JOINT,
        pooled_projection_dim=POOLED, guidance_embeds=False, axes_dims_rope=(8, 12, 12),
    ).eval().to("cuda", torch.bfloat16)

    def fwd(mm):
        b = dict(zip(TRANSFORMER_INPUTS,
                     transformer_dummies(SEQ, TXT, JOINT, POOLED, device="cuda",
                                         dtype=torch.bfloat16)))
        with torch.no_grad():
            mm(hidden_states=b["hidden_states"], timestep=b["timestep"],
               encoder_hidden_states=b["encoder_hidden_states"],
               pooled_projections=b["pooled_projections"],
               img_ids=b["img_ids"], txt_ids=b["txt_ids"], return_dict=False)

    mtq.quantize(m, mtq.FP8_DEFAULT_CFG, fwd)
    prepare_fp8_export(m)
    d = pathlib.Path("/tmp/probe")
    d.mkdir(parents=True, exist_ok=True)
    path = export_transformer(m, d, seq_len=SEQ, txt_len=TXT, joint_dim=JOINT,
                              pooled_dim=POOLED)

    model = onnx.load(str(path), load_external_data=True)
    DT = {v: k for k, v in onnx.TensorProto.DataType.items()}
    by_out = {o: n for n in model.graph.node for o in n.output}
    inits = {i.name: i for i in model.graph.initializer}

    shown = 0
    for node in model.graph.node:
        if node.op_type != "QuantizeLinear" or len(node.input) < 3 or shown >= 2:
            continue
        shown += 1
        print(f"\n[probe] QuantizeLinear {node.name}", flush=True)
        for label, name in (("x", node.input[0]), ("scale", node.input[1]),
                            ("zero_point", node.input[2])):
            src = "initializer" if name in inits else (
                f"{by_out[name].op_type} node" if name in by_out else "graph input")
            extra = ""
            if name in inits:
                extra = f" dtype={DT.get(inits[name].data_type)} dims={list(inits[name].dims)}"
            elif name in by_out and by_out[name].op_type in ("Cast", "Constant"):
                p = by_out[name]
                attrs = {a.name: (a.i if a.name == "to" else DT.get(a.t.data_type, "?"))
                         for a in p.attribute}
                extra = f" attrs={attrs} inputs={list(p.input)}"
                for pin in p.input:
                    if pin in inits:
                        extra += (f" <- init dtype={DT.get(inits[pin].data_type)} "
                                  f"dims={list(inits[pin].dims)}")
            print(f"[probe]   {label:11s} {name}  [{src}]{extra}", flush=True)


SCORE_PROMPTS = [
    "a lighthouse at dusk, dramatic sky",
    "portrait of an elderly fisherman, weathered face, natural light",
    "a bustling tokyo street at night, neon signs, rain reflections",
    "a red fox in a snowy forest, wildlife photography",
    "an oil painting of a sunflower field, impressionist style",
    "a futuristic humanoid robot in a laboratory, highly detailed",
    "a plate of colourful macarons on white marble",
    "a mountain peak at sunrise, alpine glow, dramatic clouds",
]


@app.function(image=flux_build_image, gpu="L40S", secrets=[HF_SECRET],
              volumes={"/engines": engines, "/cache/hf": hf_cache}, timeout=5400)
def score_flux(variants: str = "bf16-schnell,fp8-schnell", steps: int = 4,
               height: int = 512, width: int = 512, seed: int = 1234,
               prompts: int = 0) -> None:
    """Score each variant's quality against the first one as reference.

    Two numbers, because they answer different questions:

      CLIP score  -- does the image still match the prompt. Absolute, comparable to
                     the SDXL variants since it reuses build_flow's metric verbatim.
      pixel delta -- how far the quantised image drifted from the baseline's. A
                     variant can hold its CLIP score while producing a visibly
                     different picture, and for a precision comparison that drift is
                     the thing being traded away.

    Generation goes through the real FluxTensorRTBackend, so this measures the
    served path rather than a parallel implementation of it.
    """
    import base64
    import io
    import pathlib
    import statistics
    import sys

    import torch

    sys.path.insert(0, "/root/inference")
    sys.path.insert(0, "/root/pipelines")

    from flux_pipelines import FluxTensorRTBackend
    from PIL import Image
    from pipelines import Serving
    from schemas import GenerationParams, Variant
    from transformers import CLIPModel, CLIPProcessor

    ids = [v.strip() for v in variants.split(",") if v.strip()]
    todo = SCORE_PROMPTS[:prompts] if prompts else SCORE_PROMPTS
    backend = FluxTensorRTBackend(pathlib.Path("/engines"), max_resident=1)
    outdir = pathlib.Path("/engines/_scores") / f"{width}x{height}"
    outdir.mkdir(parents=True, exist_ok=True)

    clip = CLIPModel.from_pretrained("openai/clip-vit-base-patch32").to("cuda").eval()
    proc = CLIPProcessor.from_pretrained("openai/clip-vit-base-patch32")

    def clip_sim(img, prompt):
        inputs = proc(text=[prompt], images=img, return_tensors="pt",
                      padding=True, truncation=True).to("cuda")
        with torch.no_grad():
            out = clip(**inputs)
        ie = out.image_embeds / out.image_embeds.norm(dim=-1, keepdim=True)
        te = out.text_embeds / out.text_embeds.norm(dim=-1, keepdim=True)
        return float((ie * te).sum(dim=-1).item())

    results, reference = {}, None
    for vid in ids:
        prec = "FP8" if vid.startswith("fp8") else "BF16"
        variant = Variant(id=vid, label=vid, precision=prec, style="Base",
                          base="FLUX.1 [schnell]", sizeGB=0.0, vramGB=0.0,
                          stepsPerSec=0.0, quality=0, defaultSteps=steps,
                          blurb="scoring", licence="Apache-2.0")
        serving = Serving(engine=vid, precision=prec.lower(), architecture="flux")

        sims, images, denoise, vram = [], [], [], []
        for i, prompt in enumerate(todo):
            params = GenerationParams(prompt=prompt, variant_id=vid, steps=steps,
                                      seed=seed + i, width=width, height=height)
            out = backend.generate(variant, serving, params, lambda e: None)
            raw = base64.b64decode(out.image_url.split(",", 1)[1])
            img = Image.open(io.BytesIO(raw)).convert("RGB")
            images.append(img)
            sims.append(clip_sim(img, prompt))
            denoise.append(out.denoise_ms)
            vram.append(out.vram_peak_gb)
            # Written out, not just scored. A CLIP score cannot tell a good image
            # from a plausible-but-wrong one, and the INT8 bring-up burned days on
            # exactly that gap between a healthy-looking metric and the picture.
            img.save(outdir / f"{vid}-{i:02d}.png")
            print(f"[score] {vid} {i + 1}/{len(todo)} clip={sims[-1]:.4f}", flush=True)

        entry = {"clip": 100.0 * statistics.mean(sims), "vram_gb": max(vram),
                 "denoise_ms": statistics.median(denoise), "images": images}
        if reference is None:
            reference = entry
            entry["pixel_delta"] = 0.0
        else:
            import numpy as np
            deltas = [float(np.abs(np.asarray(a, dtype=np.float32)
                                   - np.asarray(b, dtype=np.float32)).mean())
                      for a, b in zip(entry["images"], reference["images"])]
            entry["pixel_delta"] = statistics.mean(deltas)
        results[vid] = entry
        backend._cache.clear()          # one ~20 GB bundle resident at a time
        backend._free()
        torch.cuda.empty_cache()

    ref_clip = results[ids[0]]["clip"]
    print(f"\n[score] {len(todo)} prompts at {width}x{height}, {steps} steps", flush=True)
    print(f"[score] {'variant':18s} {'CLIP':>7s} {'quality':>8s} {'pixel':>7s} "
          f"{'denoise':>9s} {'steps/s':>8s} {'VRAM':>7s}", flush=True)
    for vid in ids:
        r = results[vid]
        # The same 0-100 rescale build_flow applies to SDXL, so a FLUX quality
        # number means what an SDXL one means: CLIP score relative to the
        # baseline precision, which here is bf16 rather than fp16.
        quality = min(100, round(100.0 * r["clip"] / ref_clip)) if ref_clip else 0
        sps = steps / (r["denoise_ms"] / 1000.0) if r["denoise_ms"] else 0.0
        print(f"[score] {vid:18s} {r['clip']:7.2f} {quality:8d} {r['pixel_delta']:7.2f} "
              f"{r['denoise_ms']:8.0f}ms {sps:8.2f} {r['vram_gb']:6.2f}G", flush=True)
    print("[score] pixel delta is mean |Δ| per channel on 0-255; CLIP is the same "
          "metric build_flow uses for SDXL, so the numbers are comparable.", flush=True)
    engines.commit()
    print(f"[score] images written to {outdir}", flush=True)


@app.function(image=flux_build_image, gpu="H200",
              volumes={"/onnx": onnx_cache}, memory=200_000, cpu=16.0, timeout=14400)
def bench_schnell_on_hopper(height: int = 1024, width: int = 1024,
                            iters: int = 30) -> None:
    """Is FLUX.1's FP8 slower than bf16 because of Ada, or because of FLUX.1?

    The repo now holds two opposite FP8 results. On an L40S (Ada), schnell's FP8
    transformer was 1.40x slower than bf16 at 512x512 and 1.93x slower at
    1024x1024. On an H200 (Hopper), FLUX.2-dev's FP8 was 1.35x *faster*. Hardware
    and architecture changed together, so neither result explains the other, and
    the catalogs currently carry contradictory headlines with no account of why.

    This holds the architecture fixed and moves only the card: the same schnell
    ONNX exports that produced the L40S plans, rebuilt and timed on an H200.

    Deliberately narrow. No encoders, no VAE, no scheduler, no scoring -- just the
    transformer, executed in a loop. The question is about kernel selection for one
    engine, and everything else is noise that would have to be subtracted back out.

    Plans go to /tmp, never the engines volume: `bf16-schnell-1024` is serving, and
    a diagnostic must not overwrite a published engine.
    """
    import pathlib
    import sys
    import time

    import tensorrt as trt
    import torch

    sys.path.insert(0, "/root/pipelines")
    from build_engines import _build_engine
    from flux_engines import seq_len_for, transformer_profiles

    TXT, JOINT, POOLED = 256, 4096, 768
    seq = seq_len_for(height, width)
    out = pathlib.Path("/tmp/hopper-bench")
    out.mkdir(parents=True, exist_ok=True)

    print(f"[hopper] FLUX.1-schnell at {height}x{width} -> {seq} tokens", flush=True)
    free, total = torch.cuda.mem_get_info()
    print(f"[hopper] card: {torch.cuda.get_device_name(0)}, "
          f"{total / 1e9:.1f} GB", flush=True)

    results = {}
    for precision in ("bf16", "fp8"):
        onnx_dir = pathlib.Path("/onnx") / f"FLUX.1-schnell-{height}x{width}-{precision}"
        onnx_path = onnx_dir / "transformer.onnx"
        if not onnx_path.exists():
            print(f"[hopper] SKIP {precision}: no export at {onnx_dir}", flush=True)
            continue

        plan = out / f"transformer-{precision}.plan"
        if not plan.exists():
            t0 = time.perf_counter()
            _build_engine(onnx_path, plan, precision,
                          profiles=transformer_profiles(TXT, JOINT, POOLED, seq_len=seq))
            print(f"[hopper] built {precision} plan "
                  f"({plan.stat().st_size / 1e9:.1f} GB) in "
                  f"{time.perf_counter() - t0:.0f}s", flush=True)

        engine = trt.Runtime(trt.Logger(trt.Logger.ERROR)).deserialize_cuda_engine(
            plan.read_bytes())
        ctx = engine.create_execution_context()

        shapes = {
            "hidden_states": (1, seq, 64),
            "timestep": (1,),
            "encoder_hidden_states": (1, TXT, JOINT),
            "pooled_projections": (1, POOLED),
            "img_ids": (seq, 3),
            "txt_ids": (TXT, 3),
        }
        feeds = {}
        for i in range(engine.num_io_tensors):
            name = engine.get_tensor_name(i)
            if engine.get_tensor_mode(name) != trt.TensorIOMode.INPUT:
                continue
            dtype = _trt_torch_dtype(engine.get_tensor_dtype(name))
            t = torch.randn(shapes[name], device="cuda", dtype=dtype) \
                if dtype.is_floating_point else torch.zeros(shapes[name],
                                                            device="cuda", dtype=dtype)
            feeds[name] = t.contiguous()
            assert ctx.set_input_shape(name, shapes[name])
            ctx.set_tensor_address(name, feeds[name].data_ptr())

        outs = {}
        for i in range(engine.num_io_tensors):
            name = engine.get_tensor_name(i)
            if engine.get_tensor_mode(name) != trt.TensorIOMode.OUTPUT:
                continue
            shape = tuple(ctx.get_tensor_shape(name))
            outs[name] = torch.empty(
                shape, dtype=_trt_torch_dtype(engine.get_tensor_dtype(name)),
                device="cuda")
            ctx.set_tensor_address(name, outs[name].data_ptr())

        stream = torch.cuda.current_stream().cuda_stream
        for _ in range(5):                       # warm the tactics and the clocks
            ctx.execute_async_v3(stream)
        torch.cuda.synchronize()

        times = []
        for _ in range(iters):
            torch.cuda.synchronize()
            t0 = time.perf_counter()
            ctx.execute_async_v3(stream)
            torch.cuda.synchronize()
            times.append((time.perf_counter() - t0) * 1000.0)
        times.sort()

        finite = all(torch.isfinite(t.float()).all().item() for t in outs.values())
        results[precision] = {
            "median_ms": times[len(times) // 2],
            "p05_ms": times[max(0, int(0.05 * len(times)))],
            "plan_gb": plan.stat().st_size / 1e9,
            "finite": finite,
        }
        print(f"[hopper] {precision}: median {results[precision]['median_ms']:.2f} ms "
              f"/ call, plan {results[precision]['plan_gb']:.1f} GB, "
              f"finite={finite}", flush=True)

        del ctx, engine, feeds, outs
        import gc

        gc.collect()
        torch.cuda.empty_cache()

    if len(results) == 2:
        bf16, fp8 = results["bf16"]["median_ms"], results["fp8"]["median_ms"]
        ratio = fp8 / bf16
        print(f"\n[hopper] === FLUX.1-schnell transformer, {height}x{width} ===",
              flush=True)
        print(f"[hopper] bf16  {bf16:7.2f} ms   plan {results['bf16']['plan_gb']:.1f} GB",
              flush=True)
        print(f"[hopper] fp8   {fp8:7.2f} ms   plan {results['fp8']['plan_gb']:.1f} GB",
              flush=True)
        print(f"[hopper] FP8 is {ratio:.2f}x bf16 on this card "
              f"({'slower' if ratio > 1 else 'FASTER'})", flush=True)
        print("[hopper] the same comparison measured 1.93x SLOWER on an L40S at "
              "1024x1024. If this is below 1.0, 'FP8 loses' was a statement about "
              "Ada, not about FLUX.1.", flush=True)


def _trt_torch_dtype(trt_dtype):
    """Engine binding dtype -> torch dtype, raising on anything unmapped."""
    import tensorrt as trt
    import torch

    mapping = {trt.DataType.FLOAT: torch.float32, trt.DataType.HALF: torch.float16,
               trt.DataType.INT32: torch.int32, trt.DataType.INT8: torch.int8}
    for tn, pn in (("BF16", "bfloat16"), ("INT64", "int64"), ("BOOL", "bool"),
                   ("FP8", "float8_e4m3fn")):
        m, d = getattr(trt.DataType, tn, None), getattr(torch, pn, None)
        if m is not None and d is not None:
            mapping[m] = d
    try:
        return mapping[trt_dtype]
    except KeyError:
        raise NotImplementedError(f"unmapped TRT dtype {trt_dtype}") from None
