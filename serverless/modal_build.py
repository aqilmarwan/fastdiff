"""Offline engine build on Modal (L40S) - the GPU build box for quantized variants.

Captures real calibration activations, builds a quantized TensorRT engine with them,
and writes the bundle straight into the serving Volume (fastdiff-engines) - so no S3
write is needed; the serving app picks it up on the next deploy. Optionally also
publishes to S3 (needs a write-capable secret).

  # INT8 base: capture calibration -> build with real scales -> write to the Volume
  modal run serverless/modal_build.py::build_variant --engine int8-base --precision int8

  # later: FP8 (needs ModelOpt wired in) / LoRA variants
  #   modal run serverless/modal_build.py::build_variant --engine fp8-base --precision fp8

First run is slow (builds the ~15 GB image once, downloads SDXL ~7 GB into the HF
cache Volume, then capture + calibrated build). Re-runs are much faster.
"""

from __future__ import annotations

import modal

app = modal.App("fastdiff-build")

engines = modal.Volume.from_name("fastdiff-engines", create_if_missing=True)   # serving reads this
hf_cache = modal.Volume.from_name("fastdiff-hf-cache", create_if_missing=True)  # SDXL weights cache

# NGC TensorRT 10.3 (must match the serving TRT major) + the offline build stack.
build_image = (
    modal.Image.from_registry("nvcr.io/nvidia/tensorrt:24.08-py3")
    # Versions PINNED to the NGC tensorrt:24.08 base (CUDA 12.6, TensorRT 10.3).
    # Loose `>=` pins previously dragged in torch 2.13 + CUDA 13 libs on top of a
    # CUDA-12 base, which hung the build. Keep the whole stack in the torch-2.4 era.
    .pip_install(
        "torch==2.4.1",                  # cu124 -> matches the base's CUDA 12
        "diffusers==0.31.0",
        "transformers==4.44.2",
        "accelerate>=0.33,<0.35",
        "onnx>=1.16,<1.18",
        "onnxscript>=0.1",
        "onnx-graphsurgeon>=0.5,<0.6",   # FP8 zero-point conversion
        "onnxruntime>=1.17,<1.20",       # diag_quant: verify the exported ONNX vs TRT
        "onnxconverter-common>=1.14",    # uniform-fp16 pass on the quantised UNet ONNX
        "nvidia-modelopt[torch]>=0.19,<0.25",  # [torch] extra pulls pulp + quant deps
        "pulp",                          # modelopt searcher dep (belt-and-suspenders)
        "safetensors>=0.4",
        "boto3>=1.34",
        extra_index_url="https://download.pytorch.org/whl/cu124",
    )
    # expandable_segments trims the fragmentation that pushed the folding-heavy UNet
    # export just over the L40S's 44 GB (it left ~750 MB reserved-but-unallocated).
    .env({"HF_HOME": "/cache/hf", "PYTHONPATH": "/root/pipelines",
          "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True"})
    .add_local_dir("pipelines", "/root/pipelines", copy=True)
    # LoRA weights for the *-lora variants (build_bundle fuses them before export).
    .add_local_dir("inference/loras", "/root/pipelines/loras", copy=True)
)


@app.function(image=build_image, gpu="L40S", volumes={"/engines": engines}, timeout=900)
def diag_serving_forward(engine: str = "int8-base") -> None:
    """Reproduce the serving NaN on the build box (no serving image rebuild). Load the 4
    DEPLOYED engines and run the real serving forward -- TRT text-encode -> UNet denoise --
    probing finiteness at each stage. diag_engine proved the UNet is finite on calib inputs,
    so this shows whether serving's own conditioning (encoders) or the denoise loop is where
    NaN enters."""
    import pathlib

    import tensorrt as trt
    import torch
    from transformers import CLIPTokenizer

    root = pathlib.Path("/engines") / engine
    logger = trt.Logger(trt.Logger.ERROR)
    rt = trt.Runtime(logger)
    DT = {trt.DataType.HALF: torch.float16, trt.DataType.FLOAT: torch.float32,
          trt.DataType.INT32: torch.int32}

    def load(name):
        return rt.deserialize_cuda_engine((root / f"{name}.plan").read_bytes())

    def run(eng, ctx, feeds, cast=False):
        for i in range(eng.num_io_tensors):
            n = eng.get_tensor_name(i)
            if eng.get_tensor_mode(n) == trt.TensorIOMode.INPUT:
                t = feeds[n]
                if cast:  # the trt_runtime.py fix: cast to the binding's expected dtype
                    t = t.to(DT[eng.get_tensor_dtype(n)])
                t = t.contiguous()
                ctx.set_input_shape(n, tuple(t.shape))
                ctx.set_tensor_address(n, t.data_ptr())
        outs = {}
        for i in range(eng.num_io_tensors):
            n = eng.get_tensor_name(i)
            if eng.get_tensor_mode(n) == trt.TensorIOMode.OUTPUT:
                o = torch.empty(tuple(ctx.get_tensor_shape(n)),
                                dtype=DT[eng.get_tensor_dtype(n)], device="cuda")
                outs[n] = o
                ctx.set_tensor_address(n, o.data_ptr())
        ctx.execute_async_v3(torch.cuda.current_stream().cuda_stream)
        torch.cuda.synchronize()
        return outs

    te1, te2, unet = load("text_encoder"), load("text_encoder_2"), load("unet")
    c1, c2, cu = te1.create_execution_context(), te2.create_execution_context(), unet.create_execution_context()

    tok1 = CLIPTokenizer.from_pretrained(str(root / "tokenizer"))
    tok2 = CLIPTokenizer.from_pretrained(str(root / "tokenizer_2"))

    def fin(name, t):
        f = bool(torch.isfinite(t).all())
        print(f"[sf] {name}: finite={f} dtype={t.dtype} shape={tuple(t.shape)} "
              f"absmax={t.float().abs().max().item():.2f}", flush=True)
        return f

    # encode uncond + cond exactly like serving._encode
    seqs, pooleds = [], []
    for text in ("", "a lighthouse at dusk, dramatic sky"):
        hidden = []
        pooled_p = None
        for tok, eng, ctx, is_two in ((tok1, te1, c1, False), (tok2, te2, c2, True)):
            ids = tok(text, padding="max_length", max_length=77, truncation=True,
                      return_tensors="pt").input_ids.to("cuda").to(torch.int32)
            out = run(eng, ctx, {"input_ids": ids})
            hidden.append(out["hidden_states"])
            if is_two:
                pooled_p = out["pooled"]
        seqs.append(torch.cat(hidden, dim=-1))
        pooleds.append(pooled_p)
    prompt_embeds = torch.cat(seqs, dim=0)
    pooled = torch.cat(pooleds, dim=0)
    fin("prompt_embeds", prompt_embeds)
    fin("pooled", pooled)

    add_time_ids = torch.tensor([[1024, 1024, 0, 0, 1024, 1024]] * 2, device="cuda", dtype=torch.float16)

    # Run the REAL 30-step serving loop and find the first step whose latents go non-finite.
    # EulerScheduler inlined verbatim from inference/trt_runtime.py (that module isn't
    # mounted on the build box).
    class EulerScheduler:
        def __init__(self, n=1000, b0=0.00085, b1=0.012):
            betas = torch.linspace(b0**0.5, b1**0.5, n) ** 2
            ac = torch.cumprod(1.0 - betas, dim=0)
            self._ts = ((1 - ac) / ac) ** 0.5
            self.n = n
            self.sigmas = None

        def set_timesteps(self, steps, device="cuda"):
            idx = torch.linspace(0, self.n - 1, steps).flip(0)
            lo, hi, fr = idx.floor().long(), idx.ceil().long(), idx - idx.floor()
            sig = (1 - fr) * self._ts[lo] + fr * self._ts[hi]
            self.sigmas = torch.cat([sig, torch.zeros(1)]).to(device)
            return (idx * 1.0).to(device)

        @property
        def init_noise_sigma(self):
            return float(self.sigmas.max())

        def scale_model_input(self, s, i):
            return s / ((self.sigmas[i] ** 2 + 1) ** 0.5)

        def step(self, out, i, s):
            sig = self.sigmas[i]
            pred = s - sig * out
            deriv = (s - pred) / sig
            dt = self.sigmas[i + 1] - sig
            return s + deriv * dt

    gen = torch.Generator(device="cuda").manual_seed(1)
    latents = torch.randn((1, 4, 128, 128), generator=gen, device="cuda", dtype=torch.float16)
    sched = EulerScheduler()
    timesteps = sched.set_timesteps(30)
    latents = latents * sched.init_noise_sigma
    guidance = 6.5
    first_bad = None
    for i, t in enumerate(timesteps):
        model_in = sched.scale_model_input(torch.cat([latents, latents]), i)
        timestep = t.expand(2).to(torch.float16)
        noise = run(unet, cu, {"sample": model_in, "timestep": timestep,
                               "encoder_hidden_states": prompt_embeds, "text_embeds": pooled,
                               "time_ids": add_time_ids}, cast=True)["noise_pred"]
        nu, nc = noise.chunk(2)
        noise = nu + guidance * (nc - nu)
        latents = sched.step(noise, i, latents)
        finite = bool(torch.isfinite(latents).all())
        if i < 3 or not finite:
            print(f"[sf] step {i:2d} t={float(t):.1f} sigma={float(sched.sigmas[i]):.3f} "
                  f"model_in={model_in.dtype}/{model_in.float().abs().max():.1f} "
                  f"noise={noise.dtype}/{noise.float().abs().max():.1f} "
                  f"latents finite={finite}/{latents.float().abs().max():.1f}", flush=True)
        if not finite and first_bad is None:
            first_bad = i
            break
    print(f"\n[sf] VERDICT: {'first NaN at step ' + str(first_bad) if first_bad is not None else 'ALL 30 STEPS FINITE -- NaN is not in the denoise loop'}",
          flush=True)


@app.function(image=build_image, gpu="L40S", volumes={"/engines": engines}, timeout=600)
def diag_dtypes(engine: str = "int8-base") -> None:
    """Print every binding's dtype for all 4 deployed engines, and specifically check
    whether the text-encoder OUTPUT dtypes match the UNet INPUT dtypes. A mismatch
    (e.g. TE emits fp32, UNet expects fp16 encoder_hidden_states) makes serving bind the
    wrong-dtype bytes -> NaN. Then repro: feed the deployed UNet calib inputs but with
    encoder_hidden_states/text_embeds forced to fp32, and see if it NaNs."""
    import pathlib

    import tensorrt as trt
    import torch

    root = pathlib.Path("/engines") / engine
    logger = trt.Logger(trt.Logger.ERROR)
    rt = trt.Runtime(logger)

    dtypes = {}
    for plan in ("text_encoder", "text_encoder_2", "unet", "vae_decoder"):
        eng = rt.deserialize_cuda_engine((root / f"{plan}.plan").read_bytes())
        info = {}
        for i in range(eng.num_io_tensors):
            n = eng.get_tensor_name(i)
            mode = "in" if eng.get_tensor_mode(n) == trt.TensorIOMode.INPUT else "out"
            info[n] = f"{mode}:{eng.get_tensor_dtype(n)}"
        dtypes[plan] = (eng, info)
        print(f"[dt] {plan}: {info}", flush=True)

    # focused check: unet encoder_hidden_states / text_embeds input dtype
    unet_eng, unet_info = dtypes["unet"]
    print(f"\n[dt] UNet encoder_hidden_states dtype = {unet_info.get('encoder_hidden_states')}", flush=True)
    print(f"[dt] UNet text_embeds dtype = {unet_info.get('text_embeds')}", flush=True)
    print(f"[dt] TE1 output dtype(s) = {[v for v in dtypes['text_encoder'][1].values() if v.startswith('out')]}", flush=True)
    print(f"[dt] TE2 output dtype(s) = {[v for v in dtypes['text_encoder_2'][1].values() if v.startswith('out')]}", flush=True)


@app.function(image=build_image, gpu="L40S",
              volumes={"/engines": engines, "/cache/hf": hf_cache}, timeout=5400)
def diag_realbuild(base_model: str = "stabilityai/stable-diffusion-xl-base-1.0") -> None:
    """Reproduce the deployed NaN in one testable call: run the REAL build_bundle end-to-end
    (exactly what build_variant does), then load the produced unet.plan and check it across
    the captured schedule. diag_optlevel builds the engine inline and is finite; the deployed
    plan is NaN -- so the divergence is inside build_bundle/_build_engine. This isolates it:
    if this is NaN, bisect inside build_bundle; if finite, the publish/serving copy differs."""
    import pathlib
    import subprocess
    import sys

    import tensorrt as trt
    import torch

    sys.path.insert(0, "/root/pipelines")
    from build_engines import EngineSpec, build_bundle
    from diffusers import StableDiffusionXLPipeline  # noqa: F401 (import parity)

    calib = pathlib.Path("/tmp/calib")
    subprocess.run([sys.executable, "/root/pipelines/capture_calib.py", "--out", str(calib),
                    "--steps", "30", "--every", "3", "--limit-prompts", "30",
                    "--base-model", base_model], check=True)

    spec = EngineSpec(engine="int8-diag", precision="int8", lora=None)
    bundle = build_bundle(spec, base_model, pathlib.Path("/tmp/rb_out"),
                          pathlib.Path("/root/pipelines/loras"), calib_dir=calib, calib_size=64)
    plan = bundle / "unet.plan"
    print(f"[rb] built {plan} ({plan.stat().st_size // (1024*1024)} MB) via real build_bundle", flush=True)

    import time as _time
    logger = trt.Logger(trt.Logger.ERROR)
    eng = trt.Runtime(logger).deserialize_cuda_engine(plan.read_bytes())
    ctx = eng.create_execution_context()
    dt = {trt.DataType.HALF: torch.float16, trt.DataType.FLOAT: torch.float32}
    stream = torch.cuda.current_stream().cuda_stream

    def unet_call(feeds):  # binds inputs cast to expected dtype (matches the serving fix)
        for i in range(eng.num_io_tensors):
            name = eng.get_tensor_name(i)
            if eng.get_tensor_mode(name) == trt.TensorIOMode.INPUT:
                t = feeds[name].to(dt[eng.get_tensor_dtype(name)]).contiguous()
                ctx.set_input_shape(name, tuple(t.shape))
                ctx.set_tensor_address(name, t.data_ptr())
        out = None
        for i in range(eng.num_io_tensors):
            name = eng.get_tensor_name(i)
            if eng.get_tensor_mode(name) == trt.TensorIOMode.OUTPUT:
                out = torch.empty(tuple(ctx.get_tensor_shape(name)),
                                  dtype=dt[eng.get_tensor_dtype(name)], device="cuda")
                ctx.set_tensor_address(name, out.data_ptr())
        ctx.execute_async_v3(stream)
        torch.cuda.synchronize()
        return out

    # Full 30-step schedule with the real EulerScheduler (inlined) -- the true correctness
    # test now that the serving dtype bug is understood -- plus per-call timing for speed.
    class Sched:
        def __init__(s, n=1000, b0=0.00085, b1=0.012):
            betas = torch.linspace(b0**0.5, b1**0.5, n) ** 2
            ac = torch.cumprod(1.0 - betas, dim=0)
            s._ts = ((1 - ac) / ac) ** 0.5; s.n = n; s.sigmas = None
        def set(s, steps, dev="cuda"):
            idx = torch.linspace(0, s.n - 1, steps).flip(0)
            lo, hi, fr = idx.floor().long(), idx.ceil().long(), idx - idx.floor()
            sig = (1 - fr) * s._ts[lo] + fr * s._ts[hi]
            s.sigmas = torch.cat([sig, torch.zeros(1)]).to(dev); return (idx * 1.0).to(dev)
        def scale(s, x, i): return x / ((s.sigmas[i] ** 2 + 1) ** 0.5)
        def step(s, o, i, x):
            sig = s.sigmas[i]; pred = x - sig * o
            return x + ((x - pred) / sig) * (s.sigmas[i + 1] - sig)

    b0 = torch.load(sorted(calib.glob("batch_*.pt"))[0], map_location="cuda", weights_only=True)
    ehs, te, ti = b0["encoder_hidden_states"].half(), b0["text_embeds"].half(), b0["time_ids"].half()
    gen = torch.Generator(device="cuda").manual_seed(1)
    latents = torch.randn((1, 4, 128, 128), generator=gen, device="cuda", dtype=torch.float16)
    sch = Sched(); ts = sch.set(30); latents = latents * float(sch.sigmas.max())
    first_nan = None; t0 = _time.time()
    for i, t in enumerate(ts):
        mi = sch.scale(torch.cat([latents, latents]), i)
        noise = unet_call({"sample": mi, "timestep": t.expand(2).to(torch.float16),
                           "encoder_hidden_states": ehs, "text_embeds": te, "time_ids": ti})
        nu, nc = noise.chunk(2); noise = nu + 6.5 * (nc - nu)
        latents = sch.step(noise, i, latents)
        if not torch.isfinite(latents).all() and first_nan is None:
            first_nan = i; break
    torch.cuda.synchronize()
    ms = (_time.time() - t0) / 30 * 1000
    print(f"\n[rb] VERDICT: {'NaN at step ' + str(first_nan) if first_nan is not None else 'FINITE across all 30 steps'} "
          f"| per-unet-call ~{ms:.1f}ms (fp16 baseline ~82ms)", flush=True)


@app.function(image=build_image, gpu="L40S",
              volumes={"/engines": engines, "/cache/hf": hf_cache}, timeout=900)
def diag_engine(engine: str = "int8-base",
                base_model: str = "stabilityai/stable-diffusion-xl-base-1.0") -> None:
    """Run the built UNet .plan directly with TensorRT on a real captured input and check
    the output for NaN. Isolates the engine itself from the serving pipeline: if this is
    NaN the TRT build is at fault, if it's finite the serving is."""
    import pathlib
    import subprocess
    import sys

    import tensorrt as trt
    import torch

    sys.path.insert(0, "/root/pipelines")
    calib = pathlib.Path("/tmp/calib")
    subprocess.run([sys.executable, "/root/pipelines/capture_calib.py", "--out", str(calib),
                    "--steps", "8", "--every", "3", "--limit-prompts", "1",
                    "--base-model", base_model], check=True)
    b = torch.load(sorted(calib.glob("batch_*.pt"))[0], map_location="cuda", weights_only=True)

    logger = trt.Logger(trt.Logger.WARNING)
    eng = trt.Runtime(logger).deserialize_cuda_engine(
        pathlib.Path(f"/engines/{engine}/unet.plan").read_bytes())
    ctx = eng.create_execution_context()

    feeds = {
        "sample": b["sample"].half().contiguous(),
        "timestep": b["timestep"].half().contiguous(),
        "encoder_hidden_states": b["encoder_hidden_states"].half().contiguous(),
        "text_embeds": b["text_embeds"].half().contiguous(),
        "time_ids": b["time_ids"].half().contiguous(),
    }
    dt = {trt.DataType.HALF: torch.float16, trt.DataType.FLOAT: torch.float32}
    for name, t in feeds.items():
        ctx.set_input_shape(name, tuple(t.shape))
        ctx.set_tensor_address(name, t.data_ptr())
    # Allocate the output with its ACTUAL dtype/shape (do NOT assume it matches sample --
    # a wrong-dtype/size buffer reads back as garbage/NaN and would falsely blame the engine).
    out = None
    for i in range(eng.num_io_tensors):
        name = eng.get_tensor_name(i)
        if eng.get_tensor_mode(name) == trt.TensorIOMode.OUTPUT:
            out = torch.empty(tuple(ctx.get_tensor_shape(name)),
                              dtype=dt[eng.get_tensor_dtype(name)], device="cuda")
            ctx.set_tensor_address(name, out.data_ptr())
    ctx.execute_async_v3(torch.cuda.current_stream().cuda_stream)
    torch.cuda.synchronize()
    print(f"[engine] {engine} noise_pred: nan={bool(torch.isnan(out).any())} "
          f"inf={bool(torch.isinf(out).any())} min={out.float().min():.3f} "
          f"max={out.float().max():.3f} mean={out.float().mean():.3f}", flush=True)


@app.function(image=build_image, gpu="L40S", volumes={"/cache/hf": hf_cache}, timeout=1800)
def diag_activations(base_model: str = "stabilityai/stable-diffusion-xl-base-1.0") -> None:
    """Localise the TRT fp16-overflow WITHOUT a TRT build. The engine NaNs because some
    activation is large enough that TRT's true-fp16 accumulation overflows (65504),
    while torch/onnxruntime hide it with fp32 accumulation. So profile per-module absmax
    on a real batch for (a) the fp16 UNet and (b) the INT8 fake-quant UNet (patched
    exactly as the build), and surface the layers whose magnitude is near the fp16 limit
    or that INT8 inflates. Those are the layers to keep fp16 / force fp32-accumulate.
    """
    import pathlib
    import subprocess
    import sys

    import torch

    sys.path.insert(0, "/root/pipelines")
    from build_engines import _patch_unet_norms_for_export, _quantize_unet_modelopt
    from diffusers import StableDiffusionXLPipeline
    from diffusers.models.attention_processor import AttnProcessor

    calib = pathlib.Path("/tmp/calib")
    subprocess.run([sys.executable, "/root/pipelines/capture_calib.py", "--out", str(calib),
                    "--steps", "8", "--every", "3", "--limit-prompts", "2",
                    "--base-model", base_model], check=True)
    b = torch.load(sorted(calib.glob("batch_*.pt"))[0], map_location="cuda", weights_only=True)
    args = (b["sample"].half(), b["timestep"].half(), b["encoder_hidden_states"].half())
    kw = dict(added_cond_kwargs={"text_embeds": b["text_embeds"].half(),
                                 "time_ids": b["time_ids"].half()})

    def profile(unet) -> dict:
        stats: dict[str, float] = {}

        def hook(name):
            def _h(_m, _i, out):
                t = out[0] if isinstance(out, tuple) else out
                if torch.is_tensor(t) and t.is_floating_point():
                    m = t.detach().abs().max().item()
                    stats[name] = max(stats.get(name, 0.0), m)
            return _h

        hs = [m.register_forward_hook(hook(n)) for n, m in unet.named_modules()
              if len(list(m.children())) == 0]
        with torch.no_grad():
            unet(*args, **kw)
        for h in hs:
            h.remove()
        return stats

    pipe = StableDiffusionXLPipeline.from_pretrained(
        base_model, torch_dtype=torch.float16, use_safetensors=True, variant="fp16")
    pipe.unet.set_attn_processor(AttnProcessor())
    unet = pipe.unet.to("cuda").eval()

    fp16 = profile(unet)
    print("[act] fp16 baseline profiled", flush=True)

    _quantize_unet_modelopt(unet, "int8", calib, calib_size=16)
    _patch_unet_norms_for_export(unet)
    int8 = profile(unet)
    print("[act] int8 fake-quant profiled", flush=True)

    FP16_MAX = 65504.0
    rows = []
    for name, v8 in int8.items():
        v16 = fp16.get(name, 0.0)
        rows.append((v8, v16, v8 / max(v16, 1e-6), name))

    print("\n[act] === top 20 layers by INT8 absmax (fp16 danger zone ~>2e4) ===", flush=True)
    for v8, v16, ratio, name in sorted(rows, reverse=True)[:20]:
        flag = "  <<< NEAR/OVER FP16_MAX" if v8 > 2e4 else ""
        print(f"[act] int8={v8:12.1f} fp16={v16:12.1f} x{ratio:6.2f}  {name}{flag}", flush=True)

    print("\n[act] === top 12 layers where INT8 inflates most vs fp16 ===", flush=True)
    for v8, v16, ratio, name in sorted(rows, key=lambda r: r[2], reverse=True)[:12]:
        print(f"[act] x{ratio:8.2f} int8={v8:12.1f} fp16={v16:12.1f}  {name}", flush=True)

    over = [n for v8, _, _, n in rows if v8 > FP16_MAX]
    print(f"\n[act] {len(over)} layers already exceed fp16 max in fake-quant: {over[:8]}", flush=True)


@app.function(image=build_image, gpu="L40S", volumes={"/cache/hf": hf_cache}, timeout=5400)
def diag_optlevel(opt_level: int = 0, calib_size: int = 16, prompts: int = 2,
                  steps: int = 30,
                  base_model: str = "stabilityai/stable-diffusion-xl-base-1.0") -> None:
    """Test the fusion-bug fix: build the INT8 UNet engine (NO debug marks) at a given
    builder_optimization_level and check whether noise_pred is finite -- and, crucially,
    across `steps` iterative denoise timesteps (feeding each output back), since a single
    forward can be finite while accumulation over the real schedule diverges. Defaults
    match the fast diagnostic; pass calib_size=64 prompts=30 to match the real build
    exactly."""
    import pathlib
    import subprocess
    import sys

    import tensorrt as trt
    import torch

    sys.path.insert(0, "/root/pipelines")
    from build_engines import (_add_dynamic_profile, _export_unet,
                               _patch_unet_norms_for_export, _quantize_unet_modelopt)
    from diffusers import StableDiffusionXLPipeline
    from diffusers.models.attention_processor import AttnProcessor

    calib = pathlib.Path("/tmp/calib")
    subprocess.run([sys.executable, "/root/pipelines/capture_calib.py", "--out", str(calib),
                    "--steps", "30", "--every", "3", "--limit-prompts", str(prompts),
                    "--base-model", base_model], check=True)
    batches = sorted(calib.glob("batch_*.pt"))
    b = torch.load(batches[0], map_location="cuda", weights_only=True)

    pipe = StableDiffusionXLPipeline.from_pretrained(
        base_model, torch_dtype=torch.float16, use_safetensors=True, variant="fp16")
    pipe.unet.set_attn_processor(AttnProcessor())
    unet = pipe.unet.to("cuda").eval()
    _quantize_unet_modelopt(unet, "int8", calib, calib_size=calib_size)
    _patch_unet_norms_for_export(unet)  # required: makes the export type-consistent to parse
    onnx_dir = pathlib.Path("/tmp/ol_onnx")
    onnx_dir.mkdir(parents=True, exist_ok=True)
    unet_onnx = _export_unet(unet, onnx_dir, opset=20, dynamo=False)
    del pipe, unet
    torch.cuda.empty_cache()

    logger = trt.Logger(trt.Logger.ERROR)
    builder = trt.Builder(logger)
    network = builder.create_network(1 << int(trt.NetworkDefinitionCreationFlag.STRONGLY_TYPED))
    parser = trt.OnnxParser(network, logger)
    if not parser.parse_from_file(str(unet_onnx)):
        raise RuntimeError("; ".join(str(parser.get_error(i)) for i in range(parser.num_errors)))
    cfg = builder.create_builder_config()
    cfg.set_memory_pool_limit(trt.MemoryPoolType.WORKSPACE, 8 << 30)
    cfg.builder_optimization_level = opt_level
    _add_dynamic_profile(builder, network, cfg, trt)
    print(f"[ol] building INT8 engine at builder_optimization_level={opt_level} (no marks) ...", flush=True)
    serialized = builder.build_serialized_network(network, cfg)
    if serialized is None:
        raise RuntimeError("engine build returned None")

    eng = trt.Runtime(logger).deserialize_cuda_engine(serialized)
    ctx = eng.create_execution_context()
    dt = {trt.DataType.HALF: torch.float16, trt.DataType.FLOAT: torch.float32}
    stream = torch.cuda.current_stream().cuda_stream

    # Run several DISTINCT captured batches (different timesteps in the schedule) -- a
    # single forward can be finite while another timestep's activation range triggers the
    # bad fusion. Check every one; the build is only good if all stay finite.
    n_check = min(steps, len(batches))
    first_nan = None
    absmaxes = []
    for si in range(n_check):
        bb = torch.load(batches[si], map_location="cuda", weights_only=True)
        feeds = {k: bb[k].half().contiguous() for k in
                 ("sample", "timestep", "encoder_hidden_states", "text_embeds", "time_ids")}
        for i in range(eng.num_io_tensors):
            name = eng.get_tensor_name(i)
            if eng.get_tensor_mode(name) == trt.TensorIOMode.INPUT:
                ctx.set_input_shape(name, tuple(feeds[name].shape))
                ctx.set_tensor_address(name, feeds[name].data_ptr())
        out = None
        for i in range(eng.num_io_tensors):
            name = eng.get_tensor_name(i)
            if eng.get_tensor_mode(name) == trt.TensorIOMode.OUTPUT:
                out = torch.empty(tuple(ctx.get_tensor_shape(name)),
                                  dtype=dt[eng.get_tensor_dtype(name)], device="cuda")
                ctx.set_tensor_address(name, out.data_ptr())
        ctx.execute_async_v3(stream)
        torch.cuda.synchronize()
        ok = bool(torch.isfinite(out).all())
        absmaxes.append(out.float().abs().max().item())
        if not ok and first_nan is None:
            first_nan = si
            print(f"[ol] batch#{si} (t={feeds['timestep'][0].item():.0f}) -> NaN", flush=True)
    finite = first_nan is None
    print(f"\n[ol] opt_level={opt_level} calib_size={calib_size} prompts={prompts}: "
          f"checked {n_check} batches, all finite={finite}, "
          f"absmax range {min(absmaxes):.2f}..{max(absmaxes):.2f}", flush=True)
    print(f"[ol] VERDICT: {'FINITE across schedule -- opt level works' if finite else f'NaN at batch {first_nan} -- bug present'}",
          flush=True)


@app.function(image=build_image, gpu="L40S", volumes={"/cache/hf": hf_cache}, timeout=5400)
def diag_localize(base_model: str = "stabilityai/stable-diffusion-xl-base-1.0") -> None:
    """Definitive: find the FIRST TensorRT layer whose output goes NaN. Build the INT8
    engine exactly as the real build (quantise + fp16-keep filter + norm patch + strongly
    typed), but mark ~14 evenly-spaced intermediate activations as extra engine outputs,
    run on a real batch, and report each in execution order. The first NaN localises the
    failing region -- everything upstream is finite, so the fix targets that op/block."""
    import pathlib
    import subprocess
    import sys

    import tensorrt as trt
    import torch

    sys.path.insert(0, "/root/pipelines")
    from build_engines import (_add_dynamic_profile, _export_unet,
                               _patch_unet_norms_for_export, _quantize_unet_modelopt)
    from diffusers import StableDiffusionXLPipeline
    from diffusers.models.attention_processor import AttnProcessor

    # 1. quantise + patch exactly as the build, then export the UNet ONNX.
    calib = pathlib.Path("/tmp/calib")
    subprocess.run([sys.executable, "/root/pipelines/capture_calib.py", "--out", str(calib),
                    "--steps", "8", "--every", "3", "--limit-prompts", "2",
                    "--base-model", base_model], check=True)
    b = torch.load(sorted(calib.glob("batch_*.pt"))[0], map_location="cuda", weights_only=True)

    pipe = StableDiffusionXLPipeline.from_pretrained(
        base_model, torch_dtype=torch.float16, use_safetensors=True, variant="fp16")
    pipe.unet.set_attn_processor(AttnProcessor())
    unet = pipe.unet.to("cuda").eval()
    _quantize_unet_modelopt(unet, "int8", calib, calib_size=16)
    _patch_unet_norms_for_export(unet)
    onnx_dir = pathlib.Path("/tmp/loc_onnx")
    onnx_dir.mkdir(parents=True, exist_ok=True)
    unet_onnx = _export_unet(unet, onnx_dir, opset=20, dynamo=False)
    del pipe, unet
    torch.cuda.empty_cache()
    print("[loc] UNet exported; parsing + marking intermediate outputs ...", flush=True)

    # 2. parse into a strongly-typed network (matches _build_engine).
    logger = trt.Logger(trt.Logger.ERROR)
    builder = trt.Builder(logger)
    flags = (1 << int(trt.NetworkDefinitionCreationFlag.STRONGLY_TYPED))
    network = builder.create_network(flags)
    parser = trt.OnnxParser(network, logger)
    if not parser.parse_from_file(str(unet_onnx)):
        raise RuntimeError("; ".join(str(parser.get_error(i)) for i in range(parser.num_errors)))

    # 3. mark ~14 evenly-spaced float activations (skip shape/const outputs).
    candidates = []
    for i in range(network.num_layers):
        layer = network.get_layer(i)
        for j in range(layer.num_outputs):
            t = layer.get_output(j)
            if (not t.is_network_output and not t.is_shape_tensor
                    and t.dtype in (trt.DataType.HALF, trt.DataType.FLOAT)
                    and len(t.shape) >= 3):  # activations, not scalars/vectors
                candidates.append((i, t))
    K = 14
    step = max(1, len(candidates) // K)
    picked = candidates[::step][:K]
    marks = []
    for idx, t in picked:
        network.mark_output(t)
        marks.append((idx, t.name, t.dtype))
    print(f"[loc] {len(candidates)} candidate activations; marked {len(marks)}", flush=True)

    cfg = builder.create_builder_config()
    cfg.set_memory_pool_limit(trt.MemoryPoolType.WORKSPACE, 8 << 30)
    try:
        cfg.builder_optimization_level = 3
    except Exception:
        pass
    _add_dynamic_profile(builder, network, cfg, trt)
    print("[loc] building engine with marked outputs ...", flush=True)
    serialized = builder.build_serialized_network(network, cfg)
    if serialized is None:
        raise RuntimeError("engine build returned None")

    # 4. run on the real batch and check every output in execution (layer-index) order.
    eng = trt.Runtime(logger).deserialize_cuda_engine(serialized)
    ctx = eng.create_execution_context()
    feeds = {
        "sample": b["sample"].half().contiguous(),
        "timestep": b["timestep"].half().contiguous(),
        "encoder_hidden_states": b["encoder_hidden_states"].half().contiguous(),
        "text_embeds": b["text_embeds"].half().contiguous(),
        "time_ids": b["time_ids"].half().contiguous(),
    }
    dt = {trt.DataType.HALF: torch.float16, trt.DataType.FLOAT: torch.float32}
    for i in range(eng.num_io_tensors):
        name = eng.get_tensor_name(i)
        if eng.get_tensor_mode(name) == trt.TensorIOMode.INPUT:
            ctx.set_input_shape(name, tuple(feeds[name].shape))
            ctx.set_tensor_address(name, feeds[name].data_ptr())
    bufs = {}
    for i in range(eng.num_io_tensors):
        name = eng.get_tensor_name(i)
        if eng.get_tensor_mode(name) == trt.TensorIOMode.OUTPUT:
            shape = tuple(ctx.get_tensor_shape(name))
            buf = torch.empty(shape, dtype=dt[eng.get_tensor_dtype(name)], device="cuda")
            bufs[name] = buf
            ctx.set_tensor_address(name, buf.data_ptr())
    ctx.execute_async_v3(torch.cuda.current_stream().cuda_stream)
    torch.cuda.synchronize()

    print("\n[loc] === activations in execution order (first NaN = culprit region) ===", flush=True)
    first_bad = None
    for idx, name, _ in sorted(marks):
        buf = bufs.get(name)
        if buf is None:
            continue
        bad = bool(torch.isnan(buf).any() or torch.isinf(buf).any())
        tag = "  <<< FIRST NON-FINITE" if bad and first_bad is None else ""
        if bad and first_bad is None:
            first_bad = (idx, name)
        print(f"[loc] layer#{idx:5d} finite={not bad} absmax={buf.float().abs().max():.2f}  "
              f"{name}{tag}", flush=True)
    noise = bufs.get("noise_pred")
    if noise is not None:
        print(f"[loc] noise_pred finite={bool(torch.isfinite(noise).all())}", flush=True)
    print(f"\n[loc] VERDICT: first non-finite at {first_bad}" if first_bad
          else "\n[loc] VERDICT: all marked outputs finite -- NaN is between marks or in the tail",
          flush=True)


@app.function(image=build_image, gpu="L40S", volumes={"/cache/hf": hf_cache}, timeout=1800)
def diag_scales(base_model: str = "stabilityai/stable-diffusion-xl-base-1.0") -> None:
    """Audit the calibrated quantizer amax/scales for the pathological values that make a
    TRT INT8 engine NaN while the fake-quant stays finite: amax == 0 (scale 0 -> divide by
    zero in QuantizeLinear), amax non-finite, or amax so tiny the fp16 scale underflows to
    0. ModelOpt clamps these in torch; TRT does not. No TRT build."""
    import math
    import pathlib
    import subprocess
    import sys

    import torch

    sys.path.insert(0, "/root/pipelines")
    from build_engines import _quantize_unet_modelopt
    from diffusers import StableDiffusionXLPipeline
    from diffusers.models.attention_processor import AttnProcessor

    calib = pathlib.Path("/tmp/calib")
    subprocess.run([sys.executable, "/root/pipelines/capture_calib.py", "--out", str(calib),
                    "--steps", "8", "--every", "3", "--limit-prompts", "2",
                    "--base-model", base_model], check=True)

    pipe = StableDiffusionXLPipeline.from_pretrained(
        base_model, torch_dtype=torch.float16, use_safetensors=True, variant="fp16")
    pipe.unet.set_attn_processor(AttnProcessor())
    unet = pipe.unet.to("cuda").eval()
    _quantize_unet_modelopt(unet, "int8", calib, calib_size=16)  # includes the fp16-keep filter

    zeros, tiny, nonfinite, ok = [], [], [], 0
    gmin, gmax = math.inf, 0.0
    for name, mod in unet.named_modules():
        for qn in ("input_quantizer", "weight_quantizer"):
            q = getattr(mod, qn, None)
            if q is None or not getattr(q, "is_enabled", True):
                continue
            amax = getattr(q, "amax", None)
            if amax is None:
                continue
            a = amax.detach().float()
            amin, amx = a.abs().min().item(), a.abs().max().item()
            if not torch.isfinite(a).all():
                nonfinite.append(name + "." + qn)
            elif amin == 0.0:
                zeros.append(f"{name}.{qn}")
            elif amin < 6e-8 * 127:  # fp16 smallest normal ~6e-5; scale=amax/127 underflows
                tiny.append((amin, f"{name}.{qn}"))
            else:
                ok += 1
            gmin, gmax = min(gmin, amin if amin > 0 else gmin), max(gmax, amx)

    print(f"\n[scales] enabled quantizers OK={ok} zero-amax={len(zeros)} "
          f"tiny-amax={len(tiny)} nonfinite={len(nonfinite)}", flush=True)
    print(f"[scales] global |amax| range: {gmin:.3e} .. {gmax:.3e}", flush=True)
    if zeros:
        print(f"[scales] ZERO amax (scale=0 -> TRT divide-by-zero NaN): {zeros[:12]}", flush=True)
    for v, n in sorted(tiny)[:12]:
        print(f"[scales] tiny amax={v:.3e}  {n}", flush=True)
    if nonfinite:
        print(f"[scales] NON-FINITE amax: {nonfinite[:12]}", flush=True)
    verdict = "CONFIRMED bad scales (zero/tiny/nonfinite -> TRT NaN)" if (zeros or tiny or nonfinite) \
        else "scales all healthy -- NaN is not a scale problem"
    print(f"\n[scales] VERDICT: {verdict}", flush=True)


@app.function(image=build_image, gpu="L40S", volumes={"/cache/hf": hf_cache}, timeout=1800)
def diag_attn_scores(base_model: str = "stabilityai/stable-diffusion-xl-base-1.0") -> None:
    """Confirm the fp16 attention-score overflow WITHOUT a TRT build. Wrap every attention's
    score computation to record the max |QK^T/sqrt(d)| (pre-softmax) on a real batch, for
    the INT8 fake-quant UNet. Any value > 65504 overflows fp16 -- which is what TRT hits on
    the quantized (non-fused, fp16-accumulate) attention path, while the fused fp16-base
    kernel accumulates in fp32 and survives. Points precisely at which attentions need to
    stay fp16 / accumulate in fp32."""
    import pathlib
    import subprocess
    import sys

    import torch

    sys.path.insert(0, "/root/pipelines")
    from build_engines import _patch_unet_norms_for_export, _quantize_unet_modelopt
    from diffusers import StableDiffusionXLPipeline
    from diffusers.models.attention_processor import Attention, AttnProcessor

    calib = pathlib.Path("/tmp/calib")
    subprocess.run([sys.executable, "/root/pipelines/capture_calib.py", "--out", str(calib),
                    "--steps", "8", "--every", "3", "--limit-prompts", "2",
                    "--base-model", base_model], check=True)
    b = torch.load(sorted(calib.glob("batch_*.pt"))[0], map_location="cuda", weights_only=True)
    args = (b["sample"].half(), b["timestep"].half(), b["encoder_hidden_states"].half())
    kw = dict(added_cond_kwargs={"text_embeds": b["text_embeds"].half(),
                                 "time_ids": b["time_ids"].half()})

    pipe = StableDiffusionXLPipeline.from_pretrained(
        base_model, torch_dtype=torch.float16, use_safetensors=True, variant="fp16")
    pipe.unet.set_attn_processor(AttnProcessor())
    unet = pipe.unet.to("cuda").eval()
    _quantize_unet_modelopt(unet, "int8", calib, calib_size=16)
    _patch_unet_norms_for_export(unet)  # sets upcast_attention=True too

    # Record the pre-softmax score magnitude each Attention would compute in *fp16*
    # (reduced precision, matching TRT's non-fused quantized path), by wrapping get_scores.
    scores: dict[str, float] = {}
    for name, mod in unet.named_modules():
        if isinstance(mod, Attention):
            orig = mod.get_attention_scores

            def wrapped(query, key, attention_mask=None, _name=name, _orig=orig, _mod=mod):
                # compute the raw QK^T in fp16 (no upcast) to mirror the overflow path
                q16, k16 = query.half(), key.half()
                s = torch.baddbmm(
                    torch.zeros(1, dtype=q16.dtype, device=q16.device),
                    q16, k16.transpose(-1, -2), beta=0, alpha=_mod.scale)
                scores[_name] = max(scores.get(_name, 0.0),
                                    s.float().abs().max().item())
                return _orig(query, key, attention_mask)

            mod.get_attention_scores = wrapped

    with torch.no_grad():
        unet(*args, **kw)

    FP16_MAX = 65504.0
    ranked = sorted(scores.items(), key=lambda kv: kv[1], reverse=True)
    over = [(n, v) for n, v in ranked if v > FP16_MAX]
    print(f"\n[attn] profiled {len(scores)} attentions; "
          f"{len(over)} exceed fp16 max ({FP16_MAX:.0f}) in fp16 score compute", flush=True)
    for n, v in ranked[:12]:
        flag = "  <<< OVERFLOWS FP16" if v > FP16_MAX else ""
        kind = "cross(attn2)" if "attn2" in n else "self(attn1)"
        print(f"[attn] max|score|={v:14.1f}  {kind}  {n}{flag}", flush=True)
    print(f"\n[attn] VERDICT: {'CONFIRMED fp16 attention-score overflow' if over else 'no fp16 score overflow -- look elsewhere'}",
          flush=True)


@app.function(image=build_image, gpu="L40S", volumes={"/cache/hf": hf_cache}, timeout=1800)
def diag_quant(base_model: str = "stabilityai/stable-diffusion-xl-base-1.0") -> None:
    """Fast NaN localiser (no export, no TRT build). Quantise the UNet exactly as the
    build does, then run the *fake-quant* torch model on a real calibration batch and
    report whether the output (and each block's activations) is finite. Tells us if the
    black image comes from the quantisation itself vs. the TRT engine build."""
    import pathlib
    import subprocess
    import sys

    import torch

    sys.path.insert(0, "/root/pipelines")
    from build_engines import _quantize_unet_modelopt
    from diffusers import StableDiffusionXLPipeline

    calib = pathlib.Path("/tmp/calib")
    subprocess.run([sys.executable, "/root/pipelines/capture_calib.py", "--out", str(calib),
                    "--steps", "8", "--every", "2", "--limit-prompts", "2",
                    "--base-model", base_model], check=True)

    pipe = StableDiffusionXLPipeline.from_pretrained(
        base_model, torch_dtype=torch.float16, use_safetensors=True, variant="fp16")
    # Match the build EXACTLY: it forces eager attention before quantising. Eager attention
    # computes QK^T explicitly in fp16 (SDPA does not) and can overflow on SDXL -- test it.
    from diffusers.models.attention_processor import AttnProcessor
    pipe.unet.set_attn_processor(AttnProcessor())
    unet = pipe.unet.to("cuda").eval()

    batch = sorted(calib.glob("batch_*.pt"))[0]
    b = torch.load(batch, map_location="cuda", weights_only=True)
    args = (b["sample"].half(), b["timestep"].half(), b["encoder_hidden_states"].half())
    kw = dict(added_cond_kwargs={"text_embeds": b["text_embeds"].half(),
                                 "time_ids": b["time_ids"].half()})

    def stats(t):
        return (f"nan={bool(torch.isnan(t).any())} inf={bool(torch.isinf(t).any())} "
                f"min={t.float().min():.3f} max={t.float().max():.3f} absmax={t.float().abs().max():.3f}")

    with torch.no_grad():
        out = unet(*args, **kw).sample
    print(f"[diag] FP16 baseline out: {stats(out)}", flush=True)

    _quantize_unet_modelopt(unet, "int8", calib, calib_size=16)
    with torch.no_grad():
        out_q = unet(*args, **kw).sample
    print(f"[diag] INT8 fake-quant out: {stats(out_q)}", flush=True)

    # The fake-quant torch model is correct -- so localise the corruption to the ONNX
    # export vs the TRT build by exporting exactly as the build does and running the
    # ONNX through onnxruntime. If ORT is also NaN, the export is unfaithful; if ORT is
    # fine, the TRT engine build is at fault.
    import numpy as np
    import onnxruntime as ort
    from build_engines import _export_unet, _patch_unet_norms_for_export

    n_ln = _patch_unet_norms_for_export(unet)
    print(f"[diag] patched {n_ln} LayerNorms to fp16-native for export", flush=True)
    with torch.no_grad():
        out_p = unet(*args, **kw).sample
    print(f"[diag] INT8 fake-quant (patched norms) out: {stats(out_p)}", flush=True)

    onnx_dir = pathlib.Path("/tmp/diag_onnx")
    onnx_dir.mkdir(parents=True, exist_ok=True)
    unet_onnx = _export_unet(unet, onnx_dir, opset=20, dynamo=False)
    print("[diag] exported UNet ONNX (root-fixed); running via onnxruntime ...", flush=True)

    feeds = {
        "sample": args[0].cpu().numpy(), "timestep": args[1].cpu().numpy(),
        "encoder_hidden_states": args[2].cpu().numpy(),
        "text_embeds": kw["added_cond_kwargs"]["text_embeds"].cpu().numpy(),
        "time_ids": kw["added_cond_kwargs"]["time_ids"].cpu().numpy(),
    }

    def run_ort(path, tag):
        try:
            sess = ort.InferenceSession(str(path), providers=["CPUExecutionProvider"])
            y = sess.run(["noise_pred"], feeds)[0]
            print(f"[diag] ORT {tag} out: {stats(torch.from_numpy(np.asarray(y)))}", flush=True)
        except Exception as e:
            print(f"[diag] ORT {tag} FAILED: {str(e)[:200]}", flush=True)

    run_ort(unet_onnx, "root-fixed")


@app.function(image=build_image, gpu="L40S", volumes={"/cache/hf": hf_cache}, timeout=1800)
def smoke_quant(base_model: str = "stabilityai/stable-diffusion-xl-base-1.0") -> None:
    """Minimal repro of the ModelOpt calibration hang: load UNet -> one un-quantized
    forward (baseline) -> mtq.quantize with a single-forward loop. Reaches the exact
    hang in ~5 min (no capture/export/TRT), so fixes can be iterated cheaply."""
    import sys

    import torch

    sys.path.insert(0, "/root/pipelines")
    from diffusers import StableDiffusionXLPipeline

    print("[smoke] loading SDXL UNet ...", flush=True)
    pipe = StableDiffusionXLPipeline.from_pretrained(
        base_model, torch_dtype=torch.float16, use_safetensors=True, variant="fp16")
    unet = pipe.unet.to("cuda").eval()
    print("[smoke] UNet loaded", flush=True)

    def batch():
        return dict(
            sample=torch.randn(2, 4, 128, 128, dtype=torch.float16, device="cuda"),
            timestep=torch.tensor([999.0, 999.0], dtype=torch.float16, device="cuda"),
            encoder_hidden_states=torch.randn(2, 77, 2048, dtype=torch.float16, device="cuda"),
            text_embeds=torch.randn(2, 1280, dtype=torch.float16, device="cuda"),
            time_ids=torch.randn(2, 6, dtype=torch.float16, device="cuda"),
        )

    def fwd(m):
        b = batch()
        print("[smoke] running ONE forward ...", flush=True)
        with torch.no_grad():
            m(b["sample"], b["timestep"], b["encoder_hidden_states"],
              added_cond_kwargs={"text_embeds": b["text_embeds"], "time_ids": b["time_ids"]})
        torch.cuda.synchronize()
        print("[smoke] forward DONE", flush=True)

    print("[smoke] baseline un-quantized forward:", flush=True)
    fwd(unet)
    print("[smoke] baseline OK -> now mtq.quantize (INT8) ...", flush=True)
    import modelopt.torch.quantization as mtq
    mtq.quantize(unet, mtq.INT8_DEFAULT_CFG, fwd)
    print("[smoke] mtq.quantize DONE -- no hang!", flush=True)


@app.function(
    image=build_image,
    gpu="L40S",
    volumes={"/engines": engines, "/cache/hf": hf_cache},
    timeout=10800,  # 3 h: SDXL download + capture + calibrated quantize + slow TRT build
)
def build_variant(
    engine: str = "int8-base",
    precision: str = "int8",
    lora: str = "",
    base_model: str = "stabilityai/stable-diffusion-xl-base-1.0",
    steps: int = 30,
    every: int = 3,
    calib_size: int = 0,        # 0 = ModelOpt default (int8:64, fp8:128); small = fast diagnostic
    capture_prompts: int = 0,   # 0 = all 30; small = fast diagnostic capture
    publish: bool = False,
) -> None:
    import pathlib
    import shutil
    import subprocess
    import sys

    sys.path.insert(0, "/root/pipelines")
    from build_engines import EngineSpec, build_bundle, publish_s3

    # 1. Capture real calibration activations (INT8 / FP8 only).
    calib_dir = None
    if precision in ("int8", "fp8"):
        calib_dir = pathlib.Path("/tmp/calib")
        print(f"[build] capturing calibration: {steps} steps, every {every} ...", flush=True)
        cap_cmd = [sys.executable, "/root/pipelines/capture_calib.py",
                   "--out", str(calib_dir), "--steps", str(steps), "--every", str(every),
                   "--base-model", base_model]
        if capture_prompts:
            cap_cmd += ["--limit-prompts", str(capture_prompts)]
        subprocess.run(cap_cmd, check=True)
        hf_cache.commit()  # persist SDXL weights so later builds skip the ~7 GB download

    # 2. Build the engine bundle with those scales.
    spec = EngineSpec(engine=engine, precision=precision, lora=(lora or None))
    out_root = pathlib.Path("/tmp/out")
    print(f"[build] building {engine} ({precision}) ...", flush=True)
    bundle = build_bundle(spec, base_model, out_root, pathlib.Path("/root/pipelines/loras"),
                          calib_dir=calib_dir, calib_size=(calib_size or None))

    # 3. Write into the serving Volume (skip the heavy onnx/ dir).
    dest = pathlib.Path("/engines") / engine
    if dest.exists():
        shutil.rmtree(dest)
    dest.mkdir(parents=True)
    for item in bundle.iterdir():
        if item.name == "onnx":
            continue
        (shutil.copytree if item.is_dir() else shutil.copy2)(item, dest / item.name)
    engines.commit()
    print(f"[build] wrote {engine} into the serving Volume (fastdiff-engines)", flush=True)

    # 4. Optionally publish to S3 (needs a write-capable secret attached).
    if publish:
        publish_s3(bundle, "s3://quant-studio-engine-bucket")
        print(f"[build] also published {engine} to S3", flush=True)
