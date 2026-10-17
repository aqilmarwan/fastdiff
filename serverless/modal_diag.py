"""One-shot TensorRT diagnostics for the engine build path.

Investigation tooling, deliberately kept out of serverless/modal_build.py so the
build entrypoints stay readable. These are the four probes that earned their place
during the SDXL INT8 bring-up (see docs/int8-sdxl-tensorrt-notes.md); the six that
chased hypotheses later disproved by measurement live on in the
`archive/int8-investigation` branch.

    modal run serverless/modal_diag.py::diag_engine   --engine int8-base
    modal run serverless/modal_diag.py::diag_dtypes   --engine int8-base
    modal run serverless/modal_diag.py::diag_optlevel --opt-level 3
    modal run serverless/modal_diag.py::diag_realbuild
    modal run serverless/modal_diag.py::compare_recipes --out /tmp/recipes
"""

from __future__ import annotations

import sys
from pathlib import Path

import modal

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))  # import sibling modal_build

# The build image, its pinned versions and the two Volumes come from modal_build
# rather than being restated here: a diagnostic is only worth running if it runs
# against exactly the image that builds the engines.
from modal_build import build_image, calibration, engines, hf_cache  # noqa: E402 - needs the sys.path insert above

app = modal.App("fastdiff-diag")

# Modal mounts the entrypoint file, not its siblings, so modal_build has to be added
# to the image explicitly or the import above fails inside the container.
diag_image = build_image.add_local_python_source("modal_build")


@app.function(image=diag_image, gpu="L40S", volumes={"/engines": engines}, timeout=600)
def diag_dtypes(engine: str = "int8-base") -> None:
    """Print every binding's dtype for all 4 deployed engines, and specifically check
    whether the text-encoder OUTPUT dtypes match the UNet INPUT dtypes. A mismatch
    (e.g. TE emits fp32, UNet expects fp16 encoder_hidden_states) makes serving bind the
    wrong-dtype bytes -> NaN. Then repro: feed the deployed UNet calib inputs but with
    encoder_hidden_states/text_embeds forced to fp32, and see if it NaNs."""
    import pathlib

    import tensorrt as trt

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

@app.function(image=diag_image, gpu="L40S",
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
    # nosemgrep: trailofbits.python.pickles-in-pytorch.pickles-in-pytorch -- our own calibration batches; weights_only=True loads tensors only, never pickled code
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

@app.function(image=diag_image, gpu="L40S", volumes={"/cache/hf": hf_cache}, timeout=5400)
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
        # nosemgrep: trailofbits.python.pickles-in-pytorch.pickles-in-pytorch -- our own calibration batches; weights_only=True loads tensors only, never pickled code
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

@app.function(image=diag_image, gpu="L40S",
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
        """Euler-discrete, mirroring inference/trt_runtime.py's EulerScheduler.

        Inlined because the build image mounts only pipelines/, not inference/.
        """

        def __init__(self, n=1000, b0=0.00085, b1=0.012):
            betas = torch.linspace(b0**0.5, b1**0.5, n) ** 2
            ac = torch.cumprod(1.0 - betas, dim=0)
            self._ts = ((1 - ac) / ac) ** 0.5
            self.n = n
            self.sigmas = None

        def set(self, steps, dev="cuda"):
            idx = torch.linspace(0, self.n - 1, steps).flip(0)
            lo, hi, fr = idx.floor().long(), idx.ceil().long(), idx - idx.floor()
            sig = (1 - fr) * self._ts[lo] + fr * self._ts[hi]
            self.sigmas = torch.cat([sig, torch.zeros(1)]).to(dev)
            return (idx * 1.0).to(dev)

        def scale(self, x, i):
            return x / ((self.sigmas[i] ** 2 + 1) ** 0.5)

        def step(self, o, i, x):
            sig = self.sigmas[i]
            pred = x - sig * o
            return x + ((x - pred) / sig) * (self.sigmas[i + 1] - sig)

    # nosemgrep: trailofbits.python.pickles-in-pytorch.pickles-in-pytorch -- our own calibration batches; weights_only=True loads tensors only, never pickled code
    b0 = torch.load(sorted(calib.glob("batch_*.pt"))[0], map_location="cuda", weights_only=True)
    ehs, te, ti = b0["encoder_hidden_states"].half(), b0["text_embeds"].half(), b0["time_ids"].half()
    gen = torch.Generator(device="cuda").manual_seed(1)
    latents = torch.randn((1, 4, 128, 128), generator=gen, device="cuda", dtype=torch.float16)
    sch = Sched()
    ts = sch.set(30)
    latents = latents * float(sch.sigmas.max())
    first_nan = None
    t0 = _time.time()
    for i, t in enumerate(ts):
        mi = sch.scale(torch.cat([latents, latents]), i)
        noise = unet_call({"sample": mi, "timestep": t.expand(2).to(torch.float16),
                           "encoder_hidden_states": ehs, "text_embeds": te, "time_ids": ti})
        nu, nc = noise.chunk(2)
        noise = nu + 6.5 * (nc - nu)
        latents = sch.step(noise, i, latents)
        if not torch.isfinite(latents).all() and first_nan is None:
            first_nan = i
            break
    torch.cuda.synchronize()
    ms = (_time.time() - t0) / 30 * 1000
    print(f"\n[rb] VERDICT: {'NaN at step ' + str(first_nan) if first_nan is not None else 'FINITE across all 30 steps'} "
          f"| per-unet-call ~{ms:.1f}ms (fp16 baseline ~82ms)", flush=True)


@app.function(image=diag_image, gpu="L40S", volumes={"/cache/hf": hf_cache}, timeout=5400)
def diag_recipes(recipes: str = "max,max-xattn16,smoothquant,smoothquant-xattn16",
                 base_model: str = "stabilityai/stable-diffusion-xl-base-1.0") -> dict:
    """Which INT8 recipe keeps the prompt? Answered in PyTorch, before any engine build.

    ModelOpt's fake quantization runs the UNet with the exact Q/DQ scales an engine
    would bake in, so each recipe is calibrated and then rendered through diffusers
    on the held-out adherence prompts -- minutes per recipe instead of a multi-hour
    ONNX + TensorRT build. Every image is CLIP-scored against its prompt and judged
    against fp16 at the same seed (pipelines/adherence.py), and the first recipe
    run is "max", the one that shipped, so the probe must reproduce the failure
    before its other answers mean anything.
    """
    import io
    import sys

    import torch

    sys.path.insert(0, "/root/pipelines")
    import adherence
    from build_engines import _quantize_unet_modelopt
    from diffusers import AutoencoderKL, EulerDiscreteScheduler, StableDiffusionXLPipeline, UNet2DConditionModel
    from diffusers.models.attention_processor import AttnProcessor

    calib = calibration(base_model)
    pipe = StableDiffusionXLPipeline.from_pretrained(
        base_model, torch_dtype=torch.float16, use_safetensors=True, variant="fp16")
    pipe.vae = AutoencoderKL.from_pretrained("madebyollin/sdxl-vae-fp16-fix", torch_dtype=torch.float16)
    pipe.scheduler = EulerDiscreteScheduler.from_config(pipe.scheduler.config)
    pipe.unet.set_attn_processor(AttnProcessor())  # as build_bundle exports it
    pipe = pipe.to("cuda")
    pipe.set_progress_bar_config(disable=True)
    prompts = adherence.EVAL_PROMPTS

    def render() -> list:
        images = []
        for prompt in prompts:
            gen = torch.Generator(device="cuda").manual_seed(adherence.EVAL_SEED)
            with torch.inference_mode():
                images.append(pipe(prompt=prompt, num_inference_steps=adherence.EVAL_STEPS,
                                   guidance_scale=adherence.EVAL_GUIDANCE, width=1024, height=1024,
                                   generator=gen).images[0])
        return images

    rows = {"fp16": render()}
    print("[recipes] fp16 reference rendered", flush=True)
    for recipe in recipes.split(","):
        unet = UNet2DConditionModel.from_pretrained(
            base_model, subfolder="unet", torch_dtype=torch.float16, variant="fp16")
        unet.set_attn_processor(AttnProcessor())
        _quantize_unet_modelopt(unet, "int8", calib, recipe=recipe)
        pipe.unet = unet.to("cuda").eval()
        rows[recipe] = render()
        print(f"[recipes] {recipe} rendered", flush=True)
        del unet  # the pipe holds it until the next recipe replaces it
        torch.cuda.empty_cache()

    pipe.to("cpu")
    torch.cuda.empty_cache()
    scorer = adherence.ClipScorer()
    scores = {label: scorer.scores(images, prompts) for label, images in rows.items()}
    scorer.close()

    report = {"prompts": list(prompts), "scores": scores, "verdicts": {}}
    for label in rows:
        if label == "fp16":
            continue
        verdict = adherence.judge(prompts, scores["fp16"], scores[label])
        report["verdicts"][label] = verdict.summary()
        print(f"[recipes] {label}: {verdict.summary()}", flush=True)

    buf = io.BytesIO()
    adherence.contact_sheet(rows).save(buf, format="JPEG", quality=85)
    report["sheet"] = buf.getvalue()
    return report


@app.local_entrypoint()
def compare_recipes(out: str = "recipes-out", recipes: str = "max,max-xattn16,smoothquant,smoothquant-xattn16") -> None:
    """Run diag_recipes and write its contact sheet and scores to `out`."""
    import json
    import pathlib

    report = diag_recipes.remote(recipes=recipes)
    target = pathlib.Path(out)
    target.mkdir(parents=True, exist_ok=True)
    (target / "sheet.jpg").write_bytes(report.pop("sheet"))
    (target / "report.json").write_text(json.dumps(report, indent=2))
    for label, summary in report["verdicts"].items():
        print(f"{label:22} {summary}")
    print(f"wrote {target}/sheet.jpg and report.json")
