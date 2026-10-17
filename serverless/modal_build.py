"""Offline engine build on Modal (L40S) - the GPU build box for quantized variants.

Captures real calibration activations, builds a quantized TensorRT engine with them,
gates it on prompt adherence against fp16, and only then writes the bundle into the
serving Volume (fastdiff-engines) - so no S3 write is needed; the serving app picks
it up on the next deploy. Optionally also publishes to S3 (needs a write-capable
secret).

  # INT8 base: capture calibration -> build with real scales -> gate -> Volume
  modal run serverless/modal_build.py::build_variant --engine int8-base --precision int8

Pick the recipe with serverless/modal_diag.py::compare_recipes first: it answers
"which recipe keeps the prompt" in minutes, before a multi-hour engine build.

  # later: FP8 (needs ModelOpt wired in) / LoRA variants
  #   modal run serverless/modal_build.py::build_variant --engine fp8-base --precision fp8

First run is slow (builds the ~15 GB image once, downloads SDXL ~7 GB into the HF
cache Volume, then capture + calibrated build). Re-runs are much faster.
"""

from __future__ import annotations

import sys
from pathlib import Path

import modal

sys.path.insert(0, str(Path(__file__).resolve().parent))  # import sibling modal_app
from modal_app import serve_image  # noqa: E402 - needs the sys.path insert above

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
    .add_local_python_source("modal_app")
)

# Upscale's super-resolution engine is exported from the vendored network in
# inference/esrgan.py, with the build image's onnx and TensorRT (10.3, as serving).
sr_build_image = build_image.add_local_dir("inference", "/root/inference",
                                           ignore=["engines", "loras", "**/__pycache__"])

# The adherence gate runs in the SERVING image, not the build image: it judges a
# bundle by what customers would get, so it must load it with serving's TensorRT,
# torch and transformers. (Run in the build image's pinned transformers 4.44, it
# could not even load the live fp16 bundle's tokenizer.) The gate code and the
# CLIP weights' cache are all it adds.
gate_image = (
    serve_image
    .env({"HF_HOME": "/cache/hf"})
    .add_local_dir("pipelines", "/root/pipelines", copy=True, ignore=["data", "**/__pycache__"])
    .add_local_python_source("modal_app")
)


def calibration(base_model: str, steps: int = 30, every: int = 3, prompts: int = 0):
    """Real UNet activations for PTQ, captured once and kept on the HF cache Volume.

    capture_calib.py is deterministic (fixed prompts and seeds), so a capture is
    keyed by its parameters and reused: a build or a recipe experiment does not
    pay the ~5 min of fp16 SDXL denoising again. Call inside a function that
    mounts hf_cache at /cache/hf.
    """
    import subprocess

    key = f"{base_model.replace('/', '--')}-s{steps}-e{every}-p{prompts or 'all'}"
    out = Path("/cache/hf/calib") / key
    if (out / "DONE").exists():
        print(f"[calib] reusing captured activations {out}", flush=True)
        return out
    print(f"[calib] capturing activations: {steps} steps, every {every} -> {out}", flush=True)
    cmd = [sys.executable, "/root/pipelines/capture_calib.py", "--out", str(out),
           "--steps", str(steps), "--every", str(every), "--base-model", base_model]
    if prompts:
        cmd += ["--limit-prompts", str(prompts)]
    subprocess.run(cmd, check=True)
    (out / "DONE").touch()
    hf_cache.commit()  # the activations, and the SDXL weights the capture downloaded
    return out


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
    # 6 h: SDXL download + capture + calibrated quantize + the TRT build, which searches
    # kernels once per optimization profile -- four for SDXL's four shapes.
    timeout=21600,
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
    recipe: str = "",           # INT8 recipe (build_engines.INT8_RECIPES); "" = the default
    gate: bool = True,          # quantized bundles must keep fp16's prompt adherence to ship
    promote: bool = True,       # False: leave the bundle staged (judge it later with gate_variant)
    publish: bool = False,
) -> None:
    import shutil

    sys.path.insert(0, "/root/pipelines")
    from build_engines import DEFAULT_INT8_RECIPE, EngineSpec, build_bundle, publish_s3

    recipe = recipe or DEFAULT_INT8_RECIPE

    # 1. Capture real calibration activations (INT8 / FP8 only).
    calib_dir = None
    if precision in ("int8", "fp8"):
        calib_dir = calibration(base_model, steps, every, capture_prompts)

    # 2. Build the engine bundle with those scales.
    spec = EngineSpec(engine=engine, precision=precision, lora=(lora or None))
    out_root = Path("/tmp/out")
    print(f"[build] building {engine} ({precision}{', ' + recipe if precision == 'int8' else ''}) ...",
          flush=True)
    bundle = build_bundle(spec, base_model, out_root, Path("/root/pipelines/loras"),
                          calib_dir=calib_dir, calib_size=(calib_size or None), recipe=recipe)

    # 3. Stage the bundle on the Volume (skip the heavy onnx/ dir) before anything can
    #    fail: the build is the hour-long part, and a gate or promote failure must not
    #    throw it away. gate_variant can judge and promote a staged bundle on its own.
    staging = Path("/engines") / staged_name(engine)
    if staging.exists():
        shutil.rmtree(staging)
    staging.mkdir(parents=True)
    for item in bundle.iterdir():
        if item.name == "onnx":
            continue
        (shutil.copytree if item.is_dir() else shutil.copy2)(item, staging / item.name)
    engines.commit()
    print(f"[build] staged {engine} at {staging}", flush=True)

    # 4. A quantized bundle reaches serving only if it still draws what it is asked
    #    for. Otherwise (fp16, or gate=False) it is promoted as built.
    if gate and precision in ("int8", "fp8"):
        gate_variant.remote(engine=engine, promote=promote)
    elif promote:
        _promote(engine)

    # 5. Optionally publish to S3 (needs a write-capable secret attached).
    if publish:
        publish_s3(bundle, "s3://quant-studio-engine-bucket")
        print(f"[build] also published {engine} to S3", flush=True)


def staged_name(engine: str) -> str:
    """Where a built bundle waits on the Volume until it is promoted to `engine`."""
    return f".{engine}.incoming"


def _promote(engine: str) -> None:
    """Swap a staged bundle in as the live one. The staged copy is complete before
    this runs, so serving never sees a half-written bundle."""
    import shutil

    staging, dest = Path("/engines") / staged_name(engine), Path("/engines") / engine
    if not staging.is_dir():
        raise FileNotFoundError(f"nothing staged for {engine} at {staging}")
    if dest.exists():
        shutil.rmtree(dest)
    staging.rename(dest)
    engines.commit()
    print(f"[build] promoted {engine} into the serving Volume (fastdiff-engines)", flush=True)


@app.function(
    image=gate_image,
    gpu="L40S",
    volumes={"/engines": engines, "/cache/hf": hf_cache},
    timeout=1800,
)
def gate_variant(engine: str = "int8-base", reference: str = "fp16-base", promote: bool = True,
                 rebuild: bool = False) -> str:
    """Judge a staged bundle against fp16 and promote it only if it passes.

    The first INT8 engine was fast, finite and wrong -- it dropped the subject of
    most prompts -- and nothing between the build and customers looked. This looks:
    pipelines/adherence.py renders held-out prompts through the serving plane's
    own code and requires the candidate to keep fp16's CLIP score and be faster.
    The verdict, scores and a contact sheet land in /engines/_reports either way.

    build_variant calls this after staging; run it alone to re-judge a bundle that
    is already staged:
        modal run serverless/modal_build.py::gate_variant --engine int8-base

    `--rebuild` judges a new build of the reference engine itself against the live
    one -- fp16 gaining wide shapes -- square-only, and no slower rather than faster
    (pipelines/adherence.gate).
        modal run serverless/modal_build.py::gate_variant --engine fp16-base --reference fp16-base --rebuild
    """
    import json
    import time

    sys.path.insert(0, "/root/pipelines")
    import adherence

    engines.reload()  # see the bundle the build container just committed
    staged = staged_name(engine)
    metadata = json.loads((Path("/engines") / staged / "metadata.json").read_text())
    verdict, sheet, scores = adherence.gate(Path("/engines"), staged, Path("/engines"), reference, rebuild=rebuild)

    report_dir = Path("/engines/_reports") / f"{engine}-{time.strftime('%Y%m%d-%H%M%S')}"
    report_dir.mkdir(parents=True)
    sheet.save(report_dir / "sheet.jpg", quality=85)
    (report_dir / "report.json").write_text(json.dumps({
        "engine": engine, "reference": reference, "metadata": metadata, "passed": verdict.passed,
        "summary": verdict.summary(), "prompts": list(adherence.EVAL_PROMPTS), "scores": scores,
        "denoiseMs": {"reference": verdict.reference_ms, "candidate": verdict.candidate_ms},
    }, indent=2))
    engines.commit()
    print(f"[gate] {verdict.summary()} (report: {report_dir})", flush=True)

    if not verdict.passed:
        raise RuntimeError(f"{engine} failed the gate and stays staged, not promoted: {verdict.summary()}")
    if promote:
        _promote(engine)
    return verdict.summary()


@app.function(image=gate_image, gpu="L40S", volumes={"/engines": engines}, timeout=1800)
def measure_previews(engine: str = "int8-base", runs: int = 6) -> dict:
    """What live previews cost (docs/frontend-rebuild-prompt.md, decision 22).

    Renders the same prompts through the serving code with previews off and on,
    warm, and reports the median denoise time of each; the budget is a few
    percent. Returns one prompt's preview frames too, to judge how they look.
    """
    import statistics

    sys.path.insert(0, "/root/inference")
    from pipelines import Serving, TensorRTBackend
    from schemas import GenerationParams, Variant

    sys.path.insert(0, "/root/pipelines")
    import adherence

    backend = TensorRTBackend(Path("/engines"), max_resident=1)
    variant = Variant.model_construct(id=engine, label=engine)
    prompts = adherence.EVAL_PROMPTS[:runs]

    def run(prompt: str, preview: bool, sink=None):
        params = GenerationParams(prompt=prompt, variant_id=engine, steps=30, guidance=6.5, seed=20261016, preview=preview)
        return backend.generate(variant, Serving(engine=engine), params, sink or (lambda _event: None))

    run(prompts[0], False)  # warm: engines resident, previewer loaded below
    run(prompts[0], True)
    off = [run(prompt, False).denoise_ms for prompt in prompts]
    on = [run(prompt, True).denoise_ms for prompt in prompts]
    frames: list = []
    final = run(prompts[1], True, lambda event: event.get("type") == "preview" and frames.append(event))
    median_off, median_on = statistics.median(off), statistics.median(on)
    report = {
        "engine": engine,
        "denoiseMsOff": median_off,
        "denoiseMsOn": median_on,
        "overheadPercent": round(100 * (median_on - median_off) / median_off, 2),
        "previews": [{"step": f["step"], "bytes": len(f["image"]) * 3 // 4} for f in frames],
        "frames": [f["image"] for f in frames] + [final.image_url],
    }
    print({k: v for k, v in report.items() if k != "frames"}, flush=True)
    return report


@app.local_entrypoint()
def previews_report(engine: str = "int8-base", out: str = "previews-out") -> None:
    """Run measure_previews and write a contact sheet of the preview frames."""
    import base64
    import io
    import json
    import pathlib

    from PIL import Image

    report = measure_previews.remote(engine=engine)
    target = pathlib.Path(out)
    target.mkdir(parents=True, exist_ok=True)
    images = [Image.open(io.BytesIO(base64.b64decode(url.split(",", 1)[1]))).convert("RGB").resize((256, 256)) for url in report.pop("frames")]
    sheet = Image.new("RGB", (256 * len(images), 256))
    for index, image in enumerate(images):
        sheet.paste(image, (256 * index, 0))
    sheet.save(target / f"{engine}-previews.png")
    (target / f"{engine}-previews.json").write_text(json.dumps(report, indent=2))
    print(json.dumps(report, indent=2))


@app.function(image=sr_build_image, gpu="L40S", volumes={"/engines": engines}, timeout=3600)
def build_upscaler(promote: bool = False) -> None:
    """Upscale's super-resolution engine: Real-ESRGAN x2plus (inference/esrgan.py)
    as an fp16 TensorRT engine, staged in /engines/.realesrgan-x2.incoming.

    One dynamic profile, 64 to 1536 px a side, so any image Upscale accepts runs
    through it; opt is the 1024 square. Staged, not promoted: upscale_report
    judges it first, and promote_bundle swaps it in.
        modal run serverless/modal_build.py::build_upscaler
    """
    import json
    import shutil
    import urllib.request

    import torch

    sys.path.insert(0, "/root/inference")
    sys.path.insert(0, "/root/pipelines")
    import esrgan
    from build_engines import _build_engine

    weights = Path("/tmp/RealESRGAN_x2plus.pth")
    # nosemgrep: python.lang.security.audit.dynamic-urllib-use-detected.dynamic-urllib-use-detected -- a constant https URL, the file then checked against its sha256
    urllib.request.urlretrieve(esrgan.WEIGHTS_URL, weights)
    model = esrgan.build_model().eval().cuda()
    esrgan.load_weights(model, weights)  # refuses anything but the pinned file

    onnx_dir = Path("/tmp/onnx-sr")
    onnx_dir.mkdir(parents=True, exist_ok=True)
    onnx_path = onnx_dir / "sr.onnx"
    with torch.inference_mode():
        torch.onnx.export(
            model, (torch.rand(1, 3, 1024, 1024, device="cuda"),), str(onnx_path),
            input_names=["image"], output_names=["upscaled"],
            dynamic_axes={"image": {2: "height", 3: "width"}, "upscaled": {2: "height2", 3: "width2"}},
            opset_version=17,
            dynamo=False,  # the TorchScript exporter, as every other export here; dynamo needs onnxscript
        )

    staging = Path("/engines") / staged_name(esrgan.BUNDLE)
    if staging.exists():
        shutil.rmtree(staging)
    staging.mkdir(parents=True)
    _build_engine(onnx_path, staging / "sr.plan", "fp16",
                  profiles={"image": ((1, 3, 64, 64), (1, 3, 1024, 1024), (1, 3, 1536, 1536))})
    (staging / "metadata.json").write_text(json.dumps({
        "engine": esrgan.BUNDLE, "model": "RealESRGAN_x2plus", "scale": esrgan.SCALE, "precision": "fp16",
        "weights": esrgan.WEIGHTS_URL, "sha256": esrgan.WEIGHTS_SHA256, "licence": "BSD-3-Clause",
    }, indent=2))
    engines.commit()
    print(f"[build] staged {esrgan.BUNDLE} at {staging}", flush=True)
    if promote:
        _promote(esrgan.BUNDLE)


@app.function(image=gate_image, volumes={"/engines": engines}, timeout=600)
def promote_bundle(engine: str) -> None:
    """Swap a staged bundle in once it has been judged:
        modal run serverless/modal_build.py::promote_bundle --engine realesrgan-x2
    """
    engines.reload()
    _promote(engine)


@app.function(image=gate_image, gpu="L40S", volumes={"/engines": engines}, timeout=3600)
def measure_upscale(images: list, engine: str = "int8-base", strengths: str = "0,0.15,0.25", seed: int = 7,
                    guidance: float = 6.5, staged: bool = True) -> list:
    """What Upscale 2x costs and looks like (decision 23), on real images.

    `images` is a list of {"id", "png", "prompt"}. Each runs through the serving
    code's upscale, warm, at every strength (0 is super-resolution alone), and
    comes back as PNG with its timing and UNet calls: the numbers the price comes
    from, and the pictures the strength is chosen by. `staged` judges the staged
    super-resolution engine rather than the live one.
    """
    import base64

    sys.path.insert(0, "/root/inference")
    import esrgan
    from pipelines import Serving, TensorRTBackend
    from schemas import UpscaleParams, Variant
    from trt_runtime import TRTEngine

    engines.reload()
    backend = TensorRTBackend(Path("/engines"), max_resident=1)
    if staged:
        backend._sr = TRTEngine(Path("/engines") / staged_name(esrgan.BUNDLE) / "sr.plan")
    variant = Variant.model_construct(id=engine, label=engine)
    results, warmed = [], False
    for item in images:
        data_url = "data:image/png;base64," + base64.b64encode(item["png"]).decode()
        for strength in (float(s) for s in strengths.split(",")):
            params = UpscaleParams(image=data_url, prompt=item["prompt"], variant_id=engine, seed=seed,
                                   strength=strength, guidance=guidance)
            if not warmed:
                backend.upscale(variant, Serving(engine=engine), params, lambda _event: None)
                warmed = True
            out = backend.upscale(variant, Serving(engine=engine), params, lambda _event: None)
            stats = {k: v for k, v in out.items() if k != "image_url"}
            results.append({"id": item["id"], "strength": strength, **stats,
                            "png": base64.b64decode(out["image_url"].split(",", 1)[1])})
            print(item["id"], strength, stats, flush=True)
    return results


def _sharpness(image) -> float:
    """Mean absolute Laplacian of the luminance: fine detail, the thing an upscale adds."""
    import numpy
    from PIL import ImageFilter

    edges = image.convert("L").filter(ImageFilter.Kernel((3, 3), (0, 1, 0, 1, -4, 1, 0, 1, 0), 1, 128))
    return float(numpy.abs(numpy.asarray(edges, dtype=numpy.float64) - 128).mean())


def _fidelity(source, upscaled) -> float:
    """PSNR between the source and the upscale taken back down to the source's
    size. An upscale may add detail; it may not move, add or recolour anything
    the source shows, and that shows here as a low number."""
    import numpy
    from PIL import Image

    down = upscaled.resize(source.size, Image.BOX)
    a = numpy.asarray(source, dtype=numpy.float64)
    b = numpy.asarray(down, dtype=numpy.float64)
    return float(10 * numpy.log10(255 ** 2 / max(((a - b) ** 2).mean(), 1e-9)))


@app.local_entrypoint()
def upscale_report(images: str, out: str = "upscale-out", engine: str = "int8-base",
                   strengths: str = "0,0.15,0.25", guidance: float = 6.5, staged: bool = True) -> None:
    """Judge Upscale on real renders: comma-separated PNGs, each with the .json
    web/scripts/media/stills.mts writes beside it (for its prompt).

    Writes every result, report.json (timing, UNet calls, sharpness and fidelity
    per image and strength, against Lanczos) and one crop sheet per image:
    Lanczos, then each strength, at the same 512 px crop of the 2x image.
        modal run serverless/modal_build.py::upscale_report --images a.png,b.png --out upscale-gate
    """
    import json
    import pathlib

    from PIL import Image

    items = []
    for path in images.split(","):
        png = pathlib.Path(path)
        meta = json.loads(png.with_suffix(".json").read_text())
        items.append({"id": f"{meta['shot']}-{meta['seed']}", "png": png.read_bytes(), "prompt": meta["prompt"],
                      "path": str(png)})
    results = measure_upscale.remote(images=[{k: v for k, v in item.items() if k != "path"} for item in items],
                                     engine=engine, strengths=strengths, guidance=guidance, staged=staged)
    target = pathlib.Path(out)
    target.mkdir(parents=True, exist_ok=True)
    report = []
    for item in items:
        source = Image.open(item["path"]).convert("RGB")
        lanczos = source.resize((source.width * 2, source.height * 2), Image.LANCZOS)
        row = [("lanczos", lanczos)]
        report.append({"id": item["id"], "strength": "lanczos", "sharpness": round(_sharpness(lanczos), 3),
                       "fidelity": round(_fidelity(source, lanczos), 2)})
        for result in (r for r in results if r["id"] == item["id"]):
            path = target / f"{item['id']}-s{result['strength']}.png"
            path.write_bytes(result.pop("png"))
            image = Image.open(path).convert("RGB")
            row.append((f"s{result['strength']}", image))
            report.append({**result, "sharpness": round(_sharpness(image), 3),
                           "fidelity": round(_fidelity(source, image), 2)})
        # The crop: the centre 512 px square of the 2x image, the same for every column.
        box = (lanczos.width // 2 - 256, lanczos.height // 2 - 256, lanczos.width // 2 + 256, lanczos.height // 2 + 256)
        sheet = Image.new("RGB", (512 * len(row), 512))
        for index, (_label, image) in enumerate(row):
            sheet.paste(image.crop(box), (512 * index, 0))
        sheet.save(target / f"{item['id']}-crops.jpg", quality=92)
    (target / "report.json").write_text(json.dumps(report, indent=2))
    for line in report:
        print(line)
