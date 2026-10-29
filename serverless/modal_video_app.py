"""The video serving plane: async jobs on a scale-to-zero H200.

Gate items 1 and 3 of `docs/video-launch-prompt.md` section 13 - a served app
with a catalog entry, and the measured metrics in it. Items 2, 4 and 5 are not
here, and the catalog (`inference/video.yaml`) says why in its header.

WHY ASYNC. A clip is 48 seconds of H200 and the launch doc's decision 9 is
"scale to zero, async jobs". `submit` spawns and returns a Modal call id at
once; the caller polls `status`. Nothing about video fits inside a web request,
and Vercel's body and duration limits would reject the MP4 even if it did.

WHY THIS WRITES TO A VOLUME. Section 9.1 wants the clip PUT straight to R2 with
a presigned URL, so it never passes through the web tier. There is no R2 secret
on this account yet, so `render` takes an optional `put_url` and uses it when
given; without one it writes to the clips Volume and returns the path. The
shape is the contract's; only the destination is provisional.

WHAT IT SERVES. Cinema T2V at 1280x720 only - Wan 2.2 A14B with the
Wan2.2-Lightning Seko-V2.0 4-step distillation, as two FP8 expert plans. I2V
and 720x1280 are not exported, and Quick (TI2V-5B) does not exist at all.
"""

from __future__ import annotations

import os

import modal

app = modal.App("fastdiff-video-inference")

hf_cache = modal.Volume.from_name("fastdiff-hunyuan-hf-cache",
                                  create_if_missing=True)
clips = modal.Volume.from_name("fastdiff-video-clips", create_if_missing=True)
engines = modal.Volume.from_name("fastdiff-video-engines",
                                 create_if_missing=True)
onnx_cache = modal.Volume.from_name("fastdiff-video-onnx",
                                    create_if_missing=True)

HF_SECRET = modal.Secret.from_name("huggingface-secret")

# The TensorRT runtime and the frame writers in one image, derived from the
# build image so the TensorRT, torch and diffusers versions that produced the
# plans are the ones that run them. A plan is bound to its build environment far
# more tightly than to its caller.
serve_image = (
    modal.Image.from_registry("nvcr.io/nvidia/tensorrt:24.12-py3")
    .apt_install("libgl1", "libglib2.0-0")
    .pip_install(
        "torch>=2.8,<2.10",
        "torchvision",
        "diffusers>=0.41",
        "transformers>=4.57,<5.15",
        "accelerate>=1.0",
        "sentencepiece>=0.2",
        "protobuf>=4.25",
        "safetensors>=0.4",
        "huggingface_hub>=0.26",
        "ftfy",
        "peft>=0.14",
        "pillow>=10.3",
        "opencv-python-headless",
        "imageio-ffmpeg>=0.5",
        "imageio>=2.34",
        "numpy",
        "pyyaml",
        "requests",
        extra_index_url="https://download.pytorch.org/whl/cu128",
    )
    .env({
        "HF_HOME": "/cache/hf",
        "PYTHONPATH": "/root/pipelines:/root/inference",
        "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True",
    })
    .add_local_dir("pipelines", "/root/pipelines", copy=True)
    .add_local_dir("inference", "/root/inference", copy=True)
)

# The catalog without the GPU stack, as modal_app.py does for the image planes.
# Listing what is servable should not pull a 10 GB TensorRT image: the first
# version of this ran the catalog on `serve_image` and the endpoint cold-started
# for minutes before failing on a missing fastapi.
catalog_image = (
    modal.Image.debian_slim(python_version="3.12")
    .pip_install("fastapi[standard]", "pyyaml")
    .add_local_dir("inference", "/root/inference", copy=True)
)

MAX_MEMORY_MIB = 344_000


@app.function(
    image=serve_image,
    secrets=[HF_SECRET],
    gpu="H200",
    volumes={"/cache/hf": hf_cache, "/clips": clips,
             "/engines": engines, "/onnx": onnx_cache},
    memory=MAX_MEMORY_MIB,
    cpu=16.0,
    # Zero, per launch decision 9. A warm H200 is about $96 a day whether or not
    # anyone generates, and a clip is 48 s of it - the economics only work scaled
    # to zero. The cost is a cold start, which is why it is measured and
    # surfaced rather than hidden: the engines alone take a couple of minutes to
    # deserialize from the Volume.
    min_containers=0,
    max_containers=1,
    scaledown_window=300,
    timeout=3600,
)
def render(job_id: str, prompt: str, variant: str = "cinema-t2v-720p",
           seed: int = 0, put_url: str = "", poster_put_url: str = "") -> dict:
    """Render one clip. Spawned by `submit`, never called in a web request.

    Returns the job's metrics and where the clip landed. Raises rather than
    returning a half-result: a caller that debited credit needs a definite
    outcome, and the reconcile sweep in section 9.1 step 5 treats an exception
    as a refundable failure.
    """
    import json
    import pathlib
    import sys
    import time

    import torch
    import yaml

    sys.path.insert(0, "/root/pipelines")
    sys.path.insert(0, "/root/inference")
    from trt_runtime import free_engines, load_engines_sharing_scratch

    from video_engines import WAN22_A14B, EngineTransformer

    from diffusers import (AutoencoderKLWan, FlowMatchEulerDiscreteScheduler,
                           WanPipeline)

    started = time.perf_counter()
    catalog = yaml.safe_load(
        pathlib.Path("/root/inference/video.yaml").read_text())
    spec_row = next((v for v in catalog["variants"] if v["id"] == variant), None)
    if spec_row is None:
        raise ValueError(
            f"no variant {variant!r} in the catalog; have "
            f"{[v['id'] for v in catalog['variants']]}")

    spec = WAN22_A14B
    engines_dir = pathlib.Path("/engines")
    onnx_root = pathlib.Path("/onnx")
    loaded: dict = {}
    for role in ("high_noise", "low_noise"):
        stem = spec_row["plans"][role]
        plan = engines_dir / f"{stem}.plan"
        dims_path = onnx_root / stem / "dims.json"
        if not plan.exists():
            raise FileNotFoundError(
                f"no plan at {plan}; the catalog names it but the engines "
                f"Volume does not have it")
        if not dims_path.exists():
            raise FileNotFoundError(f"no dims.json at {dims_path}")
        loaded[role] = (plan, json.loads(dims_path.read_text()))
        # Printed beside every render, because a serving plane that reads a
        # stale plan is otherwise undetectable - this phase lost an afternoon to
        # exactly that.
        print(f"[serve] {role}: {plan.name} "
              f"({plan.stat().st_size // (1 << 20)} MiB)", flush=True)

    _, channels, latent_f, latent_h, latent_w = loaded["high_noise"][1]["latent"]
    height = latent_h * spec.vae_spatial_downsample
    width = latent_w * spec.vae_spatial_downsample
    frames = (latent_f - 1) * spec.vae_temporal_downsample + 1
    if (height, width, frames) != (spec_row["height"], spec_row["width"],
                                   spec_row["frames"]):
        raise ValueError(
            f"the plan is built for {width}x{height}/{frames}f but the catalog "
            f"advertises {spec_row['width']}x{spec_row['height']}/"
            f"{spec_row['frames']}f. Serving the mismatch would bill for a "
            f"clip nobody asked for.")

    load_start = time.perf_counter()
    pipe = WanPipeline.from_pretrained(
        catalog["base_model"], torch_dtype=torch.bfloat16,
        vae=AutoencoderKLWan.from_pretrained(
            catalog["base_model"], subfolder="vae", torch_dtype=torch.float32))

    # Nothing is fused here: the plans ARE the distilled transformers, fused at
    # export. What the pipeline still has to supply is the VAE, the text encoder
    # and a scheduler configured the way the distillation expects - Lightning's
    # own workflow samples euler at shift 5.0, while this checkpoint ships
    # UniPCMultistepScheduler at flow_shift 3.0. That is not a tuning
    # preference: at four steps the shift decides where every step lands, and
    # the default produced a sharp, nearly static clip.
    pipe.scheduler = FlowMatchEulerDiscreteScheduler(
        num_train_timesteps=1000, shift=float(spec_row["shift"]),
        use_dynamic_shifting=False)

    real = (pipe.transformer, pipe.transformer_2)
    pipe.transformer = None
    pipe.transformer_2 = None
    del real

    import gc

    gc.collect()
    torch.cuda.empty_cache()

    # One activation buffer for both experts: each asks for 63.1 GiB on top of
    # 25.4 GiB of weights, so independent contexts need ~177 GiB on a 139.8 GiB
    # card. They never run at the same time - the loop picks one per step by
    # timestep - so sharing is correct as well as necessary.
    engine_map = load_engines_sharing_scratch(
        [loaded["high_noise"][0], loaded["low_noise"][0]],
        labels=["high", "low"])
    shims = {
        role: EngineTransformer(engine_map[key], spec, loaded[role][1],
                                device="cuda", dtype=torch.float16,
                                expert=role)
        for role, key in (("high_noise", "high"), ("low_noise", "low"))
    }
    pipe.transformer = shims["high_noise"]
    pipe.transformer_2 = shims["low_noise"]
    pipe.to("cuda")
    if hasattr(pipe.vae, "enable_tiling"):
        pipe.vae.enable_tiling()
    load_seconds = time.perf_counter() - load_start
    print(f"[serve] loaded in {load_seconds:.0f}s", flush=True)

    generator = torch.Generator("cuda").manual_seed(
        seed or int.from_bytes(os.urandom(4), "big"))
    denoise_start = time.perf_counter()
    latents = pipe(prompt=prompt, height=height, width=width,
                   num_frames=frames,
                   num_inference_steps=int(spec_row["steps"]),
                   guidance_scale=float(spec_row["guidance"]),
                   guidance_scale_2=float(spec_row["guidance"]),
                   generator=generator, output_type="latent").frames
    denoise_seconds = time.perf_counter() - denoise_start
    calls = {r: s.calls for r, s in shims.items()}
    if not all(calls.values()):
        raise RuntimeError(
            f"expert split degenerate: {calls}. One plan ran the whole "
            f"trajectory, which is not the model.")

    # The engines hold ~114 GiB and are idle from here, and the VAE cannot
    # decode beside them. Released and measured, not assumed.
    pipe.transformer = None
    pipe.transformer_2 = None
    shims.clear()
    freed = free_engines(engine_map, label="wan experts")
    gc.collect()
    torch.cuda.empty_cache()

    decode_start = time.perf_counter()
    video = _decode(pipe, latents)
    decode_seconds = time.perf_counter() - decode_start

    where = pathlib.Path(f"/clips/serve/{job_id}")
    where.mkdir(parents=True, exist_ok=True)
    mp4 = where / "clip.mp4"
    poster = where / "poster.png"
    _write_mp4(video, mp4, fps=int(spec_row["fps"]))
    _write_poster(video, poster)
    clips.commit()

    uploaded = {}
    for url, path, kind in ((put_url, mp4, "clip"),
                            (poster_put_url, poster, "poster")):
        if not url:
            continue
        uploaded[kind] = _put(url, path)

    total = time.perf_counter() - started
    rate = float(spec_row["registry"]["gpu_cost_rate_usd_per_hour"])
    out = {
        "job_id": job_id, "variant": variant, "prompt": prompt,
        "width": width, "height": height, "frames": frames,
        "fps": spec_row["fps"], "steps": spec_row["steps"],
        "seed": generator.initial_seed(),
        "transformer_calls": calls,
        "load_seconds": round(load_seconds, 1),
        "denoise_seconds": round(denoise_seconds, 1),
        "decode_seconds": round(decode_seconds, 1),
        "total_seconds": round(total, 1),
        # Billed on the render, not the cold start: a caller priced the clip
        # before the container existed, and making them pay for our scheduling
        # would make the price depend on how recently somebody else generated.
        "gpu_seconds_billable": round(denoise_seconds + decode_seconds, 1),
        "gpu_cost_usd": round((denoise_seconds + decode_seconds) / 3600 * rate, 4),
        "cold": load_seconds > 60.0,
        "freed_gib": freed.get("freed_gib"),
        "clip": str(mp4), "poster": str(poster), "uploaded": uploaded,
    }
    print("[serve] " + json.dumps(out, indent=2), flush=True)
    return out


def _decode(pipe, latents):
    """WanPipeline's own decode, under no_grad.

    Copied from diffusers rather than approximated so a served clip matches the
    reference's VAE exactly. `no_grad` is not a precaution: without it the VAE
    retains a graph over 21 latent frames and every tile, and 3.9 GiB becomes
    137 GiB.
    """
    import torch

    vae = pipe.vae
    with torch.no_grad():
        latents = latents.to(vae.device, dtype=vae.dtype)
        z = vae.config.z_dim
        mean = (torch.tensor(vae.config.latents_mean)
                .view(1, z, 1, 1, 1).to(latents.device, latents.dtype))
        std = (1.0 / torch.tensor(vae.config.latents_std)
               .view(1, z, 1, 1, 1).to(latents.device, latents.dtype))
        video = vae.decode(latents / std + mean, return_dict=False)[0]
        frames = pipe.video_processor.postprocess_video(video, output_type="np")
    return frames[0] if getattr(frames, "ndim", 0) == 5 else frames


def _write_mp4(video, path, fps: int) -> None:
    import imageio
    import numpy as np

    arr = np.asarray(video)
    if arr.dtype != np.uint8:
        hi = float(arr.max())
        arr = np.clip(arr * (255.0 if hi <= 1.0 else 1.0), 0, 255).astype("uint8")
    # yuv420p and an even width/height, or the file will not play in Safari.
    imageio.mimwrite(str(path), arr, fps=fps, codec="libx264",
                     output_params=["-pix_fmt", "yuv420p"])


def _write_poster(video, path) -> None:
    import numpy as np
    from PIL import Image

    arr = np.asarray(video)
    frame = arr[0]
    if frame.dtype != np.uint8:
        hi = float(frame.max())
        frame = np.clip(frame * (255.0 if hi <= 1.0 else 1.0), 0,
                        255).astype("uint8")
    Image.fromarray(frame).save(path)


def _put(url: str, path) -> dict:
    """PUT one file to a presigned URL, reporting the status rather than raising.

    A failed upload is not a failed render: the clip exists on the Volume and
    the caller can retry the transfer. Conflating the two would refund a
    generation that succeeded.
    """
    import requests

    data = path.read_bytes()
    try:
        r = requests.put(url, data=data, timeout=300)
        return {"status": r.status_code, "bytes": len(data),
                "ok": 200 <= r.status_code < 300}
    except Exception as exc:  # noqa: BLE001
        return {"error": str(exc)[:200], "bytes": len(data), "ok": False}


@app.function(image=catalog_image, cpu=0.25, memory=512, timeout=60)
def submit(job_id: str, prompt: str, variant: str = "cinema-t2v-720p",
           seed: int = 0, put_url: str = "", poster_put_url: str = "") -> dict:
    """Spawn a render and return at once with its call id. Section 9.1 step 2."""
    call = render.spawn(job_id=job_id, prompt=prompt, variant=variant,
                        seed=seed, put_url=put_url,
                        poster_put_url=poster_put_url)
    return {"job_id": job_id, "call_id": call.object_id, "variant": variant,
            "state": "queued"}


@app.function(image=catalog_image, cpu=0.25, memory=512, timeout=60)
def status(call_id: str, timeout: int = 0) -> dict:
    """Where a spawned render has got to. Section 9.1 step 6 polls this.

    `timeout=0` returns immediately, which is what a polling client wants; the
    reconcile sweep uses the same call to decide whether a job past its deadline
    is still alive.
    """
    call = modal.FunctionCall.from_id(call_id)
    try:
        return {"call_id": call_id, "state": "succeeded",
                "result": call.get(timeout=timeout)}
    except TimeoutError:
        return {"call_id": call_id, "state": "running"}
    except Exception as exc:  # noqa: BLE001
        return {"call_id": call_id, "state": "failed",
                "error": str(exc)[:500]}


@app.function(image=catalog_image, cpu=0.25, memory=512,
              scaledown_window=300, timeout=60)
@modal.asgi_app()
def catalog():
    """The catalog without a GPU, as the image planes have.

    A CPU endpoint so the studio can list what is servable, its sizes, tasks and
    frame count, without waking an H200. Gate item 1.
    """
    import pathlib

    import yaml
    from fastapi import FastAPI

    web = FastAPI()
    doc = yaml.safe_load(pathlib.Path("/root/inference/video.yaml").read_text())

    @web.get("/variants")
    def variants() -> dict:
        return {
            "base": doc["base_label"],
            "base_model": doc["base_model"],
            "licences": doc["licences"],
            "max_resident": doc["max_resident"],
            "variants": [
                {
                    "id": v["id"], "label": v["label"],
                    "precision": v["precision"], "task": v["task"],
                    "distillation": v.get("distillation"),
                    "blurb": v["blurb"],
                    "width": v["width"], "height": v["height"],
                    "frames": v["frames"], "fps": v["fps"],
                    "steps": v["steps"],
                    "metrics": v["registry"],
                }
                for v in doc["variants"]
            ],
        }

    @web.get("/healthz")
    def healthz() -> dict:
        return {"ok": True, "variants": len(doc["variants"])}

    return web
