"""Media production on Modal: the frames behind the site's motion
(docs/frontend-rebuild-prompt.md, section 18.4).

Everything here drives the *serving* engines through inference/ code, so every
frame is something a customer's request would have made. Nothing uses
diffusers. Frames come back to the machine that ran the entrypoint; encoding,
posters and the manifest happen there (web/scripts/media/).

  # A Resolve clip: every real denoise step of one generation
  modal run serverless/modal_media.py::resolve --id hero-1 --prompt "..." --seed 20261019 \\
      --out web/.media-work

  # Seed loops (18.4.2) and concept morphs (18.4.3) for shots in shots.json, every
  # candidate in its own container, all at once
  modal run serverless/modal_media.py::loop --shots F1,F5,F9 --candidates 2 --out web/.media-work

Stop the app when a batch is done; it bills while warm.
"""

from __future__ import annotations

import sys
from pathlib import Path

import modal

sys.path.insert(0, str(Path(__file__).resolve().parent))  # import sibling modal_app
from modal_app import engines, serve_image  # noqa: E402 - needs the sys.path insert above
from modal_flux_app import serve_image as flux_serve_image  # noqa: E402

app = modal.App("centshot-media")
media_image = serve_image.add_local_python_source("modal_app", "modal_flux_app")
# FLUX runs on its own image (TRT 10.7 and torch for T5), as it does in serving.
flux_media_image = flux_serve_image.add_local_python_source("modal_app", "modal_flux_app")

#: FLUX.1-schnell, as Sharp runs it: its serving engine, four steps, no guidance.
FLUX_VARIANT, FLUX_ENGINE = "bf16-schnell", "bf16-schnell-1024"

NEGATIVE = "text, letters, watermark, logo, signature, blurry, low quality, deformed, extra fingers, distorted face, oversaturated"


@app.function(image=media_image, gpu="L40S", volumes={"/engines": engines}, timeout=1800)
def resolve_frames(prompt: str, seed: int, variant: str = "int8-base", steps: int = 30, guidance: float = 6.5,
                   width: int = 1024, height: int = 1024, negative_prompt: str = NEGATIVE) -> dict:
    """Every real step of one generation, decoded two ways (18.4.1), plus its timing.

    - noise: the scaled model input x_t / sqrt(sigma^2 + 1) -- literally noise at
      first -- decoded with the full VAE engine.
    - forming: the engine's predicted clean image x_t - sigma * eps at that step.

    Timing comes from separate, uninstrumented warm runs of the same request, so
    the clip plays at the speed a customer gets, not the speed of a run that is
    also decoding thirty frames.
    """
    import io
    import statistics

    import torch
    from PIL import Image

    sys.path.insert(0, "/root/inference")
    from pipelines import VAE_SCALE, Serving, TensorRTBackend, _tensor_to_image
    from schemas import GenerationParams, Variant

    backend = TensorRTBackend(Path("/engines"), max_resident=1)
    record = Variant.model_construct(id=variant, label=variant)
    serving = Serving(engine=variant)
    params = GenerationParams(prompt=prompt, negative_prompt=negative_prompt, variant_id=variant, steps=steps,
                              guidance=guidance, seed=seed, width=width, height=height)
    quiet = lambda _event: None  # noqa: E731

    backend.generate(record, serving, params, quiet)  # cold load
    clean = [backend.generate(record, serving, params, quiet) for _ in range(3)]
    denoise_ms = statistics.median(run.denoise_ms for run in clean)
    vae_ms = statistics.median(run.vae_ms for run in clean)

    bundle = backend._cache[variant]
    captured: list = []

    def keep(i, latents, noise, sigma):
        captured.append((latents.detach().clone(), noise.detach().clone(), float(sigma)))

    backend.on_step = keep
    final = backend.generate(record, serving, params, quiet)
    backend.on_step = None

    def jpeg(image_t) -> bytes:
        buffer = io.BytesIO()
        _tensor_to_image(image_t).save(buffer, format="JPEG", quality=95)
        return buffer.getvalue()

    noise_frames, forming_frames = [], []
    with torch.inference_mode():
        for latents, noise, sigma in captured:
            scaled = latents / ((sigma**2 + 1) ** 0.5)
            predicted = latents - sigma * noise
            noise_frames.append(jpeg(bundle.vae.infer({"latent": (scaled / VAE_SCALE).half()})["images"]))
            forming_frames.append(jpeg(bundle.vae.infer({"latent": (predicted / VAE_SCALE).half()})["images"]))

    raw = final.image_url.split(",", 1)[1]
    import base64

    final_png = base64.b64decode(raw)
    final_jpeg = io.BytesIO()
    Image.open(io.BytesIO(final_png)).convert("RGB").save(final_jpeg, format="JPEG", quality=95)
    return {
        "denoiseMs": denoise_ms,
        "vaeMs": vae_ms,
        "steps": steps,
        "noise": noise_frames,
        "forming": forming_frames,
        "final": final_jpeg.getvalue(),
        "finalPng": final_png,
    }


@app.local_entrypoint()
def resolve(id: str, prompt: str, seed: int, variant: str = "int8-base", mode: str = "fast", steps: int = 30,
            width: int = 1024, height: int = 1024, out: str = "web/.media-work") -> None:
    """Capture a Resolve clip's frames into <out>/<id>/ for web/scripts/media/resolve.mts to encode."""
    import json

    result = resolve_frames.remote(prompt=prompt, seed=seed, variant=variant, steps=steps, width=width, height=height)
    target = Path(out) / id
    for look in ("noise", "forming"):
        folder = target / look
        folder.mkdir(parents=True, exist_ok=True)
        for index, frame in enumerate(result[look]):
            (folder / f"f_{index:03d}.jpg").write_bytes(frame)
        (folder / f"f_{len(result[look]):03d}.jpg").write_bytes(result["final"])
    (target / "final.png").write_bytes(result["finalPng"])
    (target / "meta.json").write_text(json.dumps({
        "id": id, "prompt": prompt, "negativePrompt": NEGATIVE, "seed": seed, "variantId": variant, "mode": mode,
        "steps": steps, "guidance": 6.5, "width": width, "height": height,
        "denoiseMs": result["denoiseMs"], "vaeMs": result["vaeMs"],
    }, indent=2))
    print(f"{id}: {steps} steps + final, denoise {result['denoiseMs']} ms, vae {result['vaeMs']} ms -> {target}")


@app.function(image=flux_media_image, gpu="L40S", volumes={"/engines": engines}, timeout=1800)
def flux_resolve_frames(prompt: str, seed: int, width: int = 1024, height: int = 1024, steps: int = 4) -> dict:
    """A Sharp (FLUX.1-schnell) generation's every real step, decoded both ways
    with FLUX's own VAE, as resolve_frames does for SDXL: `noise` decodes x_t,
    `forming` decodes x_t - sigma * v, the clean image a flow-matching step
    predicts. Timing from uninstrumented warm runs, text encoding included."""
    import base64
    import io
    import statistics

    import torch
    from PIL import Image

    sys.path.insert(0, "/root/inference")
    from flux_pipelines import FluxTensorRTBackend
    from flux_runtime import unpack_latents
    from pipelines import Serving, _tensor_to_image
    from schemas import GenerationParams, Variant

    backend = FluxTensorRTBackend(Path("/engines"), max_resident=1)
    record = Variant.model_construct(id=FLUX_VARIANT, label=FLUX_VARIANT)
    serving = Serving(engine=FLUX_ENGINE)
    params = GenerationParams(prompt=prompt, negative_prompt="", variant_id=FLUX_VARIANT, steps=steps, guidance=0,
                              seed=seed, width=width, height=height)
    quiet = lambda _event: None  # noqa: E731
    backend.generate(record, serving, params, quiet)  # cold load
    clean = [backend.generate(record, serving, params, quiet) for _ in range(3)]
    denoise_ms = statistics.median(run.denoise_ms + run.text_encode_ms for run in clean)
    vae_ms = statistics.median(run.vae_ms for run in clean)

    bundle = backend._cache[FLUX_VARIANT]
    captured: list = []
    backend.on_step = lambda i, packed, velocity, sigma: captured.append(
        (packed.detach().clone(), velocity.detach().clone(), float(sigma)))
    final = backend.generate(record, serving, params, quiet)
    backend.on_step = None

    downsample = backend._cfg(bundle, "vae_downsample")
    scale, shift = backend._cfg(bundle, "vae_scale"), backend._cfg(bundle, "vae_shift")

    def jpeg(packed) -> bytes:
        latents = unpack_latents(packed, height, width, downsample)
        image_t = bundle.vae.infer({"latent": (latents / scale) + shift})["images"]
        buffer = io.BytesIO()
        _tensor_to_image(image_t).save(buffer, format="JPEG", quality=95)
        return buffer.getvalue()

    noise_frames, forming_frames = [], []
    with torch.inference_mode():
        for packed, velocity, sigma in captured:
            noise_frames.append(jpeg(packed))
            forming_frames.append(jpeg((packed.float() - sigma * velocity.float()).to(packed.dtype)))

    final_png = base64.b64decode(final.image_url.split(",", 1)[1])
    final_jpeg = io.BytesIO()
    Image.open(io.BytesIO(final_png)).convert("RGB").save(final_jpeg, format="JPEG", quality=95)
    return {"denoiseMs": denoise_ms, "vaeMs": vae_ms, "steps": steps, "noise": noise_frames,
            "forming": forming_frames, "final": final_jpeg.getvalue(), "finalPng": final_png}


@app.local_entrypoint()
def flux_resolve(id: str, prompt: str, seed: int, out: str = "web/.media-work/resolve") -> None:
    """Capture a Sharp Resolve's frames into <out>/<id>/ for resolve.mts, in the layout resolve() writes."""
    import json

    result = flux_resolve_frames.remote(prompt=prompt, seed=seed)
    target = Path(out) / id
    for look in ("noise", "forming"):
        folder = target / look
        folder.mkdir(parents=True, exist_ok=True)
        for index, frame in enumerate(result[look]):
            (folder / f"f_{index:03d}.jpg").write_bytes(frame)
        (folder / f"f_{len(result[look]):03d}.jpg").write_bytes(result["final"])
    (target / "final.png").write_bytes(result["finalPng"])
    (target / "meta.json").write_text(json.dumps({
        "id": id, "prompt": prompt, "negativePrompt": "", "seed": seed, "variantId": FLUX_VARIANT, "mode": "sharp",
        "steps": result["steps"], "guidance": 0, "width": 1024, "height": 1024,
        "denoiseMs": result["denoiseMs"], "vaeMs": result["vaeMs"],
    }, indent=2))
    print(f"{id}: {result['steps']} steps + final, denoise {result['denoiseMs']} ms, vae {result['vaeMs']} ms -> {target}")


def _noise(seed: int, width: int, height: int, channels: int = 4, dtype=None):
    """The initial latent noise a generation at this seed and size starts from,
    exactly as the serving loop draws it (SDXL: 4 channels in fp16; FLUX: 16 in
    bf16)."""
    import torch

    gen = torch.Generator(device="cuda").manual_seed(int(seed))
    return torch.randn((1, channels, height // 8, width // 8), generator=gen, device="cuda",
                       dtype=dtype or torch.float16)


def _orbit(za, zb, zc, frames: int, radius: float):
    """Initial noises for a seed loop: a small circle around seed a's noise,
    z = sqrt(1 - r^2) z_a + r (cos t z_b + sin t z_c), over a full turn.

    Seamless by construction, and every frame's noise stays unit variance (the
    three are independent). The radius is how far the loop wanders: at 1 it is
    the great circle through b and c, which visits unrelated images -- the
    composition itself changes (round 1, 2026-10-17); even 0.35 reshapes an SDXL
    scene. At 0.12 the scene holds and breathes, which is what a seed loop is
    for (18.4.2), with the largest frame-to-frame jump about half of 0.35's.
    """
    import math

    centre = math.sqrt(1 - radius ** 2) * za
    for k in range(frames):
        theta = 2 * math.pi * k / frames
        yield centre + radius * (math.cos(theta) * zb + math.sin(theta) * zc)


def _jpeg(image_url: str) -> bytes:
    import base64
    import io

    from PIL import Image

    image = Image.open(io.BytesIO(base64.b64decode(image_url.split(",", 1)[1]))).convert("RGB")
    buffer = io.BytesIO()
    image.save(buffer, format="JPEG", quality=94)
    return buffer.getvalue()


@app.function(image=media_image, gpu="L40S", volumes={"/engines": engines}, timeout=3600)
def loop_frames(kind: str, prompts: list, seeds: list, variant: str = "int8-base", steps: int = 30,
                guidance: float = 6.5, width: int = 1024, height: int = 1024, frames: int = 96,
                per_transition: int = 24, negative_prompt: str = NEGATIVE, radius: float = 0.12,
                density: float = 2.0) -> dict:
    """Frames for an SDXL motion loop, each one a real generation on the serving engines.

    - seed-loop (18.4.2): one prompt; the initial noise orbits seed 0's noise,
      through seeds 1 and 2 (`_orbit`).
    - concept-morph (18.4.3): fixed noise; the prompt conditioning moves linearly
      from each keyframe prompt to the next and back to the first. It renders
      up to `density` times the frames it keeps, the extra ones where the
      picture jumps, and keeps the frames at equal visual distance
      (inference/morph.py), so no transition is a cut.

    Returns JPEG frames, the index of each key frame (morphs), every render it
    made (kept or not), and the summed warm GPU time: what the loop cost.
    """
    import torch

    sys.path.insert(0, "/root/inference")
    from pipelines import Serving, TensorRTBackend
    from schemas import GenerationParams, Variant

    backend = TensorRTBackend(Path("/engines"), max_resident=1)
    record = Variant.model_construct(id=variant, label=variant)
    serving = Serving(engine=variant)
    params = GenerationParams(prompt=prompts[0], negative_prompt=negative_prompt, variant_id=variant, steps=steps,
                              guidance=guidance, seed=int(seeds[0]), width=width, height=height)
    quiet = lambda _event: None  # noqa: E731
    backend.generate(record, serving, params, quiet)  # warm: engines resident
    bundle = backend._cache[variant]

    images, keys, gpu = [], [], 0.0

    def render() -> bytes:
        nonlocal gpu
        out = backend.generate(record, serving, params, quiet)
        gpu += (out.denoise_ms + out.vae_ms) / 1000.0
        return _jpeg(out.image_url)

    if kind == "seed-loop":
        za, zb, zc = (_noise(int(seed), width, height).float() for seed in seeds[:3])
        for z in _orbit(za, zb, zc, frames, radius):
            backend.initial_latents = z
            images.append(render())
        renders = len(images)
    elif kind == "concept-morph":
        import io

        import numpy
        from PIL import Image

        import morph

        backend.initial_latents = _noise(int(seeds[0]), width, height)
        embeds = [backend._encode(bundle, prompt, negative_prompt) for prompt in prompts]
        period = len(prompts)

        def conditioning_at(u: float) -> tuple:
            k = int(u) % period
            t = u - int(u)
            (a_seq, a_pool), (b_seq, b_pool) = embeds[k], embeds[(k + 1) % period]
            # Index 1 is the prompt; index 0 is the negative, the same for every key.
            seq, pool = a_seq.clone(), a_pool.clone()
            seq[1] = torch.lerp(a_seq[1].float(), b_seq[1].float(), t).to(a_seq.dtype)
            pool[1] = torch.lerp(a_pool[1].float(), b_pool[1].float(), t).to(a_pool.dtype)
            return seq, pool

        rendered: dict = {}  # blend position -> (JPEG, small RGB array for distances)

        def render_at(u: float) -> None:
            backend.conditioning = conditioning_at(u)
            frame = render()
            small = numpy.asarray(Image.open(io.BytesIO(frame)).convert("RGB").resize((128, 128)), dtype=numpy.float32)
            rendered[u] = (frame, small)

        def gaps(points: list) -> list:
            return [float(numpy.abs(rendered[points[(i + 1) % len(points)]][1] - rendered[points[i]][1]).mean())
                    for i in range(len(points))]

        for j in range(period * per_transition):
            render_at(j / per_transition)
        while len(rendered) < density * period * per_transition:
            points = sorted(rendered)
            i = morph.widest_gap(points, gaps(points), period, min_spacing=1 / (per_transition * 16))
            if i is None:
                break
            render_at(morph.midpoint(points, i, period))
        points = sorted(rendered)
        chosen = morph.even_by_distance(points, gaps(points), period, per_transition)
        images = [rendered[points[i]][0] for i in chosen]
        keys = [k * per_transition for k in range(period)]
        renders = len(rendered)
    else:
        raise ValueError(f"unknown loop kind {kind!r}")
    backend.initial_latents = None
    backend.conditioning = None
    return {"frames": images, "keys": keys, "renders": renders, "gpuSeconds": round(gpu, 3)}


@app.function(image=flux_media_image, gpu="L40S", volumes={"/engines": engines}, timeout=3600)
def flux_loop_frames(prompt: str, seeds: list, width: int = 1024, height: int = 1024, frames: int = 96,
                     steps: int = 4, radius: float = 0.35) -> dict:
    """A FLUX.1-schnell seed loop (Sharp), the same orbit as SDXL's on FLUX's
    16-channel noise. FLUX's four steps follow its noise far less than SDXL's
    thirty: at SDXL's 0.12 it barely moved (median frame-to-frame change 0.25 of
    255, round 1), so it orbits wider. FLUX has no negative prompt and no guidance, so
    there is no concept-morph path here: no shot asks for one."""
    import torch

    sys.path.insert(0, "/root/inference")
    from flux_pipelines import FluxTensorRTBackend
    from pipelines import Serving
    from schemas import GenerationParams, Variant

    backend = FluxTensorRTBackend(Path("/engines"), max_resident=1)
    record = Variant.model_construct(id=FLUX_VARIANT, label=FLUX_VARIANT)
    serving = Serving(engine=FLUX_ENGINE)
    params = GenerationParams(prompt=prompt, negative_prompt="", variant_id=FLUX_VARIANT, steps=steps,
                              guidance=0, seed=int(seeds[0]), width=width, height=height)
    quiet = lambda _event: None  # noqa: E731
    backend.generate(record, serving, params, quiet)  # warm: engines resident

    images, gpu = [], 0.0
    za, zb, zc = (_noise(int(seed), width, height, 16, torch.bfloat16).float() for seed in seeds[:3])
    for z in _orbit(za, zb, zc, frames, radius):
        backend.initial_latents = z
        out = backend.generate(record, serving, params, quiet)
        images.append(_jpeg(out.image_url))
        gpu += (out.text_encode_ms + out.denoise_ms + out.vae_ms) / 1000.0
    backend.initial_latents = None
    return {"frames": images, "keys": [], "renders": len(images), "gpuSeconds": round(gpu, 3)}


def _seed(shot: str, n: int) -> int:
    """web/scripts/media/stills.mts seedFor: crc32 of "<shot>:<n>", never 0."""
    import zlib

    return zlib.crc32(f"{shot}:{n}".encode()) % 2_147_483_646 + 1


@app.local_entrypoint()
def loop(shots: str, candidates: int = 2, out: str = "web/.media-work", steps: int = 30, frames: int = 96,
         radius: float = 0.0) -> None:
    """Render loop shots from web/scripts/media/shots.json into
    <out>/<shot>/c<n>/ for web/scripts/media/loop.mts to encode: every candidate
    of every shot in its own container, all at once.

    Candidate n of a seed loop orbits seed 3n through seeds 3n+1 and 3n+2, at
    each model's own radius unless `--radius` sets one; candidate n of a concept
    morph holds seed n.
    """
    import json

    specs = {s["id"]: s for s in json.loads(Path("web/scripts/media/shots.json").read_text())["shots"]}
    negative = json.loads(Path("web/scripts/media/shots.json").read_text())["negativePrompt"]
    jobs = []
    for shot in shots.split(","):
        spec = specs[shot]
        sharp = spec["mode"] == "sharp"
        kind = "concept-morph" if spec.get("keys") else "seed-loop"
        prompts = spec.get("keys") or [spec["prompt"]]
        for n in range(candidates):
            seeds = [_seed(shot, 3 * n + i) for i in range(3)] if kind == "seed-loop" else [_seed(shot, n)]
            if sharp:
                call = flux_loop_frames.spawn(prompt=prompts[0], seeds=seeds, width=spec["width"],
                                              height=spec["height"], frames=frames, **({"radius": radius} if radius else {}))
            else:
                call = loop_frames.spawn(kind=kind, prompts=prompts, seeds=seeds, steps=steps, width=spec["width"],
                                         height=spec["height"], frames=frames, negative_prompt=negative,
                                         **({"radius": radius} if radius else {}))
            jobs.append((shot, n, spec, kind, prompts, seeds, sharp, call,
                         radius or (0.35 if sharp else 0.12)))

    for shot, n, spec, kind, prompts, seeds, sharp, call, orbit in jobs:
        result = call.get()
        target = Path(out) / shot / f"c{n}"
        (target / "frames").mkdir(parents=True, exist_ok=True)
        for index, frame in enumerate(result["frames"]):
            (target / "frames" / f"f_{index:04d}.jpg").write_bytes(frame)
        (target / "meta.json").write_text(json.dumps({
            "id": shot, "candidate": n, "kind": kind, "prompts": prompts, "seeds": seeds,
            "negativePrompt": "" if sharp else negative,
            "variantId": FLUX_VARIANT if sharp else "int8-base", "mode": spec["mode"],
            "steps": 4 if sharp else steps, "guidance": 0 if sharp else 6.5,
            "width": spec["width"], "height": spec["height"], "frames": len(result["frames"]), "keys": result["keys"],
            # Every generation it took, kept or not: what a receipt charges for.
            "renders": result["renders"],
            **({"radius": orbit} if kind == "seed-loop" else {}),
            "gpuSeconds": result["gpuSeconds"],
        }, indent=2))
        print(f"{shot} c{n}: {kind}, {len(result['frames'])} frames from {result['renders']} renders, "
              f"{result['gpuSeconds']}s of GPU -> {target}")


def _png(image_url: str) -> bytes:
    import base64

    return base64.b64decode(image_url.split(",", 1)[1])


@app.function(image=media_image, gpu="L40S", volumes={"/engines": engines}, timeout=3600)
def still_images(jobs: list, variant: str = "int8-base", negative_prompt: str = NEGATIVE) -> list:
    """SDXL stills as the studio makes them: one engine, warm, a list of
    {prompt, seed, steps, width, height}. Each comes back as PNG with its warm
    GPU time, so a batch of candidates costs one cold start, not one each."""
    sys.path.insert(0, "/root/inference")
    from pipelines import Serving, TensorRTBackend
    from schemas import GenerationParams, Variant

    backend = TensorRTBackend(Path("/engines"), max_resident=1)
    record = Variant.model_construct(id=variant, label=variant)
    serving = Serving(engine=variant)
    quiet = lambda _event: None  # noqa: E731
    out = []
    for index, job in enumerate(jobs):
        params = GenerationParams(prompt=job["prompt"], negative_prompt=negative_prompt, variant_id=variant,
                                  steps=job["steps"], guidance=6.5, seed=int(job["seed"]), width=job["width"],
                                  height=job["height"])
        if index == 0:
            backend.generate(record, serving, params, quiet)  # cold load, not counted
        result = backend.generate(record, serving, params, quiet)
        out.append({"png": _png(result.image_url),
                    "gpuSeconds": round((result.text_encode_ms + result.denoise_ms + result.vae_ms) / 1000.0, 3)})
    return out


@app.function(image=flux_media_image, gpu="L40S", volumes={"/engines": engines}, timeout=3600)
def flux_still_images(jobs: list) -> list:
    """FLUX.1-schnell stills as Sharp makes them: four steps, no guidance, no negative prompt."""
    sys.path.insert(0, "/root/inference")
    from flux_pipelines import FluxTensorRTBackend
    from pipelines import Serving
    from schemas import GenerationParams, Variant

    backend = FluxTensorRTBackend(Path("/engines"), max_resident=1)
    record = Variant.model_construct(id=FLUX_VARIANT, label=FLUX_VARIANT)
    serving = Serving(engine=FLUX_ENGINE)
    quiet = lambda _event: None  # noqa: E731
    out = []
    for index, job in enumerate(jobs):
        params = GenerationParams(prompt=job["prompt"], negative_prompt="", variant_id=FLUX_VARIANT, steps=4,
                                  guidance=0, seed=int(job["seed"]), width=job["width"], height=job["height"])
        if index == 0:
            backend.generate(record, serving, params, quiet)  # cold load, not counted
        result = backend.generate(record, serving, params, quiet)
        out.append({"png": _png(result.image_url),
                    "gpuSeconds": round((result.text_encode_ms + result.denoise_ms + result.vae_ms) / 1000.0, 3)})
    return out


#: The studio's modes (web/lib/pricing/config.ts): engine and steps.
MODES = {"draft": ("int8-base", 20), "fast": ("int8-base", 30), "max": ("fp16-base", 30), "sharp": (FLUX_VARIANT, 4)}


@app.local_entrypoint()
def stills(file: str = "web/scripts/media/shots.json", shots: str = "", modes: str = "", candidates: int = 0,
           out: str = "web/.media-work") -> None:
    """Render still candidates into <out>/<shot>/<mode>-<seed>.png (+ .json),
    the files web/scripts/media/stills.mts makes through /v1, which then draws
    the contact sheet from them. One container per engine, all at once; Draft
    and Fast share the INT8 one.

      modal run serverless/modal_media.py::stills --file web/scripts/media/lab.json
    """
    import json

    spec = json.loads(Path(file).read_text())
    chosen = [s for s in spec["shots"] if not shots or s["id"] in shots.split(",")]
    negative = spec["negativePrompt"]
    by_engine: dict = {}
    for shot in chosen:
        for mode in (modes or shot["mode"]).split("+"):
            variant, steps = MODES[mode]
            for n in range(candidates or shot["candidates"]):
                seed = _seed(shot["id"], n)
                target = Path(out) / shot["id"] / f"{mode}-{seed}.png"
                if not target.exists():
                    by_engine.setdefault(variant, []).append(
                        {"shot": shot["id"], "mode": mode, "prompt": shot["prompt"], "seed": seed, "steps": steps,
                         "width": shot["width"], "height": shot["height"], "target": str(target)})

    calls = {variant: (flux_still_images.spawn(jobs) if variant == FLUX_VARIANT
                       else still_images.spawn(jobs, variant=variant, negative_prompt=negative))
             for variant, jobs in by_engine.items()}
    for variant, call in calls.items():
        sharp = variant == FLUX_VARIANT
        for job, result in zip(by_engine[variant], call.get()):
            target = Path(job["target"])
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_bytes(result["png"])
            target.with_suffix(".json").write_text(json.dumps({
                "shot": job["shot"], "mode": job["mode"], "seed": job["seed"], "prompt": job["prompt"],
                "negativePrompt": "" if sharp else negative, "variantId": variant, "steps": job["steps"],
                "guidance": 0 if sharp else 6.5, "width": job["width"], "height": job["height"],
                "gpuSeconds": result["gpuSeconds"],
            }, indent=2))
        print(f"{variant}: {len(by_engine[variant])} stills")


@app.function(image=media_image, gpu="L40S", volumes={"/engines": engines}, timeout=1800)
def upscale_images(images: list, variant: str = "int8-base") -> list:
    """Upscale 2x as the product sells it (decision 23, gate 2): the serving
    code's upscale at strength 0, super-resolution alone, on the live engine.
    `images` is a list of PNG bytes; each comes back as PNG with what it ran."""
    import base64

    sys.path.insert(0, "/root/inference")
    from pipelines import Serving, TensorRTBackend
    from schemas import UpscaleParams, Variant

    backend = TensorRTBackend(Path("/engines"), max_resident=1)
    record = Variant.model_construct(id=variant, label=variant)
    out = []
    for index, png in enumerate(images):
        params = UpscaleParams(image="data:image/png;base64," + base64.b64encode(png).decode(), prompt="upscale",
                               variant_id=variant, strength=0)
        if index == 0:
            backend.upscale(record, Serving(engine=variant), params, lambda _event: None)  # warm
        result = backend.upscale(record, Serving(engine=variant), params, lambda _event: None)
        out.append({"png": base64.b64decode(result["image_url"].split(",", 1)[1]),
                    **{k: v for k, v in result.items() if k != "image_url"}})
    return out


@app.local_entrypoint()
def upscale(images: str) -> None:
    """Upscale local PNGs 2x; each lands beside its source as <stem>-2x.png with
    <stem>-2x.json recording what it ran (the post step a receipt shows)."""
    import json

    paths = [Path(p) for p in images.split(",")]
    for path, result in zip(paths, upscale_images.remote([p.read_bytes() for p in paths])):
        target = path.with_name(f"{path.stem}-2x.png")
        target.write_bytes(result.pop("png"))
        target.with_suffix(".json").write_text(json.dumps({"tool": "Real-ESRGAN x2plus", **result}, indent=2))
        print(f"{path} -> {target} ({result['width']}x{result['height']}, {result['total_ms']} ms)")
