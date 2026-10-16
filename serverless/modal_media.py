"""Media production on Modal: the frames behind the site's motion
(docs/frontend-rebuild-prompt.md, section 18.4).

Everything here drives the *serving* engines through inference/ code, so every
frame is something a customer's request would have made. Nothing uses
diffusers. Frames come back to the machine that ran the entrypoint; encoding,
posters and the manifest happen there (web/scripts/media/).

  # A Resolve clip: every real denoise step of one generation
  modal run serverless/modal_media.py::resolve --id hero-1 --prompt "..." --seed 20261019 \\
      --out web/.media-work

  # A seed loop (18.4.2) or a concept morph (18.4.3) for a shot in shots.json
  modal run serverless/modal_media.py::loop --shot F1 --out web/.media-work

Stop the app when a batch is done; it bills while warm.
"""

from __future__ import annotations

import sys
from pathlib import Path

import modal

sys.path.insert(0, str(Path(__file__).resolve().parent))  # import sibling modal_app
from modal_app import engines, serve_image  # noqa: E402 - needs the sys.path insert above

app = modal.App("centshot-media")
media_image = serve_image.add_local_python_source("modal_app")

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


def _noise(seed: int, width: int, height: int):
    """The initial latent noise a generation at this seed and size starts from,
    exactly as the serving loop draws it."""
    import torch

    gen = torch.Generator(device="cuda").manual_seed(int(seed))
    return torch.randn((1, 4, height // 8, width // 8), generator=gen, device="cuda", dtype=torch.float16)


@app.function(image=media_image, gpu="L40S", volumes={"/engines": engines}, timeout=3600)
def loop_frames(kind: str, prompts: list, seeds: list, variant: str = "int8-base", steps: int = 30,
                guidance: float = 6.5, width: int = 1024, height: int = 1024, frames: int = 96,
                per_transition: int = 24, negative_prompt: str = NEGATIVE) -> dict:
    """Frames for a motion loop, each one a real generation on the serving engines.

    - seed-loop (18.4.2): one prompt; the initial noise travels a great circle
      between two seeds' noises, z = cos(t) z_a + sin(t) z_b over a full turn, so
      the loop is seamless by construction and every frame's noise stays unit
      variance.
    - concept-morph (18.4.3): fixed noise; the prompt conditioning moves linearly
      from each keyframe prompt to the next and back to the first. Keys are
      rendered once; the encoder holds them.

    Returns JPEG frames, the index of each key frame (morphs), and the summed
    warm GPU time: what the loop cost to make.
    """
    import io
    import math

    import torch

    sys.path.insert(0, "/root/inference")
    from pipelines import Serving, TensorRTBackend, _tensor_to_image  # noqa: F401
    from schemas import GenerationParams, Variant

    backend = TensorRTBackend(Path("/engines"), max_resident=1)
    record = Variant.model_construct(id=variant, label=variant)
    serving = Serving(engine=variant)
    params = GenerationParams(prompt=prompts[0], negative_prompt=negative_prompt, variant_id=variant, steps=steps,
                              guidance=guidance, seed=int(seeds[0]), width=width, height=height)
    quiet = lambda _event: None  # noqa: E731
    backend.generate(record, serving, params, quiet)  # warm: engines resident
    bundle = backend._cache[variant]

    def render() -> tuple[bytes, float]:
        out = backend.generate(record, serving, params, quiet)
        import base64

        from PIL import Image

        image = Image.open(io.BytesIO(base64.b64decode(out.image_url.split(",", 1)[1]))).convert("RGB")
        buffer = io.BytesIO()
        image.save(buffer, format="JPEG", quality=94)
        return buffer.getvalue(), (out.denoise_ms + out.vae_ms) / 1000.0

    images, keys, gpu = [], [], 0.0
    if kind == "seed-loop":
        za, zb = _noise(int(seeds[0]), width, height).float(), _noise(int(seeds[1]), width, height).float()
        for k in range(frames):
            theta = 2 * math.pi * k / frames
            backend.initial_latents = math.cos(theta) * za + math.sin(theta) * zb
            frame, seconds = render()
            images.append(frame)
            gpu += seconds
    elif kind == "concept-morph":
        backend.initial_latents = _noise(int(seeds[0]), width, height)
        embeds = [backend._encode(bundle, prompt, negative_prompt) for prompt in prompts]
        ring = embeds + [embeds[0]]
        for i in range(len(prompts)):
            (a_seq, a_pool), (b_seq, b_pool) = ring[i], ring[i + 1]
            for j in range(per_transition):
                t = j / per_transition
                # Index 1 is the prompt; index 0 is the negative, the same for every key.
                seq = a_seq.clone()
                pool = a_pool.clone()
                seq[1] = torch.lerp(a_seq[1].float(), b_seq[1].float(), t).to(a_seq.dtype)
                pool[1] = torch.lerp(a_pool[1].float(), b_pool[1].float(), t).to(a_pool.dtype)
                backend.conditioning = (seq, pool)
                if j == 0:
                    keys.append(len(images))
                frame, seconds = render()
                images.append(frame)
                gpu += seconds
    else:
        raise ValueError(f"unknown loop kind {kind!r}")
    backend.initial_latents = None
    backend.conditioning = None
    return {"frames": images, "keys": keys, "gpuSeconds": round(gpu, 3)}


@app.local_entrypoint()
def loop(shot: str, out: str = "web/.media-work", variant: str = "int8-base", steps: int = 30,
         frames: int = 96) -> None:
    """Render a loop shot from web/scripts/media/shots.json into <out>/<shot>/ for
    web/scripts/media/loop.mts to encode."""
    import json
    import zlib

    spec = next(s for s in json.loads(Path("web/scripts/media/shots.json").read_text())["shots"] if s["id"] == shot)
    kind = "concept-morph" if spec.get("keys") else "seed-loop"
    prompts = spec.get("keys") or [spec["prompt"]]
    seeds = [zlib.crc32(f"{shot}:{n}".encode()) % 2_147_483_646 + 1 for n in range(2)]
    result = loop_frames.remote(kind=kind, prompts=prompts, seeds=seeds, variant=variant, steps=steps,
                                width=spec["width"], height=spec["height"], frames=frames)
    target = Path(out) / shot / "frames"
    target.mkdir(parents=True, exist_ok=True)
    for index, frame in enumerate(result["frames"]):
        (target / f"f_{index:04d}.jpg").write_bytes(frame)
    (Path(out) / shot / "meta.json").write_text(json.dumps({
        "id": shot, "kind": kind, "prompts": prompts, "seeds": seeds if kind == "seed-loop" else seeds[:1],
        "negativePrompt": NEGATIVE, "variantId": variant, "mode": "fast", "steps": steps, "guidance": 6.5,
        "width": spec["width"], "height": spec["height"], "frames": len(result["frames"]), "keys": result["keys"],
        "gpuSeconds": result["gpuSeconds"],
    }, indent=2))
    print(f"{shot}: {kind}, {len(result['frames'])} frames, {result['gpuSeconds']}s of GPU -> {target}")
