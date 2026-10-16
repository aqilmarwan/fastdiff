"""Media production on Modal: the frames behind the site's motion
(docs/frontend-rebuild-prompt.md, section 18.4).

Everything here drives the *serving* engines through inference/ code, so every
frame is something a customer's request would have made. Nothing uses
diffusers. Frames come back to the machine that ran the entrypoint; encoding,
posters and the manifest happen there (web/scripts/media/).

  # A Resolve clip: every real denoise step of one generation
  modal run serverless/modal_media.py::resolve --id hero-1 --prompt "..." --seed 20261019 \\
      --out web/.media-work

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
