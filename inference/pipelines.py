"""Variant loading, VRAM-budgeted caching, and the two generation backends.

`Registry` is what `main.py` talks to. It owns the variant catalog and a single
backend:

* `TensorRTBackend` -- real SDXL on CUDA via prebuilt TensorRT engines. There is
  no Hugging Face / diffusers dependency here: the text encoders, UNet, and VAE
  decoder run as `.plan` engines (fetched from S3 into the engine dir by the
  build pipeline / an init container), and the scheduler is vendored
  (`trt_runtime.EulerScheduler`). Keeps an LRU set of bundles hot in VRAM
  (``max_resident``) and measures latency / VRAM / throughput honestly.
* `DemoBackend` -- no engines, no GPU. Produces a seeded procedural image and
  simulates timing from the registry benchmark. Used automatically off-GPU so
  the frontend is fully exercisable in local dev. Its metrics are simulated and
  logged as such.
"""

from __future__ import annotations

import base64
import io
import json
import logging
import time
from collections import OrderedDict
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Optional, Protocol

import yaml

import config
from metrics import cuda_available, cuda_sync, peak_vram_gb, reset_peak_vram
from schemas import GenerationParams, GenerationResult, LatencyBreakdown, Metrics, Variant

log = logging.getLogger("studio.pipelines")

# An emit callback receives event dicts (status / progress) to stream as SSE.
Emit = Callable[[dict], None]

# SDXL constants (fixed by the base architecture).
VAE_SCALE = 0.13025
LATENT_CHANNELS = 4
VAE_DOWNSAMPLE = 8


@dataclass
class Serving:
    """How to serve a variant -- the `serving:` block from variants.yaml."""

    engine: str            # bundle key: <engine>/ under the engine dir (and S3)
    precision: str = "fp16"  # fp16 | int8 | fp8 -- informational; baked into the engine
    lora: Optional[str] = None  # baked into the engine at build time; label only
    # Which serving plane runs this variant. Comes from the catalog's top-level
    # `architecture`, defaulting to sdxl so existing catalogs and every already
    # published bundle keep working untouched.
    architecture: str = "sdxl"


@dataclass
class GenOutput:
    image_url: str
    cold: bool
    cold_load_ms: int
    denoise_ms: int
    vae_ms: int
    total_ms: int
    vram_peak_gb: float
    throughput: float
    # Only planes that measure text encoding separately set this; see
    # LatencyBreakdown.text_encode.
    text_encode_ms: int = 0


class Backend(Protocol):
    """What `Registry` requires of a serving backend.

    DemoBackend, TensorRTBackend, and DiffusersBackend are interchangeable behind
    `Registry.backend` and always have been, but the contract lived only in this
    module's docstring -- so a backend could drop a method or drift a signature
    and nothing would say so until a request hit that plane in production.

    Structural, so the three keep their independent hierarchies and no runtime
    behaviour changes; this is a statement of the existing shape, not a new one.
    """

    #: Reported by GET /healthz and GET /, and stamped into every result.
    plane: str

    def is_resident(self, variant_id: str) -> bool:
        """Whether this variant is loaded, i.e. whether the next run is warm."""
        ...

    def generate(self, variant: Variant, serving: Serving, params: GenerationParams,
                 emit: Emit) -> GenOutput:
        """Run one generation, reporting progress through `emit`."""
        ...


def _log_tensor_stats(label: str, tensor) -> None:
    """Log a tensor's range and finiteness. Localises a black image to the denoise
    loop (scheduler/UNet) vs the decode (VAE) -- the probe the INT8 bring-up needed.

    Guarded, and at DEBUG rather than INFO, because each call is four full GPU
    reductions and a sync. Python evaluates log arguments eagerly, so a bare
    ``log.debug(..., float(t.min()), ...)`` would still pay for all of them on
    every generation regardless of level; only the explicit ``isEnabledFor``
    check actually skips the work.

    Turn it back on with::

        logging.getLogger("studio.pipelines").setLevel(logging.DEBUG)
    """
    if not log.isEnabledFor(logging.DEBUG):
        return
    import torch

    log.debug("%s: min=%.3f max=%.3f mean=%.3f finite=%s", label,
              float(tensor.min()), float(tensor.max()), float(tensor.mean()),
              bool(torch.isfinite(tensor).all()))


def _img_to_data_url(image) -> str:
    buf = io.BytesIO()
    image.save(buf, format="PNG")
    return "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode("ascii")


# --------------------------------------------------------------------------- #
# Demo backend
# --------------------------------------------------------------------------- #


class DemoBackend:
    """CPU fallback: seeded procedural art + simulated metrics."""

    plane = "demo"

    def __init__(self) -> None:
        self._resident: set[str] = set()

    def is_resident(self, variant_id: str) -> bool:
        return variant_id in self._resident

    def generate(self, variant: Variant, serving: Serving, params: GenerationParams, emit: Emit) -> GenOutput:
        cold = variant.id not in self._resident
        cold_load_ms = (1400 + variant.size_gb * 230) if cold else 0.0

        emit({
            "type": "status",
            "stage": "load",
            "message": (f"Cold-loading {variant.label} weights into VRAM..." if cold
                        else f"{variant.label} resident -- warm start"),
            "cold": cold,
        })
        time.sleep(0.5 if cold else 0.12)
        self._resident.add(variant.id)

        emit({"type": "status", "stage": "denoise", "message": "Running denoising loop...", "cold": cold})
        per_step = min(1000.0 / variant.steps_per_sec, 90.0) / 1000.0
        for step in range(1, params.steps + 1):
            time.sleep(per_step)
            emit({"type": "progress", "step": step, "totalSteps": params.steps})

        emit({"type": "status", "stage": "decode", "message": "VAE decoding latents...", "cold": cold})
        time.sleep(0.2)

        denoise_ms = (params.steps / variant.steps_per_sec) * 1000.0
        vae_ms = 180 + variant.vram_gb * 6
        total_ms = cold_load_ms + denoise_ms + vae_ms
        image = _demo_image(params.prompt, params.seed, variant.quality, params.width, params.height)

        return GenOutput(
            image_url=_img_to_data_url(image),
            cold=cold,
            cold_load_ms=round(cold_load_ms),
            denoise_ms=round(denoise_ms),
            vae_ms=round(vae_ms),
            total_ms=round(total_ms),
            vram_peak_gb=round(variant.vram_gb + 0.3, 1),
            throughput=variant.steps_per_sec,
        )

    def upscale(self, variant: Variant, serving: Serving, params, emit: Emit) -> dict:
        """Upscale 2x without a GPU: a Lanczos resize standing in for the
        super-resolution engine, with the timing the real one measured (gate 2:
        about 185 ms of GPU, 1.47 s with image coding), so the studio's upscale
        is exercisable in local dev. Simulated, like every demo-plane figure."""
        from PIL import Image

        emit({"type": "status", "stage": "upscale", "message": "Upscaling 2x (simulated)...", "cold": False})
        time.sleep(0.4)
        image = Image.open(io.BytesIO(base64.b64decode(params.image.split(",", 1)[1]))).convert("RGB")
        result = image.resize((image.width * 2, image.height * 2), Image.LANCZOS)
        return {
            "image_url": _img_to_data_url(result),
            "width": result.width,
            "height": result.height,
            "tiles": 0,
            "unet_calls": 0,
            "super_resolution_ms": 185,
            "denoise_ms": 0,
            "total_ms": 1470,
        }


def _demo_image(prompt: str, seed: int, quality: int, width: int, height: int):
    """Deterministic abstract artwork. Lower quality -> visibly grainier, so the
    quant tradeoff is visible even without a GPU. Pure function of (prompt, seed)."""
    import numpy as np
    from PIL import Image

    rng = np.random.default_rng((abs(hash(prompt)) ^ (seed * 2654435761)) & 0xFFFFFFFF)
    palettes = [
        [(30, 27, 75), (124, 58, 237), (34, 211, 238), (240, 171, 252)],
        [(12, 74, 110), (14, 165, 233), (94, 234, 212), (253, 230, 138)],
        [(74, 4, 78), (219, 39, 119), (251, 113, 133), (253, 186, 116)],
        [(5, 46, 22), (22, 163, 74), (163, 230, 53), (253, 224, 71)],
        [(15, 23, 42), (99, 102, 241), (56, 189, 248), (224, 231, 255)],
    ]
    palette = palettes[int(rng.integers(0, len(palettes)))]

    w, h = max(64, width), max(64, height)
    ys, xs = np.mgrid[0:h, 0:w].astype(np.float32)
    xs /= w
    ys /= h
    canvas = np.zeros((h, w, 3), dtype=np.float32)
    base = np.array(palette[0], dtype=np.float32) / 255.0
    canvas += base * (1.0 - ys[..., None] * 0.8)

    for i in range(5):
        cx, cy = float(rng.random()), float(rng.random())
        r = 0.18 + float(rng.random()) * 0.30
        color = np.array(palette[(i + 1) % len(palette)], dtype=np.float32) / 255.0
        d2 = (xs - cx) ** 2 + (ys - cy) ** 2
        falloff = np.exp(-d2 / (2 * r * r))[..., None]
        canvas += color * falloff * (0.5 + 0.45 * float(rng.random()))

    grain = (100 - quality) / 100.0 * 0.22
    if grain > 0:
        canvas += rng.normal(0, grain, canvas.shape).astype(np.float32)

    canvas = np.clip(canvas, 0, 1)
    return Image.fromarray((canvas * 255).astype("uint8"), "RGB")


# --------------------------------------------------------------------------- #
# TensorRT backend (real SDXL, prebuilt engines)
# --------------------------------------------------------------------------- #


@dataclass
class _Bundle:
    """One variant's loaded engines + tokenizers, kept hot in VRAM."""

    te1: object
    te2: object
    unet: object
    vae: object
    tokenizers: tuple
    #: (width, height) pairs the engines were built to serve. Bundles built
    #: before wide profiles say nothing, and serve 1024x1024 only.
    sizes: tuple = ((1024, 1024),)
    #: The VAE encoder, for Upscale's img2img (inference/upscale.py). Absent from
    #: bundles built before it, which then cannot upscale.
    vae_encoder: object = None


class _ResidentBundles:
    """An LRU of loaded engine bundles, keyed by variant id.

    Shared by every engine-backed plane. Loading is the subclass's job -- it
    supplies `_load_bundle(serving)` and the bundle type -- but residency,
    eviction and the cold/warm accounting are identical whatever the architecture,
    and they are what the p95 numbers depend on.
    """

    def __init__(self, engine_dir: Path, max_resident: int) -> None:
        self.engine_dir = engine_dir
        self.max_resident = max(1, max_resident)
        self._cache: "OrderedDict[str, object]" = OrderedDict()

    def is_resident(self, variant_id: str) -> bool:
        return variant_id in self._cache

    def _ensure_loaded(self, variant: Variant, serving: Serving):
        """Return (bundle, was_cold, cold_load_ms)."""
        if variant.id in self._cache:
            self._cache.move_to_end(variant.id)
            return self._cache[variant.id], False, 0.0

        while len(self._cache) >= self.max_resident:
            evicted_id, evicted = self._cache.popitem(last=False)
            # Drop the reference BEFORE freeing, and do not bind it to `_`.
            # popitem hands the bundle back, so a live local keeps its TensorRT
            # engines -- and their device memory -- alive through the whole free
            # path. With one resident bundle that means the old engine is still
            # on the card while the new one loads: switching between the two
            # FLUX.2 variants (64.5 GB and 33 GB plans beside a 48 GB encoder)
            # OOMed a 141 GB H200 that comfortably holds either alone.
            del evicted
            log.info("Evicting %s to free VRAM", evicted_id)
            self._free()

        t0 = time.perf_counter()
        bundle = self._load_bundle(serving)
        cuda_sync()
        cold_ms = (time.perf_counter() - t0) * 1000.0
        self._cache[variant.id] = bundle
        return bundle, True, cold_ms

    @staticmethod
    def _free() -> None:
        """Release whatever the evicted bundle was holding.

        gc.collect() before empty_cache(), because refcounting alone is not enough
        here: a bundle holds pybind-wrapped TensorRT engines and contexts, and
        those participate in reference cycles that only the collector breaks.
        Without it the device memory is released whenever the next collection
        happens to run -- which is to say, after the replacement engine has
        already tried to allocate.
        """
        import gc

        gc.collect()
        try:
            import torch

            torch.cuda.empty_cache()
        except Exception:
            pass


class TensorRTBackend(_ResidentBundles):
    """Real inference from prebuilt TRT engines. HF-free, honest metrics.

    Expected per-variant bundle at ``config.ENGINE_DIR/<serving.engine>/``:
      text_encoder.plan  text_encoder_2.plan  unet.plan  vae_decoder.plan
      tokenizer/  tokenizer_2/  metadata.json

    Engine IO contract (produced by pipelines/build_engines.py):
      text_encoder(.2)   in: input_ids[B,77]      out: hidden_states, (te2) pooled
      unet               in: sample, timestep, encoder_hidden_states, text_embeds, time_ids
                         out: noise_pred    (batch 2, for classifier-free guidance)
      vae_decoder        in: latent         out: images[B,3,H,W] in [-1,1]
    """

    plane = "tensorrt"

    def _load_bundle(self, serving: Serving) -> _Bundle:
        from trt_runtime import ENGINE_FILES, TRTEngine, load_tokenizers

        bundle_dir = self.engine_dir / serving.engine
        if not bundle_dir.is_dir():
            raise FileNotFoundError(
                f"engine bundle not found: {bundle_dir}. It should be fetched from "
                f"{config.ENGINE_S3_URI or '<ENGINE_S3_URI unset>'} by the init container."
            )
        engines = {name: TRTEngine(bundle_dir / f"{name}.plan") for name in ENGINE_FILES}
        meta_path = bundle_dir / "metadata.json"
        meta = json.loads(meta_path.read_text()) if meta_path.is_file() else {}
        return _Bundle(
            te1=engines["text_encoder"],
            te2=engines["text_encoder_2"],
            unet=engines["unet"],
            vae=engines["vae_decoder"],
            tokenizers=load_tokenizers(bundle_dir),
            sizes=tuple(tuple(size) for size in meta.get("sizes", [[1024, 1024]])),
            vae_encoder=TRTEngine(bundle_dir / "vae_encoder.plan") if (bundle_dir / "vae_encoder.plan").is_file() else None,
        )

    #: Internal hook, `on_step(i, latents, noise, sigma)`: called after the guided
    #: noise prediction of every step, before the scheduler update. Media
    #: production sets it to capture every real step of a generation
    #: (docs/frontend-rebuild-prompt.md, 18.4). An attribute rather than an
    #: argument, so `generate` keeps the Backend protocol's exact signature; it
    #: is not reachable over HTTP.
    on_step: Optional[Callable] = None
    #: Internal overrides for media production (serverless/modal_media.py): the
    #: initial noise (a seed loop travels between two seeds' noises) and the
    #: text conditioning (a concept morph interpolates between prompts). Like
    #: `on_step`, attributes rather than arguments, and never set over HTTP.
    initial_latents: Optional[object] = None
    conditioning: Optional[tuple] = None

    def generate(self, variant: Variant, serving: Serving, params: GenerationParams, emit: Emit) -> GenOutput:
        import torch

        from previews import previewer, wants_preview
        from trt_runtime import EulerScheduler

        preview = previewer() if params.preview else None

        cold_before = not self.is_resident(variant.id)
        emit({
            "type": "status",
            "stage": "load",
            "message": (f"Cold-loading {variant.label} engines into VRAM..." if cold_before
                        else f"{variant.label} resident -- warm start"),
            "cold": cold_before,
        })
        bundle, cold, cold_ms = self._ensure_loaded(variant, serving)
        if (params.width, params.height) not in bundle.sizes:
            served = ", ".join(f"{w}x{h}" for w, h in bundle.sizes)
            raise ValueError(f"{params.width}x{params.height} is not served by {variant.id}; served sizes: {served}")

        reset_peak_vram()
        gen = torch.Generator(device="cuda").manual_seed(int(params.seed))

        emit({"type": "status", "stage": "denoise", "message": "Running denoising loop...", "cold": cold})

        # --- text conditioning (uncond + cond, batched for guidance) --------
        prompt_embeds, pooled = self.conditioning or self._encode(bundle, params.prompt, params.negative_prompt)
        add_time_ids = torch.tensor(
            [[params.height, params.width, 0, 0, params.height, params.width]] * 2,
            device="cuda", dtype=torch.float16,
        )

        # --- latents --------------------------------------------------------
        h = params.height // VAE_DOWNSAMPLE
        w = params.width // VAE_DOWNSAMPLE
        latents = torch.randn((1, LATENT_CHANNELS, h, w), generator=gen, device="cuda", dtype=torch.float16)
        if self.initial_latents is not None:
            latents = self.initial_latents.to("cuda", torch.float16)
        sched = EulerScheduler()
        timesteps = sched.set_timesteps(params.steps)
        latents = latents * sched.init_noise_sigma

        # --- denoise loop ---------------------------------------------------
        cuda_sync()
        denoise_start = time.perf_counter()
        for i, t in enumerate(timesteps):
            model_in = sched.scale_model_input(torch.cat([latents, latents]), i)
            timestep = t.expand(2).to(torch.float16)
            noise = bundle.unet.infer({
                "sample": model_in,
                "timestep": timestep,
                "encoder_hidden_states": prompt_embeds,
                "text_embeds": pooled,
                "time_ids": add_time_ids,
            })["noise_pred"]
            noise_uncond, noise_cond = noise.chunk(2)
            noise = noise_uncond + params.guidance * (noise_cond - noise_uncond)
            if self.on_step is not None:
                self.on_step(i, latents, noise, sched.sigmas[i])
            if preview is not None and wants_preview(i + 1, params.steps):
                # What the engine predicts the finished image is, right now.
                predicted = latents - sched.sigmas[i] * noise
                emit({"type": "preview", "step": i + 1, "totalSteps": params.steps,
                      "image": preview.data_url(predicted)})
            latents = sched.step(noise, i, latents)
            emit({"type": "progress", "step": i + 1, "totalSteps": params.steps})
        cuda_sync()
        denoise_ms = (time.perf_counter() - denoise_start) * 1000.0

        _log_tensor_stats("latents", latents)

        # --- VAE decode -----------------------------------------------------
        emit({"type": "status", "stage": "decode", "message": "VAE decoding latents...", "cold": cold})
        vae_start = time.perf_counter()
        image_t = bundle.vae.infer({"latent": latents / VAE_SCALE})["images"]
        cuda_sync()
        vae_ms = (time.perf_counter() - vae_start) * 1000.0
        _log_tensor_stats("vae out", image_t)

        image = _tensor_to_image(image_t)
        throughput = params.steps / (denoise_ms / 1000.0) if denoise_ms > 0 else 0.0

        return GenOutput(
            image_url=_img_to_data_url(image),
            cold=cold,
            cold_load_ms=round(cold_ms),
            denoise_ms=round(denoise_ms),
            vae_ms=round(vae_ms),
            total_ms=round(cold_ms + denoise_ms + vae_ms),
            vram_peak_gb=peak_vram_gb(),
            throughput=round(throughput, 2),
        )

    def upscale(self, variant: Variant, serving: Serving, params, emit: Emit) -> dict:
        """Enlarge an image 2x with this variant's engines (inference/upscale.py)."""
        import upscale
        from PIL import Image

        bundle, cold, cold_ms = self._ensure_loaded(variant, serving)
        if params.strength > 0 and bundle.vae_encoder is None:
            raise ValueError(f"{variant.id} cannot refine an upscale: its bundle has no VAE encoder")
        raw = base64.b64decode(params.image.split(",", 1)[1])
        image = Image.open(io.BytesIO(raw)).convert("RGB")
        if max(image.size) > 1536 or image.width % 8 or image.height % 8:
            raise ValueError(f"upscale takes images up to 1536 px whose sides are multiples of 8, not {image.size}")
        started = time.perf_counter()
        emit({"type": "status", "stage": "upscale", "message": "Upscaling 2x...", "cold": cold})
        result, sr_ms, denoise_ms, tiles, calls = upscale.run(
            bundle, self._upscaler(), self._encode, image, params.prompt, params.negative_prompt, params.seed,
            params.steps, params.strength, params.guidance, emit,
        )
        return {
            "image_url": _img_to_data_url(result),
            "width": result.width,
            "height": result.height,
            "tiles": tiles,
            "unet_calls": calls,
            "super_resolution_ms": round(sr_ms),
            "denoise_ms": round(denoise_ms),
            "total_ms": round((time.perf_counter() - started) * 1000.0),
        }

    #: Upscale's super-resolution engine (inference/esrgan.py), loaded on first
    #: use and then kept: it is 67 MB of weights, shared by every variant.
    _sr: object = None

    def _upscaler(self):
        import esrgan
        from trt_runtime import TRTEngine

        if self._sr is None:
            plan = self.engine_dir / esrgan.BUNDLE / "sr.plan"
            if not plan.is_file():
                raise ValueError(f"no super-resolution engine at {plan}: build it with "
                                 "serverless/modal_build.py::build_upscaler")
            self._sr = TRTEngine(plan)
        return self._sr

    def _encode(self, bundle: _Bundle, prompt: str, negative: str):
        """SDXL dual-encoder conditioning. Returns (prompt_embeds[2,77,2048], pooled[2,1280])."""
        import torch

        tok1, tok2 = bundle.tokenizers
        seqs, pooleds = [], []
        for text in (negative or "", prompt):  # uncond first, then cond
            hidden = []
            pooled_p = None
            for tok, engine, is_two in ((tok1, bundle.te1, False), (tok2, bundle.te2, True)):
                ids = tok(text, padding="max_length", max_length=77, truncation=True,
                          return_tensors="pt").input_ids.to("cuda").to(torch.int32)
                out = engine.infer({"input_ids": ids})
                hidden.append(out["hidden_states"])
                if is_two:
                    pooled_p = out["pooled"]
            seqs.append(torch.cat(hidden, dim=-1))
            pooleds.append(pooled_p)
        return torch.cat(seqs, dim=0), torch.cat(pooleds, dim=0)


def _tensor_to_image(image_t):
    """(1,3,H,W) in [-1,1] -> PIL RGB."""
    from PIL import Image

    arr = (image_t / 2 + 0.5).clamp(0, 1)[0]
    arr = (arr.permute(1, 2, 0).float().cpu().numpy() * 255).astype("uint8")
    return Image.fromarray(arr, "RGB")


def _trt_available() -> bool:
    try:
        import tensorrt  # noqa: F401

        return True
    except Exception:
        return False


# --------------------------------------------------------------------------- #
# Diffusers backend (PyTorch reference -- the framework-overhead baseline)
# --------------------------------------------------------------------------- #


class DiffusersBackend:
    """Reference SDXL via diffusers (PyTorch) - the baseline the TRT plane is
    measured against. Runs un-quantised fp16 SDXL with a switchable attention
    implementation (config.ATTENTION), so you can measure both the flash-attention
    win (vanilla vs sdpa) and the diffusers-vs-TensorRT gap.

    It ignores per-variant precision - it is always the fp16 reference - but keeps
    the exact same emit()/GenOutput contract as TensorRTBackend, so bench_compare.py
    and the web UI treat it identically. Matches the TRT plane's model choices:
    fp16-fix VAE + an Euler scheduler.
    """

    plane = "diffusers"

    def __init__(self, base_model: str, attention: str = "sdpa") -> None:
        self.base_model = base_model
        self.attention = (attention or "sdpa").lower()
        self._pipe = None  # loaded lazily on first generate

    def is_resident(self, variant_id: str) -> bool:
        return self._pipe is not None

    def _apply_attention(self, pipe) -> None:
        from diffusers.models.attention_processor import AttnProcessor, AttnProcessor2_0

        if self.attention == "xformers":
            pipe.enable_xformers_memory_efficient_attention()
        elif self.attention == "vanilla":
            pipe.unet.set_attn_processor(AttnProcessor())      # naive: no fusion, no flash
        else:  # sdpa / flash -> torch SDPA, which uses the flash-attention kernel
            pipe.unet.set_attn_processor(AttnProcessor2_0())
        log.info("diffusers attention = %s", self.attention)

    def _load(self):
        import torch
        from diffusers import AutoencoderKL, EulerDiscreteScheduler, StableDiffusionXLPipeline

        pipe = StableDiffusionXLPipeline.from_pretrained(
            self.base_model, torch_dtype=torch.float16, use_safetensors=True, variant="fp16",
        )
        # Match the TRT plane: fp16-fix VAE (stock SDXL VAE overflows in fp16) + Euler.
        pipe.vae = AutoencoderKL.from_pretrained("madebyollin/sdxl-vae-fp16-fix", torch_dtype=torch.float16)
        pipe.scheduler = EulerDiscreteScheduler.from_config(pipe.scheduler.config)
        pipe = pipe.to("cuda")
        pipe.set_progress_bar_config(disable=True)
        self._apply_attention(pipe)
        return pipe

    def generate(self, variant: Variant, serving: Serving, params: GenerationParams, emit: Emit) -> GenOutput:
        import contextlib

        import torch

        cold_before = self._pipe is None
        emit({
            "type": "status", "stage": "load", "cold": cold_before,
            "message": (f"Loading SDXL (diffusers, attention={self.attention})..." if cold_before
                        else "diffusers pipeline resident -- warm start"),
        })
        t0 = time.perf_counter()
        if self._pipe is None:
            self._pipe = self._load()
            cuda_sync()
        cold_ms = (time.perf_counter() - t0) * 1000.0 if cold_before else 0.0
        pipe = self._pipe

        reset_peak_vram()
        gen = torch.Generator(device="cuda").manual_seed(int(params.seed))

        def _cb(_pipe, step, _timestep, kwargs):
            emit({"type": "progress", "step": step + 1, "totalSteps": params.steps})
            return kwargs

        # "flash" forces the flash SDPA kernel (efficient fallback if a layer can't use it).
        sdpa_ctx = contextlib.nullcontext()
        if self.attention == "flash":
            from torch.nn.attention import SDPBackend, sdpa_kernel
            sdpa_ctx = sdpa_kernel([SDPBackend.FLASH_ATTENTION, SDPBackend.EFFICIENT_ATTENTION])

        # --- denoise (text encode + loop, no VAE) ---------------------------
        emit({"type": "status", "stage": "denoise", "message": "Running denoising loop...", "cold": cold_before})
        cuda_sync()
        denoise_start = time.perf_counter()
        with torch.inference_mode(), sdpa_ctx:
            latents = pipe(
                prompt=params.prompt,
                negative_prompt=params.negative_prompt or None,
                num_inference_steps=params.steps,
                guidance_scale=params.guidance,
                width=params.width,
                height=params.height,
                generator=gen,
                output_type="latent",
                callback_on_step_end=_cb,
            ).images
        cuda_sync()
        denoise_ms = (time.perf_counter() - denoise_start) * 1000.0

        # --- VAE decode -----------------------------------------------------
        emit({"type": "status", "stage": "decode", "message": "VAE decoding latents...", "cold": cold_before})
        vae_start = time.perf_counter()
        with torch.inference_mode():
            image_t = pipe.vae.decode(latents / pipe.vae.config.scaling_factor, return_dict=False)[0]
        cuda_sync()
        vae_ms = (time.perf_counter() - vae_start) * 1000.0

        image = _tensor_to_image(image_t)
        throughput = params.steps / (denoise_ms / 1000.0) if denoise_ms > 0 else 0.0
        return GenOutput(
            image_url=_img_to_data_url(image),
            cold=cold_before,
            cold_load_ms=round(cold_ms),
            denoise_ms=round(denoise_ms),
            vae_ms=round(vae_ms),
            total_ms=round(cold_ms + denoise_ms + vae_ms),
            vram_peak_gb=peak_vram_gb(),
            throughput=round(throughput, 2),
        )


def _diffusers_available() -> bool:
    try:
        import diffusers  # noqa: F401

        return True
    except Exception:
        return False


# --------------------------------------------------------------------------- #
# Registry
# --------------------------------------------------------------------------- #


class Registry:
    """The served catalog, and the backend for each architecture in it.

    One catalog file is one base model: `base_model` and `base_label` are per-file,
    so serving a second architecture means a second file rather than a per-variant
    field. `config.CATALOGS` defaults to just variants.yaml, so a single-catalog
    deploy behaves exactly as before.
    """

    def __init__(self, variants_file: Path | None = None) -> None:
        paths = ([Path(variants_file)] if variants_file is not None
                 else list(config.CATALOGS))

        self._variants: list[Variant] = []
        self._serving: dict[str, Serving] = {}
        architectures: list[str] = []
        max_resident = 0
        base_models: dict[str, str] = {}

        for path in paths:
            doc = yaml.safe_load(Path(path).read_text())
            # A catalog names its architecture; absent means the original SDXL one.
            arch = doc.get("architecture", "sdxl")
            if arch not in architectures:
                architectures.append(arch)
            # `base_model` is the HF id used to build engines; the UI shows base_label.
            base = doc.get("base_label", "SDXL 1.0")
            base_models[arch] = doc.get(
                "base_model", "stabilityai/stable-diffusion-xl-base-1.0")
            # config.MAX_RESIDENT (env) overrides the YAML -- set it to 1 on a 24GB card.
            max_resident = max(max_resident, int(doc.get("max_resident", 2)))
            self._load_catalog(doc, base, arch)

        max_resident = config.MAX_RESIDENT or max_resident or 2
        self._by_id = {v.id: v for v in self._variants}
        self._build_backends(architectures, base_models, max_resident)
        for variant in self._variants:
            variant.sizes = self._served_sizes(variant.id)

    def _served_sizes(self, variant_id: str) -> list[list[int]]:
        """The shapes a variant can actually make: what its engine bundle says it was
        built for, or 1024x1024 for a bundle that says nothing. Planes without
        engines can draw anything, and offer what the engines will serve."""
        serving = self._serving[variant_id]
        meta = config.ENGINE_DIR / serving.engine / "metadata.json"
        if not isinstance(self.backend, TensorRTBackend) and not meta.is_file():
            return [list(size) for size in config.SDXL_SIZES] if serving.architecture == "sdxl" else [[1024, 1024]]
        # The bundle's own word wherever it can be read, GPU or not: the catalog
        # function (catalog_app.py) serves a GPU app's catalog from a CPU.
        try:
            return [list(size) for size in json.loads(meta.read_text()).get("sizes", [[1024, 1024]])]
        except (OSError, ValueError):
            return [[1024, 1024]]

    def _load_catalog(self, doc: dict, base: str, arch: str) -> None:
        for raw in doc["variants"]:
            if raw["id"] in self._serving:
                raise ValueError(
                    f"duplicate variant id {raw['id']!r} across catalogs; ids address "
                    f"engines and must be unique"
                )
            reg = raw["registry"]
            self._variants.append(Variant(
                id=raw["id"],
                label=raw["label"],
                precision=raw["precision"],
                style=raw["style"],
                base=base,
                lora_name=raw.get("loraName"),
                size_gb=reg["sizeGB"],
                vram_gb=reg["vramGB"],
                steps_per_sec=reg["stepsPerSec"],
                quality=reg["quality"],
                default_steps=reg["defaultSteps"],
                blurb=raw["blurb"],
                licence=raw["licence"],
            ))
            sv = raw.get("serving", {})
            self._serving[raw["id"]] = Serving(
                engine=sv.get("engine", raw["id"]),
                precision=sv.get("precision", "fp16"),
                lora=sv.get("lora"),
                architecture=arch,
            )

    def _build_backends(self, architectures: list[str], base_models: dict[str, str],
                        max_resident: int) -> None:
        """One backend per architecture served. `self.backend` stays the default
        plane, which is what /healthz and / report -- those are per-process."""
        base_model = base_models.get(architectures[0], "")
        use_gpu = not config.FORCE_DEMO and cuda_available()
        want_diffusers = config.BACKEND == "diffusers"
        self.backend: Backend
        if use_gpu and want_diffusers and _diffusers_available():
            log.info("Diffusers backend (PyTorch baseline, attention=%s)", config.ATTENTION)
            self.backend = DiffusersBackend(base_model, attention=config.ATTENTION)
        elif use_gpu and not want_diffusers and _trt_available():
            log.info("CUDA + TensorRT detected -- using TensorRTBackend (real metrics)")
            self.backend = TensorRTBackend(config.ENGINE_DIR, max_resident)
        else:
            if config.FORCE_DEMO:
                reason = "STUDIO_DEMO set"
            elif not cuda_available():
                reason = "no CUDA device"
            elif want_diffusers:
                reason = "diffusers not importable"
            else:
                reason = "tensorrt not importable"
            log.warning("DEMO plane (%s) -- metrics are simulated, not measured", reason)
            self.backend = DemoBackend()

        # Every architecture runs on the default backend unless it needs its own.
        # On the demo and diffusers planes that is all of them: neither depends on
        # the engine layout, and a simulated FLUX result is still a FLUX result.
        self._backends: dict[str, Backend] = {a: self.backend for a in architectures}

        if isinstance(self.backend, TensorRTBackend):
            # Imported inside the branch rather than at module scope: these modules
            # import the LRU base and the image helpers back out of this one.
            if "flux" in architectures:
                from flux_pipelines import FluxTensorRTBackend

                log.info("FLUX catalog present -- adding the %s plane",
                         FluxTensorRTBackend.plane)
                self._backends["flux"] = FluxTensorRTBackend(config.ENGINE_DIR,
                                                             max_resident)
            # A separate plane rather than a branch inside the FLUX.1 one: FLUX.2
            # differs in conditioning, latent layout, position ids and engine
            # inputs, and every one of those fails by rendering a plausible image.
            if "flux2" in architectures:
                from flux2_pipelines import Flux2TensorRTBackend

                log.info("FLUX.2 catalog present -- adding the %s plane",
                         Flux2TensorRTBackend.plane)
                self._backends["flux2"] = Flux2TensorRTBackend(config.ENGINE_DIR,
                                                               max_resident)

    @property
    def plane(self) -> str:
        return self.backend.plane

    def variants(self) -> list[Variant]:
        return self._variants

    def has(self, variant_id: str) -> bool:
        return variant_id in self._by_id

    def get(self, variant_id: str) -> Variant:
        return self._by_id[variant_id]

    def upscale(self, params, emit: Emit):
        """POST /upscale: only SDXL engine bundles with a VAE encoder can."""
        from schemas import UpscaleResult

        variant = self._by_id[params.variant_id]
        serving = self._serving[variant.id]
        backend = self._backends.get(serving.architecture, self.backend)
        if not hasattr(backend, "upscale"):
            raise ValueError(f"{variant.id} cannot upscale")
        out = backend.upscale(variant, serving, params, emit)
        return UpscaleResult(variant_id=variant.id, **out)

    def run(self, params: GenerationParams, emit: Emit) -> GenerationResult:
        variant = self._by_id[params.variant_id]
        serving = self._serving[variant.id]
        backend = self._backends.get(serving.architecture, self.backend)
        out = backend.generate(variant, serving, params, emit)
        return GenerationResult(
            image_url=out.image_url,
            variant_id=variant.id,
            params=params,
            metrics=Metrics(
                cold=out.cold,
                latency_ms=LatencyBreakdown(
                    cold_load=out.cold_load_ms,
                    denoise=out.denoise_ms,
                    vae_decode=out.vae_ms,
                    total=out.total_ms,
                    text_encode=out.text_encode_ms or None,
                ),
                throughput_steps_per_sec=out.throughput,
                vram_peak_gb=out.vram_peak_gb,
            ),
        )
