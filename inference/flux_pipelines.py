"""The FLUX serving plane: a DiT over packed latents, flow-matched.

A sibling of TensorRTBackend rather than a mode of it. Every line of the SDXL
denoise loop differs for FLUX -- the conditioning, the latent rank, the absence of
classifier-free guidance, the scheduler and the VAE scaling -- so parameterising
it would put an `if architecture ==` inside the one loop whose p95 is the product.
What genuinely is shared is shared by import: `TRTEngine`, the `_ResidentBundles`
LRU, `_tensor_to_image`, `_img_to_data_url` and `_log_tensor_stats`.

Bundle layout under `<engine_dir>/<serving.engine>/`:
    transformer.plan  vae_decoder.plan  metadata.json
and, shared by every FLUX variant, `<engine_dir>/_flux-encoders/`:
    tokenizer/  tokenizer_2/  text_encoder/  text_encoder_2/

Two departures from the SDXL plane worth stating plainly:

* **T5 and CLIP run in torch, not TensorRT.** That gives up "no torch models at
  request time", but not the property that actually matters: nothing is fetched
  from the Hub at request time, because the encoder weights ship inside the
  bundle and load with `local_files_only=True`. They are converted to engines
  later; `metadata.json["t5_backend"]` records which is in use so that swap is a
  metadata change plus a `.plan`, not a code fork.
* **No classifier-free guidance.** FLUX.1-schnell is guidance-distilled, so there
  is no uncond pass, no batch-2 concat and no `guidance` input at all (its
  transformer is built with `guidance_embeds=False`). `params.guidance` is
  therefore ignored, which the variant blurb should say. This is also why the
  engine profile pins batch 1.
"""

from __future__ import annotations

import logging
import time
from dataclasses import dataclass, field
from typing import Optional

from metrics import cuda_sync, peak_vram_gb, reset_peak_vram
from pipelines import (
    GenOutput,
    Serving,
    _img_to_data_url,
    _log_tensor_stats,
    _ResidentBundles,
    _tensor_to_image,
)
from schemas import GenerationParams, Variant

log = logging.getLogger("studio.flux")


@dataclass
class _FluxBundle:
    """One FLUX variant's engines, torch encoders and resolved build metadata."""

    transformer: object          # TRTEngine
    vae: object                  # TRTEngine
    clip: object                 # torch CLIPTextModel, pooled projection only
    t5: object                   # torch T5EncoderModel, sequence context
    tokenizers: tuple            # (CLIPTokenizer, T5TokenizerFast)
    meta: dict = field(default_factory=dict)


def denoise(transformer, packed, context, pooled, img_ids, txt_ids, sched, timesteps,
            emit=None, on_step=None):
    """Run the flow-matching loop and return the final packed latents.

    Split out of `generate` and device-agnostic on purpose: it is the part most
    likely to be silently wrong, and this way it can be exercised on CPU against a
    fake engine. `transformer` needs only an `infer(feeds) -> dict` method, which
    is TRTEngine's whole interface.

    `on_step(i, packed, velocity, sigma)` hears every step before the scheduler
    moves it on, as SDXL's hook does: media production decodes x_t - sigma * v,
    the clean image the step predicts (serverless/modal_media.py).
    """
    import torch

    dtype = packed.dtype
    for i, t in enumerate(timesteps):
        # The scheduler counts timesteps in 0..1000, the transformer expects 0..1.
        # Dropping this /1000 yields a plausible but wrong image and nothing in the
        # logs, so it is asserted in pipelines/tests/test_flux_backend.py.
        timestep = (t / 1000.0).reshape(1).to(dtype)
        velocity = transformer.infer({
            "hidden_states": packed,
            "timestep": timestep,
            "encoder_hidden_states": context,
            "pooled_projections": pooled,
            "img_ids": img_ids,
            "txt_ids": txt_ids,
        })["output"]
        if on_step is not None:
            on_step(i, packed, velocity, sched.sigmas[i])
        packed = sched.step(velocity, i, packed).to(dtype)
        if emit is not None:
            emit({"type": "progress", "step": i + 1, "totalSteps": len(timesteps)})
    assert torch.is_tensor(packed)
    return packed


class FluxTensorRTBackend(_ResidentBundles):
    """FLUX.1-schnell from prebuilt TensorRT engines."""

    plane = "tensorrt-flux"

    # Fallbacks for bundles built before a given metadata key existed. The real
    # values belong to the checkpoint and are written into metadata.json at build
    # time: a wrong `shift` or a dropped `vae_shift` is a quality regression that
    # renders perfectly happily, so they are recorded rather than assumed.
    DEFAULTS = {
        "latent_channels": 16,
        "vae_downsample": 8,
        "vae_scale": 0.3611,
        "vae_shift": 0.1159,
        "max_sequence_length": 256,     # schnell; dev uses 512
        "scheduler_params": {"shift": 1.0, "use_dynamic_shifting": False},
    }

    #: Internal overrides for media production (serverless/modal_media.py): the
    #: initial noise, `[1, 16, H/8, W/8]` before packing, so a seed loop can travel
    #: between two seeds' noises, and a per-step hook (see `denoise`) for Resolve
    #: captures. Attributes rather than arguments, so `generate` keeps the Backend
    #: protocol's signature; never set over HTTP.
    initial_latents: Optional[object] = None
    on_step: Optional[object] = None

    def _cfg(self, bundle: _FluxBundle, key: str):
        return bundle.meta.get(key, self.DEFAULTS[key])

    @staticmethod
    def _check_resolution(bundle: _FluxBundle, variant: Variant,
                          params: GenerationParams) -> None:
        """Reject a size the engine was not built for, in words.

        FLUX packs latents into a token sequence, so the image size *is* the
        transformer's sequence length -- 1024 tokens at 512x512, 4096 at 1024x1024
        -- and TensorRT bakes that in: `transformer_profiles` is deliberately
        static because the dynamic sequence axis was silently collapsed by the
        builder. Without this check a mismatched request surfaces as a shape error
        from inside `set_input_shape`, naming neither the engine's resolution nor
        the request's.
        """
        want_h = bundle.meta.get("resolution")
        want_w = bundle.meta.get("width", want_h)
        if want_h is None:
            return          # bundle predates the key; let TRT speak
        if (params.height, params.width) != (want_h, want_w):
            raise ValueError(
                f"{variant.id} is a {want_w}x{want_h} engine; got a request for "
                f"{params.width}x{params.height}. FLUX engines are built per "
                f"resolution -- pick a variant built for this size."
            )

    def _load_bundle(self, serving: Serving) -> _FluxBundle:
        import json

        import torch
        from transformers import CLIPTextModel, CLIPTokenizer, T5EncoderModel, T5TokenizerFast

        from flux_runtime import FLUX_ENGINE_FILES
        from trt_runtime import TRTEngine

        d = self.engine_dir / serving.engine
        if not d.is_dir():
            raise FileNotFoundError(f"FLUX engine bundle not found: {d}")

        meta = {}
        meta_path = d / "metadata.json"
        if meta_path.is_file():
            meta = json.loads(meta_path.read_text())

        names = meta.get("engines", list(FLUX_ENGINE_FILES))
        engines = {n: TRTEngine(d / f"{n}.plan") for n in names}

        # T5-XXL is ~9.5 GB in bf16 and identical for every FLUX variant, so the
        # encoders are staged once beside the bundles rather than copied into each
        # one. `encoders_dir` is relative to the engine dir; absent means the older
        # layout where they lived inside the bundle.
        enc = (self.engine_dir / meta["encoders_dir"]) if "encoders_dir" in meta else d

        # local_files_only: a cold start must never depend on the Hub being up, and
        # FLUX's repos are gated, so a silent re-fetch would fail in production
        # rather than in the build.
        clip = CLIPTextModel.from_pretrained(
            enc / "text_encoder", torch_dtype=torch.bfloat16, local_files_only=True).to("cuda").eval()
        t5 = T5EncoderModel.from_pretrained(
            enc / "text_encoder_2", torch_dtype=torch.bfloat16, local_files_only=True).to("cuda").eval()

        return _FluxBundle(
            transformer=engines["transformer"],
            vae=engines["vae_decoder"],
            clip=clip,
            t5=t5,
            tokenizers=(
                CLIPTokenizer.from_pretrained(enc / "tokenizer", local_files_only=True),
                T5TokenizerFast.from_pretrained(enc / "tokenizer_2", local_files_only=True),
            ),
            meta=meta,
        )

    def _encode(self, bundle: _FluxBundle, prompt: str, max_seq: int):
        """FLUX conditioning: a CLIP pooled vector and a T5 sequence.

        Unlike SDXL these are two separate transformer inputs, not a feature-dim
        concatenation, and only T5 contributes a sequence. CLIP is truncated to its
        own 77 tokens and contributes the pooled projection alone.
        """
        import torch

        tok_clip, tok_t5 = bundle.tokenizers

        clip_ids = tok_clip(prompt, padding="max_length", max_length=77, truncation=True,
                            return_tensors="pt").input_ids.to("cuda")
        t5_ids = tok_t5(prompt, padding="max_length", max_length=max_seq, truncation=True,
                        return_tensors="pt").input_ids.to("cuda")

        with torch.no_grad():
            pooled = bundle.clip(clip_ids, output_hidden_states=False).pooler_output
            context = bundle.t5(t5_ids, output_hidden_states=False)[0]
        return context, pooled

    def generate(self, variant: Variant, serving: Serving, params: GenerationParams,
                 emit) -> GenOutput:
        import torch

        from flux_runtime import (
            FlowMatchEulerScheduler,
            pack_latents,
            prepare_latent_image_ids,
            prepare_text_ids,
            unpack_latents,
        )

        cold_before = not self.is_resident(variant.id)
        emit({
            "type": "status",
            "stage": "load",
            "message": (f"Cold-loading {variant.label} engines into VRAM..." if cold_before
                        else f"{variant.label} resident -- warm start"),
            "cold": cold_before,
        })
        bundle, cold, cold_ms = self._ensure_loaded(variant, serving)
        self._check_resolution(bundle, variant, params)

        reset_peak_vram()
        gen = torch.Generator(device="cuda").manual_seed(int(params.seed))

        channels = self._cfg(bundle, "latent_channels")
        downsample = self._cfg(bundle, "vae_downsample")
        max_seq = self._cfg(bundle, "max_sequence_length")
        sched_params = self._cfg(bundle, "scheduler_params")

        emit({"type": "status", "stage": "denoise", "message": "Running denoising loop...", "cold": cold})

        # Timed and reported: T5-XXL is 4.7B running in torch, and at four denoise
        # steps it is a large share of the request rather than a rounding error.
        cuda_sync()
        encode_start = time.perf_counter()
        context, pooled = self._encode(bundle, params.prompt, max_seq)
        cuda_sync()
        encode_ms = (time.perf_counter() - encode_start) * 1000.0

        # --- latents: 16 channels, then 2x2 packed into a token sequence -----
        h = params.height // downsample
        w = params.width // downsample
        latents = torch.randn((1, channels, h, w), generator=gen, device="cuda",
                              dtype=torch.bfloat16)
        if self.initial_latents is not None:
            latents = self.initial_latents.to("cuda", torch.bfloat16)
        packed = pack_latents(latents)
        seq_len = packed.shape[1]

        img_ids = prepare_latent_image_ids(h, w, device="cuda", dtype=torch.bfloat16)
        txt_ids = prepare_text_ids(context.shape[1], device="cuda", dtype=torch.bfloat16)
        # Rank is version-dependent in diffusers (it moved from [B,S,3] to [S,3]);
        # the engine was exported against rank 2, and the wrong rank is a scrambled
        # image rather than an error, so assert rather than trust.
        assert img_ids.ndim == 2 and txt_ids.ndim == 2, (
            f"FLUX position ids must be rank 2, got img={tuple(img_ids.shape)} "
            f"txt={tuple(txt_ids.shape)}"
        )

        sched = FlowMatchEulerScheduler(**sched_params)
        timesteps = sched.set_timesteps(params.steps, image_seq_len=seq_len)
        # init_noise_sigma is 1.0 for flow matching, so the noise is used unscaled.

        # --- denoise loop: batch 1, no CFG ----------------------------------
        cuda_sync()
        denoise_start = time.perf_counter()
        packed = denoise(bundle.transformer, packed, context, pooled, img_ids, txt_ids,
                         sched, timesteps, emit=emit, on_step=self.on_step)
        cuda_sync()
        denoise_ms = (time.perf_counter() - denoise_start) * 1000.0

        _log_tensor_stats("latents", packed)

        # --- VAE decode: unpack, then undo the scale AND the shift ----------
        emit({"type": "status", "stage": "decode", "message": "VAE decoding latents...", "cold": cold})
        vae_start = time.perf_counter()
        latents = unpack_latents(packed, params.height, params.width, downsample)
        latents = (latents / self._cfg(bundle, "vae_scale")) + self._cfg(bundle, "vae_shift")
        image_t = bundle.vae.infer({"latent": latents})["images"]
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
            total_ms=round(cold_ms + encode_ms + denoise_ms + vae_ms),
            text_encode_ms=round(encode_ms),
            vram_peak_gb=peak_vram_gb(),
            throughput=round(throughput, 2),
        )
