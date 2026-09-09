"""FLUX.2-dev served from prebuilt TensorRT engines.

A third serving plane beside SDXL's and FLUX.1's, not a branch inside FLUX.1's.
The two FLUX generations share a name and a flow-matching loop and differ in
almost everything the loop touches: conditioning comes from one Mistral3 VLM
rather than T5+CLIP, there is no pooled vector, `guidance` is an engine input,
position ids are rank 3 with four columns, and the latent pack is a transpose
rather than a 2x2 shuffle. Every one of those, wired wrong, renders a plausible
image and logs nothing -- so they get their own module rather than a flag.

Two things are deliberately *not* done here, because the build already did them:

* **No latent rescaling.** FLUX.2's VAE has no `scaling_factor` or `shift_factor`;
  it denormalises from its own BatchNorm running statistics. Those are checkpoint
  state, so they are baked into `vae_decoder.plan` together with unpatchify. The
  latents go from the denoise loop to the engine untouched.
* **No sequence-length guessing.** The engines are built per resolution, and the
  size is checked against metadata before anything runs.

The text encoder is 48 GB and stays resident, which is why this plane needs a
141 GB card: 64.4 GB of transformer plan plus 48 GB of encoder does not fit an
80 GB H100 in any precision. See docs/flux2-architecture.md.
"""

from __future__ import annotations

import logging
import time
from dataclasses import dataclass, field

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

log = logging.getLogger("studio.flux2")


@dataclass
class _Flux2Bundle:
    """One FLUX.2 variant's engines, torch text encoder and build metadata."""

    transformer: object          # TRTEngine
    vae: object                  # TRTEngine -- denorm + unpatchify + decode
    encoder: object              # torch Mistral3ForConditionalGeneration
    processor: object            # PixtralProcessor, used via apply_chat_template
    meta: dict = field(default_factory=dict)
    encode_cfg: dict = field(default_factory=dict)


def denoise(transformer, packed, context, img_ids, txt_ids, guidance,
            sched, timesteps, emit=None):
    """Run the flow-matching loop and return the final packed latents.

    Module-level and device-agnostic on purpose, exactly as FLUX.1's is: it is the
    part most likely to be silently wrong, and this way it runs on CPU against a
    fake engine. `transformer` needs only `infer(feeds) -> dict`.

    Note the timestep is fed in 0..1 while the scheduler counts 0..1000, and that
    `guidance` is passed on every step -- FLUX.2-dev has guidance embeddings where
    schnell was guidance-distilled and took no such input.
    """
    import torch

    dtype = packed.dtype
    for i, t in enumerate(timesteps):
        # device=packed.device, not the default: this scheduler returns plain
        # Python floats, so as_tensor would build a CPU tensor whose data_ptr is a
        # host address. TensorRT binds it without complaint and faults reading it.
        timestep = (torch.as_tensor(t, dtype=torch.float32, device=packed.device)
                    / 1000.0).reshape(1).to(dtype)
        velocity = transformer.infer({
            "hidden_states": packed,
            "encoder_hidden_states": context,
            "timestep": timestep,
            "img_ids": img_ids,
            "txt_ids": txt_ids,
            "guidance": guidance,
        })["output"]
        packed = sched.step(velocity, i, packed).to(dtype)
        if emit is not None:
            emit({"type": "progress", "step": i + 1, "totalSteps": len(timesteps)})
    assert torch.is_tensor(packed)
    return packed


def pad_to(input_ids, mask, length: int, pad_id: int):
    """Right-pad or truncate to exactly `length`, mask following suit.

    Done here rather than by the processor: transformers 5.x stopped forwarding
    `padding`/`max_length` through `apply_chat_template`'s **kwargs and only warns
    about it, so asking the processor produced a variable-length batch -- which a
    static engine profile rejects, and which surfaced as a CUDA illegal memory
    access rather than a shape error. It is also simply correct, since the engine's
    text axis is fixed at build time and not negotiable.
    """
    import torch

    have = input_ids.shape[1]
    if have == length:
        return input_ids, mask
    if have > length:
        return input_ids[:, :length], mask[:, :length]
    pad = torch.full((input_ids.shape[0], length - have), pad_id, dtype=input_ids.dtype)
    zeros = torch.zeros((mask.shape[0], length - have), dtype=mask.dtype)
    return torch.cat([input_ids, pad], dim=1), torch.cat([mask, zeros], dim=1)


def encode_prompt(encoder, processor, prompt: str, cfg: dict | None = None):
    """Prompt -> `[1, 512, 15360]` conditioning, the way Flux2Pipeline does it.

    Module-level so the FP8 calibration pass and the serving path cannot drift:
    calibrating a quantiser on conditioning that differs from what serving produces
    would tune the scales for the wrong distribution, and nothing would report it.

    Three details here are not guessable and all three are silent when wrong: the
    prompt goes through the processor's *chat template* with a system message rather
    than a plain tokenize; three specific hidden layers are read, not the last one;
    and the result is padded to the engine's fixed length. The layer indices and the
    system message are in no checkpoint file, so they travel with the staged encoder
    in encode.json.
    """
    import torch

    from flux2_runtime import (
        FLUX2_HIDDEN_LAYERS,
        FLUX2_MAX_SEQUENCE_LENGTH,
        stack_hidden_states,
    )

    cfg = cfg or {}
    layers = tuple(cfg.get("hidden_states_layers") or FLUX2_HIDDEN_LAYERS)
    max_len = cfg.get("max_sequence_length") or FLUX2_MAX_SEQUENCE_LENGTH
    system_message = cfg.get("system_message")

    messages = [[
        *([{"role": "system", "content": [{"type": "text", "text": system_message}]}]
          if system_message else []),
        {"role": "user", "content": [{"type": "text", "text": prompt}]},
    ]]
    inputs = processor.apply_chat_template(
        messages, add_generation_prompt=False, tokenize=True, return_dict=True,
        return_tensors="pt",
    )

    tok = getattr(processor, "tokenizer", processor)
    pad_id = next((int(v) for v in (getattr(tok, "pad_token_id", None),
                                    getattr(tok, "eos_token_id", None))
                   if v is not None), 0)
    input_ids, mask = pad_to(inputs["input_ids"], inputs["attention_mask"],
                             max_len, pad_id)

    device = next(encoder.parameters()).device
    with torch.no_grad():
        out = encoder(input_ids=input_ids.to(device), attention_mask=mask.to(device),
                      output_hidden_states=True, use_cache=False)
    context = stack_hidden_states(out.hidden_states, layers).to(torch.bfloat16)
    assert context.shape[1] == max_len, (
        f"conditioning is {context.shape[1]} tokens, engine expects {max_len}")
    return context


class Flux2TensorRTBackend(_ResidentBundles):
    """FLUX.2-dev from prebuilt TensorRT engines."""

    plane = "tensorrt-flux2"

    # Fallbacks for bundles built before a key existed. The real values are written
    # into metadata.json at build time from the checkpoint's own configs -- these
    # exist so a missing key is a stale bundle rather than a crash, not so the
    # values can be assumed.
    DEFAULTS = {
        "latent_channels": 32,
        "packed_features": 128,
        "pixels_per_token": 16,
        "max_sequence_length": 512,
    }

    def _cfg(self, bundle: _Flux2Bundle, key: str):
        return bundle.meta.get(key, self.DEFAULTS[key])

    @staticmethod
    def _check_resolution(bundle: _Flux2Bundle, variant: Variant,
                          params: GenerationParams) -> None:
        """Reject a size the engine was not built for, in words.

        FLUX.2 packs latents into a token sequence, so the image size *is* the
        transformer's sequence length, and TensorRT bakes it in. Without this the
        mismatch surfaces from inside `set_input_shape`, naming neither size.
        """
        want_h = bundle.meta.get("resolution")
        want_w = bundle.meta.get("width", want_h)
        if want_h is None:
            return
        if (params.height, params.width) != (want_h, want_w):
            raise ValueError(
                f"{variant.id} is a {want_w}x{want_h} engine; got a request for "
                f"{params.width}x{params.height}. FLUX.2 engines are built per "
                f"resolution -- pick a variant built for this size."
            )

    def _load_bundle(self, serving: Serving) -> _Flux2Bundle:
        import json

        import torch
        from transformers import AutoProcessor, Mistral3ForConditionalGeneration

        from flux2_runtime import FLUX2_ENGINE_FILES
        from trt_runtime import TRTEngine

        d = self.engine_dir / serving.engine
        if not d.is_dir():
            raise FileNotFoundError(f"FLUX.2 engine bundle not found: {d}")

        meta = {}
        if (d / "metadata.json").is_file():
            meta = json.loads((d / "metadata.json").read_text())

        names = meta.get("engines", list(FLUX2_ENGINE_FILES))
        engines = {n: TRTEngine(d / f"{n}.plan") for n in names}

        # The 48 GB encoder is staged once beside the bundles, not copied into each.
        enc = (self.engine_dir / meta["encoders_dir"]) if "encoders_dir" in meta else d

        encode_cfg = {}
        if (enc / "encode.json").is_file():
            encode_cfg = json.loads((enc / "encode.json").read_text())

        # local_files_only: a cold start must never depend on the Hub being up, and
        # FLUX.2-dev is gated, so a silent re-fetch would fail in production rather
        # than in the build.
        encoder = Mistral3ForConditionalGeneration.from_pretrained(
            enc / "text_encoder", torch_dtype=torch.bfloat16,
            local_files_only=True).to("cuda").eval()
        processor = AutoProcessor.from_pretrained(enc / "tokenizer",
                                                  local_files_only=True)

        return _Flux2Bundle(transformer=engines["transformer"],
                            vae=engines["vae_decoder"], encoder=encoder,
                            processor=processor, meta=meta, encode_cfg=encode_cfg)

    def _encode(self, bundle: _Flux2Bundle, prompt: str):
        """Prompt -> `[1, 512, 15360]` conditioning. See encode_prompt."""
        return encode_prompt(bundle.encoder, bundle.processor, prompt,
                             bundle.encode_cfg)

    def generate(self, variant: Variant, serving: Serving, params: GenerationParams,
                 emit) -> GenOutput:
        import torch

        from flux2_runtime import (
            Flux2FlowMatchScheduler,
            pack_latents,
            prepare_latent_ids,
            prepare_text_ids,
            unpack_latents,
        )

        cold_before = not self.is_resident(variant.id)
        emit({
            "type": "status", "stage": "load", "cold": cold_before,
            "message": (f"Cold-loading {variant.label} engines into VRAM..."
                        if cold_before else f"{variant.label} resident -- warm start"),
        })
        bundle, cold, cold_ms = self._ensure_loaded(variant, serving)
        self._check_resolution(bundle, variant, params)

        reset_peak_vram()
        gen = torch.Generator(device="cuda").manual_seed(int(params.seed))

        features = self._cfg(bundle, "packed_features")
        per_token = self._cfg(bundle, "pixels_per_token")

        # Timed separately and reported: a 24B encoder in torch is far too large to
        # fold silently into the denoise number.
        emit({"type": "status", "stage": "encode",
              "message": "Encoding the prompt...", "cold": cold})
        cuda_sync()
        t0 = time.perf_counter()
        context = self._encode(bundle, params.prompt)
        cuda_sync()
        encode_ms = (time.perf_counter() - t0) * 1000.0
        _log_tensor_stats("context", context)

        # --- latents: already packed by the VAE's own patchify -----------------
        h = params.height // per_token
        w = params.width // per_token
        latents = torch.randn((1, features, h, w), generator=gen, device="cuda",
                              dtype=torch.bfloat16)
        packed = pack_latents(latents)

        img_ids = prepare_latent_ids(params.height, params.width, device="cuda",
                                     dtype=torch.bfloat16)
        txt_ids = prepare_text_ids(context.shape[1], device="cuda",
                                   dtype=torch.bfloat16)
        assert img_ids.ndim == 3 and img_ids.shape[-1] == 4, (
            f"FLUX.2 position ids must be rank 3 with 4 columns, got "
            f"{tuple(img_ids.shape)}"
        )

        # Guidance-embedded, not classifier-free: one forward per step, and the
        # scale is an input rather than a second batch element.
        guidance = torch.full((1,), float(params.guidance), device="cuda",
                              dtype=torch.bfloat16)

        sched = Flux2FlowMatchScheduler(
            **{k: v for k, v in (bundle.meta.get("scheduler_params") or {}).items()
               if k in ("num_train_timesteps", "time_shift_type")})
        timesteps = sched.set_timesteps(params.steps, image_seq_len=packed.shape[1])

        emit({"type": "status", "stage": "denoise",
              "message": "Running denoising loop...", "cold": cold})
        cuda_sync()
        t0 = time.perf_counter()
        packed = denoise(bundle.transformer, packed, context, img_ids, txt_ids,
                         guidance, sched, timesteps, emit=emit)
        cuda_sync()
        denoise_ms = (time.perf_counter() - t0) * 1000.0
        _log_tensor_stats("latents", packed)

        # --- decode: no rescaling here; the engine does denorm + unpatchify ----
        emit({"type": "status", "stage": "decode",
              "message": "VAE decoding latents...", "cold": cold})
        t0 = time.perf_counter()
        latents = unpack_latents(packed, params.height, params.width)
        image_t = bundle.vae.infer({"latent": latents})["images"]
        cuda_sync()
        vae_ms = (time.perf_counter() - t0) * 1000.0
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
