"""Offline: SDXL (+ optional LoRA) -> ONNX -> TensorRT engine bundle -> S3.

This is the *build* side of the TensorRT migration. HF is used here, once, to
pull the base weights and export them to ONNX; the resulting `.plan` engines are
what the serving plane runs (no HF/diffusers at request time). Invoked per
variant by pipelines/build_flow.py's build step on the real plane.

A bundle directory (published to ``s3://.../<engine>/``) contains:
    text_encoder.plan  text_encoder_2.plan  unet.plan  vae_decoder.plan
    tokenizer/  tokenizer_2/  metadata.json

Only the UNet is quantised; the VAE and text encoders stay FP16. Quantisation is
NVIDIA ModelOpt PTQ (`_quantize_unet_modelopt`) calibrated on real activations
captured by pipelines/capture_calib.py -- it replaced a fragile
IInt8EntropyCalibrator2 path that died with an illegal memory access.

Precision -> TensorRT build:
    fp16 -> weakly typed, FP16 flag.
    int8 -> weakly typed, INT8 + FP16 flags, scales read from the ONNX Q/DQ nodes.
            VALIDATED: 1.46x faster than fp16 at -18% VRAM, images correct.
            Deliberately NOT strongly typed -- that route needs an fp32 LayerNorm
            rewrite which breaks INT8 fusion and lands ~3x SLOWER than fp16.
    fp8  -> strongly typed (TRT has no weakly-typed FP8 path), via _fp8_pre_export
            and _fp8_convert_zp.
            *** NEVER VALIDATED END TO END. *** No FP8 engine has been built or
            served from this code. Treat it as a sketch, not a working path, and
            expect to iterate. See docs/int8-sdxl-tensorrt-notes.md, which also
            explains why NVIDIA's own quantize.py is the preferred route for new
            architectures.

GPU-only and heavy. Everything is imported lazily. The engine-build specifics
(opset, dynamic axes, calibration) follow NVIDIA's SDXL demo conventions but must
be validated on-device before production.
"""

from __future__ import annotations

import json
import logging
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

log = logging.getLogger("studio.build_engines")

# Static input shapes for a 1024x1024 SDXL at CFG batch 2 (uncond+cond).
_B, _SEQ, _LAT, _H, _W = 2, 77, 128, 1024, 1024

# Every (width, height) the SDXL engines serve: square and the three cinematic
# shapes (docs/frontend-rebuild-prompt.md, decision 21).
#
# One engine, one optimization profile per shape, each static in height and
# width. A single dynamic profile covering them all built fine and rendered
# every shape correctly, but cost the square shape 4.4% (2617 vs 2507 ms of
# denoise, 2026-10-16): the builder picks one set of kernels for the whole
# range. Per-shape profiles give each shape the kernels a static build would,
# and the serving runtime routes each call to the profile that fits
# (inference/trt_runtime.py). Square comes first: profile 0 is the default.
SDXL_SIZES = ((1024, 1024), (1344, 768), (768, 1344), (1536, 640))


def _sdxl_profiles() -> dict:
    """Per component, one TensorRT (min, opt, max) table per size in SDXL_SIZES."""
    def unet(h: int, w: int) -> dict:
        return {
            "sample": ((1, 4, h, w), (_B, 4, h, w), (_B, 4, h, w)),
            "timestep": ((1,), (_B,), (_B,)),
            "encoder_hidden_states": ((1, _SEQ, 2048), (_B, _SEQ, 2048), (_B, _SEQ, 2048)),
            "text_embeds": ((1, 1280), (_B, 1280), (_B, 1280)),
            "time_ids": ((1, 6), (_B, 6), (_B, 6)),
        }

    def vae(h: int, w: int) -> dict:
        return {"latent": ((1, 4, h, w),) * 3}

    latents = [(height // 8, width // 8) for width, height in SDXL_SIZES]
    return {
        "unet": [unet(h, w) for h, w in latents],
        "vae_decoder": [vae(h, w) for h, w in latents],
        # Upscale tiles are always 1024x1024 (inference/upscale.py).
        "vae_encoder": [{"image": ((1, 3, _H, _W),) * 3}],
    }


@dataclass
class EngineSpec:
    engine: str            # bundle key (== serving.engine)
    precision: str         # fp16 | int8 | fp8
    lora: Optional[str] = None  # LoRA name to fuse before export


def _normalise_lora(lora_path: Path) -> dict:
    """Load a LoRA safetensors and normalise its keys for diffusers.

    Community LoRAs vary in layout; the two mismatches we handle:
      * a doubled UNet prefix ``unet.unet.`` -> ``unet.`` (what breaks target-module
        matching with a "Target modules not found" ValueError), and
      * the ``.lora.down`` / ``.lora.up`` naming -> diffusers' ``.lora_A`` / ``.lora_B``.
    Keys already in diffusers form pass through untouched.
    """
    from safetensors.torch import load_file

    state = load_file(str(lora_path))
    out: dict = {}
    for key, val in state.items():
        k = key
        while k.startswith("unet.unet."):
            k = k.replace("unet.unet.", "unet.", 1)
        k = k.replace(".lora.down.weight", ".lora_A.weight").replace(".lora.up.weight", ".lora_B.weight")
        out[k] = val
    if out != state:
        log.info("  normalised %d LoRA keys for diffusers", sum(1 for a, b in zip(out, state) if a != b))
    return out


# Layers every recipe keeps in FP16. SDXL is numerically fragile: quantising the
# input/output convs, the time/added embeddings and the norms drives the UNet output
# to NaN -- a solid-black image even though the engine builds and runs. NVIDIA's SDXL
# recipe keeps these out (modelopt examples/diffusers/quantization/utils.py).
# Module-name substrings, matched as ModelOpt "*<name>*" wildcards.
KEEP_FP16 = ("time_emb_proj", "time_embedding", "conv_in", "conv_out", "conv_shortcut",
             "add_embedding", "pos_embed", "time_proj", "proj_out", "norm")

# The cross-attention projections that read the text: attn2's key and value take
# encoder_hidden_states, the CLIP token embeddings, as input. Those embeddings carry
# a few huge outlier channels, so a per-tensor INT8 scale sized to the outliers
# leaves the rest of the prompt a handful of levels -- the subject goes missing.
CROSS_ATTN_KV = ("attn2.to_k", "attn2.to_v")

# name -> (ModelOpt base config, SmoothQuant alpha or None, extra layers kept FP16).
# "max" is what shipped first and lost prompts (docs/int8-prompt-adherence.md). The
# recipe probe (serverless/modal_diag.py::compare_recipes) on 16 held-out prompts,
# mean CLIP score: fp16 29.18 | max 18.89 | max-xattn16 28.77 | smoothquant 29.21 |
# smoothquant-xattn16 29.13. SmoothQuant moves the text embeddings' outliers into
# the weights, so the whole UNet can stay INT8 and keep the prompt.
INT8_RECIPES: dict[str, tuple[str, Optional[float], tuple[str, ...]]] = {
    "max": ("INT8_DEFAULT_CFG", None, ()),
    "max-xattn16": ("INT8_DEFAULT_CFG", None, CROSS_ATTN_KV),
    "smoothquant": ("INT8_SMOOTHQUANT_CFG", 0.8, ()),
    "smoothquant-xattn16": ("INT8_SMOOTHQUANT_CFG", 0.8, CROSS_ATTN_KV),
}
DEFAULT_INT8_RECIPE = "smoothquant"


def _spread(files: list, n: int) -> list:
    """n files evenly across the list, not its first n.

    capture_calib writes each prompt's timesteps consecutively, so the first 64 of
    300 batches were 6 prompts out of 30 -- the rest never shaped a scale.
    """
    if len(files) <= n:
        return list(files)
    return [files[(i * len(files)) // n] for i in range(n)]


def _quant_config(precision: str, recipe: str) -> dict:
    """The ModelOpt config for a precision and recipe, with the FP16 layers excluded
    up front -- so they never calibrate, and SmoothQuant never folds a smoothing
    scale into a layer whose quantizer is then switched off."""
    import copy

    import modelopt.torch.quantization as mtq

    if precision == "int8":
        base, alpha, extra_fp16 = INT8_RECIPES[recipe]
        cfg = copy.deepcopy(getattr(mtq, base))
        if alpha is not None:
            cfg["algorithm"] = {"method": "smoothquant", "alpha": alpha}
    else:
        cfg, extra_fp16 = copy.deepcopy(mtq.FP8_DEFAULT_CFG), ()
    for name in KEEP_FP16 + extra_fp16:
        cfg["quant_cfg"][f"*{name}*"] = {"enable": False}
    return cfg


def _quantize_unet_modelopt(unet, precision: str, calib_dir: Path, calib_size: Optional[int] = None,
                            recipe: str = DEFAULT_INT8_RECIPE) -> None:
    """PTQ the UNet to INT8/FP8 with NVIDIA ModelOpt, calibrating on the real
    activations captured by pipelines/capture_calib.py.

    In place: the UNet gains Q/DQ modules that export to ONNX QuantizeLinear/
    DequantizeLinear (via the legacy exporter, opset 20). Only the UNet is
    quantized -- encoders and VAE stay fp16. `recipe` picks an INT8_RECIPES entry.
    """
    import modelopt.torch.quantization as mtq
    import torch

    # The calibration forward MUST run on GPU. build_bundle loads the pipe on CPU
    # (fine for the fp16 CPU ONNX export), but an SDXL UNet forward on CPU takes
    # minutes -- that looked like a hang and blew the 3 h build timeout. Move it.
    unet.to("cuda")

    cfg = _quant_config(precision, recipe)
    default_n = 64 if precision == "int8" else 128        # NVIDIA's SDXL calib sizes
    files = _spread(sorted(Path(calib_dir).glob("batch_*.pt")), calib_size or default_n)
    if not files:
        raise FileNotFoundError(f"no calibration batches in {calib_dir} -- run capture_calib.py")
    print(f"[calib] ModelOpt {precision} PTQ ({recipe if precision == 'int8' else 'fp8'}): "
          f"calibrating the UNet on {len(files)} batches", flush=True)

    def forward_loop(model):
        for i, f in enumerate(files):
            # nosemgrep: trailofbits.python.pickles-in-pytorch.pickles-in-pytorch -- our own calibration batches; weights_only=True loads tensors only, never pickled code
            b = torch.load(f, map_location=unet.device, weights_only=True)
            with torch.no_grad():
                model(
                    b["sample"].to(torch.float16),
                    b["timestep"].to(torch.float16),
                    b["encoder_hidden_states"].to(torch.float16),
                    added_cond_kwargs={
                        "text_embeds": b["text_embeds"].to(torch.float16),
                        "time_ids": b["time_ids"].to(torch.float16),
                    },
                )
            if (i + 1) % 16 == 0 or i + 1 == len(files):
                print(f"[calib] forward {i + 1}/{len(files)}", flush=True)

    mtq.quantize(unet, cfg, forward_loop)
    enabled = sum(1 for name, m in unet.named_modules()
                  if name.endswith("input_quantizer") and getattr(m, "is_enabled", False))
    print(f"[calib] mtq.quantize DONE -- {enabled} quantized layer inputs", flush=True)

    # Free the calibration cache but keep the UNet on GPU: the ONNX export runs its
    # tracing forward on the same device, and a CPU export of a 2.6B model is minutes-
    # slow. Freeing the cache here (calibration holds ~20 GB) is what makes the on-GPU
    # export -- constant folding included -- fit on the L40S without OOM.
    torch.cuda.empty_cache()


def _fp8_pre_export(unet) -> None:
    """FP8 workaround (NVIDIA's generate_fp8_scales): FP8 Conv can't export to ONNX
    directly, so force the quantizers to 8-bit and rescale amax by 127/448 (INT8 vs
    E4M3 range). The UNet then exports as INT8 Q/DQ, which _fp8_convert_zp flips to
    FP8 afterward. Call after ModelOpt calibration, before export.
    """
    import torch

    for _, module in unet.named_modules():
        iq = getattr(module, "input_quantizer", None)
        wq = getattr(module, "weight_quantizer", None)
        if isinstance(module, (torch.nn.Linear, torch.nn.Conv2d)) and iq is not None \
                and wq is not None and getattr(iq, "_amax", None) is not None:
            iq._num_bits = 8
            wq._num_bits = 8
            iq._amax = iq._amax * (127 / 448.0)
            wq._amax = wq._amax * (127 / 448.0)


def _fp8_convert_zp(onnx_path: Path) -> None:
    """FP8 workaround (NVIDIA's convert_zp_fp8): rewrite the exported INT8 Q/DQ
    zero-points to FP8 E4M3 so TRT builds a real FP8 engine. Rewrites in place.
    """
    import onnx
    import onnx_graphsurgeon as gs

    model = onnx.load(str(onnx_path), load_external_data=True)
    graph = gs.import_onnx(model)
    graph.cleanup().toposort()
    model = gs.export_onnx(graph)

    zp = {n.input[2] for n in model.graph.node
          if n.op_type == "QuantizeLinear" and len(n.input) > 2}
    log.info("FP8: converting %d Q/DQ zero-points INT8 -> E4M3", len(zp))
    for node in model.graph.node:
        if node.output and node.output[0] in zp:
            node.attribute[0].t.data_type = onnx.TensorProto.FLOAT8E4M3FN

    model = gs.export_onnx(gs.import_onnx(model).cleanup())
    onnx.save(model, str(onnx_path), save_as_external_data=True,
              all_tensors_to_one_file=True, location=onnx_path.name + "_data")


def _patch_unet_norms_for_export(unet) -> int:
    """Rewrite every nn.LayerNorm forward so the ONNX export is a *type-consistent* fp32
    fused LayerNormalization bracketed by explicit fp16<->fp32 Casts. Returns the count.

    torch.onnx exports nn.LayerNorm as the fused ONNX ``LayerNormalization`` with the input
    up-cast to fp32 (for stability) but the weight left fp16 -- a mixed-type node that
    onnxruntime and a strongly-typed TRT build both reject, and a weakly-typed build mis-
    compiles to NaN (black image). Doing the norm in fp32 with fp32 weight/bias makes the
    fused op's operands all fp32 (consistent -> parses + loads) and stable (variance over
    ~1280 channels overflows in true fp16, which a primitive fp16 norm hits on TRT even
    though CPU onnxruntime hides it by computing in fp32). Output is cast back to fp16, so
    only the norm itself runs fp32 -- the fused op keeps it fast. This is the root fix; the
    export then needs no downstream ONNX type surgery.
    """
    import types

    import torch
    import torch.nn.functional as F

    def _ln_forward(self, x):
        y = F.layer_norm(x.float(), self.normalized_shape,
                         self.weight.float() if self.weight is not None else None,
                         self.bias.float() if self.bias is not None else None, self.eps)
        return y.to(x.dtype)

    n = 0
    for module in unet.modules():
        if isinstance(module, torch.nn.LayerNorm):
            module.forward = types.MethodType(_ln_forward, module)
            n += 1
    return n


def build_bundle(spec: EngineSpec, base_model: str, out_root: Path, lora_dir: Path,
                 calib_dir: Optional[Path] = None, calib_size: Optional[int] = None,
                 recipe: str = DEFAULT_INT8_RECIPE) -> Path:
    """Build a full engine bundle for one variant. Returns its local directory."""
    import torch
    from diffusers import StableDiffusionXLPipeline

    bundle = out_root / spec.engine
    bundle.mkdir(parents=True, exist_ok=True)
    log.info("Building %s bundle (%s%s)", spec.engine, spec.precision,
             f", lora={spec.lora}" if spec.lora else "")

    pipe = StableDiffusionXLPipeline.from_pretrained(
        base_model, torch_dtype=torch.float16, use_safetensors=True, variant="fp16"
    )
    # SDXL's stock VAE overflows in fp16 and decodes to a solid black image. Swap
    # in the fp16-fix VAE so the fp16 VAE engine decodes correctly.
    from diffusers import AutoencoderKL
    pipe.vae = AutoencoderKL.from_pretrained("madebyollin/sdxl-vae-fp16-fix", torch_dtype=torch.float16)

    if spec.lora:
        lora_path = lora_dir / f"{spec.lora}.safetensors"
        if not lora_path.exists():
            raise FileNotFoundError(f"LoRA {lora_path} missing -- train it first (build_flow train step).")
        pipe.load_lora_weights(_normalise_lora(lora_path))
        pipe.fuse_lora()  # bake weights in so the exported engine carries the style

    # The legacy ONNX exporter (torch 2.4) -- required for the UNet's ModelOpt Q/DQ
    # (the dynamo exporter mangles Q/DQ) -- has a bug exporting SDPA attention. Force
    # eager attention everywhere so every component exports cleanly: swap the UNet's
    # attention processor and reload the CLIP text encoders as eager.
    from diffusers.models.attention_processor import AttnProcessor
    pipe.unet.set_attn_processor(AttnProcessor())
    from transformers import CLIPTextModel, CLIPTextModelWithProjection
    pipe.text_encoder = CLIPTextModel.from_pretrained(
        base_model, subfolder="text_encoder", torch_dtype=torch.float16,
        variant="fp16", attn_implementation="eager")
    pipe.text_encoder_2 = CLIPTextModelWithProjection.from_pretrained(
        base_model, subfolder="text_encoder_2", torch_dtype=torch.float16,
        variant="fp16", attn_implementation="eager")

    # Every ONNX export traces a forward on the model's own device. Keep the whole
    # pipe on GPU so the text-encoder and (large, 1024x1024) VAE-decoder exports run
    # on CUDA -- a CPU VAE-decoder export takes tens of minutes. Calibration/quant of
    # the UNet also needs GPU. Folding is disabled for the UNet export, so peak VRAM
    # stays well under the L40S's 47 GB even with all components resident.
    import torch as _torch
    if _torch.cuda.is_available():
        pipe.to("cuda")

    onnx_dir = bundle / "onnx"
    onnx_dir.mkdir(exist_ok=True)

    # Only the UNet is quantised (it dominates compute + VRAM); the VAE and text
    # encoders stay FP16. For INT8/FP8, quantise the UNet with ModelOpt *before*
    # export -- it inserts Q/DQ nodes calibrated on real activations, and the engine
    # is then a strongly-typed build. Only the UNet export changes (opset 20, legacy
    # exporter for correct Q/DQ); encoders + VAE are unchanged fp16.
    quantized = spec.precision in ("int8", "fp8")
    if quantized:
        if calib_dir is None:
            raise ValueError(f"{spec.precision} build needs calib_dir -- run capture_calib.py first")
        _quantize_unet_modelopt(pipe.unet, spec.precision, calib_dir, calib_size=calib_size, recipe=recipe)
        if spec.precision == "fp8":
            # FP8 builds strongly-typed, which rejects the mixed fp32/fp16 LayerNorm the
            # exporter emits -- so make every norm type-consistent (fp32-fused) first.
            # INT8 builds weakly-typed and auto-casts the mismatch, so it skips this (the
            # fp32 norm patch would kill INT8 fusion and make the engine ~3x slower).
            n_ln = _patch_unet_norms_for_export(pipe.unet)
            print(f"[build] patched {n_ln} LayerNorms to fp32-fused (fp8 strongly-typed export)", flush=True)
            _fp8_pre_export(pipe.unet)  # export as INT8 Q/DQ; _fp8_convert_zp flips to FP8

    # Export sequentially (not in a dict literal) so every other model can be evicted
    # from GPU before the UNet export -- with fp32 attention (upcast) the UNet export's
    # activations nearly fill the L40S, so leave it the whole card. Export the VAE first
    # too, then evict all three non-UNet models.
    components = {}
    components["text_encoder"] = (
        _export_text_encoder(pipe.text_encoder, onnx_dir, "text_encoder", pooled=False), "fp16")
    components["text_encoder_2"] = (
        _export_text_encoder(pipe.text_encoder_2, onnx_dir, "text_encoder_2", pooled=True), "fp16")
    components["vae_decoder"] = (_export_vae_decoder(pipe.vae, onnx_dir), "fp16")
    components["vae_encoder"] = (_export_vae_encoder(pipe.vae, onnx_dir), "fp16")
    pipe.text_encoder.to("cpu")
    pipe.text_encoder_2.to("cpu")
    pipe.vae.to("cpu")
    torch.cuda.empty_cache()
    components["unet"] = (
        _export_unet(pipe.unet, onnx_dir, opset=20 if quantized else 18,
                     dynamo=False if quantized else None), spec.precision)
    pipe.unet.to("cpu")
    torch.cuda.empty_cache()
    if spec.precision == "fp8":
        _fp8_convert_zp(onnx_dir / "unet.onnx")  # INT8 Q/DQ zero-points -> FP8 E4M3

    # Every ONNX is on disk now, so the torch models -- still resident on GPU from the
    # export -- are dead weight. TRT engine building needs almost the whole card (the
    # UNet strongly-typed build + text_encoder_2's large const allocations), so evict
    # them first, or the build OOMs with ~44 GB already held by these modules.
    for m in (pipe.unet, pipe.vae, pipe.text_encoder, pipe.text_encoder_2):
        m.to("cpu")
    torch.cuda.empty_cache()
    print("[build] torch models -> CPU, GPU freed for TRT engine builds", flush=True)

    profiles = _sdxl_profiles()
    for name, (onnx_path, precision) in components.items():
        _build_engine(onnx_path, bundle / f"{name}.plan", precision, profiles=profiles.get(name))

    # Tokenizers travel with the bundle so serving loads them offline.
    pipe.tokenizer.save_pretrained(str(bundle / "tokenizer"))
    pipe.tokenizer_2.save_pretrained(str(bundle / "tokenizer_2"))
    (bundle / "metadata.json").write_text(json.dumps({
        "engine": spec.engine, "precision": spec.precision, "lora": spec.lora,
        "base_model": base_model, "resolution": _H,
        # What the engines serve; inference/pipelines.py refuses anything else.
        "sizes": [list(size) for size in SDXL_SIZES],
        **({"recipe": recipe} if spec.precision == "int8" else {}),
    }, indent=2))

    del pipe
    torch.cuda.empty_cache()
    return bundle


# --------------------------------------------------------------------------- #
# ONNX export (one function per component; dynamic batch on the token dim)
# --------------------------------------------------------------------------- #


def _export_text_encoder(model, onnx_dir: Path, name: str, pooled: bool) -> Path:
    import torch

    path = onnx_dir / f"{name}.onnx"
    model = model.eval()
    ids = torch.zeros((1, _SEQ), dtype=torch.int32, device=model.device)
    outputs = ["hidden_states"] + (["pooled"] if pooled else [])

    class _Wrap(torch.nn.Module):
        def __init__(self, m):
            super().__init__()
            self.m = m
        def forward(self, input_ids):
            out = self.m(input_ids, output_hidden_states=True)
            hs = out.hidden_states[-2]                 # SDXL uses the penultimate layer
            return (hs, out[0]) if pooled else (hs,)

    torch.onnx.export(
        _Wrap(model), (ids,), str(path),
        input_names=["input_ids"], output_names=outputs,
        dynamic_axes={"input_ids": {0: "B"}, **{o: {0: "B"} for o in outputs}},
        opset_version=18,
    )
    return path


def _export_unet(unet, onnx_dir: Path, opset: int = 18, dynamo=None) -> Path:
    import torch

    path = onnx_dir / "unet.onnx"
    unet = unet.eval()
    dev, dt = unet.device, torch.float16
    # Trace at batch 1, not the CFG batch of 2. The batch axis is exported dynamic
    # (see dynamic_axes below) and the TRT profile fixes it to 1..2 at build time, so
    # the served engine still runs CFG batch 2. Tracing at batch 1 halves the ~18 GB of
    # activations the trace holds -- the headroom that lets constant folding (which
    # materialises fp32 copies of the 2.6B weights) finish without OOM on the L40S.
    eb = 1
    dummies = (
        torch.randn(eb, 4, _LAT, _LAT, dtype=dt, device=dev),          # sample
        torch.tensor([1.0] * eb, dtype=dt, device=dev),                # timestep
        torch.randn(eb, _SEQ, 2048, dtype=dt, device=dev),             # encoder_hidden_states
    )
    added = {"text_embeds": torch.randn(eb, 1280, dtype=dt, device=dev),
             "time_ids": torch.randn(eb, 6, dtype=dt, device=dev)}

    class _Wrap(torch.nn.Module):
        def __init__(self, m):
            super().__init__()
            self.m = m
        def forward(self, sample, timestep, encoder_hidden_states, text_embeds, time_ids):
            return self.m(sample, timestep, encoder_hidden_states,
                          added_cond_kwargs={"text_embeds": text_embeds, "time_ids": time_ids}).sample

    # ModelOpt Q/DQ (int8/fp8) must use the legacy exporter (dynamo=False) at opset 20 --
    # the dynamo exporter has a known Q/DQ bug (see NVIDIA's modelopt_export_sd). Constant
    # folding is OFF: with the fp32-fused LayerNorm patch the graph is already type-
    # consistent, so folding buys nothing, and it materialises fp32 copies of the 2.6B
    # weights that OOM the L40S once fp32 attention (upcast) inflates the trace too.
    extra = {} if dynamo is None else {"dynamo": dynamo, "do_constant_folding": False}
    print(f"[export] exporting UNet ONNX (opset {opset}, dynamo={dynamo}) ...", flush=True)
    torch.onnx.export(
        _Wrap(unet), (*dummies, added["text_embeds"], added["time_ids"]), str(path),
        input_names=["sample", "timestep", "encoder_hidden_states", "text_embeds", "time_ids"],
        output_names=["noise_pred"],
        # timestep must share the batch axis too, or the engine is inconsistent at
        # the profile's min-batch corner and build_serialized_network returns None.
        # The latent's height and width are dynamic as well: one engine serves
        # every shape in SDXL_SIZES.
        dynamic_axes={
            **{k: {0: "B"} for k in ["timestep", "encoder_hidden_states", "text_embeds", "time_ids"]},
            "sample": {0: "B", 2: "H", 3: "W"},
            "noise_pred": {0: "B", 2: "H", 3: "W"},
        },
        opset_version=opset,
        **extra,
    )
    print("[export] UNet ONNX exported", flush=True)
    return path


def _export_vae_decoder(vae, onnx_dir: Path) -> Path:
    import torch

    path = onnx_dir / "vae_decoder.onnx"
    vae = vae.eval()
    latent = torch.randn(1, 4, _LAT, _LAT, dtype=torch.float16, device=vae.device)

    class _Wrap(torch.nn.Module):
        def __init__(self, m):
            super().__init__()
            self.m = m
        def forward(self, latent):
            return self.m.decode(latent).sample

    torch.onnx.export(
        _Wrap(vae), (latent,), str(path),
        input_names=["latent"], output_names=["images"],
        dynamic_axes={"latent": {0: "B", 2: "h", 3: "w"}, "images": {0: "B", 2: "H", 3: "W"}},
        opset_version=18,
    )
    return path


def _export_vae_encoder(vae, onnx_dir: Path) -> Path:
    """The VAE's encoder, for Upscale's img2img tiles (inference/upscale.py).

    Image in [-1, 1] at 1024x1024 -- tiles are always that size -- to the mean of
    the latent distribution, unscaled; serving multiplies by the VAE scale, as it
    divides by it before decoding.
    """
    import torch

    path = onnx_dir / "vae_encoder.onnx"
    vae = vae.eval()
    image = torch.randn(1, 3, _H, _W, dtype=torch.float16, device=vae.device)

    class _Wrap(torch.nn.Module):
        def __init__(self, m):
            super().__init__()
            self.m = m

        def forward(self, image):
            return self.m.encode(image).latent_dist.mean

    torch.onnx.export(
        _Wrap(vae), (image,), str(path),
        input_names=["image"], output_names=["latent"],
        opset_version=18,
    )
    return path


# --------------------------------------------------------------------------- #
# TensorRT engine build
# --------------------------------------------------------------------------- #


def _UNetCalibrator(cache_path: Path, calib_dir: Optional[Path] = None, num_batches: int = 16):
    """INT8 entropy calibrator for the UNet, fed via torch device tensors.

    If ``calib_dir`` holds ``batch_*.pt`` files captured by
    ``pipelines/capture_calib.py`` (real UNet activations from actual denoising),
    it calibrates on those -- the correct way, giving faithful INT8 scales.
    Otherwise it falls back to random tensors: a *working* engine but poor scales
    and noisy quality (this is what made INT8 a "fallback"). TRT's computed scales
    are cached to ``cache_path``.

    Built inside a factory so ``tensorrt`` stays a lazy import.
    """
    import tensorrt as trt
    import torch

    shapes = {
        "sample": (_B, 4, _LAT, _LAT),
        "timestep": (_B,),
        "encoder_hidden_states": (_B, _SEQ, 2048),
        "text_embeds": (_B, 1280),
        "time_ids": (_B, 6),
    }
    files = sorted(Path(calib_dir).glob("batch_*.pt")) if calib_dir else []
    if files:
        log.info("INT8 calibrating on %d real activation batches from %s", len(files), calib_dir)
    else:
        log.warning("INT8 calibrating on RANDOM tensors (no calib_dir) -- scales will be poor")

    class _Calib(trt.IInt8EntropyCalibrator2):
        def __init__(self):
            super().__init__()
            self.cache_path = Path(cache_path)
            self.idx = 0
            self._buffers = {}  # keep refs so the device memory outlives get_batch

        def get_batch_size(self):
            return _B

        def get_batch(self, names):
            if files:
                if self.idx >= len(files):
                    return None
                # nosemgrep: trailofbits.python.pickles-in-pytorch.pickles-in-pytorch -- our own calibration batches; weights_only=True loads tensors only, never pickled code
                data = torch.load(files[self.idx], map_location="cpu", weights_only=True)
                self._buffers = {
                    n: data[n].to("cuda", torch.float16).contiguous() for n in names if n in data
                }
            else:
                if self.idx >= num_batches:
                    return None
                self._buffers = {
                    n: torch.randn(shapes[n], device="cuda", dtype=torch.float16).contiguous()
                    for n in names if n in shapes
                }
            self.idx += 1
            if len(self._buffers) != len(names):
                return None
            return [int(self._buffers[n].data_ptr()) for n in names]

        def read_calibration_cache(self):
            return self.cache_path.read_bytes() if self.cache_path.exists() else None

        def write_calibration_cache(self, cache):
            self.cache_path.write_bytes(cache)

    return _Calib()


def _build_engine(onnx_path: Path, plan_path: Path, precision: str, *,
                  profiles: Optional[dict] = None,
                  opt_level: Optional[int] = None,
                  workspace_gib: int = 8) -> None:
    """Build one engine. `profiles` maps input name -> (min, opt, max) shape and
    replaces the SDXL batch-1/2/2 default; FLUX needs it because its packed latent
    has a dynamic *sequence* dim, which the default would clamp to 2 tokens.
    """
    import tensorrt as trt

    class _Logger(trt.ILogger):
        # Collect ERROR/INTERNAL_ERROR messages so a failed (None) build reports
        # the real reason instead of a bare "returned None".
        def __init__(self):
            trt.ILogger.__init__(self)
            self.errors: list[str] = []

        def log(self, severity, msg):
            if severity <= trt.ILogger.Severity.ERROR:
                self.errors.append(msg)
            if severity <= trt.ILogger.Severity.INFO:
                print(f"[TRT] {msg}", flush=True)

    logger = _Logger()
    builder = trt.Builder(logger)
    # TRT 10 networks are always explicit-batch (the flag was removed); TRT 8
    # needs it set. Handle both so the same build box works across versions.
    flags = 0
    if hasattr(trt.NetworkDefinitionCreationFlag, "EXPLICIT_BATCH"):
        flags = 1 << int(trt.NetworkDefinitionCreationFlag.EXPLICIT_BATCH)
    # INT8 builds WEAKLY-typed with the INT8+FP16 flags: TRT reads the Q/DQ scales from the
    # ONNX but keeps its fast INT8 tensor-core tactics and auto-casts the mixed-precision
    # LayerNorm the exporter emits (so no fp32 norm patch, which killed INT8 fusion and made
    # the engine ~3x slower than fp16). The "weakly-typed INT8 is NaN" belief was wrong: the
    # NaN was a serving-side dtype bug (fp32 latents bound to the fp16 sample input), fixed
    # in inference/trt_runtime.py. FP8 stays strongly-typed (TRT has no weakly-typed FP8).
    strongly_typed = precision == "fp8"
    if strongly_typed and hasattr(trt.NetworkDefinitionCreationFlag, "STRONGLY_TYPED"):
        flags |= 1 << int(trt.NetworkDefinitionCreationFlag.STRONGLY_TYPED)
    network = builder.create_network(flags)
    parser = trt.OnnxParser(network, logger)
    # parse_from_file (not parse(read_bytes())) so TRT can resolve weights that
    # torch.onnx.export stored as external data sidecar files next to the .onnx.
    if not parser.parse_from_file(str(onnx_path)):
        errs = "; ".join(str(parser.get_error(i)) for i in range(parser.num_errors))
        raise RuntimeError(f"ONNX parse failed for {onnx_path.name}: {errs}")

    cfg = builder.create_builder_config()
    # 8 GiB was enough for every image engine this repo has built, and is not
    # enough for video. TensorRT silently drops any tactic whose scratch
    # exceeds the workspace, so a limit set below what a fused attention kernel
    # needs leaves only the unfused tactic - which at 75,600 tokens wants
    # 917 GB for the score matrix, fails to allocate, and produces
    #
    #   IBuilder::buildSerializedNetwork: Error Code 10: Internal Error
    #   (Could not find any implementation for node {ForeignNode[...]})
    #
    # a message that says nothing about workspace. Callers serving long
    # sequences should raise it; `workspace_gib` exists so that is a decision
    # rather than a constant.
    cfg.set_memory_pool_limit(trt.MemoryPoolType.WORKSPACE,
                              workspace_gib << 30)

    # Keep the layer-precision and tactic metadata in the plan. Without it
    # EngineInspector reports names only, and there is no way to answer "how much of
    # this engine is actually running in the precision on the label" -- which for a
    # project whose product is a precision-vs-latency comparison is the question.
    # Costs a little plan size and nothing at runtime.
    detailed = getattr(trt.ProfilingVerbosity, "DETAILED", None)
    if detailed is not None:
        cfg.profiling_verbosity = detailed

    def _set(flag_name: str) -> bool:
        # BuilderFlag member names vary slightly across TensorRT versions; resolve
        # by name and skip (with a warning) rather than crash on a missing attr.
        flag = getattr(trt.BuilderFlag, flag_name, None)
        if flag is None:
            log.warning("TensorRT BuilderFlag.%s unavailable (trt %s) -- skipping", flag_name, trt.__version__)
            return False
        cfg.set_flag(flag)
        return True

    if strongly_typed:
        # FP8: precision comes entirely from the Q/DQ nodes; no builder flags allowed.
        pass
    elif precision == "int8":
        # Weakly-typed INT8: enable INT8 (use the Q/DQ scales + INT8 tensor-core tactics)
        # and FP16 (run everything not quantised in fp16, not fp32). This is what makes the
        # engine actually faster than the fp16 baseline.
        _set("INT8")
        _set("FP16")
    elif precision == "bf16":
        # BF16 only, deliberately without FP16 alongside: FLUX is bf16-native, and
        # offering both lets TRT silently pick fp16 kernels for it. Whether adding
        # FP16 is faster is a one-flag experiment, not an assumption to bake in.
        _set("BF16")
    else:
        _set("FP16")                                # fp16 fallback for unsupported layers

    if profiles:
        _add_explicit_profile(builder, network, cfg, profiles)
    else:
        _add_dynamic_profile(builder, network, cfg, trt)

    print(f"[build-trt] building {plan_path.name} ({precision}, strongly_typed={strongly_typed}) ...", flush=True)
    serialized = builder.build_serialized_network(network, cfg)
    if serialized is None:
        detail = " | ".join(logger.errors[-6:]) or "no TRT error captured (see [TRT] log above)"
        raise RuntimeError(f"engine build failed for {onnx_path.name}: {detail}")
    # serialized is an IHostMemory (no len); .nbytes is its size, and write_bytes
    # accepts its buffer view -- so take the view. bytes() would copy the whole
    # plan a second time in host RAM, which is 24 GB wasted on a FLUX.1 transformer
    # and 64 GB on a 32B one.
    plan_path.write_bytes(memoryview(serialized))
    print(f"[build-trt] built {plan_path.name} ({serialized.nbytes / 1e6:.0f} MB, {precision})", flush=True)


def _add_explicit_profile(builder, network, cfg, profiles) -> None:
    """Set each input's (min, opt, max) shape from an explicit table -- or from a
    list of tables, one optimization profile each (SDXL's per-shape profiles).

    The SDXL default below assumes every dynamic dim means CFG batch. FLUX breaks
    that on both counts: batch is pinned at 1 (it is guidance-distilled, so there is
    no uncond pass) and the dynamic dim is the packed sequence length, which varies
    with resolution. Silently clamping that to 2 would build an engine that accepts a
    two-token image.
    """
    for table in (profiles if isinstance(profiles, list) else [profiles]):
        profile = builder.create_optimization_profile()
        for i in range(network.num_inputs):
            inp = network.get_input(i)
            if inp.name not in table:
                raise KeyError(
                    f"no shape profile for engine input {inp.name!r}; "
                    f"have {sorted(table)}"
                )
            lo, opt, hi = table[inp.name]
            profile.set_shape(inp.name, lo, opt, hi)
        cfg.add_optimization_profile(profile)


def _add_dynamic_profile(builder, network, cfg, trt) -> None:
    """Fix the batch dim to 2 (CFG); text encoders run batch 1..2."""
    profile = builder.create_optimization_profile()
    for i in range(network.num_inputs):
        inp = network.get_input(i)
        shape = list(inp.shape)
        lo = [1 if d == -1 else d for d in shape]
        opt = [2 if d == -1 else d for d in shape]
        hi = [2 if d == -1 else d for d in shape]
        profile.set_shape(inp.name, lo, opt, hi)
    cfg.add_optimization_profile(profile)


# --------------------------------------------------------------------------- #
# Publish
# --------------------------------------------------------------------------- #


def publish_s3(bundle: Path, s3_uri: str) -> None:
    """Upload a bundle to ``<s3_uri>/<bundle-name>/`` (skips the local onnx/ dir)."""
    import boto3

    assert s3_uri.startswith("s3://"), s3_uri
    bucket, _, prefix = s3_uri[len("s3://"):].partition("/")
    key_root = f"{prefix.rstrip('/')}/{bundle.name}" if prefix else bundle.name
    s3 = boto3.client("s3")
    for path in bundle.rglob("*"):
        if path.is_dir() or "onnx" in path.relative_to(bundle).parts:
            continue
        key = f"{key_root}/{path.relative_to(bundle).as_posix()}"
        s3.upload_file(str(path), bucket, key)
    log.info("  published %s -> s3://%s/%s", bundle.name, bucket, key_root)
