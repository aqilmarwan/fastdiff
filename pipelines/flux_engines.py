"""Offline: FLUX.1-schnell -> ONNX -> TensorRT engine bundle.

The FLUX sibling of build_engines.py. Separate module rather than a branch inside
it, because every shape constant there is SDXL's (`_B, _SEQ, _LAT = 2, 77, 128`,
four latent channels, a 2048-wide encoder_hidden_states) and that file builds the
engines currently serving production. What is architecture-neutral is imported
rather than copied: `_build_engine` and `publish_s3`.

A bundle is the same contract as the SDXL one, with a different component list:
    transformer.plan  vae_decoder.plan
    tokenizer/  tokenizer_2/  text_encoder/  text_encoder_2/  metadata.json

Three things here differ from the SDXL build in ways that bite:

* **Dynamic sequence, static batch.** The packed latent is `[1, S, 64]` where S
  varies with resolution, and batch is pinned at 1 because schnell is
  guidance-distilled and needs no uncond pass. build_engines' profile helper
  assumes the opposite on both counts, so FLUX passes an explicit profile table.
* **The transformer is loaded on its own**, not via FluxPipeline. T5 is ~9.5 GB
  and CLIP another ~250 MB; neither is needed to export the transformer, and
  keeping them off the device is the single biggest memory win in a 12B export.
* **metadata.json is written to be read.** The VAE's scale and shift, the
  scheduler's parameters and the tokenizer sequence length are properties of the
  checkpoint, and serving reads them back rather than hardcoding them. They are
  taken from the checkpoint's own config files, never assumed.
"""

from __future__ import annotations

import json
import logging
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

log = logging.getLogger("studio.flux_engines")

@dataclass(frozen=True)
class FluxSpec:
    """Everything that differs between FLUX generations, in one place.

    These started as module constants, which was right while schnell was the only
    FLUX. FLUX.2 changes almost all of them -- a 32-channel VAE that patchifies
    itself, a transformer patch of 1, four position-id columns, `guidance` in place
    of `pooled_projections` -- and the failure mode for every one is a plausible
    image rather than an error. A spec makes the difference explicit and lets the
    same export and quantisation code serve both, instead of a second copy that
    drifts.

    See docs/flux2-architecture.md for where each FLUX.2 value was read from.
    """

    name: str
    latent_channels: int          # VAE latent channels
    vae_downsample: int           # VAE spatial compression
    vae_patch: int                # patchify inside the VAE (FLUX.2 does its own 2x2)
    transformer_patch: int        # patchify in the denoise loop (FLUX.1's 2x2)
    transformer_inputs: tuple     # ONNX input names, in the wrapper's argument order
    id_columns: int               # position-id width: 3 axes for FLUX.1, 4 for FLUX.2
    id_rank: int                  # 2 for FLUX.1's [S,C]; 3 for FLUX.2's [B,S,C]
    txt_len: int                  # tokenizer sequence length
    keep_exact: tuple             # FP8 keep-list, matched by exact module name
    keep_contains: tuple          # FP8 keep-list, matched by substring

    @property
    def pixels_per_token(self) -> int:
        """Image pixels per transformer token, along one axis.

        16 for both generations, but reached differently: FLUX.1 is 8x in the VAE
        and 2x2 in the loop, FLUX.2 is 8x and 2x2 both inside the VAE.
        """
        return self.vae_downsample * self.vae_patch * self.transformer_patch

    @property
    def packed_features(self) -> int:
        """Channel count of one packed token. 64 for FLUX.1, 128 for FLUX.2."""
        return self.latent_channels * (self.vae_patch ** 2) * (self.transformer_patch ** 2)

    def seq_len_for(self, height: int, width: int) -> int:
        return (height // self.pixels_per_token) * (width // self.pixels_per_token)


# Modules kept out of FP8 -- see the long rationale above FLUX1_SCHNELL's
# keep-lists below. EXACT vs CONTAINS matters: `proj_out` as a substring also
# catches single_transformer_blocks.N.proj_out, which is ordinary hot-path compute.
FLUX1_SCHNELL = FluxSpec(
    name="flux1-schnell",
    latent_channels=16,
    vae_downsample=8,
    vae_patch=1,
    transformer_patch=2,
    transformer_inputs=("hidden_states", "timestep", "encoder_hidden_states",
                        "pooled_projections", "img_ids", "txt_ids"),
    id_columns=3,
    id_rank=2,
    txt_len=256,                  # schnell's documented length (the tokenizer allows 512)
    keep_exact=(
        "x_embedder",             # packed latents -> hidden, the entry point
        "context_embedder",       # T5 context -> hidden
        "proj_out",               # hidden -> packed latents, the model's exit point
    ),
    keep_contains=(
        "time_text_embed",        # timestep + pooled CLIP conditioning
        "norm_out.linear",        # final AdaLN, scales the whole stream
        "norm1.linear",           # AdaLayerNormZero modulators, per block
        "norm1_context.linear",
    ),
)

# FLUX.2 drops `pooled_projections` (there is no CLIP and no pooled vector) and
# adds `guidance`, which Flux2Pipeline always passes. Three of FLUX.1's seven
# keep-list patterns match nothing here: `time_text_embed` is renamed, and the
# per-block norm1 modulators were hoisted to shared top-level modules. Since
# disable_fp8_on_fragile_layers only raises at *zero* matches, reusing FLUX.1's
# list would have looked like success and shipped as quality loss.
FLUX2_DEV = FluxSpec(
    name="flux2-dev",
    latent_channels=32,
    vae_downsample=8,
    vae_patch=2,                  # AutoencoderKLFlux2 patchifies internally
    transformer_patch=1,
    transformer_inputs=("hidden_states", "encoder_hidden_states", "timestep",
                        "img_ids", "txt_ids", "guidance"),
    id_columns=4,                 # axes_dims_rope has four entries
    id_rank=3,                    # [B, S, 4]
    txt_len=512,
    keep_exact=(
        "x_embedder",
        "context_embedder",
        "proj_out",
        "pos_embed",
    ),
    keep_contains=(
        "time_guidance_embed",    # FLUX.1's time_text_embed, renamed
        "norm_out.linear",
        # Shared across blocks in FLUX.2 rather than per-block, so keeping these
        # out of FP8 costs far less than FLUX.1's norm1.linear did.
        "double_stream_modulation_img.linear",
        "double_stream_modulation_txt.linear",
        "single_stream_modulation.linear",
    ),
)

# Module-level aliases, kept so existing FLUX.1 callers and tests read unchanged.
PATCH = FLUX1_SCHNELL.transformer_patch
VAE_DOWNSAMPLE = FLUX1_SCHNELL.vae_downsample
LATENT_CHANNELS = FLUX1_SCHNELL.latent_channels
PACKED_FEATURES = FLUX1_SCHNELL.packed_features            # 64
TRANSFORMER_INPUTS = FLUX1_SCHNELL.transformer_inputs
TRANSFORMER_OUTPUT = "output"


def seq_len_for(height: int, width: int, spec: FluxSpec = FLUX1_SCHNELL) -> int:
    """Packed token count for an image size: one token per 16x16 pixels."""
    return spec.seq_len_for(height, width)


class _TransformerWrap:
    """Positional-argument wrapper for ONNX export.

    torch.onnx.export traces positionally, but the transformer takes keywords and
    returns a dataclass, so the wrapper fixes an argument order -- the one
    `spec.transformer_inputs` declares -- and unwraps `.sample`.

    The order is the spec's rather than hardcoded because the two generations do
    not share it: FLUX.1 passes `pooled_projections` and no `guidance` (it is
    guidance-distilled), FLUX.2 the reverse. Passing the wrong set does not fail
    at export -- it produces an engine with the wrong bindings.
    """

    def __new__(cls, model, spec: FluxSpec = FLUX1_SCHNELL):
        import torch

        names = tuple(spec.transformer_inputs)

        class _Wrap(torch.nn.Module):
            def __init__(self, m):
                super().__init__()
                self.m = m

            def forward(self, *args):
                assert len(args) == len(names), (
                    f"{spec.name} expects {len(names)} inputs {names}, got {len(args)}"
                )
                return self.m(**dict(zip(names, args)), return_dict=False)[0]

        return _Wrap(model)


def transformer_dummies(seq_len: int, txt_len: int, joint_dim: int,
                        pooled_dim: Optional[int] = None, device="cpu", dtype=None,
                        spec: FluxSpec = FLUX1_SCHNELL, guidance: float = 4.0):
    """One dummy per `spec.transformer_inputs`, in that order.

    Position-id rank and width are the spec's: FLUX.1 is rank 2 `[S, 3]` (diffusers
    0.31), FLUX.2 is rank 3 `[B, S, 4]`. The wrong rank is a scrambled image rather
    than an error, so the export asserts it against the spec.
    """
    import torch

    dtype = dtype or torch.bfloat16
    kw = {"device": device, "dtype": dtype}

    def ids(length: int):
        shape = (length, spec.id_columns)
        if spec.id_rank == 3:
            shape = (1, *shape)
        return torch.zeros(*shape, **kw)

    available = {
        "hidden_states": lambda: torch.randn(1, seq_len, spec.packed_features, **kw),
        "timestep": lambda: torch.tensor([0.5], **kw),
        "encoder_hidden_states": lambda: torch.randn(1, txt_len, joint_dim, **kw),
        "pooled_projections": lambda: torch.randn(1, pooled_dim or 0, **kw),
        "img_ids": lambda: ids(seq_len),
        "txt_ids": lambda: ids(txt_len),
        # Flux2Pipeline builds this as torch.full([1], guidance_scale) expanded to
        # the batch, so it is a per-sample scalar rather than a schedule.
        "guidance": lambda: torch.full((1,), guidance, **kw),
    }
    missing = [n for n in spec.transformer_inputs if n not in available]
    if missing:
        raise NotImplementedError(f"no dummy defined for {missing}")
    return tuple(available[n]() for n in spec.transformer_inputs)


def transformer_profiles(txt_len: int, joint_dim: int,
                         pooled_dim: Optional[int] = None, seq_len: int = 0,
                         spec: FluxSpec = FLUX1_SCHNELL) -> dict:
    """TensorRT (min, opt, max) shapes keyed by input name. All static.

    **One engine serves one resolution.** The ONNX carries a dynamic sequence axis
    and TensorRT's parser preserves it -- `hidden_states` arrives as `(1, -1, 64)`
    -- but the builder then narrows the profile back to a single size no matter
    what maximum is requested. Measured on TensorRT 10.7 with a max of twice the
    opt: the built engine reports
    `profile0 = [(1, 64, 64), (1, 64, 64), (1, 64, 64)]`, and `set_input_shape` for
    anything larger returns False. Exporting with constant folding on changes
    nothing. FLUX's RoPE resolves its position embedding to a concrete token count
    during the build, and that pins the graph.

    So this asks for exactly one size rather than pretending otherwise: a profile
    that silently collapses is worse than one that never claimed to be dynamic.
    It is also what a latency benchmark wants -- static shapes give the builder its
    best tactics -- and the service caps requests at 1024x1024 anyway. Serving more
    than one resolution means one engine per resolution, which the bundle format
    already allows, with the size recorded in metadata.json.
    """
    def ids(length: int):
        shape = (length, spec.id_columns)
        return (1, *shape) if spec.id_rank == 3 else shape

    available = {
        "hidden_states": (1, seq_len, spec.packed_features),
        "timestep": (1,),
        "encoder_hidden_states": (1, txt_len, joint_dim),
        "pooled_projections": (1, pooled_dim or 0),
        "img_ids": ids(seq_len),
        "txt_ids": ids(txt_len),
        "guidance": (1,),
    }
    return {name: (available[name],) * 3 for name in spec.transformer_inputs}


def patch_norms_for_export(module) -> int:
    """Decompose every RMSNorm so the graph is exportable. Returns the count.

    FLUX normalises Q and K with RMSNorm. diffusers 0.31 computed it from
    primitives, but 0.32+ calls `F.rms_norm`, and torch's legacy ONNX exporter has
    no lowering for `aten::rms_norm` at any opset -- the export dies with
    UnsupportedOperatorError. The dynamo exporter handles it, but the SDXL work
    established that dynamo mangles ModelOpt's Q/DQ nodes, which the FP8 path
    depends on, so the legacy exporter has to keep working.

    The replacement is diffusers 0.31's own body, which is the reference this was
    validated against and exports cleanly. In place, so call it immediately before
    export; pipelines/tests/test_flux_norms.py checks it is numerically identical
    to whatever the installed diffusers does.
    """
    import torch

    def _rms_forward(self, hidden_states):
        input_dtype = hidden_states.dtype
        variance = hidden_states.to(torch.float32).pow(2).mean(-1, keepdim=True)
        hidden_states = hidden_states * torch.rsqrt(variance + self.eps)
        weight = getattr(self, "weight", None)
        if weight is not None:
            if weight.dtype in (torch.float16, torch.bfloat16):
                hidden_states = hidden_states.to(weight.dtype)
            hidden_states = hidden_states * weight
            bias = getattr(self, "bias", None)
            if bias is not None:
                hidden_states = hidden_states + bias
        else:
            hidden_states = hidden_states.to(input_dtype)
        return hidden_states

    import types

    n = 0
    for m in module.modules():
        # Match by name so both diffusers' RMSNorm and torch.nn.RMSNorm are covered
        # without importing either -- the class moved between diffusers versions.
        if type(m).__name__.endswith("RMSNorm") and hasattr(m, "eps"):
            m.forward = types.MethodType(_rms_forward, m)
            n += 1
    log.info("decomposed %d RMSNorm modules for ONNX export", n)
    return n


# Modules kept out of FP8. FLUX shares no module names with SDXL, so the SDXL
# filter (conv_in, time_emb_proj, add_embedding, ...) matches nothing here -- and a
# filter that matches nothing quantises the embeddings, builds a valid engine, and
# renders noise. pipelines/tests/test_flux_filter.py asserts this matches real
# modules and still leaves attention and the feed-forwards quantisable.
#
# The rationale, stated as a hypothesis to be measured rather than assumed: these
# produce scales and shifts that multiply the whole residual stream, so an FP8 error
# in one is a global perturbation rather than a local one. Same failure mode as
# SDXL's time_emb_proj and add_embedding.
# Modules kept out of FP8, split by how they are matched. FLUX shares no module
# names with SDXL, so the SDXL filter (conv_in, time_emb_proj, add_embedding, ...)
# matches nothing here -- and a filter that matches nothing quantises the
# embeddings, builds a valid engine, and renders noise.
#
# The rationale, stated as a hypothesis to be measured rather than assumed: keep the
# modules whose output multiplies or shifts the entire residual stream, because an
# FP8 error there is a global perturbation rather than a local one. Same failure
# mode as SDXL's time_emb_proj and add_embedding.
#
# EXACT vs CONTAINS matters more than it looks. `proj_out` as a substring also
# catches single_transformer_blocks.N.proj_out -- 38 of them in the real model --
# which is ordinary hot-path compute and does not meet the rationale above.
# Excluding those would quietly hand back most of what FP8 is for.
FLUX_KEEP_EXACT = FLUX1_SCHNELL.keep_exact
FLUX_KEEP_CONTAINS = FLUX1_SCHNELL.keep_contains


def keep_list_param_share(transformer, exact=(), contains=()) -> dict:
    """What fraction of the model's *weight* this keep-list holds out of FP8.

    The module count that disable_fp8_on_fragile_layers returns answers "did the
    patterns match anything". This answers the question that decides whether FP8
    pays at all, and the two can disagree completely: FLUX.2's keep-list matches
    four modules and holds back 2.5% of the weight, FLUX.1's matches 115 and holds
    back 18.5%, and FP8 was faster on the first and slower on the second.

    Delegates to model_probe so the number computed here at build time is the same
    number Phase 0 predicted from a meta-device model, by the same code. If the two
    ever disagree, that is a finding and not a rounding difference.
    """
    from model_probe import param_rows, quantised_param_share

    return quantised_param_share(param_rows(transformer), exact=exact,
                                 contains=contains)


def disable_fp8_on_fragile_layers(transformer, exact=None, contains=None,
                                  spec: FluxSpec = FLUX1_SCHNELL,
                                  min_expected: int = 1,
                                  warn_share: bool = True) -> int:
    """Turn the quantizers off on the fragile modules. Returns how many.

    Called after mtq.quantize and before the export. The keep-list comes from the
    spec because the two generations share almost none of it: FLUX.1's
    `time_text_embed` is `time_guidance_embed` in FLUX.2, and FLUX.1's per-block
    `norm1.linear`/`norm1_context.linear` modulators became shared top-level
    `*_modulation.linear` modules.

    `min_expected` exists because the old zero-check is too weak. Matching *nothing*
    raises, but so should matching implausibly few: reusing FLUX.1's list against
    FLUX.2 matches four of seven patterns, which looks like success at build time
    and only shows up as a degraded image an hour later. Callers that know how many
    modules to expect should say so.
    """
    exact = tuple(spec.keep_exact if exact is None else exact)
    contains = tuple(spec.keep_contains if contains is None else contains)
    n = 0
    for name, module in transformer.named_modules():
        hit = name in exact or any(k in name for k in contains)
        if not hit or not hasattr(module, "input_quantizer"):
            continue
        for q in ("input_quantizer", "weight_quantizer", "output_quantizer"):
            quantizer = getattr(module, q, None)
            if quantizer is not None:
                quantizer.disable()
        n += 1
    if n < max(1, min_expected):
        raise RuntimeError(
            f"the {spec.name} FP8 keep-list matched {n} quantised modules, expected at "
            f"least {max(1, min_expected)}. Too few means the embeddings or modulators "
            "get quantised, which builds a valid engine and renders a degraded or noisy "
            f"image with nothing failing at build time. exact={exact} contains={contains} "
            "-- check these against this checkpoint's named_modules()."
        )
    # The other end of the same mistake, and the one that is silent. Matching too
    # little raises above; matching too *much* builds a perfectly valid engine that
    # is mostly not quantised, and the only symptom is latency -- which is why it
    # went unnoticed on FLUX.1 for an entire bring-up. Warn, never raise: a heavy
    # keep-list is sometimes the deliberate choice, and the response is to argue
    # with the keep-list rather than to abort a build that will still run.
    if warn_share:
        try:
            from model_probe import keep_list_warning
            report = keep_list_param_share(transformer, exact=exact,
                                           contains=contains)
        except Exception as exc:                      # never block a build on a diagnostic
            log.warning("could not compute the keep-list parameter share: %s", exc)
        else:
            log.info("%s keep-list: %d modules, %.1f%% of parameters held out of FP8, "
                     "plan-size ratio floor %.3f", spec.name, n,
                     100 * report["kept_by_keeplist_share"],
                     1.0 - report["quantised_share"] / 2.0)
            warning = keep_list_warning(report)
            if warning:
                log.warning("%s: %s", spec.name, warning)
    log.info("kept %d fragile modules out of FP8 (%s)", n, spec.name)
    return n


def prepare_fp8_export(transformer) -> int:
    """Make FP8 quantizers exportable. Returns how many were rescaled.

    NVIDIA's generate_fp8_scales, applied to a DiT. FP8 tensor quantizers have no
    ONNX representation, so `torch.onnx.export` silently drops them: the graph comes
    out as plain bf16 with zero QuantizeLinear nodes, and TensorRT then builds a
    valid engine that is not quantised at all. Nothing anywhere raises -- you simply
    ship a bf16 engine labelled FP8.

    The workaround is NVIDIA's: force the quantizers to 8-bit so they export as INT8
    Q/DQ, rescaling amax by 127/448 for the difference between INT8's range and
    E4M3's, then rewrite the zero-points to E4M3 in the ONNX afterwards with
    convert_fp8_zero_points.

    Call after calibration and immediately before export.
    """
    import torch

    n = 0
    for _, module in transformer.named_modules():
        iq = getattr(module, "input_quantizer", None)
        wq = getattr(module, "weight_quantizer", None)
        # FLUX is all nn.Linear; Conv2d is included so the same helper covers a
        # convolutional backbone unchanged.
        if isinstance(module, (torch.nn.Linear, torch.nn.Conv2d)) and iq is not None \
                and wq is not None and getattr(iq, "_amax", None) is not None:
            iq._num_bits = 8
            wq._num_bits = 8
            iq._amax = iq._amax * (127 / 448.0)
            wq._amax = wq._amax * (127 / 448.0)
            n += 1
    log.info("prepared %d quantizers for FP8 export", n)
    return n


def convert_fp8_zero_points(onnx_path: Path) -> int:
    """Point every Q/DQ zero-point at an FP8 E4M3 constant. Returns the count.

    The second half of the workaround in prepare_fp8_export, and the step that
    actually decides what TensorRT builds: it reads the zero-point's dtype, so if
    this misses them the builder produces a perfectly good INT8 engine and nothing
    downstream says otherwise. That is not hypothetical -- it is what shipped to the
    first 12B FP8 build, whose engine contained 0 FP8 tensors and 649 INT8 ones.

    The exporter wires zero-points as `Constant -> Cast(to=INT8) -> QuantizeLinear`.
    Rewriting the Constant alone leaves the Cast forcing INT8; rewriting the Cast's
    `to` makes TensorRT reject the node outright ("Invalid Node ... Cast"). So the
    Constant is rewritten to FP8 zeros and the Q/DQ is repointed straight at it,
    leaving the Cast dead for cleanup. Direct Constant and initializer wirings are
    handled too, since the shape differs between exports.
    """
    import onnx
    import onnx_graphsurgeon as gs

    model = onnx.load(str(onnx_path), load_external_data=True)
    graph = gs.import_onnx(model)
    graph.cleanup().toposort()
    model = gs.export_onnx(graph)

    FP8 = onnx.TensorProto.FLOAT8E4M3FN
    by_out = {o: n for n in model.graph.node for o in n.output}
    inits = {i.name: i for i in model.graph.initializer}

    def as_fp8_zeros(tensor) -> None:
        """Zeros keep the same byte width from INT8, so only the dtype changes."""
        n_elems = 1
        for d in tensor.dims:
            n_elems *= d
        tensor.data_type = FP8
        tensor.raw_data = b"\x00" * max(n_elems, 1)
        del tensor.int32_data[:]
        del tensor.float_data[:]

    converted = 0
    qdq = [n for n in model.graph.node
           if n.op_type in ("QuantizeLinear", "DequantizeLinear") and len(n.input) > 2]
    for node in qdq:
        zp = node.input[2]
        producer = by_out.get(zp)
        if producer is not None and producer.op_type == "Cast" and producer.input:
            src = producer.input[0]
            src_node = by_out.get(src)
            if src_node is not None and src_node.op_type == "Constant":
                for attr in src_node.attribute:
                    if attr.name == "value":
                        as_fp8_zeros(attr.t)
                node.input[2] = src          # bypass the INT8 Cast
                converted += 1
                continue
            if src in inits:
                as_fp8_zeros(inits[src])
                node.input[2] = src
                converted += 1
                continue
        if producer is not None and producer.op_type == "Constant":
            for attr in producer.attribute:
                if attr.name == "value":
                    as_fp8_zeros(attr.t)
            converted += 1
        elif zp in inits:
            as_fp8_zeros(inits[zp])
            converted += 1

    if converted == 0:
        raise RuntimeError(
            f"no zero-points converted out of {len(qdq)} Q/DQ nodes. TensorRT would "
            f"build INT8 rather than FP8 and nothing downstream would say so."
        )

    # Drop the now-dead Cast nodes.
    graph = gs.import_onnx(model)
    graph.cleanup().toposort()
    onnx.save(gs.export_onnx(graph), str(onnx_path), save_as_external_data=True,
              all_tensors_to_one_file=True, location=onnx_path.name + "_data")
    log.info("converted %d of %d Q/DQ zero-points to FP8 E4M3", converted, len(qdq))
    return converted


def export_transformer(transformer, onnx_dir: Path, seq_len: int, txt_len: int,
                       joint_dim: int, pooled_dim: Optional[int] = None,
                       opset: int = 20, fold: bool = False,
                       spec: FluxSpec = FLUX1_SCHNELL,
                       dynamo: bool | None = None) -> Path:
    """Trace the transformer to ONNX at one fixed sequence length.

    `seq_len` is the resolution this engine will serve: TensorRT pins the sequence
    length at build time for this graph, so the trace length, the profile and the
    served resolution are all the same number. See transformer_profiles.
    """
    import torch

    path = onnx_dir / "transformer.onnx"
    names = tuple(spec.transformer_inputs)
    dummies = transformer_dummies(seq_len, txt_len, joint_dim, pooled_dim,
                                  device=next(transformer.parameters()).device,
                                  dtype=next(transformer.parameters()).dtype,
                                  spec=spec)

    # Checked by name, not by tuple position: FLUX.1 and FLUX.2 order their inputs
    # differently, so the old index-based assert silently checked the wrong tensors
    # the moment a second spec existed. Rank and width are both spec-declared
    # because diffusers has moved them between versions and the wrong one is a
    # scrambled image rather than an error.
    for ids_name in ("img_ids", "txt_ids"):
        ids = dummies[names.index(ids_name)]
        assert ids.ndim == spec.id_rank and ids.shape[-1] == spec.id_columns, (
            f"{spec.name} {ids_name} must be rank {spec.id_rank} with "
            f"{spec.id_columns} columns, got {tuple(ids.shape)}"
        )

    # Must happen before the trace: F.rms_norm has no ONNX lowering.
    patch_norms_for_export(transformer)

    log.info("exporting %s transformer ONNX (opset %d, seq=%d, inputs=%s)",
             spec.name, opset, seq_len, names)
    torch.onnx.export(
        _TransformerWrap(transformer.eval(), spec=spec),
        dummies,
        str(path),
        input_names=list(names),
        output_names=[TRANSFORMER_OUTPUT],
        # No dynamic_axes: TensorRT narrows this graph's sequence axis to a single
        # size at build time regardless (see transformer_profiles), so declaring it
        # dynamic only produces an ONNX whose flexibility the engine cannot honour.
        # The traced seq_len is the resolution this engine serves.
        opset_version=opset,
        # Left to torch's default unless a caller insists. torch 2.9 made the
        # dynamo exporter the default and it is why the 32B bf16 export cost only
        # its own weights -- it traces symbolically instead of running a forward
        # and retaining every activation. But build_engines.py records that
        # dynamo mangled ModelOpt's Q/DQ back on torch 2.4, so the FP8 path needs
        # to be able to pin the legacy exporter until that is retested.
        **({} if dynamo is None else {"dynamo": dynamo}),
        # Folding materialises a second copy of every weight, which is what OOMed
        # the 2.6B SDXL export on a 44 GB card. TensorRT folds during the build
        # anyway, so nothing is lost.
        do_constant_folding=fold,
    )
    return path


def vae_profiles(latent_hw: int, spec: FluxSpec = FLUX1_SCHNELL) -> dict:
    """Static (min, opt, max) for the VAE decoder's single input.

    Needed for the same reason the transformer needs one: without an explicit
    table, _build_engine falls back to the SDXL helper, which treats every dynamic
    dim as CFG batch and pins it to 1..2. A VAE built that way accepts a 2x2 latent,
    `set_input_shape` then fails for a real one, the output shape stays -1, and the
    first generation dies allocating [1, 3, -1, -1].
    """
    return {"latent": ((1, spec.latent_channels, latent_hw, latent_hw),) * 3}


def export_vae_decoder(vae, onnx_dir: Path, latent_hw: int, dtype=None,
                       spec: FluxSpec = FLUX1_SCHNELL) -> Path:
    """FLUX VAE decoder: 16 latent channels, unlike build_engines' hardcoded 4.

    Static spatial dims, matching the transformer: one engine, one resolution.
    """
    import torch

    path = onnx_dir / "vae_decoder.onnx"
    vae = vae.eval()
    dtype = dtype or next(vae.parameters()).dtype
    latent = torch.randn(1, spec.latent_channels, latent_hw, latent_hw,
                         device=next(vae.parameters()).device, dtype=dtype)

    class _Wrap(torch.nn.Module):
        def __init__(self, m):
            super().__init__()
            self.m = m

        def forward(self, latent):
            return self.m.decode(latent).sample

    torch.onnx.export(
        _Wrap(vae), (latent,), str(path),
        input_names=["latent"], output_names=["images"],
        opset_version=18,
    )
    return path


def flux2_vae_profiles(latent_hw: int, spec: FluxSpec = FLUX2_DEV) -> dict:
    """Static profile for the FLUX.2 decoder, which takes the PACKED latent.

    `latent_hw` is H // 16 -- the transformer's own grid -- not H // 8, because the
    graph does its own unpatchify. See export_flux2_vae_decoder.
    """
    return {"latent": ((1, spec.packed_features, latent_hw, latent_hw),) * 3}


def export_flux2_vae_decoder(vae, onnx_dir: Path, latent_hw: int, dtype=None) -> Path:
    """Export denormalise -> unpatchify -> decode as one graph.

    FLUX.2 has three steps between the denoise loop and an image, and only the last
    is `vae.decode`:

        latents = latents * bn_std + bn_mean     # per-channel, from the VAE's own
                                                 # BatchNorm running statistics
        latents = unpatchify(latents)            # 128 ch, HxW -> 32 ch, 2Hx2W
        image   = vae.decode(latents)

    All three are baked in here rather than left to serving. The BatchNorm vectors
    are *checkpoint state*, not config -- FLUX.2's VAE config has no
    `scaling_factor` or `shift_factor` at all -- so leaving them out would mean
    shipping two 128-long tensors through metadata.json and trusting every serving
    path to apply them in the right order. Getting that wrong is a plausible,
    wrongly-exposed image with nothing in the logs, which is precisely the failure
    FLUX.1's VAE shift already cost us once.

    Consequence: this engine's input is the packed `[1, 128, H/16, W/16]` latent
    straight out of the denoise loop, so serving hands the transformer's output
    over unmodified.
    """
    import torch

    path = onnx_dir / "vae_decoder.onnx"
    vae = vae.eval()
    dtype = dtype or next(vae.parameters()).dtype
    device = next(vae.parameters()).device

    class _Wrap(torch.nn.Module):
        def __init__(self, m):
            super().__init__()
            self.m = m
            bn, eps = m.bn, m.config.batch_norm_eps
            # Cloned into buffers so they are baked as constants in the graph.
            self.register_buffer("bn_mean", bn.running_mean.view(1, -1, 1, 1).clone())
            self.register_buffer(
                "bn_std", torch.sqrt(bn.running_var.view(1, -1, 1, 1) + eps).clone())

        def forward(self, latent):
            x = latent * self.bn_std.to(latent.dtype) + self.bn_mean.to(latent.dtype)
            b, c, h, w = x.shape
            # Flux2Pipeline._unpatchify_latents, verbatim.
            x = x.reshape(b, c // 4, 2, 2, h, w)
            x = x.permute(0, 1, 4, 2, 5, 3)
            x = x.reshape(b, c // 4, h * 2, w * 2)
            return self.m.decode(x, return_dict=False)[0]

    latent = torch.randn(1, FLUX2_DEV.packed_features, latent_hw, latent_hw,
                         device=device, dtype=dtype)
    log.info("exporting FLUX.2 VAE decoder (bn+unpatchify+decode), latent %dx%d",
             latent_hw, latent_hw)
    torch.onnx.export(
        _Wrap(vae).to(device), (latent,), str(path),
        input_names=["latent"], output_names=["images"], opset_version=18,
    )
    return path


def write_metadata(bundle: Path, *, engine: str, precision: str, base_model: str,
                   height: int, width: int, vae_cfg: dict, scheduler_cfg: dict,
                   max_sequence_length: int, t5_backend: str = "torch") -> None:
    """Record what serving must not have to guess.

    Everything here is a property of the checkpoint, read from its own config
    files at build time. A wrong `shift` or a dropped `shift_factor` renders a
    perfectly plausible, subtly wrong image, so these travel with the engines
    instead of being restated in the serving code.
    """
    meta = {
        "architecture": "flux",
        "engine": engine,
        "precision": precision,
        "base_model": base_model,
        "resolution": height,
        "width": width,
        "engines": ["transformer", "vae_decoder"],
        "latent_channels": LATENT_CHANNELS,
        "vae_downsample": VAE_DOWNSAMPLE,
        "patch_size": PATCH,
        "vae_scale": vae_cfg["scaling_factor"],
        "vae_shift": vae_cfg.get("shift_factor", 0.0),
        "max_sequence_length": max_sequence_length,
        "scheduler": "flow_match",
        "scheduler_params": scheduler_cfg,
        "t5_backend": t5_backend,
    }
    (bundle / "metadata.json").write_text(json.dumps(meta, indent=2))
    log.info("wrote metadata.json for %s", engine)


def scheduler_params_from_config(cfg: dict) -> dict:
    """The subset of a FlowMatchEulerDiscreteScheduler config serving needs.

    Taken from the checkpoint's scheduler/scheduler_config.json rather than
    assumed: schnell ships shift=1.0 with dynamic shifting off, dev turns it on,
    and the two produce different images from the same prompt and seed.
    """
    keys = ("num_train_timesteps", "shift", "use_dynamic_shifting",
            "base_shift", "max_shift", "base_image_seq_len", "max_image_seq_len")
    return {k: cfg[k] for k in keys if k in cfg}


def build_bundle(spec, base_model: str, out_root: Path, *, height: int = 1024,
                 width: int = 1024, calib_dir: Optional[Path] = None) -> Path:
    """Not implemented yet -- Phase 2. The export and profile helpers above are
    unit-tested on CPU against a tiny FluxTransformer2DModel; this is the part that
    needs the real 12B checkpoint and a GPU, and it is deliberately not written
    speculatively ahead of being able to run it."""
    raise NotImplementedError(
        "FLUX bundle build lands with the first real engine build; the export "
        "wrapper, profiles and metadata helpers above are ready and tested."
    )
