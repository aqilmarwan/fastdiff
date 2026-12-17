#!/usr/bin/env python3
"""Offline: a video DiT -> ONNX -> TensorRT engine bundle. Phase 4.

The video sibling of flux_engines.py, and separate for the same reason that one
is separate from build_engines.py: every shape constant there is an image's. A
FLUX latent is `[1, S, 64]` with one spatial sequence; a video latent is
`[1, C, F, H, W]` with a *time* axis that enters the token count linearly and
self-attention quadratically, which is the single fact that decides how these
engines are built.

What is architecture-neutral is imported from flux_engines rather than copied:
`patch_norms_for_export`, `prepare_fp8_export`, `convert_fp8_zero_points`,
`disable_fp8_on_fragile_layers`. The FP8 export workaround in particular - force
the quantizers to 8 bits, rescale amax by 127/448, rewrite the zero-points to
E4M3 afterwards - is a property of ModelOpt and ONNX, not of FLUX, and it is the
only reason an FP8 export of either model is possible at all.

Nothing here imports torch at module scope. The shape arithmetic is the part that
has to be right before a GPU is touched, and it is pure: docs/video-phase4-exports.md
records that these same functions reproduce the token counts the instrumented
Phase 2 run reported, 111,600 and 75,600, from the config alone.
"""
from __future__ import annotations

import contextlib
import json
import logging
from dataclasses import dataclass, field
from pathlib import Path

log = logging.getLogger("studio.video_engines")


@dataclass(frozen=True)
class VideoSpec:
    """Everything that differs between the two video architectures, in one place.

    Written out rather than read from the config at use time because three of
    these have already been guessed wrong on this project - a diffusers module
    path twice, and a boundary comparison once - and a wrong one here produces a
    plausible video rather than an error. Every field is a value read from a
    config file, and `from_config` is the only sanctioned way to fill them.
    """

    name: str
    # The *transformer's* input channel count, which is not always the VAE's
    # latent channel count and is the one an engine binds. Hunyuan 1.5 takes 65
    # where the VAE emits 32, because the pipeline concatenates two more blocks
    # along the channel axis. An engine built for 32 would be wrong in a way that
    # renders.
    latent_channels: int
    vae_latent_channels: int
    vae_spatial_downsample: int
    vae_temporal_downsample: int
    patch_size: tuple[int, int, int]        # (time, height, width)
    text_dim: int
    text_len: int                           # the export/profile *opt* point
    transformer_inputs: tuple[str, ...]
    # The text axis is dynamic where the frames axis is static, and the reason is
    # the same quadratic test applied to a different range. Total self-attention
    # sequence is `tokens + text`, so for Hunyuan at the locked envelope moving
    # text from 19 to 512 moves the dominant term by 0.4% while moving frames
    # from 1 to 121 moves it 970x. A dynamic axis costs what it costs kernel
    # selection across its range; 0.4% buys variable-length prompts for nothing,
    # and that is what removes the need for an attention mask in the graph.
    text_len_max: int = 0
    text_len_padded: int = 0                # what the shipped pipeline pads to
    # Arguments `forward` requires but the exported graph does not bind, because
    # they are constant once the text is trimmed. `encoder_attention_mask` is the
    # case this field exists for: it is a required argument, and at the trimmed
    # length every text position is real, so the mask is all-ones and equivalent
    # to no mask at all. Neutralising it at trace time is what turns Phase 3's
    # 2.00x from a monkeypatch on diffusers' attention dispatcher into a property
    # of the graph. Listed rather than silently dropped, because a *required*
    # argument that vanishes from an engine is exactly the kind of thing that
    # should be written down.
    neutralised_inputs: tuple[str, ...] = ()
    # A second conditioning stream, where one exists. Hunyuan 1.5 carries a ByT5
    # glyph encoder beside Qwen2.5-VL, which is what lets it render legible text,
    # and it has its own width and its own mask.
    text_2_dim: int = 0
    text_2_len: int = 0
    text_2_len_max: int = 0
    # HunyuanVideo 1.5 takes a third conditioning stream from a vision encoder
    # and decides which task it is running by inspecting the *value*:
    # `is_t2v = torch.all(image_embeds == 0)`. A T2V engine therefore bakes zeros
    # in, which is correct for T2V and wrong for I2V - so the two need separate
    # engines, which is what locked decision 8 ("T2V first, I2V after") already
    # implies. Recorded in dims.json, because feeding a real image to a T2V
    # engine would take the T2V branch and silently ignore it.
    image_tokens: int = 0
    image_dim: int = 0
    # The dtype the timestep is traced at, and it is not the same for the two
    # models. Hunyuan's time_embed keeps whatever it is given, so a float32
    # timestep makes the modulation float32 and attention then fails with
    # "query.dtype: BFloat16 ... value.dtype: float". Wan's sinusoidal
    # projection produces float32 regardless of its input. So this is a measured
    # per-model fact, not a convention, and "model" means the weights' dtype.
    timestep_dtype: str = "model"
    # One entry per FP8 build of this model: label -> {"exact", "contains"}.
    # A dict rather than a single pair because on Hunyuan the keep-list is not a
    # detail to inherit, it is the decision - its modulation is 32.85% of its
    # weight - and section 8.4 therefore calls for two builds of the same model.
    # Every pattern here has been confirmed to match at least one module on the
    # live checkpoint by verify_export_spec; a pattern that matches nothing is
    # the documented silent failure that builds a valid engine and renders noise.
    keep_lists: dict = field(default_factory=dict)
    # Wan runs two experts over disjoint halves of the trajectory. The graph is
    # shared; only the weights differ. Named here so the catalog can express
    # "two plans, one logical variant" rather than encoding it in a plan name.
    experts: tuple[str, ...] = ("single",)
    notes: dict = field(default_factory=dict)

    @property
    def is_moe(self) -> bool:
        return len(self.experts) > 1


def latent_shape(spec: VideoSpec, height: int, width: int, frames: int) -> dict:
    """The transformer's input shape and token count at one envelope point.

    Raises rather than rounding. A frame count that is not `k * temporal + 1`
    makes the VAE's own padding decide the latent length, and the resulting
    token count is then a property of a diffusers implementation detail rather
    than of the engine being built - which is precisely the class of mistake that
    cost this project an hour per occurrence in Phases 2 and 3.
    """
    t_down = spec.vae_temporal_downsample
    s_down = spec.vae_spatial_downsample
    pt, ph, pw = spec.patch_size

    if frames < 1 or height < 1 or width < 1:
        raise ValueError(f"degenerate envelope: {frames}f {height}x{width}")
    if (frames - 1) % t_down:
        raise ValueError(
            f"{spec.name}: {frames} frames is not k*{t_down}+1, so the VAE pads and "
            f"the latent length stops being derivable. Nearest valid: "
            f"{((frames - 1) // t_down) * t_down + 1} or "
            f"{((frames - 1) // t_down + 1) * t_down + 1}"
        )
    for axis, size in (("height", height), ("width", width)):
        if size % s_down:
            raise ValueError(f"{spec.name}: {axis} {size} is not a multiple of "
                             f"the VAE's spatial downsample {s_down}")

    latent_f = (frames - 1) // t_down + 1
    latent_h, latent_w = height // s_down, width // s_down
    for axis, size, patch in (("time", latent_f, pt), ("height", latent_h, ph),
                              ("width", latent_w, pw)):
        if size % patch:
            raise ValueError(f"{spec.name}: latent {axis} {size} is not a multiple "
                             f"of patch {patch}")

    tokens = (latent_f // pt) * (latent_h // ph) * (latent_w // pw)
    return {
        "frames": frames, "height": height, "width": width,
        # What the engine binds, not what the VAE emits.
        "latent": [1, spec.latent_channels, latent_f, latent_h, latent_w],
        "vae_latent": [1, spec.vae_latent_channels, latent_f, latent_h, latent_w],
        "latent_frames": latent_f,
        "latent_height": latent_h,
        "latent_width": latent_w,
        "tokens": tokens,
        "text": [1, spec.text_len, spec.text_dim],
        "text_len_max": spec.text_len_max or spec.text_len,
        "text_2_len_max": (spec.text_2_len_max or spec.text_2_len) or None,
        # Every stream that carries real tokens, which on T2V excludes the image
        # stream entirely. The shipped pipeline's figure is text_len_padded.
        "joint_sequence": tokens + spec.text_len + (spec.text_2_len or 0),
    }


def attention_cost_ratio(spec: VideoSpec, height: int, width: int,
                         frames: int, reference_frames: int) -> float:
    """Self-attention work relative to the reference frame count, quadratically.

    The number that decided section 8.1. A dynamic *batch* axis is linear, so a
    wide profile costs a wide profile. A dynamic *time* axis is quadratic in the
    dominant term, so a 1-to-121 frame profile spans 970x and no kernel choice is
    good at both ends.
    """
    tokens = latent_shape(spec, height, width, frames)["tokens"]
    ref = latent_shape(spec, height, width, reference_frames)["tokens"]
    return (tokens / ref) ** 2


def write_dims(spec: VideoSpec, onnx_dir: Path, height: int, width: int,
               frames: int, precision: str, extra: dict | None = None) -> Path:
    """Write dims.json *before* the export, per the brief.

    Not a convenience. The FLUX bring-ups established the order: an export that
    fails or is interrupted still leaves behind a record of what shape it was
    meant to be, and the alternative is an orphan .onnx whose profile nobody can
    reconstruct. It is also the file serving reads back, so a shape disagreement
    between build and runtime surfaces as a mismatch rather than as a scrambled
    clip.
    """
    onnx_dir = Path(onnx_dir)
    onnx_dir.mkdir(parents=True, exist_ok=True)
    dims = {
        "spec": spec.name,
        "precision": precision,
        "static": True,
        "experts": list(spec.experts),
        "inputs": list(spec.transformer_inputs),
        "patch_size": list(spec.patch_size),
        "vae_spatial_downsample": spec.vae_spatial_downsample,
        "vae_temporal_downsample": spec.vae_temporal_downsample,
        **latent_shape(spec, height, width, frames),
    }
    if extra:
        dims.update(extra)
    path = onnx_dir / "dims.json"
    path.write_text(json.dumps(dims, indent=2) + "\n")
    # nosemgrep: python.lang.security.audit.logging.logger-credential-leak.python-logger-credential-disclosure -- "tokens" here is a sequence-length count, not a credential; every value logged is a shape
    log.info("wrote %s: %s tokens at %dx%d/%df (%s)", path, dims["tokens"],
             width, height, frames, precision)
    return path


# The two specs, every field from a config file read in Phase 0 and recorded in
# docs/hunyuan15-architecture.md and docs/wan22-architecture.md.
#
# Hunyuan's text length is the one field that is not a constant of the
# checkpoint: the pipeline pads the Qwen2.5-VL stream to a fixed width and then
# builds a [1, 1, S, S] boolean attention mask over latents *and* text together,
# 12.45 GB of it, to hide the padding. Phase 2 measured that mask as the entire
# reason this model achieved 17% of an H200 while its arithmetic said 54%, and
# Phase 3 adopted trimming it as the baseline. An engine exported at the trimmed
# length needs no mask at all, so here the trim stops being a monkeypatch on
# diffusers' attention dispatcher and becomes a property of the graph.
HUNYUAN_15_720P = VideoSpec(
    name="hunyuanvideo15-720p-t2v",
    # 65 = 32 latents + 32 cond_latents_concat + 1 mask_concat. On the T2V path
    # the last two are structurally zero - prepare_cond_latents_and_mask says so
    # in its own docstring - so 33 of 65 input channels carry nothing. The engine
    # binds all 65 regardless, and that is a binding fact rather than a choice.
    latent_channels=65,
    vae_latent_channels=32,
    # The VAE does all the compression here: 16x spatial inside the VAE and
    # `patch_size: 1` in the transformer, which is the mirror image of Wan's 8x
    # plus a 2x2 patch. The two reach the same token count by opposite routes,
    # and getting this pair wrong cancels out in the token count while making
    # every shape in dims.json wrong.
    vae_spatial_downsample=16,
    vae_temporal_downsample=4,
    patch_size=(1, 1, 1),
    text_dim=3584,                 # Qwen2.5-VL
    text_len=256,                  # profile opt point, a prompt-length decision
    # 1000, not 512, and measured rather than chosen: inspect_text_masks read
    # the pipeline's own encode_prompt and Qwen2.5-VL returns exactly 1000
    # positions every time, of which 17 to 20 were valid on three ordinary
    # prompts. 512 was a prompt-length guess, and a profile ceiling below a
    # length serving can really send does not fail at build time - it fails on
    # the first call, with the output shape left at -1. The text axis spans
    # 0.89% of the attention cost over its whole range (see
    # attention_cost_ratio), so carrying the true ceiling costs nothing that
    # can be measured, which is why there is no reason to carry a guess.
    text_len_max=1000,
    text_len_padded=1985,          # measured in Phase 2; 19 real, 1,966 padding
    text_2_dim=1472,               # ByT5 glyph encoder, the legible-text stream
    # The ByT5 glyph stream, and its own ceiling rather than the first stream's.
    # It measured **zero** valid positions on all three prompts, because none
    # asked for legible text to be rendered - so 256 is a capacity, not an
    # expectation, and what serving should send when there is no text to render
    # is an open question rather than 256 zeros.
    text_2_len=256,
    text_2_len_max=256,
    image_tokens=729,              # vision_num_semantic_tokens, all masked on T2V
    image_dim=1152,                # image_embed_dim
    transformer_inputs=("hidden_states", "timestep", "encoder_hidden_states",
                        "encoder_hidden_states_2", "image_embeds"),
    neutralised_inputs=("encoder_attention_mask", "encoder_attention_mask_2"),
    notes={
        "trim": "exported with a dynamic text axis and all-ones masks folded "
                "away, which is what makes Phase 3's 2.00x a property of the "
                "graph rather than a patch on diffusers' dispatcher",
        "unused_optional": "timestep_r (use_meanflow is false), image_embeds (I2V)",
        "zero_channels": "33 of 65 input channels are structurally zero on T2V",
    },
    # Two builds, and they differ in exactly one thing: whether the per-block
    # modulators are quantised. The shared part - entry and exit projections, the
    # final AdaLN, the timestep embedder - is held back in both, because
    # releasing it as well would confound the experiment with FLUX.1's known
    # failure mode and the result would answer neither question.
    # The quantisable modules, not the containers that hold them. The first
    # version of this list said `x_embedder` and `context_embedder`, which are
    # nn.Modules owning no weight - the layers are `x_embedder.proj`, a Conv3d,
    # and `context_embedder.proj_in`. It passed three phases of checking because
    # the spec gate compared the patterns against *every* module name instead of
    # against the quantisable ones, so a container matched and protected
    # nothing, while the `contains` patterns matched enough modulation that no
    # count looked wrong. `time_proj` is gone for a related reason and has no
    # fix: on this model it is the sinusoidal embedding and owns no weight at
    # all, so there was never anything there to hold in high precision.
    keep_lists={
        "conservative": {
            "exact": ("x_embedder.proj", "context_embedder.proj_in", "proj_out"),
            "contains": ("norm1.linear", "norm1_context.linear",
                         "norm_out.linear", "time_text_embed"),
        },
        "aggressive": {
            "exact": ("x_embedder.proj", "context_embedder.proj_in", "proj_out"),
            "contains": ("norm_out.linear", "time_text_embed"),
        },
    },
)

# Wan carries modulation as a bare per-block nn.Parameter plus one shared
# projection, which ModelOpt cannot quantise and therefore cannot get wrong: the
# keep-list costs 1.6% of the weight rather than Hunyuan's 33%. Its text is in
# cross-attention at under 0.5% of the forward, so there is no trim to make.
WAN22_A14B = VideoSpec(
    name="wan22-a14b-t2v",
    latent_channels=16,
    vae_latent_channels=16,        # the transformer binds what the VAE emits
    vae_spatial_downsample=8,
    vae_temporal_downsample=4,
    patch_size=(1, 2, 2),
    text_dim=4096,                 # umT5-XXL
    text_len=512,
    text_len_max=512,
    text_len_padded=512,           # cross-attention only, under 0.5% of the forward
    transformer_inputs=("hidden_states", "timestep", "encoder_hidden_states"),
    experts=("high_noise", "low_noise"),
    notes={"boundary_ratio": 0.875,
           "split": "13 of 40 steps high-noise, measured, integer timesteps"},
    # One build, not two. Wan's per-block modulation is a bare nn.Parameter that
    # ModelOpt cannot quantise whatever a keep-list says, so there is no
    # aggressive variant to try: the only Linear in the modulation path is the
    # shared time_proj, and holding it back costs 1.63% of the weight. Verified
    # against both experts, whose module lists are identical.
    keep_lists={
        "conservative": {
            "exact": ("proj_out", "patch_embedding"),
            "contains": ("time_proj", "condition_embedder"),
        },
    },
)


def check_spec_against_model(spec: VideoSpec, model,
                             keep_scenarios: dict | None = None) -> dict:
    """Confirm a VideoSpec describes the model it claims to, before the export.

    This exists because of a specific, repeated failure on this project: a
    diffusers internal that was guessed instead of read. The module path
    `transformer_hunyuan_video1_5` (real: `transformer_hunyuan_video15`) and a
    boundary comparison in sigma space rather than integer-timestep space both
    cost an hour of H200 time, and neither raised - they produced a plausible
    result. So every field of the spec that can be checked against the live model
    is checked here, on a meta-device model, for free.

    Returns a report; the caller decides what is fatal. Nothing is logged as a
    pass that was not actually tested.
    """
    import inspect

    sig = inspect.signature(type(model).forward)
    accepted = [p for p in sig.parameters if p != "self"]
    required = [p for p, v in sig.parameters.items()
                if p != "self" and v.default is inspect.Parameter.empty]

    declared = tuple(spec.transformer_inputs) + tuple(spec.neutralised_inputs)
    unknown = [n for n in declared if n not in accepted]
    # A required argument is satisfied either by being bound as an engine input
    # or by being neutralised at trace time. Anything else is fatal: the trace
    # would raise, or worse, trace with a default that is not what serving sends.
    missing_required = [n for n in required if n not in declared]
    omitted = [n for n in accepted if n not in declared]

    # Against the *quantisable* modules, not against every module. This check
    # used to compare patterns with `model.named_modules()`, which includes
    # containers - and that is how `x_embedder` passed it for three phases while
    # protecting nothing at all. The real module with a weight is
    # `x_embedder.proj`, a Conv3d; `x_embedder` is the nn.Module holding it. A
    # keep-list entry naming a container is not a keep-list entry: nothing
    # iterates it, no initializer carries its name, and FP8 quantises the layer
    # underneath while every count says the pattern matched.
    import torch.nn as nn

    quantisable_types = (nn.Linear, nn.Conv1d, nn.Conv2d, nn.Conv3d)
    all_names = [n for n, _ in model.named_modules()]
    module_names = [n for n, m in model.named_modules()
                    if isinstance(m, quantisable_types)]
    unmatched: dict = {}
    for label, keep in (spec.keep_lists or {}).items():
        miss_exact = [k for k in keep.get("exact", ()) if k not in module_names]
        miss_contains = [k for k in keep.get("contains", ())
                         if not any(k in n for n in module_names)]
        if miss_exact or miss_contains:
            row: dict = {"exact": miss_exact, "contains": miss_contains}
            # The distinction worth printing, because the two have different
            # fixes: a pattern that names nothing is a typo, and a pattern that
            # names a container needs the quantisable child's name instead.
            row["named_a_container"] = sorted(
                {k for k in miss_exact + miss_contains
                 if any(k == n or k in n for n in all_names)})
            row["candidates"] = {
                k: sorted(n for n in module_names if k in n)[:6]
                for k in miss_exact + miss_contains
                if any(k in n for n in module_names) or
                any(k in n for n in all_names)}
            unmatched[label] = row

    report = {
        "spec": spec.name,
        "model_class": type(model).__name__,
        "forward_accepts": accepted,
        "forward_requires": required,
        # A name in the spec that forward does not accept is fatal: the export
        # would trace with the wrong argument order or raise a TypeError.
        "unknown_inputs": unknown,
        # A required argument the spec omits is fatal for the same reason.
        "missing_required_inputs": missing_required,
        # Omitted optional arguments are a decision, not an error - dropping
        # `attention_mask` is the entire point of the trimmed graph - so they are
        # reported for reading rather than flagged.
        "omitted_optional_inputs": omitted,
        "neutralised_inputs": list(spec.neutralised_inputs),
        # Fatal. A keep-list pattern that matches nothing on this checkpoint is
        # the failure that cost FLUX.2 a whole bring-up: four of FLUX.1's seven
        # patterns matched nothing, which looked like success at build time.
        "unmatched_keep_patterns": unmatched,
        "ok": not (unknown or missing_required or unmatched),
    }

    keep_scenarios = keep_scenarios or spec.keep_lists
    if keep_scenarios:
        from model_probe import (keep_list_warning, param_rows,
                                 predicted_plan_ratio, quantised_param_share)

        rows = param_rows(model)
        priced = {}
        for label, keep in keep_scenarios.items():
            exact = tuple(keep.get("exact", ()))
            contains = tuple(keep.get("contains", ()))
            sub = quantised_param_share(rows, exact=exact, contains=contains)
            priced[label] = {
                "kept_by_keeplist_share": round(sub["kept_by_keeplist_share"], 4),
                "quantised_share": round(sub["quantised_share"], 4),
                "plan_ratio_floor": round(
                    predicted_plan_ratio(sub["quantised_share"]), 3),
                "warning": keep_list_warning(sub),
                "unmatched_exact": [k for k in exact if k not in module_names],
                "unmatched_contains": [k for k in contains
                                       if not any(k in n for n in module_names)],
            }
        report["keep_scenarios"] = priced
        report["total_params"] = rows and sum(r[2] for r in rows)
    return report


# The config field names each architecture actually uses, read in Phase 0 and
# recorded in the architecture docs. A lookup rather than a chain of `or`s,
# because an `or` chain silently takes the first key that happens to exist and
# that is how the first draft of these specs ended up with the VAE's channel
# count instead of the transformer's.
CONFIG_FIELDS = {
    "hunyuanvideo15-720p-t2v": {
        "latent_channels": "in_channels",
        "text_dim": "text_embed_dim",
        "text_2_dim": "text_embed_2_dim",
        "patch_spatial": "patch_size",
        "patch_temporal": "patch_size_t",
    },
    "wan22-a14b-t2v": {
        "latent_channels": "in_channels",
        "text_dim": "text_dim",
        "patch_spatial": None,          # Wan declares patch_size as a 3-tuple
        "patch_temporal": None,
    },
}


def spec_vs_config(spec: VideoSpec, cfg: dict) -> dict:
    """Compare the spec's declared constants against the checkpoint's own config.

    Every field in a VideoSpec is a value someone read out of a config file, and
    the point of writing them down is that they stop being re-read - which means
    they can drift, or be wrong from the start. They were: the first draft had
    Hunyuan's VAE at 8x with a 2x2 patch rather than 16x with no patch, which
    gives the same token count and a completely wrong latent shape.
    """
    fields = CONFIG_FIELDS.get(spec.name, {})
    out: dict = {}

    def compare(name, declared, actual):
        out[name] = {"spec": declared, "config": actual,
                     "agrees": declared == actual}

    compare("latent_channels", spec.latent_channels,
            cfg.get(fields.get("latent_channels", "in_channels")))
    compare("text_dim", spec.text_dim, cfg.get(fields.get("text_dim", "text_dim")))
    if spec.text_2_dim:
        compare("text_2_dim", spec.text_2_dim,
                cfg.get(fields.get("text_2_dim", "")))

    spatial_key, temporal_key = fields.get("patch_spatial"), fields.get("patch_temporal")
    if spatial_key:
        # A scalar spatial patch applied to both axes, plus a separate temporal one.
        actual = (cfg.get(temporal_key), cfg.get(spatial_key), cfg.get(spatial_key))
    else:
        patch = cfg.get("patch_size")
        actual = tuple(patch) if isinstance(patch, (list, tuple)) else patch
    compare("patch_size", spec.patch_size, actual)
    return out


TRANSFORMER_OUTPUT = "noise_pred"


def video_dummies(spec: VideoSpec, shape: dict, device="cpu", dtype=None,
                  text_len: int | None = None) -> dict:
    """One dummy per bound input, keyed by name rather than positional.

    By name because the two architectures order their arguments differently and
    an index-based dummy table silently feeds the wrong tensor the moment a
    second spec exists - which is a defect flux_engines.py had to fix once
    already, and the fix is cheaper to copy than to rediscover.
    """
    import torch

    dtype = dtype or torch.bfloat16
    kw = {"device": device, "dtype": dtype}
    timestep_dtype = (dtype if spec.timestep_dtype == "model"
                      else getattr(torch, spec.timestep_dtype))
    _, channels, lf, lh, lw = shape["latent"]
    tlen = text_len or spec.text_len

    available = {
        "hidden_states": lambda: torch.randn(1, channels, lf, lh, lw, **kw),
        # The value is 500.0 rather than 0.5 or 1.0 on purpose: Wan picks its
        # expert by comparing the *integer* timestep against a boundary, so a
        # value at the boundary would trace the wrong expert, and Phase 2's
        # measurement of 13-of-40 steps turned on exactly that comparison. The
        # dtype is the spec's, because the two models disagree about it - see
        # VideoSpec.timestep_dtype.
        "timestep": lambda: torch.tensor([500.0], device=device,
                                         dtype=timestep_dtype),
        "encoder_hidden_states": lambda: torch.randn(1, tlen, spec.text_dim, **kw),
        "encoder_hidden_states_2": lambda: torch.randn(
            1, spec.text_2_len or tlen, spec.text_2_dim, **kw),
        # Zeros, deliberately: this is what selects the text-to-video path.
        "image_embeds": lambda: torch.zeros(1, spec.image_tokens,
                                            spec.image_dim, **kw),
    }
    missing = [n for n in spec.transformer_inputs if n not in available]
    if missing:
        raise ValueError(f"{spec.name}: no dummy defined for {missing}")
    return {n: available[n]() for n in spec.transformer_inputs}


def trim_joint_text(transformer, keep: int) -> int:
    """Drop the masked tail of the joint text stream, and the mask with it.

    This is the proper home of Phase 3's 2.00x, and reading the model was what
    located it. HunyuanVideo 1.5's forward does not hand the blocks three
    separate conditioning streams - it concatenates them in validity order:

        [valid_image, valid_byt5, valid_mllm, invalid_image, invalid_byt5, invalid_mllm]

    with a matching mask, so **every masked position is already at the tail**. On
    the text-to-video path the image stream is 729 tokens whose mask is forced to
    all-zero (the forward decides `is_t2v = torch.all(image_embeds == 0)` and
    then multiplies that stream by 0.0), and 729 + 256 ByT5 + 1000 Qwen2.5-VL is
    exactly the 1,985 text positions Phase 2 measured in the 12.45 GB attention
    mask.

    So with every supplied text token valid, the stream the blocks need is just
    its own prefix, and truncating it is arithmetically exact rather than an
    approximation. After the truncation there is nothing left to mask, which is
    why the mask can be dropped entirely - and a dropped mask is the whole 2.00x.

    Phase 3 achieved the same thing by patching diffusers' attention dispatcher
    to index_select inside all 5,400 attention calls. This does it once per
    forward, and in a form that survives into an exported graph: `keep` is
    derived from input shapes, not from the mask's contents, so nothing here is
    data-dependent.
    """
    import functools

    blocks = getattr(transformer, "transformer_blocks", None)
    if blocks is None:
        raise AttributeError(
            f"{type(transformer).__name__} has no transformer_blocks; the trim "
            f"patches the blocks because that is where the mask is consumed")

    # The mask's position is read off the block's own signature, not counted by
    # hand. The transformer calls its blocks positionally
    # (hidden_states, encoder_hidden_states, temb, encoder_attention_mask,
    # image_rotary_emb), and a hardcoded index here would silently blank
    # `image_rotary_emb` instead if diffusers reordered them - which is a wrong
    # clip rather than an error, and is the exact failure mode this project has
    # hit twice from guessing diffusers internals.
    import inspect

    params = [p for p in inspect.signature(blocks[0].forward).parameters
              if p != "self"]
    mask_names = [p for p in params if "mask" in p]
    if not mask_names:
        raise AttributeError(
            f"{type(blocks[0]).__name__}.forward takes no mask argument "
            f"({params}); there is nothing to drop and the trim would be a "
            f"silent no-op")
    text_index = params.index("encoder_hidden_states")
    mask_indices = {params.index(n) for n in mask_names}

    def patch(block):
        original = block.forward

        @functools.wraps(original)
        def forward(*args, **kwargs):
            args = list(args)
            if len(args) > text_index:
                # Idempotent: after the first block the stream is already `keep`
                # long, and slicing to `keep` again is a no-op.
                args[text_index] = args[text_index][:, :keep]
            elif "encoder_hidden_states" in kwargs:
                kwargs["encoder_hidden_states"] = \
                    kwargs["encoder_hidden_states"][:, :keep]
            # Dropped, not replaced with all-ones: an all-ones mask still
            # materialises [1, 1, S, S] and still takes the masked attention
            # path, which is the cost being removed.
            for i in mask_indices:
                if len(args) > i:
                    args[i] = None
            for name in mask_names:
                if name in kwargs:
                    kwargs[name] = None
            return original(*args, **kwargs)

        block.forward = forward

    for block in blocks:
        patch(block)
    log.info("trimmed the joint text stream to %d positions in %d blocks, and "
             "dropped the attention mask", keep, len(blocks))
    return len(blocks)


def neutralise_masks(model, spec: VideoSpec) -> int:
    """Make the required mask arguments constants, so the graph has no mask.

    The structural form of the 2.00x Phase 3 measured. The shipped pipeline pads
    the text stream to 1,985 positions for a prompt of about 19 and then builds a
    [1, 1, 113585, 113585] boolean mask - 12.45 GB - whose only job is to hide
    that padding. Phase 2 measured that mask as the entire reason this model
    achieved 17% of an H200 while its arithmetic said 54%.

    Trimming the text to its real length makes the mask all-ones, which is
    equivalent to no mask, and *that* is what an engine should contain. So the
    mask arguments are bound to all-ones here and the trace never sees the
    branch that builds the dense tensor.

    This is sound only if serving actually trims. An engine built this way and
    fed padded text attends to the padding and produces a wrong clip with nothing
    raising, so the trim is a property of the bundle: dims.json records it, and
    the runtime reads dims.json.
    """
    import functools

    import torch

    if not spec.neutralised_inputs:
        return 0

    original = model.forward

    @functools.wraps(original)
    def forward(*args, **kwargs):
        for name in spec.neutralised_inputs:
            kwargs.pop(name, None)
        text = kwargs.get("encoder_hidden_states")
        if text is not None:
            ones = torch.ones(text.shape[0], text.shape[1],
                              dtype=torch.bool, device=text.device)
            if "encoder_attention_mask" in spec.neutralised_inputs:
                kwargs["encoder_attention_mask"] = ones
            second = kwargs.get("encoder_hidden_states_2")
            if second is not None and "encoder_attention_mask_2" in spec.neutralised_inputs:
                kwargs["encoder_attention_mask_2"] = torch.ones(
                    second.shape[0], second.shape[1],
                    dtype=torch.bool, device=second.device)
        return original(*args, **kwargs)

    model.forward = forward
    log.info("%s: neutralised %d mask inputs; the graph carries no attention mask",
             spec.name, len(spec.neutralised_inputs))
    return len(spec.neutralised_inputs)


class _VideoWrap:
    """Positional-argument wrapper for ONNX export, named by the spec.

    Same pattern as flux_engines._TransformerWrap and for the same reason:
    torch.onnx.export traces positionally, the transformer takes keywords and
    returns a dataclass, and the two architectures do not share an argument
    order. Passing the wrong set does not fail at export - it produces an engine
    with the wrong bindings, which renders.
    """

    def __new__(cls, model, spec: VideoSpec):
        import torch

        names = tuple(spec.transformer_inputs)

        class _Wrap(torch.nn.Module):
            def __init__(self, m):
                super().__init__()
                self.m = m

            def forward(self, *args):
                out = self.m(**dict(zip(names, args)), return_dict=False)
                return out[0] if isinstance(out, (tuple, list)) else out

        return _Wrap(model)


def takes_varargs(module) -> bool:
    """Whether the traced module's forward is `*args` rather than named inputs.

    Asked rather than assumed, because the answer changed under us: the generic
    wrapper takes `*args`, the bespoke T2V graph has five named parameters, and
    `dynamic_shapes` needs one more level of nesting for the first and not the
    second. Assuming the wrapper's shape produced "inputs has 5 elements, but
    dynamic_shapes has 1 elements" on the sixth export attempt - the mirror
    image of the error on the second.
    """
    import inspect

    return any(p.kind is inspect.Parameter.VAR_POSITIONAL
               for p in inspect.signature(module.forward).parameters.values())


def text_dynamic_shapes(spec: VideoSpec, dynamo: bool, varargs: bool = True):
    """The dynamic text axis, in whichever form this exporter accepts.

    torch 2.9 made dynamo the default exporter and deprecated `dynamic_axes`
    there: it tries to convert the dict into `dynamic_shapes` and fails on a
    wrapper with several positional inputs, with a treespec error that says
    nothing about the cause. The legacy exporter, which the FP8 path pins, still
    wants `dynamic_axes`. So both forms are built here from one declaration
    rather than being written twice and drifting.

    The two text streams get *independent* dimensions. Sharing one would make
    torch.export require the Qwen2.5-VL stream and the ByT5 glyph stream to be
    the same length, which they are not and need not be.

    `varargs` describes the traced module's signature, and it has to, because
    torch.export matches `dynamic_shapes` against the *pytree* of the inputs
    rather than against the tensor list. `_VideoWrap.forward` takes `*args`, so
    that pytree has a single node holding a tuple - and a flat four-element
    dynamic_shapes against it fails with "inputs has 1 elements, but
    dynamic_shapes has 4 elements", which is the second thing the first two
    export attempts died on. One extra level of nesting is the whole fix; it is
    a parameter rather than a constant so that it stays wrong-proof if the
    wrapper ever gains an explicit signature.
    """
    names = tuple(spec.transformer_inputs)
    text_inputs = [n for n in names if n.startswith("encoder_hidden_states")]
    if not text_inputs:
        return None
    if not dynamo:
        return {"dynamic_axes": {n: {1: f"text_{i}"}
                                 for i, n in enumerate(text_inputs)}}

    from torch.export import Dim

    ceiling = spec.text_len_max or spec.text_len
    dims = {n: Dim(f"text_{i}", min=1, max=ceiling)
            for i, n in enumerate(text_inputs)}
    flat = tuple({1: dims[n]} if n in dims else None for n in names)
    return {"dynamic_shapes": (flat,) if varargs else flat}


def model_dtype(model):
    """The dtype the model's *compute* is in, by parameter count.

    `next(model.parameters()).dtype` is the usual idiom and it is a landmine on
    any model that keeps part of itself in fp32. Wan declares

        _keep_in_fp32_modules = ['rope', 'time_embedder', 'scale_shift_table',
                                 'norm1', 'norm2', 'norm3']

    so after loading at bf16 it holds 0.03B float32 parameters beside 14.26B
    bf16 ones - and one of the float32 ones comes first in iteration order. A
    dummy built from that reported dtype is float32, and the export dies at the
    very first Conv3d with "Input type (float) and bias type (c10::BFloat16)",
    which names the symptom and not the cause.

    Counting answers the question that was actually being asked: what dtype do
    the weights that do the work have. Note that `flux_engines` uses the
    `next(parameters())` idiom too; it has not bitten there because neither FLUX
    transformer declares `_keep_in_fp32_modules`, which is luck rather than
    design.
    """
    counts: dict = {}
    for param in model.parameters():
        counts[param.dtype] = counts.get(param.dtype, 0) + param.numel()
    if not counts:
        raise ValueError(f"{type(model).__name__} has no parameters")
    return max(counts, key=lambda d: counts[d])


def joint_text_keep(spec: VideoSpec, text_len: int | None = None) -> int:
    """How many joint-text positions a T2V graph needs: the valid ones.

    Everything the model masks sits at the tail of the concatenation, so the
    count is the sum of the streams that carry real tokens. On T2V that is the
    two text streams and not the image stream, whose 729 positions are masked
    out by construction.
    """
    return (text_len or spec.text_len) + (spec.text_2_len or 0)


GEMM_OPS = ("MatMul", "Gemm", "Conv", "ConvTranspose", "ConvInteger",
            "MatMulInteger", "QLinearMatMul", "QLinearConv", "Einsum")


# Ops that change a tensor's layout or precision and nothing else. A weight
# that reaches a GEMM through these is still that GEMM's weight.
PASSTHROUGH_OPS = ("Transpose", "Reshape", "Cast", "Identity", "Squeeze",
                   "Unsqueeze", "Flatten")


def graph_weights(graph, max_hops: int = 4) -> dict:
    """The initializers in a graph that are weights FP8 would shrink.

    Both halves of the definition matter and the second is not optional. Two
    dimensions or more rules out biases and norm scales, which ride along in
    high precision either way. It does not rule out things shaped like a weight
    that are not one: Wan carries its per-block modulation as a 3-D
    `scale_shift_table` parameter feeding an Add, and a rope frequency table is
    a 2-D buffer feeding nothing resembling a GEMM. Both are initializers.

    So the test is what *consumes* it - but not only what consumes it directly.
    torch stores a Linear's weight as [out, in] and a MatMul wants [in, out], so
    an unoptimised graph puts a Transpose in between and the exporter's
    optimiser is what folds it away. A detector that only looked at direct
    consumers therefore found 27 weights in an optimised tiny graph and **4** in
    the unoptimised one, and then reported that 100% of the weight kept its
    name - which was true of the four it could see and meaningless as a share.
    That is the same shape of mistake as a gate comparing a graph against
    itself: a green result that proves nothing is worse than a red one.

    So the walk follows PASSTHROUGH_OPS forward, up to `max_hops`, and a weight
    is anything that reaches a GEMM that way.
    """
    producers: dict[str, object] = {}
    consumers: dict[str, list] = {}
    for node in graph.node:
        for out in node.output:
            producers[out] = node
        for inp in node.input:
            consumers.setdefault(inp, []).append(node)

    def reaches_gemm(name: str) -> bool:
        seen, frontier = {name}, [(name, 0)]
        while frontier:
            tensor, hops = frontier.pop()
            for node in consumers.get(tensor, ()):
                if node.op_type in GEMM_OPS:
                    return True
                if node.op_type in PASSTHROUGH_OPS and hops < max_hops:
                    for out in node.output:
                        if out not in seen:
                            seen.add(out)
                            frontier.append((out, hops + 1))
        return False

    weights: dict[str, int] = {}
    for init in graph.initializer:
        if len(init.dims) < 2 or not reaches_gemm(init.name):
            continue
        count = 1
        for d in init.dims:
            count *= d
        weights[init.name] = count
    return weights


def attention_matmuls(graph, max_hops: int = 4) -> list:
    """The MatMul nodes that multiply two activations: attention.

    The distinction that decides most of the FP8 case on video. Phase 2 priced
    attention at 90% of Hunyuan's FLOPs and 72% of Wan's, and ModelOpt only
    quantises attention MatMuls when the graph matches its fp8 fMHA v2 pattern -
    so how many of these end up behind a DequantizeLinear is the measurement,
    not the plan-size ratio.

    "A projection consumes a weight, attention does not" is the right idea and
    the naive version of it is wrong on exactly the graphs this project now
    exports. With the exporter's optimiser off, a Linear's `[out, in]` weight
    reaches its MatMul through a Transpose, so *neither* input is an initializer
    and a direct test counts every projection as attention: 774 of them on the
    Hunyuan graph instead of 112.

    So the walk goes backward through PASSTHROUGH_OPS, mirroring graph_weights'
    forward walk. A MatMul with no weight behind either input is attention. The
    two graphs of the same model - optimised and not - agree on the count, which
    is the check that this is measuring the model rather than the export.
    """
    producers: dict[str, object] = {}
    for node in graph.node:
        for out in node.output:
            producers[out] = node
    initializers = {i.name for i in graph.initializer}

    def from_weight(name: str, hops: int = 0) -> bool:
        if name in initializers:
            return True
        node = producers.get(name)
        if node is None or hops >= max_hops:
            return False
        if node.op_type not in PASSTHROUGH_OPS:
            return False
        return any(from_weight(i, hops + 1) for i in node.input)

    return [node.name for node in graph.node if node.op_type == "MatMul"
            and not any(from_weight(i) for i in node.input)]


def inline_constant_nodes(onnx_path, out_path=None) -> dict:
    """Move every Constant node's value into the initializer list.

    The second half of the price of `optimize=False`, and the same shape of
    problem as the SplitToSequence fold. TensorRT requires several op inputs to
    be *initializers* rather than computed tensors - a ReduceMean's axes, a
    Reshape's shape, a Slice's starts and ends - and refuses the graph when they
    are not:

        ReduceMean (reduceTensor): UNSUPPORTED_NODE:
        Assertion failed: inputAxes.is_weights(): Axis input must be an
        initializer!

    An unoptimised torch export feeds all of those from `Constant` nodes, and
    constant folding is exactly what the exporter's optimiser would have done
    about it. Doing it here instead keeps the thing the optimiser costs us,
    which is every weight's parameter name.

    Semantically an identity: a Constant node emits a fixed tensor, and an
    initializer *is* a fixed tensor under a name. Nothing is folded through an
    operator, nothing is evaluated, and no weight is touched - so unlike a real
    constant-folding pass this cannot change a single number.

    General rather than op-by-op on purpose. The alternative was to chase each
    "must be an initializer" assertion as TensorRT reported it, one container
    per discovery, with no way to know how long the list was.
    """
    import numpy as np
    import onnx
    from onnx import numpy_helper

    onnx_path = Path(onnx_path)
    model = onnx.load(str(onnx_path), load_external_data=False)
    graph = model.graph
    taken = {init.name for init in graph.initializer}
    outputs = {value.name for value in graph.output}

    # Every spelling of a Constant's value. `value` is the one torch emits; the
    # scalar and list forms are in the spec and cost four lines to support,
    # which is cheaper than finding out the hard way that one appeared.
    scalars = {
        "value_float": lambda a: np.array(a.f, dtype=np.float32),
        "value_int": lambda a: np.array(a.i, dtype=np.int64),
        "value_floats": lambda a: np.array(list(a.floats), dtype=np.float32),
        "value_ints": lambda a: np.array(list(a.ints), dtype=np.int64),
    }

    def tensor_of(node):
        """The Constant's value as a TensorProto, or None if we cannot tell."""
        for attr in node.attribute:
            if attr.name == "value":
                return attr.t
            if attr.name in scalars:
                return numpy_helper.from_array(scalars[attr.name](attr))
        return None

    inlined, skipped, kept = 0, [], []
    for node in graph.node:
        if node.op_type != "Constant" or len(node.output) != 1:
            kept.append(node)
            continue
        name = node.output[0]
        # A graph output has to stay produced by a node, and a name collision
        # would silently rebind someone else's tensor.
        if name in outputs or name in taken:
            skipped.append({"node": node.name or name,
                            "why": "name is a graph output or already an "
                                   "initializer"})
            kept.append(node)
            continue
        value = tensor_of(node)
        if value is None:
            skipped.append({"node": node.name or name,
                            "why": "no readable value attribute (sparse?)"})
            kept.append(node)
            continue
        # Copied whole and renamed, rather than rebuilt field by field: a
        # TensorProto already *is* an initializer, and reconstructing one is
        # how a dtype or a dims list gets dropped in a case nobody tested.
        initializer = onnx.TensorProto()
        initializer.CopyFrom(value)
        initializer.name = name
        graph.initializer.append(initializer)
        taken.add(name)
        inlined += 1

    del graph.node[:]
    graph.node.extend(kept)
    out_path = Path(out_path) if out_path else onnx_path
    onnx.save(model, str(out_path))
    report = {"onnx": str(out_path), "inlined": inlined,
              "skipped": skipped, "constants_left": sum(
                  1 for n in graph.node if n.op_type == "Constant")}
    log.info("inlined %d Constant nodes as initializers, %d skipped, %d left",
             inlined, len(skipped), report["constants_left"])
    return report


def fold_split_to_sequence(onnx_path, out_path=None) -> dict:
    """Rewrite SplitToSequence + SequenceAt back into a plain Split.

    The one graph surgery this project performs, and it exists because two
    requirements collided head-on:

      * The keep-list anchors on parameter names, and the dynamo exporter's
        optimiser renames every tensor it rewrites - including `proj_out`, the
        output layer. So exports run with `optimize=False`.
      * Without the optimiser, `torch.chunk` lowers to `SplitToSequence`
        followed by one `SequenceAt` per piece, and **TensorRT cannot parse
        either**: `UNSUPPORTED_NODE ... operator: SequenceAt`. The FP8 build
        died on exactly that, 111 SplitToSequence and 650 SequenceAt on
        Hunyuan, 43 and 248 on Wan - which is the per-block modulation's
        `.chunk(6, dim=1)` and nothing else.

    So rather than choosing between a nameable graph and a buildable one, the
    sequence pair is folded back into the `Split` the optimiser would have
    produced. Narrow by construction: it touches no initializer, so every
    parameter name survives, and it rewrites only groups it fully understands -
    anything else is left alone and reported rather than guessed at.

    Cheap in a way worth stating: the model's 16.6 GB lives in the external data
    file, and this rewrites only the 14 MB protobuf beside it. Writing in place
    (`out_path=None`) leaves that external file untouched, so a 16.6 GB model is
    repaired for the cost of its graph.
    """
    import onnx
    from onnx import numpy_helper

    onnx_path = Path(onnx_path)
    model = onnx.load(str(onnx_path), load_external_data=False)
    graph = model.graph

    inline: dict = {}
    for init in graph.initializer:
        if init.data_location == onnx.TensorProto.EXTERNAL:
            continue
        try:
            inline[init.name] = numpy_helper.to_array(init)
        except Exception:                               # noqa: BLE001 - optional
            continue
    for node in graph.node:
        if node.op_type == "Constant":
            for attr in node.attribute:
                if attr.name == "value":
                    try:
                        inline[node.output[0]] = numpy_helper.to_array(attr.t)
                    except Exception:                   # noqa: BLE001 - optional
                        pass

    consumers: dict = {}
    for index, node in enumerate(graph.node):
        for name in node.input:
            consumers.setdefault(name, []).append(index)

    def attribute(node, name, default=None):
        for attr in node.attribute:
            if attr.name == name:
                return onnx.helper.get_attribute_value(attr)
        return default

    def axis_extent(name: str, axis: int):
        """The static size of `name`'s `axis`, or None if the graph does not say.

        Checked against initializers and declared value_info, because a scalar
        chunk size only yields an arity when there is a concrete extent to
        divide. Guessing one would be guessing how many pieces the split has.
        """
        for init in graph.initializer:
            if init.name == name:
                dims = list(init.dims)
                return dims[axis] if -len(dims) <= axis < len(dims) else None
        for collection in (graph.value_info, graph.input, graph.output):
            for value in collection:
                if value.name != name:
                    continue
                dims = value.type.tensor_type.shape.dim
                if not -len(dims) <= axis < len(dims):
                    return None
                dim = dims[axis]
                return dim.dim_value if dim.HasField("dim_value") else None
        return None

    folded, skipped, drop = 0, [], set()
    new_nodes: dict = {}
    for index, node in enumerate(graph.node):
        if node.op_type != "SplitToSequence":
            continue
        pieces, bad = [], None
        for other in consumers.get(node.output[0], ()):
            consumer = graph.node[other]
            if consumer.op_type != "SequenceAt":
                bad = f"consumed by {consumer.op_type}"
                break
            position = inline.get(consumer.input[1])
            if position is None:
                bad = "SequenceAt index is not a readable constant"
                break
            pieces.append((int(position), other, consumer.output[0]))
        if bad is None and not pieces:
            bad = "no SequenceAt consumers"
        sizes = inline.get(node.input[1]) if len(node.input) > 1 else None
        if bad is None:
            # keepdims only matters when `split` is a scalar, and a scalar split
            # with keepdims=0 squeezes the axis - which Split does not do, so
            # that case needs an extra node and is left alone instead.
            scalar = sizes is not None and sizes.ndim == 0
            if scalar and attribute(node, "keepdims", 1) != 1:
                bad = "scalar split with keepdims=0 would need a Squeeze"
        # The arity comes from the split *specification*, never from how many
        # SequenceAt nodes happen to read it. Deriving it from the consumers was
        # a real bug and TensorRT is what caught it: a chunk(6) over a 12288
        # axis whose graph consumes two of the six became Split(num_outputs=2),
        # which cuts 6144-wide pieces instead of 2048-wide ones. Unsqueeze that
        # against [1, tokens, 2048] and the result is
        #
        #   node_mul_9061 (Mul): INVALID_NODE
        #   broadcast dimensions must be conformable
        #
        # at parse time, with nothing upstream complaining. Explicit sizes give
        # the arity outright; a scalar chunk gives it only with a static axis to
        # divide. Without either, the fold declines.
        arity = None
        if bad is None:
            if sizes is not None and sizes.ndim == 1:
                arity = int(sizes.shape[0])
            elif sizes is not None and sizes.ndim == 0:
                extent = axis_extent(node.input[0],
                                     int(attribute(node, "axis", 0)))
                chunk_size = int(sizes)
                if extent is None or chunk_size <= 0:
                    bad = ("scalar split over an axis whose extent is not "
                           "statically known")
                else:
                    arity = -(-extent // chunk_size)
            else:
                bad = "no split input, so the arity is unknowable"
        if bad is None:
            positions = sorted(p for p, _, _ in pieces)
            if len(set(positions)) != len(positions):
                bad = f"SequenceAt indices repeat: {positions}"
            elif any(p < 0 or p >= arity for p in positions):
                bad = (f"SequenceAt indices {positions} fall outside "
                       f"0..{arity - 1}")
        if bad is not None:
            skipped.append({"node": node.name or f"#{index}", "why": bad})
            continue

        # One output per chunk, in order, with "" for the chunks nothing reads.
        # ONNX treats an empty output name as "not produced", which is how a
        # partially consumed split keeps its true arity.
        consumed = {position: name for position, _, name in pieces}
        outputs = [consumed.get(i, "") for i in range(arity)]
        axis = attribute(node, "axis", 0)
        split = onnx.helper.make_node(
            "Split", list(node.input[:1]), outputs,
            name=(node.name or f"split_{index}") + "_folded", axis=int(axis))
        if sizes is not None and sizes.ndim == 1:
            # Explicit sizes ride along as Split's second input, unchanged.
            split.input.append(node.input[1])
        else:
            split.attribute.append(
                onnx.helper.make_attribute("num_outputs", arity))
        new_nodes[index] = split
        drop.update(other for _, other, _ in pieces)
        folded += 1

    kept = []
    for index, node in enumerate(graph.node):
        if index in drop:
            continue
        kept.append(new_nodes.get(index, node))
    del graph.node[:]
    graph.node.extend(kept)

    out_path = Path(out_path) if out_path else onnx_path
    # Never with save_as_external_data: the data file already exists next to the
    # graph and is not being changed. Rewriting it would turn a 14 MB edit into
    # a 16.6 GB one.
    onnx.save(model, str(out_path))
    remaining: dict = {}
    for node in graph.node:
        if node.op_type.startswith("Sequence") or node.op_type == "SplitToSequence":
            remaining[node.op_type] = remaining.get(node.op_type, 0) + 1
    report = {"onnx": str(out_path), "folded": folded,
              "sequence_at_removed": len(drop), "skipped": skipped,
              "remaining_sequence_ops": remaining,
              "nodes_before": len(kept) + len(drop) - folded + folded,
              "nodes_after": len(graph.node)}
    log.info("folded %d SplitToSequence groups, removed %d SequenceAt, "
             "%d skipped, %s left", folded, len(drop), len(skipped),
             remaining or "no sequence ops")
    return report


# Attributes TensorRT refuses the *presence* of, mapped to the value that makes
# them a no-op. ONNX's own default for ScatterND's `reduction` is "none", which
# means plain assignment - so an explicit "none" says nothing the absence of the
# attribute does not already say, and TensorRT's importer asserts on
# `attrs.count("reduction")` rather than on what it contains.
NOOP_ATTRIBUTES = {
    ("ScatterND", "reduction"): "none",
    ("ScatterElements", "reduction"): "none",
    ("Scatter", "reduction"): "none",
}


def strip_noop_attributes(onnx_path, out_path=None) -> dict:
    """Drop attributes that say nothing and that TensorRT refuses anyway.

    The fourth thing TensorRT refused about an unoptimised export:

        ScatterND (importScatterND): UNSUPPORTED_NODE_ATTR: Assertion failed:
        !attrs.count("reduction"): Attribute reduction is not supported.

    Read before being fixed, because the two possible readings needed opposite
    responses. `reduction="add"` would be semantics TensorRT cannot express, and
    no graph surgery could fix it honestly. The measured value is
    **`reduction="none"`**, which is the operator's own default - plain
    assignment - so removing it changes nothing a reader or a runtime could
    observe, and TensorRT accepts the node.

    Only values that are provably no-ops are removed, from a table rather than
    a rule. An attribute carrying real behaviour is left in place and reported,
    so the next refusal of this shape is a finding rather than a silent
    rewrite of what the graph computes.

    On Wan these nodes come from the rope frequency table being *built* in the
    graph - `empty_like` into Expand, `copy` into Cast, `slice_scatter` into
    ScatterND over a 64x1 index. That subgraph is entirely constant, so a
    sufficiently aggressive constant fold would remove it rather than fix it,
    which is worth revisiting if the built plan shows it costing anything per
    call. It is not worth conflating with making the graph parse.
    """
    import onnx

    onnx_path = Path(onnx_path)
    model = onnx.load(str(onnx_path), load_external_data=False)

    stripped, kept = 0, []
    for node in model.graph.node:
        for attr in list(node.attribute):
            noop = NOOP_ATTRIBUTES.get((node.op_type, attr.name))
            if noop is None:
                continue
            value = onnx.helper.get_attribute_value(attr)
            if isinstance(value, bytes):
                value = value.decode("utf-8", "replace")
            if value == noop:
                node.attribute.remove(attr)
                stripped += 1
            else:
                kept.append({"node": node.name or node.op_type,
                             "attribute": attr.name, "value": str(value)[:40]})

    out_path = Path(out_path) if out_path else onnx_path
    onnx.save(model, str(out_path))
    report = {"onnx": str(out_path), "stripped": stripped,
              "kept_meaningful": kept}
    log.info("stripped %d no-op attributes TensorRT refuses, kept %d that "
             "carry behaviour", stripped, len(kept))
    if kept:
        log.warning("%d attributes TensorRT refuses carry real behaviour and "
                    "were left in place: %s", len(kept), kept[:4])
    return report


def canonicalise_for_tensorrt(onnx_path, out_path=None) -> dict:
    """Make an unoptimised export parseable by TensorRT, keeping every name.

    The whole bill for `optimize=False`, paid in one place.

    That flag is not a preference: the exporter's optimiser renames every tensor
    its rewriter touches, `proj_out` included, and the keep-list cannot protect
    a layer it cannot name. But the same `optimize()` call also does **constant
    folding**, and TensorRT depends on that - it requires a ReduceMean's axes to
    be an initializer, and an unoptimised export feeds them from
    `Reshape(initializer, initializer)`, whose result is a computed tensor. Two
    behaviours behind one flag, one wanted and one not.

    They turn out to be separable. `onnxscript.optimizer.fold_constants` is the
    folding half on its own, and folding creates new names only for the
    constants it folds - weights are not rewritten, so they keep their names.
    That is checked here rather than assumed: the share of weight carrying a
    parameter name is measured before and after, and a drop is reported.

    Three steps, each idempotent:

      1. `fold_split_to_sequence`, ours, because folding does not rewrite
         `torch.chunk`'s SplitToSequence/SequenceAt pair into a Split - that is
         a rewriter rule, and the rewriter is the part we are avoiding.
      2. `fold_constants`, onnxscript's, for the evaluation. Preferred over a
         hand-written folder for a "safe subset" of shape operators, because
         that would mean evaluating operators on our own judgement of which are
         safe.
      3. `inline_constant_nodes`, ours, as a final sweep for Constant nodes left
         standing - a strict subset of what onnxscript's
         LiftConstantsToInitializersPass does, kept because it is tested here
         and runs when onnxscript is not importable.
    """
    import onnx

    onnx_path = Path(onnx_path)
    before = weight_name_origins(onnx_path)
    sequences = fold_split_to_sequence(onnx_path, out_path)
    target = Path(out_path) if out_path else onnx_path

    folded: dict = {"available": False}
    try:
        from onnxscript import optimizer as onnxscript_optimizer

        model = onnx.load(str(target), load_external_data=False)
        result = onnxscript_optimizer.fold_constants(model)
        onnx.save(model, str(target))
        folded = {"available": True,
                  "symbolic_value_count": getattr(
                      result, "symbolic_value_count", None),
                  "folded_count": getattr(result, "folded_count", None),
                  "detail": str(result)[:200]}
    except Exception as exc:                            # noqa: BLE001 - reported
        folded = {"available": False,
                  "error": f"{type(exc).__name__}: {exc}"[:300]}

    constants = inline_constant_nodes(target)
    attributes = strip_noop_attributes(target)
    after = weight_name_origins(target)
    report = {
        "onnx": str(target),
        "sequences_folded": sequences["folded"],
        "sequence_ops_left": sequences["remaining_sequence_ops"],
        "constant_folding": folded,
        "constants_inlined": constants["inlined"],
        "constants_left": constants["constants_left"],
        "noop_attributes_stripped": attributes["stripped"],
        "attributes_kept_meaningful": attributes["kept_meaningful"],
        "named_weight_share_before": before["named_weight_share"],
        "named_weight_share_after": after["named_weight_share"],
        "weight_initializers_before": before["weight_initializers"],
        "weight_initializers_after": after["weight_initializers"],
        "skipped": (sequences["skipped"] + constants["skipped"]
                    + attributes["kept_meaningful"]),
    }
    # The guarantee this whole approach exists for. If folding renamed weights
    # after all, then `optimize=False` bought nothing and the keep-list is back
    # to being unable to name proj_out - which is a finding, not a warning.
    lost = (before["named_weight_share"] - after["named_weight_share"])
    report["named_weight_share_lost"] = lost
    report["names_preserved"] = lost <= 1e-9
    log.info("canonicalised %s: %d sequence groups, %d constants inlined, "
             "named weight share %.3f%% -> %.3f%%",
             target.parent.name, sequences["folded"], constants["inlined"],
             100 * before["named_weight_share"],
             100 * after["named_weight_share"])
    if not report["names_preserved"]:
        log.error("%s: canonicalising cost %.3f%% of nameable weight - the "
                  "keep-list can no longer reach what it protects",
                  target.parent.name, 100 * lost)
    return report


def weight_name_origins(onnx_path, prefix: str = "m.") -> dict:
    """How much of a graph's weight still carries its parameter name.

    A keep-list cannot protect a layer it cannot name, and whether it can is a
    property of the *file* rather than of the architecture. Measured, because
    the two models disagree sharply: Hunyuan's graph keeps 118 parameter-named
    weight initializers holding 2.76B params against 662 renamed ones holding
    5.52B, and Wan's keeps **four**, holding 185M against 14.10B renamed. The
    dynamo exporter's optimiser renames every tensor it rewrites, and what it
    chooses to rewrite is not something a config predicts.
    """
    import onnx

    graph = onnx.load(str(onnx_path), load_external_data=False).graph
    weights = graph_weights(graph)
    buckets: dict[str, dict] = {}
    for name, count in weights.items():
        key = ("parameter name" if prefix and name.startswith(prefix)
               else "exporter rewrite (val_*)" if name.startswith("val_")
               else "other")
        row = buckets.setdefault(key, {"initializers": 0, "params": 0,
                                       "sample": []})
        row["initializers"] += 1
        row["params"] += count
        if len(row["sample"]) < 3:
            row["sample"].append(name)
    total = sum(c for c in weights.values())
    named = buckets.get("parameter name", {}).get("params", 0)
    # Every protectable module, collapsed over block indices. The full list and
    # not a sample, because this *is* the set a keep-list can reach: a pattern
    # naming anything outside it protects nothing, whatever the model says.
    from model_probe import collapse_indices

    protectable: dict[str, int] = {}
    for name, count in weights.items():
        if not (prefix and name.startswith(prefix)):
            continue
        module = name[len(prefix):]
        for suffix in (".weight", ".bias"):
            if module.endswith(suffix):
                module = module[: -len(suffix)]
        key = collapse_indices(module)
        protectable[key] = protectable.get(key, 0) + count
    return {"onnx": str(onnx_path), "total_weight_params": total,
            "weight_initializers": len(weights),
            "named_weight_params": named,
            "named_weight_share": (named / total) if total else 0.0,
            "protectable_modules": dict(sorted(protectable.items(),
                                               key=lambda kv: -kv[1])),
            "by_origin": buckets}


def weight_fingerprints(onnx_path, chunk: int = 1 << 20) -> dict:
    """A content hash for every weight in a graph, read by offset.

    The weights of two exports of the same checkpoint are the same bytes; only
    the names differ, because the exporter's optimiser renames whatever its
    rewriter touches. So a content hash recovers the correspondence exactly -
    no heuristics, no shape guessing, and shape guessing is measured as
    unusable anyway (it would hold 444 of Hunyuan's hot modules out of FP8 and
    report that it had protected seven).

    Read by offset from the external data file rather than materialised. A
    28.7 GB graph has its weights in a sidecar, every initializer records its
    `location`, `offset` and `length`, and hashing a byte range costs a file
    read. Loading them as tensors instead would cost 28.7 GB of RAM for
    information already on disk.

    Returns `{hash: [names]}`, a list because byte-identical weights are
    possible - two zero-initialised biases, for instance - and a silent
    many-to-one would be the kind of mapping error that renders a plausible
    clip.
    """
    import hashlib

    import onnx

    onnx_path = Path(onnx_path)
    model = onnx.load(str(onnx_path), load_external_data=False)
    directory = onnx_path.parent
    handles: dict = {}
    fingerprints: dict = {}
    skipped = []
    try:
        for init in model.graph.initializer:
            if len(init.dims) < 2:
                continue
            if init.data_location != onnx.TensorProto.EXTERNAL:
                # Inline, so hash what is already here.
                digest = hashlib.blake2b(init.raw_data or b"",
                                         digest_size=16).hexdigest()
                fingerprints.setdefault(digest, []).append(init.name)
                continue
            meta = {entry.key: entry.value for entry in init.external_data}
            location = meta.get("location")
            if location is None:
                skipped.append(init.name)
                continue
            handle = handles.get(location)
            if handle is None:
                handle = handles[location] = open(directory / location, "rb")
            handle.seek(int(meta.get("offset", 0)))
            remaining = int(meta.get("length", 0))
            digest = hashlib.blake2b(digest_size=16)
            while remaining > 0:
                block = handle.read(min(chunk, remaining))
                if not block:
                    break
                digest.update(block)
                remaining -= len(block)
            fingerprints.setdefault(digest.hexdigest(), []).append(init.name)
    finally:
        for handle in handles.values():
            handle.close()
    if skipped:
        log.warning("%s: %d initializers carry no external location and were "
                    "not fingerprinted", onnx_path.parent.name, len(skipped))
    return {"onnx": str(onnx_path), "fingerprints": fingerprints,
            "weights": sum(len(v) for v in fingerprints.values()),
            "distinct": len(fingerprints), "skipped": skipped}


def recover_weight_names(named_onnx, renamed_onnx) -> dict:
    """Map a renamed graph's weights back to their parameter names, by content.

    `named_onnx` is an `optimize=False` export, where every weight still
    carries its parameter path. `renamed_onnx` is an `optimize=True` export of
    the same checkpoint, which TensorRT can build and in which the main data
    path has become `val_9711`. Both hold the same weight bytes.

    The result is what a keep-list needs to work on the buildable graph, and
    the ambiguity is reported rather than resolved: a hash present once on each
    side is an exact match, and anything else is listed. One-to-one is the only
    case a keep-list may rely on, because a wrong match means quantising a
    layer the keep-list named and reporting that it did not.
    """
    left = weight_fingerprints(named_onnx)
    right = weight_fingerprints(renamed_onnx)

    mapping, ambiguous, missing = {}, [], []
    for digest, names in right["fingerprints"].items():
        sources = left["fingerprints"].get(digest)
        if not sources:
            missing.extend(names)
            continue
        if len(sources) != 1 or len(names) != 1:
            ambiguous.append({"hash": digest[:12], "named": sources,
                              "renamed": names})
            continue
        mapping[names[0]] = sources[0]
    unmatched_named = [
        name for digest, names in left["fingerprints"].items()
        if digest not in right["fingerprints"] for name in names]

    report = {
        "named": str(named_onnx), "renamed": str(renamed_onnx),
        "named_weights": left["weights"], "renamed_weights": right["weights"],
        "mapping": mapping,
        "matched": len(mapping),
        "ambiguous": ambiguous[:20],
        "ambiguous_count": len(ambiguous),
        "renamed_without_a_match": missing[:20],
        "renamed_without_a_match_count": len(missing),
        "named_without_a_match": unmatched_named[:20],
        "named_without_a_match_count": len(unmatched_named),
    }
    log.info("recovered %d of %d weight names by content; %d ambiguous, "
             "%d unmatched", len(mapping), right["weights"], len(ambiguous),
             len(missing))
    return report


# E4M3's largest finite magnitude. A per-tensor scale is amax/448, so that the
# tensor's extreme maps to the format's extreme and nothing clips.
FP8_E4M3_MAX = 448.0


def capture_quant_amax(transformer, samples: list, spec: VideoSpec,
                       device: str = "cuda", limit: int = 8) -> dict:
    """Per-module weight and input amax, from real forwards. In PyTorch.

    The calibration half of an FP8 build, done where attention fuses. The ONNX
    route had to run these forwards in onnxruntime, which does not fuse
    attention and therefore asked for 457 GB for a single MatMul at this
    envelope; PyTorch's SDPA fuses, and Phase 2 ran the entire pipeline in
    77.9 GB. The same forwards, in the framework that can afford them.

    Two amax per quantisable module:

      * **weight**, which is static and needs no forwards at all.
      * **input activation**, the running maximum over the replayed
        calibration, which is what a forward hook is for.

    Per-tensor, matching what `mtq.FP8_DEFAULT_CFG` collects and what TensorRT
    consumes without an axis. Per-channel weight scales would be better for
    quality and TensorRT supports them; that is an improvement to measure, not
    a default to assume.

    Returns `{module_name: {"weight": amax, "input": amax, "shape": [...]}}`,
    keyed by the torch module name - which is the key the graph already carries,
    because `optimize=False` kept every initializer called
    `m.<module>.weight`.
    """
    import torch
    import torch.nn as nn

    quantisable = (nn.Linear, nn.Conv1d, nn.Conv2d, nn.Conv3d)
    stats: dict = {}
    handles = []

    def make_hook(name: str):
        def hook(module, args):
            if not args or not torch.is_tensor(args[0]):
                return
            # amax over the whole tensor, in fp32, because the maximum of a
            # bf16 tensor computed in bf16 is itself rounded.
            value = float(args[0].detach().float().abs().max())
            row = stats[name]
            row["input"] = max(row["input"], value)
            row["calls"] += 1
        return hook

    for name, module in transformer.named_modules():
        if not isinstance(module, quantisable):
            continue
        weight = getattr(module, "weight", None)
        if weight is None:
            continue
        stats[name] = {
            "weight": float(weight.detach().float().abs().max()),
            "input": 0.0, "calls": 0,
            "shape": list(weight.shape),
        }
        handles.append(module.register_forward_pre_hook(make_hook(name)))

    if not stats:
        raise ValueError(f"{type(transformer).__name__}: no quantisable "
                         f"modules found, so there is nothing to calibrate")

    spread = thin_calibration(samples, keep=limit) if len(samples) > limit \
        else list(samples)

    # The captured samples carry the dtype of the pipeline that produced them -
    # bf16, because that is what Phase 2 and the calibration capture ran in -
    # and the model whose scales are wanted may be fp16, because that is what
    # the FP8 graph is built from. Replaying one into the other gives
    #
    #   RuntimeError: Input type (c10::BFloat16) and bias type (c10::Half)
    #   should be the same
    #
    # at the first Conv3d. So every floating input is cast to the model's own
    # compute dtype, and the timestep follows the spec's rule rather than the
    # same one - the two models disagree about it, which cost this project two
    # wrong guesses already (see VideoSpec.timestep_dtype).
    compute = model_dtype(transformer)
    timestep_dtype = (compute if spec.timestep_dtype == "model"
                      else getattr(torch, spec.timestep_dtype))

    def to_model(name: str, value):
        if not torch.is_floating_point(value):
            return value.to(device)
        want = timestep_dtype if name == "timestep" else compute
        return value.to(device=device, dtype=want)

    try:
        with torch.no_grad():
            for i, row in enumerate(spread):
                kwargs = {k: to_model(k, v) for k, v in row.items()
                          if k in spec.transformer_inputs}
                # The masks the forward requires but the engine does not bind.
                # All-ones, which is the graph's own contract - every supplied
                # token is valid, and hunyuan_t2v_graph builds exactly this.
                #
                # It is also a *limitation* worth stating rather than hiding.
                # The captured streams are padded as diffusers produced them
                # (1000 Qwen positions, 17-20 valid; 256 ByT5, 0 valid), so an
                # all-ones mask attends padding the engine will never be sent.
                # The amax of a tensor is barely moved by that - pad embeddings
                # are ordinary magnitudes - but activations deeper in the stack
                # are, so these scales are approximate for Hunyuan in a way
                # they are not for Wan, whose 512 umT5 positions are what the
                # engine really gets. The *plan-size* ratio does not depend on
                # scale values at all; a quality comparison does, and fixing it
                # properly means recording the masks in the capture.
                for name in spec.neutralised_inputs:
                    partner = name.replace("attention_mask", "hidden_states")
                    stream = kwargs.get(partner)
                    if stream is None:
                        raise ValueError(
                            f"{spec.name}: {name} has no partner stream "
                            f"{partner} among {sorted(kwargs)}, so its width "
                            f"cannot be derived")
                    kwargs[name] = torch.ones(
                        stream.shape[0], stream.shape[1],
                        dtype=torch.bool, device=device)
                missing = [n for n in spec.transformer_inputs
                           if n not in kwargs]
                for name in missing:
                    if name == "image_embeds":
                        # Zeros, which is what selects the text-to-video path.
                        kwargs[name] = torch.zeros(
                            1, spec.image_tokens, spec.image_dim,
                            device=device, dtype=compute)
                    else:
                        raise ValueError(
                            f"{spec.name}: calibration sample {i} is missing "
                            f"{name} and it cannot be synthesised")
                transformer(**kwargs, return_dict=False)
    finally:
        for handle in handles:
            handle.remove()

    silent = sorted(n for n, row in stats.items() if row["calls"] == 0)
    zero = sorted(n for n, row in stats.items()
                  if row["calls"] and row["input"] == 0.0)
    report = {
        "spec": spec.name,
        "modules": len(stats),
        "forwards": len(spread),
        "amax": stats,
        # A module no forward touched has no activation range, so quantising it
        # would be quantising against a scale of nothing. A module whose input
        # is identically zero is the same problem wearing a number.
        "never_called": silent,
        "zero_input_amax": zero,
    }
    log.info("captured amax for %d modules over %d forwards; %d never called, "
             "%d with a zero input range", len(stats), len(spread),
             len(silent), len(zero))
    if silent or zero:
        log.warning("%d modules have no usable input range: %s",
                    len(silent) + len(zero), (silent + zero)[:6])
    return report


def graph_keep_list(onnx_path, keep: dict, prefix: str = "m.",
                    min_expected: int = 1) -> dict:
    """Resolve a module-name keep-list against an ONNX graph, and price it.

    The FP8 route moved from the torch model to the graph, and the keep-list had
    to move with it. On the torch side a keep-list is module names and
    `quantised_param_share` can price it; on the graph side ModelOpt wants
    `nodes_to_exclude`, a list of regexes over *node* names, and nothing in that
    list says how much weight it holds back. Section 8.5's acceptance gate is a
    plan-size ratio, and without a share to compare it against the gate has no
    signal - so the share is computed here, on the file that is about to be
    quantised.

    The translation is exact rather than approximate, because the exporter keeps
    the parameter names: the Hunyuan graph's largest initializer is
    `m.transformer_blocks.9.norm1.linear.weight`, which is the torch module name
    with the export wrapper's `m.` in front and `.weight` behind. Strip both and
    the same `matches_keep_list` that drives the torch path applies unchanged -
    one keep-list, two representations, no second definition to drift.

    Reads shapes only. `load_external_data=False` keeps a 16.59 GB export to its
    14 MB of protobuf, so this is cheap enough to run before every build.

    Returns the node names to exclude, already regex-escaped and anchored, plus
    the weight share they hold and the plan-size floor that implies.
    """
    import re

    import onnx

    from model_probe import (collapse_indices, matches_keep_list,
                             predicted_plan_ratio)

    exact = tuple(keep.get("exact", ()))
    contains = tuple(keep.get("contains", ()))
    if not exact and not contains:
        raise ValueError("empty keep-list: nothing to resolve")

    graph = onnx.load(str(onnx_path), load_external_data=False).graph

    def module_of(name: str) -> str:
        """The torch module name this initializer belonged to."""
        if prefix and name.startswith(prefix):
            name = name[len(prefix):]
        for suffix in (".weight", ".bias"):
            if name.endswith(suffix):
                return name[: -len(suffix)]
        return name

    weights = graph_weights(graph)

    kept_params = quantised_params = 0
    kept_modules: dict[str, int] = {}
    kept_weights: set[str] = set()
    for name, count in weights.items():
        if matches_keep_list(module_of(name), exact, contains):
            kept_params += count
            kept_weights.add(name)
            key = collapse_indices(module_of(name))
            kept_modules[key] = kept_modules.get(key, 0) + count
        else:
            quantised_params += count
    total = kept_params + quantised_params
    if total == 0:
        raise ValueError(
            f"{onnx_path}: no initializer of 2 dimensions or more is consumed "
            f"by a MatMul, Gemm or Conv - is this a graph with its weights "
            f"still attached?")

    # Which nodes consume a kept weight. A node can consume more than one, and a
    # weight can feed more than one node, so this is neither a bijection nor
    # something to assume.
    nodes, unnamed = [], 0
    for node in graph.node:
        if not any(i in kept_weights for i in node.input):
            continue
        if not node.name:
            unnamed += 1
            continue
        nodes.append(node.name)
    # An unnamed node cannot be put in nodes_to_exclude, so it would be
    # quantised in silence - the same shape of failure as a missing zero-point
    # rewrite building a perfectly good INT8 engine with nothing reporting it.
    if unnamed:
        raise ValueError(
            f"{onnx_path}: {unnamed} nodes consume a kept weight but have no "
            f"name, so nothing can exclude them")
    if len(nodes) < min_expected:
        raise ValueError(
            f"{onnx_path}: keep-list matched {len(nodes)} nodes, expected at "
            f"least {min_expected}: exact={exact} contains={contains}")

    # Patterns that matched nothing. ModelOpt takes regexes and would accept a
    # stale pattern without complaint, which is how FLUX.1's list looked like a
    # success against FLUX.2 while matching four of seven.
    modules = {module_of(n) for n in weights}
    unmatched = sorted(
        [p for p in exact if p not in modules]
        + [p for p in contains if not any(p in m for m in modules)])

    # Where the weight actually lives, by whether its name survived the export.
    # Not a diagnostic afterthought: the Wan graph's largest weights come back as
    # `val_9711` rather than `m.blocks.0.ffn.net.0.proj.weight`, because the
    # dynamo exporter's optimiser renames the tensors it rewrites, while
    # Hunyuan's kept every parameter name. A keep-list anchored on parameter
    # names is only as good as the share of weight whose names survived, so that
    # share is reported rather than assumed - a keep-list cannot protect a layer
    # it cannot name.
    named_params = sum(c for n, c in weights.items()
                       if prefix and n.startswith(prefix))
    kept_share = kept_params / total
    report = {
        "onnx": str(onnx_path),
        "nodes_to_exclude": [f"^{re.escape(n)}$" for n in sorted(nodes)],
        "node_count": len(nodes),
        "weight_initializers": len(weights),
        "kept_weight_params": kept_params,
        "quantised_weight_params": quantised_params,
        "total_weight_params": total,
        "kept_weight_share": kept_share,
        "quantised_weight_share": quantised_params / total,
        "predicted_plan_ratio_floor": predicted_plan_ratio(
            quantised_params / total),
        "kept_modules": dict(sorted(kept_modules.items(),
                                    key=lambda kv: -kv[1])),
        "unmatched_patterns": unmatched,
        "named_weight_params": named_params,
        "named_weight_share": named_params / total,
    }
    log.info("%s: keep-list holds %.2f%% of %s weight params across %d nodes, "
             "plan-size ratio floor %.3f%s",
             Path(onnx_path).parent.name, 100 * kept_share, f"{total:,}",
             len(nodes), report["predicted_plan_ratio_floor"],
             f", UNMATCHED {unmatched}" if unmatched else "")
    if named_params < total:
        log.warning("%s: only %.1f%% of weight carries a parameter name "
                    "(%s of %s params) - the rest was renamed by the exporter "
                    "and a keep-list cannot reach it",
                    Path(onnx_path).parent.name, 100 * named_params / total,
                    f"{named_params:,}", f"{total:,}")
    if kept_share > 0.20:
        # Warn, never raise: Hunyuan's conservative build holds 33% on purpose,
        # because that 33% is per-block modulation. The number being deliberate
        # is exactly why it has to be printed.
        log.warning("%s: a keep-list holding %.1f%% of the weight puts the "
                    "plan-size floor at %.3f - FP8 has little left to shrink",
                    Path(onnx_path).parent.name, 100 * kept_share,
                    report["predicted_plan_ratio_floor"])
    return report


def first_matching_overload(op, traced_ops):
    """The first traced op that is an overload of `op`, or None.

    The whole rule, in one pure function, so it can be tested without torch's
    ONNX stack - importing that pulls onnxscript, which belongs in the export
    image and not in a shape test. Duck-typed on `overloadpacket` because that
    attribute *is* the criterion: an op that carries one is an OpOverload, and
    `prim.device.default` carries `prim.device`, which is not `aten.add`.
    """
    for traced in traced_ops:
        if getattr(traced, "overloadpacket", None) == op:
            return traced
    return None


def patch_type_promotion_overload_discovery() -> bool:
    """Make torch's ONNX type-promotion pass ignore incidentally dispatched ops.

    Wan's bf16 export dies in FX decomposition with

        AssertionError: Expected same OpOverload packet,
                        got prim.device != aten.add

    and that is torch, not the model. `find_compatible_op_overload` exists
    because promoting an argument can change which overload of an op applies, so
    it re-dispatches the op under a TorchDispatchMode to see which one the
    promoted arguments select - and then takes `traced_ops[0]`. `prim.device` is
    a metadata query rather than an operation, so anything that reads a tensor's
    device while the op dispatches lands in that list first and the assertion
    fires on the wrong element. The pass only runs on genuinely mixed-dtype
    nodes, which is why Wan reaches it and the uniformly-bf16 models do not:
    diffusers keeps rope, time_embedder, scale_shift_table and the norms in fp32
    on purpose (`_keep_in_fp32_modules`), so a bf16 Wan really does add fp32 to
    bf16.

    The fix is the function's own stated intent - the first traced op whose
    overload *packet* is the one being resolved - with torch's original left to
    raise if there is none. Narrow enough to upstream.

    Not the alternative. Casting the model to a single dtype would also silence
    the pass, by changing the numbers the engine is supposed to reproduce, and
    silence is the wrong kind of fix for an assertion that is right to exist.

    Idempotent. Returns whether the patch is in place: this reaches into a torch
    internal, so a release that moves it or fixes it leaves the export running
    unpatched rather than failing on an import.
    """
    try:
        from torch.onnx._internal.fx.passes import type_promotion as tp
    except ImportError:                      # moved, renamed, or gone
        log.info("torch has no fx type-promotion pass to patch")
        return False
    original = getattr(tp, "find_compatible_op_overload", None)
    trace_mode = getattr(tp, "_OpTraceDispatchMode", None)
    if original is None or trace_mode is None:
        log.info("torch's type-promotion pass no longer discovers overloads "
                 "by re-dispatch; nothing to patch")
        return False
    if getattr(original, "_fastdiff_patched", False):
        return True

    def find_compatible_op_overload(op, args, kwargs):
        # Resolved per call rather than captured: a closure holding the class
        # would keep running against a version of it that has since been
        # replaced, which is both wrong in production and untestable.
        mode = getattr(tp, "_OpTraceDispatchMode", trace_mode)()
        with mode:
            op(*args, **kwargs)
        found = first_matching_overload(op, mode.traced_ops)
        if found is not None:
            return found
        # Nothing matched, so torch's assertion is the right answer and torch
        # should be the one to say it. Deliberately not a message of our own.
        return original(op, args, kwargs)

    find_compatible_op_overload._fastdiff_patched = True
    tp.find_compatible_op_overload = find_compatible_op_overload
    log.info("patched torch's ONNX type-promotion overload discovery")
    return True


def export_video_transformer(transformer, onnx_dir: Path, spec: VideoSpec,
                             height: int, width: int, frames: int,
                             precision: str = "bf16", opset: int = 20,
                             dynamo: bool | None = None,
                             fold: bool = False,
                             static_text: bool | None = None,
                             trim: bool = True,
                             optimize: bool | None = False) -> dict:
    """Trace one video transformer to ONNX at one envelope point.

    Order matters and is the brief's: dims.json is written **first**, so an
    export that OOMs or is killed still leaves behind a record of the shape it
    was meant to be. The FLUX bring-ups left orphan .onnx files whose profile
    nobody could reconstruct, twice.

    `optimize=False` is the video default and callers should pass `False`
    rather than `None`: `None` means "leave torch's default", so a wrapper
    defaulting to `None` silently cancels this one - which it did once, and the
    graph-side keep-list gate is what noticed.

    `dynamo` is left to torch's default for bf16, where it traces over
    FakeTensors and the export costs roughly the weights alone. FP8 must pin it
    False: dynamo raises ConversionError on ModelOpt's Q/DQ, and the legacy
    exporter retains activations, which is why the FP8 path calibrates on GPU and
    then moves the model to CPU for the trace.
    """
    import torch

    from flux_engines import patch_norms_for_export

    onnx_dir = Path(onnx_dir)
    shape = latent_shape(spec, height, width, frames)
    dims_path = write_dims(spec, onnx_dir, height, width, frames, precision,
                           extra={"opset": opset,
                                  "output": TRANSFORMER_OUTPUT,
                                  "neutralised_inputs": list(spec.neutralised_inputs),
                                  "text_trim_required": bool(spec.neutralised_inputs),
                                  "joint_text_keep": joint_text_keep(spec),
                                  "timestep_dtype": spec.timestep_dtype,
                                  "image_tokens": spec.image_tokens,
                                  "task": "t2v" if spec.image_tokens else "single"})

    transformer = transformer.eval()
    device = next(transformer.parameters()).device
    dtype = model_dtype(transformer)
    # The bespoke graph assembles the conditioning itself, so the dispatcher-level
    # mask patching is only for architectures that trace as they ship.
    bespoke = spec.name in GRAPH_BUILDERS
    masks = 0 if bespoke else neutralise_masks(transformer, spec)
    keep = joint_text_keep(spec)
    trimmed = trim_joint_text(transformer, keep) if (trim and masks) else 0
    # Must happen before the trace: F.rms_norm has no ONNX lowering. Shared with
    # the FLUX path because it is a property of torch, not of an architecture.
    norms = patch_norms_for_export(transformer)

    dummies = video_dummies(spec, shape, device=device, dtype=dtype)
    names = tuple(spec.transformer_inputs)
    path = onnx_dir / "transformer.onnx"

    # The frames and spatial axes are pinned, per section 8.1: over a 1-to-121
    # frame profile they span 961x in self-attention work, and kernel selection
    # cannot be good at both ends of that. The text axis is dynamic because the
    # same measure puts it at 0.89%, which is what buys variable-length prompts
    # and therefore removes the attention mask from the graph.
    # A dynamic text axis exists for exactly one reason: to make padding
    # unnecessary, so that no attention mask is needed. A model with nothing to
    # neutralise has no mask to avoid, and Wan is that model - its text reaches
    # the blocks through *cross*-attention at a fixed 512 umT5 positions, under
    # 0.5% of the forward, with no joint mask anywhere. So Wan's text axis is
    # static, which is a property of the model.
    #
    # The *exporter* is a separate question and no longer follows from it. Wan's
    # first attempt paired the static axis with the legacy exporter and read the
    # dynamo ConversionError as the cost of asking for something it did not
    # need; the cost probe then measured the legacy exporter at 342 GB for 19%
    # of this envelope against a 344 GB ceiling, which makes legacy not a
    # fallback but an impossibility here. So the ConversionError had to be
    # fixed rather than avoided - see patch_type_promotion_overload_discovery.
    if static_text is None:
        static_text = not spec.neutralised_inputs
    if static_text and dynamo is None:
        dynamo = False

    using_dynamo = dynamo is not False
    # Only dynamo runs the FX type-promotion pass, and only Wan reaches the bug
    # in it, but the patch is a no-op where neither is true.
    promotion_patched = (patch_type_promotion_overload_discovery()
                         if using_dynamo else False)
    traced = build_export_module(transformer, spec)
    dynamic = {} if static_text else (
        text_dynamic_shapes(spec, using_dynamo,
                            varargs=takes_varargs(traced)) or {})

    # nosemgrep: python.lang.security.audit.logging.logger-credential-leak.python-logger-credential-disclosure -- "tokens" here is a sequence-length count, not a credential; every value logged is a shape or an input name
    log.info("exporting %s %s ONNX: opset %d, %s tokens, inputs %s, text %s",
             spec.name, precision, opset, shape["tokens"], names,
             "static" if static_text else "dynamic")
    torch.onnx.export(
        traced,
        tuple(dummies[n] for n in names),
        str(path),
        input_names=list(names),
        output_names=[TRANSFORMER_OUTPUT],
        **dynamic,
        opset_version=opset,
        **({} if dynamo is None else {"dynamo": dynamo}),
        # Off, deliberately, and this is a decision rather than a default.
        #
        # The dynamo exporter's own optimiser renames every tensor it rewrites,
        # and the keep-list anchors on parameter names. Measured on the 720p
        # graphs exported with it on:
        #
        #     Hunyuan   118 named weight initializers,  33.4% of weight
        #     Wan         4 named weight initializers,   1.3% of weight
        #
        # and the names that survived were exactly the modulation and
        # conditioning MLPs - the main data path came back as `val_9711`. For
        # Hunyuan that happens to cover most of what the keep-list wants, and it
        # still loses `proj_out`, which is the output layer and precisely the
        # kind a keep-list exists to protect. For Wan it loses everything.
        #
        # With it off, a two-layer probe keeps **100%** of weight named, over the
        # same 27 weight initializers - including proj_out, every attention
        # projection and the FFN. Node names are no alternative: they come back
        # as `node_linear_3` and `node_MatMul_187`, with no module path at all.
        #
        # What is given up is exporter-side graph tidying, which TensorRT redoes
        # during the build anyway. What is bought is a keep-list that can name
        # the layers it protects. The reference graphs are exported the same way
        # on purpose, so the FP8 engine and the engine it is compared against
        # differ in precision and in nothing else.
        **({} if optimize is None else {"optimize": optimize}),
        # Folding materialises a second copy of every weight, which OOMed the
        # 2.6B SDXL export on a 44 GB card. TensorRT folds during the build.
        do_constant_folding=fold,
    )
    # Immediately, and in place. With `optimize=False` the exporter leaves
    # torch.chunk as SplitToSequence plus one SequenceAt per piece, and
    # TensorRT cannot parse either - so a graph that skipped this step is
    # exportable and unbuildable, which is the worst of the two states to leave
    # an artifact in. Costs the 14 MB protobuf, not the weights beside it.
    # Both canonicalisations, and only when the optimiser is off, because they
    # are precisely the two things it did that TensorRT depends on: folding
    # torch.chunk's sequence pair into a Split, and making constants
    # initializers. Without them a graph is exportable and unbuildable.
    canonical = (canonicalise_for_tensorrt(path) if optimize is False
                 else {"sequences_folded": 0, "constants_inlined": 0,
                       "skipped": [], "names_preserved": True})
    return {"onnx": str(path), "dims": str(dims_path), "shape": shape,
            "canonical": canonical,
            "masks_neutralised": masks, "blocks_trimmed": trimmed,
            "graph": "bespoke" if bespoke else "wrapped",
            "joint_text_keep": keep, "norms_patched": norms,
            "inputs": list(names), "precision": precision,
            "text_axis": "static" if static_text else "dynamic",
            "exporter": "dynamo" if using_dynamo else "legacy",
            "optimize": optimize,
            "type_promotion_patched": promotion_patched}


def build_video_plan(onnx_dir, plan_path, precision: str,
                     profiles: dict | None = None,
                     workspace_gib: int = 64) -> dict:
    """Build one TensorRT plan from an exported video graph, and price it.

    `profiles` defaults to the `profiles.json` the export wrote next to the
    graph, which is deliberate: `build_engines`' own helper treats every dynamic
    dimension as a CFG batch and clamps it to 1..2, and a video engine built
    that way accepts a toy latent, fails `set_input_shape` for a real one, leaves
    the output shape at -1, and dies allocating a negative tensor on the first
    generation. That exact failure is recorded in
    `flux_engines.vae_profiles`' docstring, and the file beside the graph exists
    so it cannot happen twice.
    """
    import time

    from build_engines import _build_engine

    onnx_dir, plan_path = Path(onnx_dir), Path(plan_path)
    if profiles is None:
        profiles = json.loads((onnx_dir / "profiles.json").read_text())
    shaped = {name: tuple(tuple(s) for s in corners)
              for name, corners in profiles.items()}
    plan_path.parent.mkdir(parents=True, exist_ok=True)
    # 64 GiB, not build_engines' 8. A video engine's attention is two orders of
    # magnitude longer than an image engine's, and TensorRT drops any tactic
    # whose scratch exceeds the workspace without saying so - leaving the
    # unfused attention tactic, which wants 917 GB at this envelope, and then
    # reporting "Could not find any implementation" with no mention of
    # workspace at all. An H200 has 141 GB, so 64 is affordable and still
    # leaves room for the weights.
    started = time.time()
    _build_engine(onnx_dir / "transformer.onnx", plan_path, precision,
                  profiles=shaped, workspace_gib=workspace_gib)
    elapsed = time.time() - started
    size = plan_path.stat().st_size
    log.info("built %s: %.2f GB in %.0f s", plan_path.name, size / 1e9, elapsed)
    return {"plan": str(plan_path), "precision": precision,
            "bytes": size, "seconds": round(elapsed, 1),
            "workspace_gib": workspace_gib,
            "profiles": {k: [list(s) for s in v] for k, v in shaped.items()}}


def plan_size_ratio(fp8_bytes: int, reference_bytes: int,
                    quantised_share: float) -> dict:
    """Section 8.5's gate: the measured ratio against the floor the share implies.

    The floor is arithmetic - two bytes per parameter become one for the
    quantised fraction - and a real plan always sits above it, because it also
    carries scales, fused constants and whatever TensorRT decided to keep in
    high precision. So the question is never whether the ratio equals the floor;
    it is how far above it the plan landed.

    The band comes from the two plans this repo has actually measured rather
    than from a round number:

    | | floor | measured | above floor |
    |---|---|---|---|
    | FLUX.1 | 0.666 | 0.82 | +0.15 |
    | FLUX.2 | 0.503 | 0.51 | +0.01 |

    **FP8 was slower on the first and 1.35x faster on the second**, so those two
    distances are not arbitrary points on a scale - they are the only two
    outcomes this repo has measured, one on each side of the question. +0.01 is
    where FP8 paid; +0.15 is where it did not. A new plan can be placed against
    them directly.

    Beyond both, the method itself is in question rather than the model. A plan
    more than 0.25 above its floor is outside everything observed, and that is
    the number the brief already chose for Wan when it said a ratio above 0.75
    against a floor of 0.508 would falsify the share-based method outright -
    a statement about the method, which is why section 8.5 says to stop and
    report rather than benchmark it.
    """
    from model_probe import predicted_plan_ratio

    if reference_bytes <= 0:
        raise ValueError(f"reference plan is {reference_bytes} bytes")
    ratio = fp8_bytes / reference_bytes
    floor = predicted_plan_ratio(quantised_share)
    above = ratio - floor
    # Two separate questions, and conflating them was a real defect. How far
    # above the floor a plan lands says whether the *share predicted the plan*.
    # How low the floor is says whether *FP8 has anything to win*. Hunyuan's
    # conservative build landed 0.0009 above a floor of 0.667 - the tightest
    # prediction of the four - and 0.667 is FLUX.1's floor, where FP8 came out
    # slower. Reporting that as "as close to its floor as FLUX.2, where FP8
    # paid 1.35x" was true of the prediction and badly misleading about the
    # engine.
    if above > 0.25:
        predicted = ("falsifies the share-based method: further above its floor "
                     "than either measured FLUX plan, so the share does not "
                     "predict the plan here and section 8.5 says to stop and "
                     "report rather than benchmark")
    elif ratio >= 1.0:
        predicted = ("the FP8 plan is no smaller than the reference, so "
                     "whatever TensorRT did it was not a quantised build")
    elif above > 0.15:
        predicted = ("as far above its floor as FLUX.1 (+0.15), so the share "
                     "over-predicted the compression")
    else:
        predicted = (f"the share predicted the plan, {above:+.4f} from the "
                     f"arithmetic floor")

    # And what the floor itself permits, which is set by the keep-list and not
    # by the build. FLUX.1 at a floor of 0.666 was slower; FLUX.2 at 0.503 was
    # 1.35x faster. The floor is the ceiling on what FP8 can return.
    if floor > 0.60:
        worth = (f"but a floor of {floor:.3f} leaves FP8 at most "
                 f"{100 * (1 - floor):.0f}% of the weight to remove - FLUX.1's "
                 f"floor was 0.666 and FP8 came out *slower* there, so this "
                 f"keep-list is the expensive one")
    elif floor > 0.55:
        worth = (f"and a floor of {floor:.3f} is between the two measured "
                 f"cases, so the speed result is genuinely open")
    else:
        worth = (f"and a floor of {floor:.3f} is FLUX.2 territory, where FP8 "
                 f"paid 1.35x - the speed question is a benchmark rather than "
                 f"an argument")
    verdict = f"{predicted}; {worth}"
    return {"fp8_bytes": fp8_bytes, "reference_bytes": reference_bytes,
            "plan_size_ratio": round(ratio, 4),
            "predicted_floor": round(floor, 4),
            "above_floor": round(above, 4),
            "quantised_share": quantised_share,
            "share_predicted_the_plan": above <= 0.15 and ratio < 1.0,
            "floor_leaves_room": floor <= 0.55,
            "verdict": verdict}


def onnx_calibration_arrays(samples: list, spec: VideoSpec,
                            dtype: str = "float16",
                            limit: int = 8) -> tuple[dict, dict]:
    """Captured torch forwards into one numpy array per graph input.

    The torch route replayed these samples through the model; the ONNX route
    feeds them to onnxruntime instead, which wants `dict[str, ndarray]` with the
    calibration batch on axis 0.

    Three things have already cost a run each and are handled here rather than
    at the call site:

      * **Dtype.** float32 arrays against an fp16 graph get "Unexpected input
        data type. Actual: (tensor(float)), expected: (tensor(float16))", and
        numpy cannot hold bfloat16 at all. The arrays are built in the graph's
        dtype, with the timestep following the spec because the two models
        disagree about it.
      * **The text axis is dynamic.** A single ndarray cannot hold rows of
        different widths, and the whole reason that axis is dynamic is that
        prompts differ in length. So the samples are grouped by shape and the
        largest group wins, with the rest reported rather than quietly dropped.
      * **image_embeds is never captured** because it is structurally zero on
        the T2V path - that is what selects the task. Synthesised, from the spec.

    Returns (arrays, meta). meta carries what was discarded, which belongs in
    the build record: calibration quality is an input to the quality gate.
    """
    import numpy as np

    if not samples:
        raise ValueError("no calibration samples")
    names = list(spec.transformer_inputs)
    np_dtype = np.dtype(dtype)
    timestep_dtype = (np_dtype if spec.timestep_dtype == "model"
                      else np.dtype(spec.timestep_dtype))

    def key_of(row: dict) -> tuple:
        return tuple((n, tuple(row[n].shape)) for n in names if n in row)

    groups: dict[tuple, list] = {}
    for row in samples:
        groups.setdefault(key_of(row), []).append(row)

    def timestep_span(rows: list) -> float:
        values = [float(r["timestep"].flatten()[0]) for r in rows
                  if "timestep" in r]
        return (max(values) - min(values)) if values else 0.0

    # Size first, then timestep span. Which group is chosen matters more than it
    # looks: the groups are different *prompts*, so this discards a prompt - but
    # FP8's per-tensor amax is set by the range a tensor takes across the
    # trajectory, and one prompt's forwards already span the whole sigma range
    # including the unconditional pass. A group that covers more of that range
    # is worth more than one that covers more prompts, which is why the
    # tie-break is the timestep span and not the capture order.
    key, chosen = max(groups.items(),
                      key=lambda kv: (len(kv[1]), timestep_span(kv[1])))
    spread = thin_calibration(chosen, keep=limit) if len(chosen) > limit \
        else list(chosen)

    arrays: dict = {}
    for name in names:
        if name in spread[0]:
            want = timestep_dtype if name == "timestep" else np_dtype
            arrays[name] = np.concatenate(
                [np.asarray(row[name].float().numpy()).astype(want)
                 for row in spread], axis=0)
        elif name == "image_embeds":
            arrays[name] = np.zeros(
                (len(spread), spec.image_tokens, spec.image_dim), dtype=np_dtype)
        else:
            raise ValueError(
                f"{spec.name}: input {name!r} is neither captured nor "
                f"synthesisable - calibration would feed the graph nothing")
    meta = {
        "samples_captured": len(samples),
        "samples_used": len(spread),
        "shape_groups": len(groups),
        "discarded_other_shapes": len(samples) - len(chosen),
        "chosen_shapes": {n: list(s) for n, s in key},
        # Every group, not only the chosen one. The discarded groups are other
        # prompts' text lengths, and those are exactly the numbers the TensorRT
        # profile has to cover - a profile whose max sits below a length the
        # pipeline really produces fails on the first call, with the output
        # shape left at -1.
        "all_shape_groups": [
            {"samples": len(rows),
             "shapes": {n: list(s) for n, s in group_key}}
            for group_key, rows in sorted(groups.items(),
                                          key=lambda kv: -len(kv[1]))],
        "group_sizes": sorted((len(rows) for rows in groups.values()),
                              reverse=True),
        "timestep_span": round(timestep_span(spread), 1),
        "timesteps": [round(float(r["timestep"].flatten()[0]), 1)
                      for r in spread if "timestep" in r],
        "dtype": str(np_dtype),
        "timestep_dtype": str(timestep_dtype),
        "shapes": {n: list(a.shape) for n, a in arrays.items()},
    }
    log.info("calibration: %d of %d captured forwards, %d shape group(s) "
             "sized %s, timesteps spanning %.0f, arrays in %s",
             meta["samples_used"], meta["samples_captured"],
             meta["shape_groups"], meta["group_sizes"], meta["timestep_span"],
             meta["dtype"])
    return arrays, meta


def demote_fp32_in_graph(onnx_path, out_path=None) -> dict:
    """Retype the graph's fp32 declarations to fp16, so a strongly-typed build
    has fp16 to honour.

    The measured reason this exists. TensorRT has no weakly-typed FP8 path, so
    an FP8 build is `strongly_typed`, and a strongly-typed network gets exactly
    the precisions the graph declares. These graphs declare fp32 wherever the
    *model* writes `.float()` - Wan's `FP32LayerNorm`, its `scale_shift_table`,
    everything in diffusers' `_keep_in_fp32_modules` - so the FP8 plan came out
    **46% fp32** against the fp16 plan's 4.6%, and no amount of FP8 on the
    projections pays for that:

        fp16 plan   5,059 Half (92%)    254 Float (4.6%)      0 FP8
        fp8  plan   2,394 Half (39%)  2,829 Float (46%)     723 FP8

    measured 1.008x on Wan and 0.939x on Hunyuan.

    **This does not make the FP8 engine less precise than its own baseline.**
    The weakly-typed fp16 build already demotes those regions - that is what
    92% Half means - and that engine is the reference every speedup is measured
    against. Declaring fp16 explicitly brings the FP8 build to parity with the
    comparison rather than below it. What it does give up is diffusers' own
    judgement that those modules want fp32, which is a quality question for the
    temporal harness and is the same question the fp16 reference already owes.

    Three things are retyped, and nothing else:

      * `Cast` nodes targeting FLOAT become FLOAT16.
      * *Inline* FLOAT initializers become FLOAT16. External ones are skipped
        and reported: the weights live in a 28.7 GB sidecar and are already
        fp16, so a FLOAT one there would be a finding rather than a conversion.
      * FLOAT declarations on graph inputs, outputs and value_info.

    `stash_type` on LayerNormalization is deliberately left alone. It selects an
    *accumulation* precision rather than a tensor dtype, fp16 accumulation in a
    normaliser is exactly the kind of thing that silently degrades, and it does
    not show up as an fp32 tensor in the plan anyway.
    """
    import numpy as np
    import onnx
    from onnx import numpy_helper

    FLOAT = onnx.TensorProto.FLOAT
    FLOAT16 = onnx.TensorProto.FLOAT16

    onnx_path = Path(onnx_path)
    model = onnx.load(str(onnx_path), load_external_data=False)
    graph = model.graph

    casts = 0
    for node in graph.node:
        if node.op_type != "Cast":
            continue
        for attr in node.attribute:
            if attr.name == "to" and attr.i == FLOAT:
                attr.i = FLOAT16
                casts += 1

    # External fp32 initializers are converted too, by reading their bytes out
    # of the sidecar. Leaving them was tried and is **worse than not demoting
    # at all**: it gives every one of them an fp32 `B` against a demoted fp16
    # `A`, and TensorRT refuses the build -
    #
    #   node_linear: IMatrixMultiplyLayer must have same input types.
    #   `A` is of type Half and `B` is of type Float.
    #
    # A partial demotion creates mismatches that neither consistent precision
    # would. They are small by construction: an fp32 weight in an fp16 export
    # is one of diffusers' `_keep_in_fp32_modules` - rope, time_embedder,
    # scale_shift_table, the norms - which measured 0.03B of Wan's 14.29B. The
    # cap is a guard, not an expectation: anything larger is a real model
    # weight that should never have been fp32, and converting it silently would
    # hide that.
    inline, converted, skipped = 0, 0, []
    directory = onnx_path.parent
    handles: dict = {}
    budget = 512 * 1024 * 1024
    spent = 0
    try:
        for init in graph.initializer:
            if init.data_type != FLOAT:
                continue
            if init.data_location != onnx.TensorProto.EXTERNAL:
                values = numpy_helper.to_array(init).astype(np.float16)
                init.CopyFrom(numpy_helper.from_array(values, init.name))
                inline += 1
                continue
            meta = {e.key: e.value for e in init.external_data}
            location, length = meta.get("location"), int(meta.get("length", 0))
            if location is None or length <= 0 or spent + length > budget:
                skipped.append({"name": init.name, "bytes": length,
                                "why": "no location" if location is None
                                else "over the conversion budget"})
                continue
            handle = handles.get(location)
            if handle is None:
                handle = handles[location] = open(directory / location, "rb")
            handle.seek(int(meta.get("offset", 0)))
            raw = handle.read(length)
            values = np.frombuffer(raw, dtype=np.float32).astype(np.float16)
            dims = list(init.dims)
            if values.size != int(np.prod(dims) if dims else 1):
                skipped.append({"name": init.name, "bytes": length,
                                "why": f"{values.size} values for dims {dims}"})
                continue
            init.CopyFrom(numpy_helper.from_array(
                values.reshape(dims), init.name))
            converted += 1
            spent += length
    finally:
        for handle in handles.values():
            handle.close()
    external = [row["name"] for row in skipped]

    declared = 0
    for collection in (graph.input, graph.output, graph.value_info):
        for value in collection:
            tensor_type = value.type.tensor_type
            if tensor_type.elem_type == FLOAT:
                tensor_type.elem_type = FLOAT16
                declared += 1

    out_path = Path(out_path) if out_path else onnx_path
    onnx.save(model, str(out_path))
    report = {
        "onnx": str(out_path),
        "casts_retyped": casts,
        "inline_initializers_demoted": inline,
        "external_initializers_converted": converted,
        "external_bytes_read": spent,
        "declarations_retyped": declared,
        "external_fp32_initializers": external[:10],
        "external_fp32_count": len(external),
        "skipped": skipped[:10],
    }
    log.info("demoted fp32 to fp16: %d Cast nodes, %d inline and %d external "
             "initializers (%.1f MB read), %d declarations",
             casts, inline, converted, spent / 1e6, declared)
    if external:
        # Now genuinely a finding rather than a known gap: every fp32 weight
        # small enough to be a keep-in-fp32 module has been converted, so
        # what is left is too large to be one.
        log.error("%d fp32 initializers could not be converted, which leaves "
                  "the graph mixed and unbuildable: %s",
                  len(external), skipped[:4])
    return report


def insert_fp8_qdq(onnx_path, amax: dict, keep: dict, out_path=None,
                   prefix: str = "m.", min_expected: int = 1) -> dict:
    """Put FP8 Q/DQ around every quantisable GEMM the keep-list does not hold.

    The other half of calibrating in PyTorch. ModelOpt's ONNX path cannot run
    this graph - three attempts, and the decisive one is that onnxruntime
    partitions the graph and the partition cuts the attention pattern so
    TensorRT cannot fuse what it is handed - so the scales come from
    `capture_quant_amax` and the nodes are written here.

    What TensorRT needs is a QuantizeLinear/DequantizeLinear pair on each
    operand of a GEMM, with E4M3 zero-points and a per-tensor scale. It reads
    those, folds them, and emits an FP8 GEMM. Scale is `amax / 448`, 448 being
    E4M3's largest finite magnitude, so a tensor's extreme lands on the
    format's extreme and nothing clips.

    Both operands, deliberately. Quantising only the weight leaves the GEMM
    running in fp16 with a dequantised weight and buys nothing: the tensor-core
    speed-up needs both sides in FP8.

    The keep-list is applied by the same rule as everywhere else, on the torch
    module name recovered from the initializer, so one decision keeps one
    meaning across the model, the graph and the engine. A module with no usable
    activation range is skipped and reported rather than quantised against a
    scale of nothing.
    """
    import numpy as np
    import onnx
    from onnx import helper, numpy_helper

    from model_probe import matches_keep_list

    exact = tuple(keep.get("exact", ()))
    contains = tuple(keep.get("contains", ()))
    onnx_path = Path(onnx_path)
    model = onnx.load(str(onnx_path), load_external_data=False)
    graph = model.graph
    rows = amax.get("amax", amax)

    def module_of(name: str) -> str:
        if prefix and name.startswith(prefix):
            name = name[len(prefix):]
        for suffix in (".weight", ".bias"):
            if name.endswith(suffix):
                return name[: -len(suffix)]
        return name

    weights = graph_weights(graph)

    # Which weight a GEMM input came from, following the same passthrough ops
    # backward that graph_weights follows forward. Needed for exactly the
    # reason attention_matmuls needed it: with `optimize=False` a Linear's
    # [out, in] weight reaches its MatMul through a Transpose, so neither of
    # the GEMM's inputs *is* an initializer. Looking only at direct inputs
    # found 4 weighted GEMMs in a graph with 407 weights - the four Convs and
    # embedders whose weight feeds in unaltered - and quantised none of them,
    # because the keep-list holds all four.
    producers = {out: node for node in graph.node for out in node.output}

    def weight_behind(name: str, hops: int = 0):
        if name in weights:
            return name
        node = producers.get(name)
        if node is None or hops >= 4 or node.op_type not in PASSTHROUGH_OPS:
            return None
        for candidate in node.input:
            found = weight_behind(candidate, hops + 1)
            if found is not None:
                return found
        return None

    added, kept, skipped = [], [], []
    new_nodes, new_inits = [], []
    rewrites: dict = {}

    # DequantizeLinear's output type follows its *scale's* type, so a float32
    # scale emits float32 into an fp16 graph and the first bias add fails at
    # parse with
    #
    #   node_linear_5: ElementWiseOperation SUM must have same input types.
    #   But they are of types Float and Half.
    #
    # The scale therefore takes the graph's own float dtype, read off the
    # weights rather than assumed - the same graph is exported in bf16 and
    # fp16, and only one of those can be hardcoded.
    float_types = {}
    for init in graph.initializer:
        if init.name in weights:
            float_types[init.data_type] = float_types.get(init.data_type, 0) + 1
    scale_type = (max(float_types, key=float_types.get) if float_types
                  else onnx.TensorProto.FLOAT)
    scale_numpy = {onnx.TensorProto.FLOAT16: np.float16,
                   onnx.TensorProto.FLOAT: np.float32,
                   onnx.TensorProto.DOUBLE: np.float64}.get(scale_type)
    if scale_numpy is None:
        raise ValueError(
            f"{onnx_path}: weights are "
            f"{onnx.TensorProto.DataType.Name(scale_type)}, which has no numpy "
            f"equivalent to build a scale from - bf16 graphs cannot carry "
            f"numpy-built scales, which is the same wall ModelOpt's ONNX path "
            f"hits. Quantise the fp16 export instead.")

    def quantise(tensor_name: str, scale: float, tag: str) -> str:
        """Q then DQ on `tensor_name`, returning the dequantised name."""
        scale_name, zero_name = f"{tag}_scale", f"{tag}_zero"
        new_inits.append(numpy_helper.from_array(
            np.array(scale, dtype=scale_numpy), scale_name))
        # E4M3 zero-point, which is what makes this an FP8 engine rather than
        # an INT8 one. A single raw byte of 0; numpy has no float8 to build it
        # from, which is the same reason the torch route needed a rewrite pass.
        zero = onnx.TensorProto()
        zero.name = zero_name
        zero.data_type = onnx.TensorProto.FLOAT8E4M3FN
        zero.raw_data = b"\x00"
        new_inits.append(zero)
        q_out, dq_out = f"{tag}_q", f"{tag}_dq"
        new_nodes.append(helper.make_node(
            "QuantizeLinear", [tensor_name, scale_name, zero_name], [q_out],
            name=f"{tag}_QuantizeLinear"))
        new_nodes.append(helper.make_node(
            "DequantizeLinear", [q_out, scale_name, zero_name], [dq_out],
            name=f"{tag}_DequantizeLinear"))
        return dq_out

    for index, node in enumerate(graph.node):
        if node.op_type not in GEMM_OPS:
            continue
        # The operand that traces back to a weight, and the one that does not.
        behind = {i: weight_behind(i) for i in node.input}
        weight_inputs = [i for i, w in behind.items() if w is not None]
        if len(weight_inputs) != 1:
            continue
        weight_input = weight_inputs[0]
        weight_name = behind[weight_input]
        module = module_of(weight_name)
        if matches_keep_list(module, exact, contains):
            kept.append(module)
            continue
        row = rows.get(module)
        if row is None:
            skipped.append({"module": module, "why": "no amax captured"})
            continue
        if not row.get("weight") or not row.get("input"):
            skipped.append({"module": module,
                            "why": f"unusable range: weight "
                                   f"{row.get('weight')}, input "
                                   f"{row.get('input')}"})
            continue
        activation = next((i for i in node.input if i != weight_input), None)
        if activation is None:
            skipped.append({"module": module, "why": "no activation input"})
            continue
        tag = f"fp8_{index}_{module.replace('.', '_')}"
        # Q/DQ goes on the tensors that *enter* the GEMM, which for a
        # transposed weight is the Transpose's output rather than the
        # initializer. TensorRT folds the pair back through the Transpose into
        # the weight when it builds, so the result is the same and the graph
        # stays valid without reordering anything.
        rewrites[index] = {
            activation: quantise(activation,
                                 row["input"] / FP8_E4M3_MAX, tag + "_x"),
            weight_input: quantise(weight_input,
                                   row["weight"] / FP8_E4M3_MAX, tag + "_w"),
        }
        added.append(module)

    if len(added) < min_expected:
        raise ValueError(
            f"{onnx_path}: would quantise {len(added)} GEMMs, expected at "
            f"least {min_expected}; keep-list holds {len(kept)} and "
            f"{len(skipped)} were skipped")

    # Rebuild the node list with the Q/DQ pairs inserted ahead of each GEMM and
    # its inputs rebound. Order matters: ONNX requires a node's inputs to be
    # produced before it.
    rebuilt = []
    for index, node in enumerate(graph.node):
        swap = rewrites.get(index)
        if swap is None:
            rebuilt.append(node)
            continue
        for pair in new_nodes:
            if pair.name.startswith(f"fp8_{index}_"):
                rebuilt.append(pair)
        patched = onnx.NodeProto()
        patched.CopyFrom(node)
        for position, name in enumerate(node.input):
            if name in swap:
                patched.input[position] = swap[name]
        rebuilt.append(patched)
    del graph.node[:]
    graph.node.extend(rebuilt)
    graph.initializer.extend(new_inits)

    out_path = Path(out_path) if out_path else onnx_path
    onnx.save(model, str(out_path))
    report = {
        "onnx": str(out_path),
        "quantised_gemms": len(added),
        "kept_by_keeplist": len(kept),
        "skipped": skipped[:20],
        "skipped_count": len(skipped),
        "quantize_linear_added": len(added) * 2,
        "scale_dtype": onnx.TensorProto.DataType.Name(scale_type),
        "modules": sorted(set(added))[:12],
    }
    log.info("inserted FP8 Q/DQ on %d GEMMs, keep-list held %d, skipped %d",
             len(added), len(kept), len(skipped))
    return report


def inspect_fp8_graph(path, expected_inputs=None, excluded=()) -> dict:
    """Read a quantised graph back and check it is FP8, and that it obeyed.

    Four questions, and the last one is new to this route:

      1. Are there Q/DQ nodes at all.
      2. Are their zero-points **FP8 E4M3** rather than INT8. On the torch route
         this needed a hand-written rewrite, and missing it built a perfectly
         good INT8 engine with nothing reporting it. On the ONNX route ModelOpt
         emits E4M3 directly - which is a reason to prefer this route and not a
         reason to stop checking.
      3. Are the graph's inputs still the graph's inputs.
      4. **Was the keep-list honoured.** `nodes_to_exclude` is a list of regexes
         handed to someone else's code; a pattern that silently fails to match
         produces a quantised modulation layer, which is exactly the thing the
         keep-list exists to prevent and exactly the thing no error would
         mention. So the kept nodes are looked up in the output graph and
         checked for a DequantizeLinear on their inputs.
    """
    import re

    import onnx

    graph = onnx.load(str(path), load_external_data=False).graph
    ops: dict = {}
    for node in graph.node:
        ops[node.op_type] = ops.get(node.op_type, 0) + 1

    inits = {i.name: i for i in graph.initializer}
    zero_points: dict = {}
    for node in graph.node:
        if node.op_type in ("QuantizeLinear", "DequantizeLinear") \
                and len(node.input) > 2:
            init = inits.get(node.input[2])
            if init is not None:
                name = onnx.TensorProto.DataType.Name(init.data_type)
                zero_points[name] = zero_points.get(name, 0) + 1

    produced_by = {out: node.op_type for node in graph.node for out in node.output}

    # Did FP8 reach attention, or only the projections - see attention_matmuls
    # for why that question is the one section 8 turns on, and for why the naive
    # version of the test is wrong on an unoptimised graph.
    attention_names = set(attention_matmuls(graph))
    attention, attention_quantised = len(attention_names), 0
    for node in graph.node:
        if node.name not in attention_names:
            continue
        if any(produced_by.get(i) == "DequantizeLinear" for i in node.input):
            attention_quantised += 1

    patterns = [re.compile(p) for p in excluded]
    kept_nodes, violations = 0, []
    for node in graph.node:
        if not node.name or not any(p.match(node.name) for p in patterns):
            continue
        kept_nodes += 1
        if any(produced_by.get(i) == "DequantizeLinear" for i in node.input):
            violations.append(node.name)

    inputs = [v.name for v in graph.input]
    report = {
        "onnx": str(path),
        "nodes": len(graph.node),
        "quantize_linear": ops.get("QuantizeLinear", 0),
        "dequantize_linear": ops.get("DequantizeLinear", 0),
        "zero_point_dtypes": zero_points,
        "is_fp8": any("FLOAT8" in k for k in zero_points),
        "inputs": inputs,
        "outputs": [v.name for v in graph.output],
        "attention_matmul": attention,
        "attention_matmul_quantised": attention_quantised,
        "attention_quantised_share": (attention_quantised / attention
                                      if attention else None),
        "kept_nodes_found": kept_nodes,
        "kept_nodes_expected": len(patterns),
        "keep_list_violations": violations,
        "keep_list_honoured": not violations and kept_nodes == len(patterns),
    }
    if expected_inputs is not None:
        report["inputs_preserved"] = inputs == list(expected_inputs)
    return report


def video_profiles(spec: VideoSpec, shape: dict,
                   static_text: bool | None = None) -> dict:
    """(min, opt, max) per input for the TensorRT build.

    Explicit rather than inferred. build_engines' helper treats every dynamic dim
    as a CFG batch and pins it to 1..2; a video engine built that way accepts a
    toy latent, `set_input_shape` then fails for a real one, the output shape
    stays -1, and the first generation dies allocating a negative tensor. That
    exact failure is recorded in flux_engines.vae_profiles' docstring.
    """
    latent = tuple(shape["latent"])
    # The same rule the export uses, for the same reason: a profile that
    # disagrees with how the graph was traced is rejected at build time.
    #
    #   Input tensor encoder_hidden_states has static dimensions that don't
    #   match kMIN dimensions in profile index 0. Input dimensions are
    #   [1,512,4096] but profile dimensions are [1,1,4096].
    #
    # Wan traces its text axis static - it has no mask to avoid, so there is
    # nothing a dynamic axis would buy - and then this function offered it a
    # 1..512 range anyway. TensorRT will not reconcile the two, and it says so
    # before it selects a single tactic, which is why that failure looked like
    # something far worse than it was.
    if static_text is None:
        static_text = not spec.neutralised_inputs
    lo, opt, hi = 1, spec.text_len, (spec.text_len_max or spec.text_len)
    if static_text:
        lo = hi = opt = spec.text_len
    profiles = {"hidden_states": (latent,) * 3,
                "timestep": ((1,),) * 3}
    for name in spec.transformer_inputs:
        if name == "encoder_hidden_states":
            profiles[name] = tuple((1, n, spec.text_dim) for n in (lo, opt, hi))
        elif name == "encoder_hidden_states_2":
            width = spec.text_2_dim
            second = spec.text_2_len or spec.text_len
            ceiling = (spec.text_2_len_max or spec.text_2_len
                       or spec.text_len_max or spec.text_len)
            corners = ((second, second, second) if static_text
                       else (lo, second, ceiling))
            profiles[name] = tuple((1, n, width) for n in corners)
        elif name == "image_embeds":
            # Pinned, and pinned at zeros by the graph: this input selects the
            # task, and a T2V engine has exactly one task.
            profiles[name] = ((1, spec.image_tokens, spec.image_dim),) * 3
    return {n: profiles[n] for n in spec.transformer_inputs}


def capture_transformer_inputs(transformer, store: list, keep: int = 8,
                               fields: tuple[str, ...] = ("hidden_states",
                                                          "timestep",
                                                          "encoder_hidden_states",
                                                          "encoder_hidden_states_2")):
    """Record the real inputs a transformer sees, for later PTQ calibration.

    Calibration needs the activation ranges a *real* trajectory produces, and
    there are three reasons not to synthesise them:

      * **The unconditional pass sees a different distribution.** Both models run
        true CFG as two separate batch-1 forwards, so half of all calls condition
        on an empty or negative prompt. The brief flags this as raised on
        Qwen-Image and never tested; capturing from the running pipeline covers
        it by construction rather than by intention.
      * **Wan's two experts see disjoint sigma ranges.** Each is calibrated from
        the steps it actually runs, selected on the captured timestep.
      * A latent at sigma 0.1 is not noise, and amax collected only on noise
        would be wrong for exactly the steps that decide the final frame.

    Captures at most `keep` calls, evenly spread across the run rather than the
    first `keep`, because the first calls are all high-noise and would miss the
    other expert entirely.

    Returns a handle with `.stop()`; the caller owns the lifetime.
    """
    import functools

    original = transformer.forward
    state = {"calls": 0}

    @functools.wraps(original)
    def forward(*args, **kwargs):
        state["calls"] += 1
        row = {k: v.detach().to("cpu") for k, v in kwargs.items()
               if k in fields and hasattr(v, "detach")}
        if row:
            store.append(row)
        return original(*args, **kwargs)

    transformer.forward = forward

    class _Handle:
        def stop(self):
            transformer.forward = original
            return state["calls"]

    return _Handle()


def thin_calibration(store: list, keep: int = 8) -> list:
    """Keep `keep` samples spread evenly over the trajectory, not the first few.

    Separate from the capture so the thinning is testable without a pipeline, and
    because the right count is not known until the run is over.
    """
    if keep < 1:
        raise ValueError(f"keep must be >= 1, got {keep}")
    if len(store) <= keep:
        return list(store)
    step = (len(store) - 1) / (keep - 1) if keep > 1 else 1
    return [store[min(len(store) - 1, round(i * step))] for i in range(keep)]


def split_by_expert(store: list, boundary_timestep: float) -> dict:
    """Partition captured samples by which Wan expert ran them.

    The comparison is `timestep >= boundary` on the *integer* timestep, which is
    how WanPipeline itself decides - and getting that wrong by comparing sigmas
    instead predicted the wrong split in Phase 2 by a whole step. The boundary
    here is therefore a timestep, not a ratio.
    """
    high, low = [], []
    for row in store:
        t = row.get("timestep")
        value = float(t.flatten()[0]) if t is not None else 0.0
        (high if value >= boundary_timestep else low).append(row)
    return {"high_noise": high, "low_noise": low}


def calibration_loop(transformer, samples: list, spec: VideoSpec,
                     device="cuda") -> int:
    """Replay captured inputs through the quantised model. Returns the count.

    This is the `forward_loop` ModelOpt's mtq.quantize wants. The masks are
    neutralised exactly as the export neutralises them, so the ranges collected
    here are the ranges the exported graph will actually see - calibrating with a
    mask and exporting without one would collect amax for a computation the
    engine does not perform.
    """
    import torch

    if not samples:
        raise ValueError(f"{spec.name}: no calibration samples")
    neutralise_masks(transformer, spec)
    with torch.no_grad():
        for i, row in enumerate(samples):
            kwargs = {k: v.to(device) for k, v in row.items()
                      if k in spec.transformer_inputs}
            missing = [n for n in spec.transformer_inputs if n not in kwargs]
            if missing:
                raise ValueError(
                    f"{spec.name}: calibration sample {i} is missing {missing}; "
                    f"it has {sorted(row)}. A sample captured from a different "
                    f"pipeline configuration will calibrate the wrong graph.")
            transformer(**kwargs, return_dict=False)
    log.info("%s: calibrated on %d captured forwards", spec.name, len(samples))
    return len(samples)


@dataclass(frozen=True)
class KeepListSpec:
    """The shape `flux_engines.disable_fp8_on_fragile_layers` wants for a spec.

    That function takes a FluxSpec for its name and its default patterns, and a
    video spec carries several named keep-lists rather than one pair. This is the
    adapter, written down rather than built inline with `type()` so the error
    messages the guard prints name the build they came from.
    """

    name: str
    keep_exact: tuple[str, ...]
    keep_contains: tuple[str, ...]

    @classmethod
    def of(cls, spec: VideoSpec, label: str) -> "KeepListSpec":
        keep = spec.keep_lists[label]
        return cls(name=f"{spec.name}/{label}",
                   keep_exact=tuple(keep.get("exact", ())),
                   keep_contains=tuple(keep.get("contains", ())))


def expected_keep_count(model, keep: dict) -> int:
    """How many quantisable modules this keep-list should protect on this model.

    `disable_fp8_on_fragile_layers`'s `min_expected` exists because matching
    implausibly few is as bad as matching nothing, and on FLUX.2 the right value
    turned out not to scale with depth - it was guessed at 20 by scaling from a
    toy model and the real answer was 10, because FLUX.2 hoists modulation to
    shared top-level modules. A guess was wrong there and would be wrong here for
    the opposite reason: Hunyuan's modulation *is* per-block, so its count scales
    with 54 layers.

    So it is counted rather than guessed, on the same model that is about to be
    quantised, before ModelOpt touches it. The guard then checks that the set
    ModelOpt actually attached quantizers to is the set we counted - which is the
    real question, and a number written in a source file cannot answer it.
    """
    import torch.nn as nn

    exact = tuple(keep.get("exact", ()))
    contains = tuple(keep.get("contains", ()))
    n = 0
    for name, module in model.named_modules():
        if not isinstance(module, (nn.Linear, nn.Conv1d, nn.Conv2d, nn.Conv3d)):
            continue
        if name in exact or any(k in name for k in contains):
            n += 1
    if n == 0:
        raise RuntimeError(
            f"this keep-list matches no quantisable module on "
            f"{type(model).__name__}: exact={exact} contains={contains}. That "
            f"builds a valid engine which renders noise, which is why it raises "
            f"here rather than at the export.")
    log.info("keep-list should protect %d quantisable modules", n)
    return n


def maskless_attn_processor(module):
    """A HunyuanVideo 1.5 attention processor that never builds a mask.

    diffusers' own processor builds the mask **unconditionally**, on every one of
    the 5,400 attention calls in a 50-step run, with no branch to skip it:

        attention_mask = F.pad(attention_mask, (seq_len - attention_mask.shape[1], 0), value=True)
        self_attn_mask_1 = attention_mask.view(b, 1, 1, seq_len).repeat(1, 1, seq_len, 1)
        attention_mask = (self_attn_mask_1 & self_attn_mask_1.transpose(2, 3)).bool()

    At the locked envelope `seq_len` is 113,585, so that `.repeat` is the 12.45 GB
    tensor Phase 2 found, and it exists to hide 1,966 padded text positions. With
    the streams trimmed every position is valid, the mask is all-True, and
    all-True is the same thing as no mask - but "the same thing as" is not a
    branch diffusers has, so the three lines have to go.

    They cannot be left in and folded away either. In the T2V graph the text mask
    would be a `torch.ones` constant, which ONNX constant-folding would happily
    fold into a 12.45 GB *constant* baked into the engine. The ops must be absent,
    not constant.

    Everything else is diffusers' processor line for line, including the detail
    that the latent stream comes first in the concatenation and is split back off
    the tail by `encoder_hidden_states.shape[1]`. `verify_graph_equivalence`
    checks the result numerically rather than trusting that claim.
    """
    import torch
    import torch.nn.functional as F  # noqa: N812 - diffusers' own spelling

    dispatch = getattr(module, "dispatch_attention_fn", None)
    if dispatch is None:
        raise AttributeError(
            f"{module.__name__} has no dispatch_attention_fn; this processor is "
            f"pinned to diffusers' structure and must be revisited")
    if not hasattr(F, "scaled_dot_product_attention"):
        raise ImportError("needs torch >= 2.0")

    class _Maskless:
        _attention_backend = None
        _parallel_config = None

        def __call__(self, attn, hidden_states, encoder_hidden_states=None,
                     attention_mask=None, image_rotary_emb=None):
            query = attn.to_q(hidden_states).unflatten(2, (attn.heads, -1))
            key = attn.to_k(hidden_states).unflatten(2, (attn.heads, -1))
            value = attn.to_v(hidden_states).unflatten(2, (attn.heads, -1))
            # Guarded, unlike diffusers' own processor, which calls these
            # unconditionally. It can: it is only ever installed on the modules
            # that have them. This one is installed by *matching the processor it
            # replaces*, which is narrower, but a guard costs nothing and the
            # failure it prevents is "'NoneType' object is not callable" from a
            # module nobody expected to be in the set.
            if attn.norm_q is not None:
                query = attn.norm_q(query)
            if attn.norm_k is not None:
                key = attn.norm_k(key)

            if image_rotary_emb is not None:
                from diffusers.models.embeddings import apply_rotary_emb

                query = apply_rotary_emb(query, image_rotary_emb, sequence_dim=1)
                key = apply_rotary_emb(key, image_rotary_emb, sequence_dim=1)

            if encoder_hidden_states is not None:
                enc_q = attn.add_q_proj(encoder_hidden_states).unflatten(
                    2, (attn.heads, -1))
                enc_k = attn.add_k_proj(encoder_hidden_states).unflatten(
                    2, (attn.heads, -1))
                enc_v = attn.add_v_proj(encoder_hidden_states).unflatten(
                    2, (attn.heads, -1))
                if attn.norm_added_q is not None:
                    enc_q = attn.norm_added_q(enc_q)
                if attn.norm_added_k is not None:
                    enc_k = attn.norm_added_k(enc_k)
                query = torch.cat([query, enc_q], dim=1)
                key = torch.cat([key, enc_k], dim=1)
                value = torch.cat([value, enc_v], dim=1)

            # The entire difference from diffusers: attn_mask=None.
            hidden_states = dispatch(
                query, key, value, attn_mask=None, dropout_p=0.0,
                is_causal=False, backend=self._attention_backend,
                parallel_config=self._parallel_config)
            hidden_states = hidden_states.flatten(2, 3).to(query.dtype)

            if encoder_hidden_states is not None:
                text_len = encoder_hidden_states.shape[1]
                hidden_states, encoder_hidden_states = (
                    hidden_states[:, :-text_len], hidden_states[:, -text_len:])
                if getattr(attn, "to_out", None) is not None:
                    hidden_states = attn.to_out[1](attn.to_out[0](hidden_states))
                if getattr(attn, "to_add_out", None) is not None:
                    encoder_hidden_states = attn.to_add_out(encoder_hidden_states)
            return hidden_states, encoder_hidden_states

    return _Maskless()


def install_maskless_attention(transformer) -> int:
    """Swap the mask-building processor for the maskless one. Returns how many.

    Selected by *the class of the processor already installed*, not by duck-typing
    the attention module. The first attempt matched any module with `to_q` and
    `add_q_proj`, which caught the token refiner's attention inside
    `context_embedder` - a module with a different processor, no `norm_q`, and no
    mask problem - and died with "'NoneType' object is not callable". Replacing
    only what you mean to replace is both narrower and self-documenting.
    """
    import inspect

    module = inspect.getmodule(type(transformer))
    target = getattr(module, "HunyuanVideo15AttnProcessor2_0", None)
    if target is None:
        raise AttributeError(
            f"{module.__name__} has no HunyuanVideo15AttnProcessor2_0; the "
            f"maskless swap is pinned to that class and must be revisited")
    processor = maskless_attn_processor(module)
    n = 0
    for _, child in transformer.named_modules():
        if isinstance(getattr(child, "processor", None), target):
            child.processor = processor
            n += 1
    if n == 0:
        raise RuntimeError(
            f"no joint-attention modules found on {type(transformer).__name__}; "
            f"the maskless processor would be a silent no-op and the engine "
            f"would carry the 12.45 GB mask")
    log.info("installed the maskless attention processor on %d modules", n)
    return n


def snapshot_attention(transformer) -> dict:
    """The processors currently installed, so they can be put back.

    Needed because installing the maskless processor mutates the model, and the
    equivalence check uses the *same* model for both arms. Without a restore,
    the first comparison passes and every later one compares the maskless graph
    against itself - which reports a perfect match and proves nothing. That is
    the kind of green result that is worse than a red one.
    """
    return {name: child.processor
            for name, child in transformer.named_modules()
            if getattr(child, "processor", None) is not None}


def restore_attention(transformer, snapshot: dict) -> int:
    """Put the original processors back. Returns how many."""
    modules = dict(transformer.named_modules())
    for name, processor in snapshot.items():
        modules[name].processor = processor
    return len(snapshot)


def hunyuan_t2v_graph(transformer, spec: VideoSpec):
    """The T2V graph, assembled from the model's own submodules.

    Why this exists, as a chain of forced steps rather than a preference:

      1. The engine needs a **dynamic text axis**, because the alternative is a
         static one, which needs padding, which needs a mask - and the mask is
         the 12.45 GB tensor that made this model achieve 17% of an H200 while
         its arithmetic said 54%.
      2. A dynamic axis needs the **dynamo** exporter, since `dynamic_axes`
         under the legacy exporter cannot express it on a specialised trace.
      3. dynamo needs **no data-dependent operations**, and diffusers' forward
         has one: it reorders the three conditioning streams with boolean
         indexing, `image[image_mask]`, which produces an unbacked symbolic size
         and fails with `GuardOnDataDependentSymNode: Eq(u0, 1)`.

    So the conditioning assembly has to be ours. Nothing else is: the RoPE, the
    time embedding, both context embedders, all 54 blocks, the output projection
    and the unpatchify are the model's own modules, called in the model's own
    order. What is replaced is the ~70 lines that pad, reorder and mask - which
    on the text-to-video path compute, exactly:

        cat([valid_byt5, valid_mllm, masked_image_729, zeroed_padding])

    Every supplied text token is valid by contract, and everything after the two
    text streams is masked out, so the stream the blocks need is `cat([byt5,
    mllm])` with no mask. That is a truncation of the model's own output, not an
    approximation of it, and `verify_graph_equivalence` checks it numerically
    rather than taking this paragraph's word for it.

    Pinned to diffusers' structure, deliberately and visibly: every submodule is
    fetched by name up front, so a rename fails here with a clear message rather
    than rendering a plausible clip.
    """
    import torch

    needed = ("rope", "time_embed", "x_embedder", "context_embedder",
              "context_embedder_2", "cond_type_embed", "transformer_blocks",
              "norm_out", "proj_out")
    missing = [n for n in needed if not hasattr(transformer, n)]
    if missing:
        raise AttributeError(
            f"{type(transformer).__name__} is missing {missing}; this graph is "
            f"pinned to diffusers' HunyuanVideo 1.5 structure and must be "
            f"revisited rather than patched around")

    install_maskless_attention(transformer)

    cfg = transformer.config
    p_t = cfg.patch_size_t
    p_h = p_w = cfg.patch_size

    class _Graph(torch.nn.Module):
        def __init__(self, m):
            super().__init__()
            self.m = m

        def forward(self, hidden_states, timestep, encoder_hidden_states,
                    encoder_hidden_states_2, image_embeds=None):
            m = self.m
            batch, _, frames, height, width = hidden_states.shape
            post_f, post_h, post_w = frames // p_t, height // p_h, width // p_w

            image_rotary_emb = m.rope(hidden_states)
            temb = m.time_embed(timestep, timestep_r=None)
            hidden_states = m.x_embedder(hidden_states)

            # All-ones, because every supplied token is a real one. The refiner
            # inside context_embedder reads this mask, and it is text-sized
            # rather than joint-sized, so it costs nothing worth measuring.
            text_mask = torch.ones(batch, encoder_hidden_states.shape[1],
                                   dtype=torch.bool,
                                   device=encoder_hidden_states.device)
            text = m.context_embedder(encoder_hidden_states, timestep, text_mask)
            text = text + m.cond_type_embed(
                torch.zeros_like(text[:, :, 0], dtype=torch.long))

            text_2 = m.context_embedder_2(encoder_hidden_states_2)
            text_2 = text_2 + m.cond_type_embed(
                torch.ones_like(text_2[:, :, 0], dtype=torch.long))

            # ByT5 first, then Qwen2.5-VL: the model's own concatenation order
            # is [valid_image, valid_byt5, valid_mllm, ...] and the image stream
            # is empty-by-mask on T2V. image_embeds is accepted and ignored for
            # exactly that reason, and the signature keeps it so the engine's
            # bindings match the pipeline's call.
            encoder_hidden_states = torch.cat([text_2, text], dim=1)

            for block in m.transformer_blocks:
                hidden_states, encoder_hidden_states = block(
                    hidden_states, encoder_hidden_states, temb, None,
                    image_rotary_emb)

            hidden_states = m.norm_out(hidden_states, temb)
            hidden_states = m.proj_out(hidden_states)
            hidden_states = hidden_states.reshape(
                batch, post_f, post_h, post_w, -1, p_t, p_h, p_w)
            hidden_states = hidden_states.permute(0, 4, 1, 5, 2, 6, 3, 7)
            return hidden_states.flatten(6, 7).flatten(4, 5).flatten(2, 3)

    return _Graph(transformer)


#: Spec name -> the graph builder that produces an exportable module for it.
#: A table rather than a flag, because the two architectures need different
#: amounts of help: Wan's forward traces as it ships.
GRAPH_BUILDERS = {"hunyuanvideo15-720p-t2v": hunyuan_t2v_graph}


def build_export_module(transformer, spec: VideoSpec):
    """The module to trace: a bespoke graph where one is needed, else a wrapper."""
    builder = GRAPH_BUILDERS.get(spec.name)
    if builder is None:
        return _VideoWrap(transformer, spec)
    log.info("%s: tracing a bespoke T2V graph (%s)", spec.name, builder.__name__)
    return builder(transformer, spec)


def verify_component_equivalence(transformer, spec: VideoSpec,
                                 text_len: int = 32,
                                 latent_tokens: int = 7200) -> dict:
    """The real gate: is each component a truncation, measured where it serves.

    Three measurements settled where this gate belongs, and all three are worth
    keeping written down because each one ruled something out:

      * A full 54-block forward differs by **1.5e-02**, about twice bf16
        epsilon. That looks like a failure and is not: it is amplification.
      * Padding the Qwen2.5-VL stream to 1000 positions or to 500 gives
        **bit-identical** output, so there is no "accumulation noise from a
        harmless change" to use as a control. Masked positions are exactly
        neutral; removing them is not the same operation.
      * Each component on its own is equivalent to within bf16 accumulation:
        one block's latent stream at **3.9e-06**, its text stream at 6.0e-04,
        the token refiner at 4.4e-03 - against an epsilon of 7.8e-03.

    Which is `docs/video-amplification.md`'s thesis arriving in a new place: a
    per-operation difference far below epsilon compounds through depth into
    something visible. Phase 2 measured the same trim at 8.87e-06 per attention
    call and still got a 7.14% different clip. So the structural claim - that
    dropping masked positions is a truncation - is testable per component and
    not testable on the output, and this gate tests it per component.

    Measured on whatever device the model is on, deliberately. The refiner
    comparison is *exactly zero* on CPU and 4.4e-03 on an H200: the noise floor
    is a property of the kernels, so a gate that passes on a laptop says nothing
    about the card that serves.
    """
    import torch

    device = next(transformer.parameters()).device
    dtype = model_dtype(transformer)
    kw = {"dtype": dtype, "device": device}
    eps = float(torch.finfo(dtype).eps)
    shipped_pad = spec.text_len_padded - spec.image_tokens - spec.text_2_len

    torch.manual_seed(0)
    text = torch.randn(1, text_len, spec.text_dim, **kw)
    text_2 = torch.randn(1, text_len, spec.text_2_dim, **kw)
    timestep = torch.tensor([500.0], device=device, dtype=dtype)

    def relative(a, b) -> float:
        scale = a.float().abs().mean().clamp_min(1e-12)
        return float((a.float() - b.float()).abs().mean() / scale)

    def prefix_mask(width: int) -> torch.Tensor:
        mask = torch.zeros(1, width, dtype=torch.bool, device=device)
        mask[:, :text_len] = True
        return mask

    measured: dict = {}
    with torch.no_grad():
        padded = torch.zeros(1, shipped_pad, spec.text_dim, **kw)
        padded[:, :text_len] = text
        refined = transformer.context_embedder(padded, timestep,
                                               prefix_mask(shipped_pad))
        measured["token_refiner"] = relative(
            refined[:, :text_len],
            transformer.context_embedder(
                text, timestep,
                torch.ones(1, text_len, dtype=torch.bool, device=device)))

        padded_2 = torch.zeros(1, spec.text_2_len, spec.text_2_dim, **kw)
        padded_2[:, :text_len] = text_2
        refined_2 = transformer.context_embedder_2(padded_2)
        measured["byt5_embedder"] = relative(
            refined_2[:, :text_len],
            transformer.context_embedder_2(text_2))

        block = transformer.transformer_blocks[0]
        inner = refined.shape[-1]
        temb = transformer.time_embed(timestep, timestep_r=None)
        latent = torch.randn(1, latent_tokens, inner, **kw)
        valid = torch.cat([refined_2[:, :text_len], refined[:, :text_len]], dim=1)
        full = torch.cat([
            valid,
            torch.zeros(1, spec.image_tokens, inner, **kw),
            torch.zeros_like(refined_2[:, text_len:]),
            torch.zeros_like(refined[:, text_len:]),
        ], dim=1)
        mask = torch.zeros(1, full.shape[1], dtype=torch.bool, device=device)
        mask[:, :valid.shape[1]] = True

        original = snapshot_attention(transformer)
        try:
            with_mask = block(latent, full, temb, mask, None)
            install_maskless_attention(transformer)
            maskless = block(latent, valid, temb, None, None)
        finally:
            restore_attention(transformer, original)
        measured["block_latent"] = relative(with_mask[0], maskless[0])
        measured["block_text"] = relative(with_mask[1][:, :valid.shape[1]],
                                          maskless[1])

    worst = max(measured, key=lambda k: measured[k])
    return {
        "spec": spec.name,
        "device": str(device),
        "dtype": str(dtype),
        "dtype_eps": eps,
        "latent_tokens": latent_tokens,
        "text_len": text_len,
        "components": measured,
        "worst_component": worst,
        "worst_relative": measured[worst],
        "all_below_eps": all(v < eps for v in measured.values()),
    }


def verify_graph_equivalence(transformer, spec: VideoSpec, height: int,
                             width: int, frames: int,
                             text_len: int = 32,
                             control_pad: int = 500,
                             tolerance: float = 2.0,
                             text_2_len: int | None = None) -> dict:
    """Run the bespoke graph against diffusers' own forward, with a control.

    The claim under test is that dropping the masked tail is a *truncation*
    rather than an approximation. The first version of this check compared the
    difference against bf16 epsilon and failed at 1.5e-02 - about twice epsilon -
    which is the wrong test, and docs/video-amplification.md says why: over 54
    blocks a per-operation difference far below epsilon compounds, so the output
    of a deep composition has a noise floor of its own and epsilon is not it.
    Phase 2 measured the dispatcher trim at 8.87e-06 *per attention call*; this
    is 5,400 of those plus a changed reduction order.

    So the tolerance comes from a perturbation at the same depth, which is the
    rule that doc ends on. The control runs **diffusers against itself** with the
    text padded to two different widths and the same real tokens marked valid in
    both. That change is mathematically exact - the extra positions are masked -
    so whatever difference it produces is pure accumulation noise through the
    same 54 blocks, and it is the only honest yardstick for the candidate.

    Verdict: the candidate passes when its difference is within `tolerance` x the
    control's. Epsilon is still reported, because it is informative, but it is
    not the gate.

    `text_2_len` exists because the default - as many valid ByT5 positions as
    mllm positions - is true of no real prompt. inspect_text_masks read the
    pipeline's own encoders and the glyph stream came back with **zero** valid
    positions on all three prompts, none of which asked for legible text to be
    rendered. So the case that actually ships is `text_2_len=0`, and it is the
    one case this gate never ran: at the default, both the reference and the
    candidate see a glyph stream full of real tokens, which no prompt produces.
    """
    import torch

    shape = latent_shape(spec, height, width, frames)
    _, channels, lf, lh, lw = shape["latent"]
    device = next(transformer.parameters()).device
    dtype = model_dtype(transformer)
    kw = {"device": device, "dtype": dtype}

    torch.manual_seed(0)
    latent = torch.randn(1, channels, lf, lh, lw, **kw)
    timestep = torch.tensor([500.0], device=device, dtype=dtype)
    valid_2 = text_len if text_2_len is None else text_2_len
    text = torch.randn(1, text_len, spec.text_dim, **kw)
    text_2 = torch.randn(1, valid_2, spec.text_2_dim, **kw)
    image = torch.zeros(1, spec.image_tokens, spec.image_dim, **kw)
    shipped_pad = spec.text_len_padded - spec.image_tokens - spec.text_2_len

    def prefix_mask(width_: int, valid: int) -> torch.Tensor:
        mask = torch.zeros(1, width_, dtype=torch.bool, device=device)
        mask[:, :valid] = True
        return mask

    def diffusers_forward(pad: int) -> torch.Tensor:
        """diffusers' own path with the mllm stream padded to `pad`."""
        padded_text = torch.zeros(1, pad, spec.text_dim, **kw)
        padded_text[:, :text_len] = text
        padded_2 = torch.zeros(1, spec.text_2_len, spec.text_2_dim, **kw)
        padded_2[:, :valid_2] = text_2
        return transformer(
            hidden_states=latent, timestep=timestep,
            encoder_hidden_states=padded_text,
            encoder_attention_mask=prefix_mask(pad, text_len),
            encoder_hidden_states_2=padded_2,
            encoder_attention_mask_2=prefix_mask(spec.text_2_len, valid_2),
            image_embeds=image, return_dict=False)[0]

    # Snapshotted because the bespoke graph installs a maskless attention
    # processor on this very model. Without the restore, a second call would
    # compare the maskless graph against itself and report a perfect match.
    original = snapshot_attention(transformer)
    try:
        with torch.no_grad():
            reference = diffusers_forward(shipped_pad)
            control = diffusers_forward(control_pad)
            candidate = build_export_module(transformer, spec)(
                latent, timestep, text, text_2, image)
    finally:
        restore_attention(transformer, original)

    if reference.shape != candidate.shape:
        raise AssertionError(
            f"{spec.name}: the graph returns {tuple(candidate.shape)} where "
            f"diffusers returns {tuple(reference.shape)}")

    scale = reference.float().abs().mean().clamp_min(1e-12)

    def compare(other) -> dict:
        diff = (other.float() - reference.float()).abs()
        return {"max_abs": float(diff.max()), "mean_abs": float(diff.mean()),
                "relative": float(diff.mean() / scale)}

    graph, floor = compare(candidate), compare(control)
    eps = float(torch.finfo(dtype).eps)
    ratio = graph["relative"] / max(floor["relative"], 1e-12)
    report = {
        "spec": spec.name,
        "shape": list(reference.shape),
        "text_len": text_len,
        "text_2_len": valid_2,
        "shipped_pad": shipped_pad,
        "control_pad": control_pad,
        "graph": graph,
        # diffusers vs diffusers, a change that is exact by construction.
        "control": floor,
        "ratio_to_control": ratio,
        "tolerance": tolerance,
        "dtype_eps": eps,
        "relative": graph["relative"],
        # Neither of these is the gate - verify_component_equivalence is. A
        # full forward through 54 blocks measures amplification, and the control
        # being exactly zero means there is no noise floor to normalise against.
        "within_control": ratio <= tolerance,
        "below_eps": graph["relative"] < eps,
    }
    log.info("%s: graph %.3e, control %.3e, ratio %.2f (tolerance %.1f)",
             spec.name, graph["relative"], floor["relative"], ratio, tolerance)
    return report


# --------------------------------------------------------------------------- #
# Rendering a clip through a plan, which is what the quality gate needs
# --------------------------------------------------------------------------- #
#
# `benchmark_video_plans` feeds an engine random tensors and times it. That
# answers "how fast" and deliberately not "is it the same clip" - the docstring
# says so. Closing the second question needs the engine standing where the
# diffusers transformer stands, inside the real pipeline, so the VAE, the
# scheduler and the text encoders are all the ones the reference used and the
# precision is the only thing that changed.
#
# The whole risk in doing that is silent plausibility. Every input this shim
# mishandles produces a video rather than an exception: a dropped mask makes the
# engine attend to padding, a wrong expert renders the wrong half of the
# trajectory, a transposed stream renders noise that still has three channels.
# So this class refuses far more than it coerces, and every refusal names the
# two things the caller can do about it.


class EnginePlacementError(RuntimeError):
    """A plan cannot stand in for this transformer call, with the reason why."""


class EngineTransformer:
    """A TensorRT plan wearing the interface diffusers' video pipelines call.

    Constructed around an already-deserialized engine rather than a path, so the
    caller owns the plan's lifetime and two experts can share one process
    without this class deciding when 28 GB is freed.

    `config`, `dtype` and `device` exist because the pipelines read them off the
    transformer to build latents and timesteps before they ever call it. They
    are taken from the plan's own `dims.json` rather than from the live model, so
    a shim around an engine built at the wrong shape disagrees with the pipeline
    loudly instead of broadcasting.
    """

    def __init__(self, engine, spec: VideoSpec, dims: dict, *,
                 device: str = "cuda", dtype=None, expert: str = "single",
                 mask_tolerance: float = 0.0):
        import torch

        self.engine = engine
        self.spec = spec
        self.dims = dims
        self.expert = expert
        self.device = torch.device(device)
        self.dtype = dtype or torch.float16
        # A mask-free engine is only equivalent to a masked forward when every
        # position it attends to is real. The gate below checks that; this is
        # how much deviation from all-ones is tolerated, and the default is
        # none. It is a constructor argument rather than a constant because a
        # caller who has *measured* that a particular padding is harmless should
        # be able to say so in one place, not edit this file.
        self.mask_tolerance = mask_tolerance
        self.bound = tuple(engine.inputs)
        self.calls = 0

        latent = dims.get("latent")
        if not latent or len(latent) != 5:
            raise EnginePlacementError(
                f"{spec.name}: dims.json has no 5-D 'latent' entry (got "
                f"{latent!r}). The shim reports shape to the pipeline before the "
                f"first call, so it cannot be inferred from one.")
        self.latent = tuple(latent)

        # Exactly the arguments the forward will accept. Anything outside this
        # set is either neutralised on purpose or unknown, and the two are
        # handled very differently.
        self.expected = set(spec.transformer_inputs)
        self.neutralised = set(spec.neutralised_inputs)
        unbound = self.expected - set(self.bound)
        if unbound:
            raise EnginePlacementError(
                f"{spec.name}: the spec declares inputs {sorted(unbound)} that "
                f"this engine does not bind. The engine binds {list(self.bound)}. "
                f"Either the plan was built from a different spec revision or the "
                f"spec changed after the build; rebuild rather than feed around it.")

        self.config = _engine_config(spec, dims)

    # -- the pipeline's view ------------------------------------------------ #

    @contextlib.contextmanager
    def cache_context(self, *args, **kwargs):
        """A no-op stand-in for diffusers' transformer-level cache context.

        Not optional and not guesswork: both denoising loops wrap the call in
        `with current_model.cache_context(...)` - Wan passes a name plus
        `step_index`, `sigma` and `num_inference_steps`; Hunyuan passes one
        positional identifier. Without this the shim raises AttributeError on
        the first step, inside someone else's loop.

        It does nothing because the thing it would cache is block-level
        activation reuse across steps, and a TensorRT plan has no blocks to
        reuse - the engine is the whole forward. Accepting the call and
        discarding the hint is therefore exact rather than approximate: there is
        no caching to skip.
        """
        yield

    def __getattr__(self, name):
        """Any attribute the pipelines want that this shim does not model.

        AttributeError specifically, not EnginePlacementError: `hasattr` is how
        diffusers tests for optional interfaces, and it only reads a raised
        AttributeError as "no". Raising anything else would make every optional
        feature look present and then explode.

        The message names the shim because the default one ("'EngineTransformer'
        object has no attribute 'enable_cache'") surfaces three frames into a
        diffusers loop and reads like a diffusers bug.
        """
        # `self.spec` would re-enter __getattr__ if it is not set yet - during
        # construction, or on an unpickled instance - and recurse until the
        # stack dies. Read it off __dict__ instead.
        spec = self.__dict__.get("spec")
        who = getattr(spec, "name", "an unconstructed engine")
        raise AttributeError(
            f"EngineTransformer (standing in for {who}) does not model "
            f"'{name}'. It implements the forward call, `config`, `dtype`, "
            f"`device` and `cache_context`, which is what both video denoising "
            f"loops were measured to use. If the pipeline now needs '{name}', "
            f"add it here deliberately rather than letting the shim grow an "
            f"attribute whose semantics nobody checked.")

    def __call__(self, *args, **kwargs):
        if args:
            raise EnginePlacementError(
                f"{self.spec.name}: positional arguments are refused. The two "
                f"architectures order their forward arguments differently, so a "
                f"positional call feeds the wrong tensor to the right name "
                f"without raising. Call with keywords.")
        return self.forward(**kwargs)

    def forward(self, *, return_dict: bool = True, **kwargs):
        feeds, dropped = self._resolve(kwargs)
        out = self.engine.infer(feeds)
        if len(out) != 1:
            raise EnginePlacementError(
                f"{self.spec.name}: engine returned {len(out)} outputs "
                f"({sorted(out)}); the transformer call expects exactly one "
                f"noise prediction.")
        sample = next(iter(out.values()))
        # The pipelines subtract this from the latent in the latent's dtype. An
        # engine whose output binding is fp16 against an fp32 latent would
        # otherwise upcast per step and quietly change the scheduler's
        # arithmetic relative to the reference.
        sample = sample.to(dtype=self.dtype)
        self.calls += 1
        if self.calls == 1 and dropped:
            log.info("%s: %d neutralised argument(s) verified and dropped: %s",
                     self.spec.name, len(dropped), ", ".join(sorted(dropped)))
        if return_dict:
            return _TransformerOutput(sample)
        return (sample,)

    # -- input handling ----------------------------------------------------- #

    def _resolve(self, kwargs: dict) -> tuple[dict, set]:
        """Bound feeds for this call, plus the neutralised names that were checked.

        Splits the pipeline's keyword arguments three ways: bound (goes to the
        engine), neutralised (must be equivalent to absent, and is verified to
        be), and unknown (refused). `None` is treated as absent throughout,
        because the pipelines pass `encoder_attention_mask=None` on paths where
        they have no mask and that is not an error.
        """
        supplied = {k: v for k, v in kwargs.items() if v is not None}
        unknown = set(supplied) - self.expected - self.neutralised - _IGNORED_KWARGS
        if unknown:
            raise EnginePlacementError(
                f"{self.spec.name}: unexpected argument(s) {sorted(unknown)}. "
                f"This engine binds {list(self.bound)} and neutralises "
                f"{sorted(self.neutralised) or 'nothing'}. An argument the engine "
                f"cannot see changes the reference forward's result and not this "
                f"one, so it is refused rather than ignored.")

        missing = self.expected - set(supplied)
        if missing:
            raise EnginePlacementError(
                f"{self.spec.name}: required input(s) {sorted(missing)} were not "
                f"supplied (or were None). The engine has no default for them.")

        checked = set()
        for name in sorted(self.neutralised & set(supplied)):
            self._verify_neutral(name, supplied[name])
            checked.add(name)

        feeds = {}
        for name in self.bound:
            value = supplied[name]
            feeds[name] = self._verify_bound(name, value)
        return feeds, checked

    def _verify_neutral(self, name: str, value) -> None:
        """Refuse a 'neutralised' argument that is not actually neutral.

        This is the single most dangerous thing the shim does. The graph was
        traced with these arguments removed, on the argument proved in Phase 3:
        at the trimmed length every text position is valid, so the mask is
        all-ones and attention over it is attention over nothing. Hand the same
        engine a *padded* stream and its mask is no longer all-ones: the engine
        cannot see the mask, attends to the padding, and renders a clip that
        looks fine and is not the reference. Nothing downstream would catch it,
        which is why it is caught here.
        """
        import torch

        if not isinstance(value, torch.Tensor):
            raise EnginePlacementError(
                f"{self.spec.name}: neutralised argument '{name}' is a "
                f"{type(value).__name__}, which this shim cannot verify is "
                f"equivalent to absent. Pass a tensor or omit it.")
        as_float = value.to(dtype=torch.float32)
        off = float((1.0 - as_float).abs().max().item()) if value.numel() else 0.0
        if off > self.mask_tolerance:
            invalid = int((as_float < 1.0).sum().item())
            raise EnginePlacementError(
                f"{self.spec.name}: '{name}' is not all-ones - {invalid} of "
                f"{value.numel()} positions are masked out, deviating by {off:.3g}. "
                f"This engine was exported with '{name}' neutralised, which is "
                f"only equivalent to the reference forward when every position is "
                f"valid. It cannot see this mask and will attend to the masked "
                f"positions, producing a plausible clip that is not the "
                f"reference.\n"
                f"Two ways forward, both legitimate: trim the conditioning "
                f"streams to their valid prefix so the mask really is all-ones "
                f"(see trim_joint_text, and this is what the engine was built "
                f"for), or rebuild the engine with the mask bound as an input and "
                f"give up the attention-mask-free fast path.")

    def _verify_bound(self, name: str, value):
        """A bound feed, shape-checked where the shape is knowable here.

        `TRTEngine.infer` already casts dtype/device and checks the shape against
        the profile, so this does not repeat that. It checks the two things the
        engine cannot: that the latent matches the shape this plan was *built*
        for, and that the text streams are the length a mask-free graph requires.
        """
        import torch

        if not isinstance(value, torch.Tensor):
            raise EnginePlacementError(
                f"{self.spec.name}: input '{name}' is a {type(value).__name__}, "
                f"not a tensor.")

        if name == "hidden_states":
            got = tuple(value.shape)
            if got[1:] != self.latent[1:]:
                raise EnginePlacementError(
                    f"{self.spec.name}: latent is {got}, but this plan was built "
                    f"for {self.latent}. The frames axis is static by design "
                    f"(section 8.1), so a different envelope needs a different "
                    f"plan, not a different feed.")
            if got[0] != self.latent[0]:
                raise EnginePlacementError(
                    f"{self.spec.name}: batch is {got[0]} against the plan's "
                    f"{self.latent[0]}. Classifier-free guidance doubles the "
                    f"batch; run the two passes separately or build a plan with "
                    f"a batch profile that admits {got[0]}.")

        if name in _TEXT_STREAMS and self.neutralised:
            # A mask-free graph has no way to ignore a position, so its text
            # length is not a preference, it is a precondition.
            axis = _TEXT_STREAMS[name]
            want = getattr(self.spec, axis, 0)
            got = value.shape[1]
            if want and got != want:
                raise EnginePlacementError(
                    f"{self.spec.name}: '{name}' has {got} positions, but this "
                    f"engine was exported mask-free at {want}. Padding to the "
                    f"built length would make the engine attend to the padding; "
                    f"trimming below it would change the sequence the plan's "
                    f"kernels were selected for. Render prompts whose valid "
                    f"length is {want}, or rebuild with a dynamic text axis - "
                    f"which, on an FP8 plan, does not build (see "
                    f"'Q/DQ and a dynamic text axis cannot be built together').")
        return value


class _TransformerOutput:
    """`Transformer2DModelOutput` without importing diffusers to get it.

    The pipelines read `.sample` and nothing else off this, and constructing the
    real dataclass would make this module import diffusers at serving time for
    one attribute.
    """

    __slots__ = ("sample",)

    def __init__(self, sample):
        self.sample = sample

    def __getitem__(self, index):
        if index != 0:
            raise IndexError(index)
        return self.sample


# Arguments the pipelines pass that are control flow rather than data, so they
# neither reach the engine nor indicate a mismatch.
_IGNORED_KWARGS = frozenset({
    "return_dict", "attention_kwargs", "joint_attention_kwargs",
    "cross_attention_kwargs",
})

# Which spec field holds the exported length of each conditioning stream.
_TEXT_STREAMS = {
    "encoder_hidden_states": "text_len",
    "encoder_hidden_states_2": "text_2_len",
}


def _engine_config(spec: VideoSpec, dims: dict):
    """The attribute bag the pipelines read off a transformer before calling it.

    A plain namespace rather than a dict because diffusers reads
    `transformer.config.in_channels`, not `config["in_channels"]`, and a dict
    would fail with an AttributeError three frames into someone else's code.
    """
    from types import SimpleNamespace

    patch = tuple(dims.get("patch_size") or spec.patch_size)
    return SimpleNamespace(
        in_channels=spec.latent_channels,
        out_channels=spec.latent_channels,
        patch_size=patch,
        text_dim=spec.text_dim,
        # Named for what it is: this engine's own envelope, not the model's
        # capability. A caller asking the shim what it can render gets the plan's
        # answer.
        latent_shape=tuple(dims["latent"]),
        tokens=dims.get("tokens"),
        precision=dims.get("precision"),
        experts=tuple(dims.get("experts") or spec.experts),
    )


# lightx2v's Wan2.2-Lightning, Apache-2.0, confirmed on the Hub by
# find_lightning_loras. One 4-step LoRA per expert, which is why the fuse is two
# targeted loads and not one: putting the high-noise LoRA on both experts would
# render most of the trajectory with the wrong distillation and still produce a
# plausible clip.
LIGHTNING_REPO = "lightx2v/Wan2.2-Lightning"
LIGHTNING_DIRS = {
    "t2v": "Wan2.2-T2V-A14B-4steps-lora-rank64-Seko-V1.1",
    "i2v": "Wan2.2-I2V-A14B-4steps-lora-rank64-Seko-V1",
}


#: Name fragments PEFT inserts around a wrapped layer. A fused LoRA leaves the
#: module as a `lora.Linear`, so `blocks.0.attn1.to_q.weight` becomes
#: `blocks.0.attn1.to_q.base_layer.weight`. Comparing raw names before and after
#: therefore finds no overlap and reads a perfectly good fuse as a no-op - which
#: is exactly what the first version of this guard did.
_PEFT_NAME_NOISE = (".base_layer", ".default")
_PEFT_OWN_PARAMS = ("lora_A", "lora_B", "lora_down", "lora_up",
                    "lora_magnitude", "lora_embedding")


def normalise_param_name(name: str) -> str:
    """A parameter name with PEFT's wrapper decoration removed."""
    for noise in _PEFT_NAME_NOISE:
        name = name.replace(noise, "")
    return name


def weight_fingerprint(module, limit: int = 8, block: str = "blocks.0.") -> dict:
    """A few weight checksums, for proving a fuse landed.

    Deliberately a sum rather than a hash: a LoRA fuse is an additive update, so
    a changed sum is positive evidence the weights moved, and an unchanged sum on
    every sampled tensor is the signature of a no-op.

    Names are normalised because PEFT renames what it wraps, and the adapter's
    own tensors are skipped - they exist only after the load, so counting them
    would make any load look effective whether or not it merged.
    """
    out = {}
    for name, p in module.named_parameters():
        if p.ndim < 2 or block not in name:
            continue
        if any(own in name for own in _PEFT_OWN_PARAMS):
            continue
        key = normalise_param_name(name)
        if key in out:
            continue
        out[key] = float(p.detach().float().abs().sum())
        if len(out) >= limit:
            break
    return out


def fuse_lightning(pipe, task: str = "t2v", scale: float = 1.0,
                   repo: str = LIGHTNING_REPO, subdir: str = "") -> dict:
    """Fuse the per-expert Lightning LoRA into both Wan experts, and prove it.

    `load_lora_into_transformer` takes the target transformer explicitly - read
    off diffusers rather than assumed - so the high-noise LoRA goes to
    `transformer` and the low-noise one to `transformer_2`.

    Raises if a fuse did not change the sampled weights. A silently-failed LoRA
    load is the dangerous case: the model still renders, correctly even, at 40
    steps, and only falls apart at 4 - where the step count would take the
    blame.
    """
    # `subdir` names the variant explicitly. The repo ships several 4-step T2V
    # LoRAs (Seko-V1, V1.1, V2.0, 250928) and they do not behave alike - a
    # negative result on one is not a negative result on the family, which this
    # phase briefly asserted anyway.
    subdir = subdir or LIGHTNING_DIRS[task]
    report: dict = {"repo": repo, "subdir": subdir, "scale": scale,
                    "experts": {}}

    targets = [("high_noise", pipe.transformer), ("low_noise", pipe.transformer_2)]
    before = {role: weight_fingerprint(tf) for role, tf in targets}

    for role, tf in targets:
        weight_name = f"{subdir}/{role}_model.safetensors"
        state = type(pipe).lora_state_dict(repo, weight_name=weight_name)
        if isinstance(state, tuple):          # (state_dict, metadata)
            state = state[0]
        # Lightning ships the original Wan naming
        # (`diffusion_model.blocks.N.cross_attn.k.lora_down.weight`) while this
        # checkpoint's modules are `blocks.N.attn2.to_k`. `lora_state_dict`
        # applies `_convert_non_diffusers_wan_lora_to_diffusers` when it sees the
        # `diffusion_model.` prefix; if that ever stops happening, every key
        # misses silently, so it is checked rather than trusted.
        raw = [k for k in state if k.startswith("diffusion_model.")]
        if raw:
            raise RuntimeError(
                f"{role}: {len(raw)} of {len(state)} LoRA keys still carry the "
                f"`diffusion_model.` prefix, so diffusers did not convert them "
                f"to its own module naming. Loading them would match nothing "
                f"and report success. First: {raw[0]}")
        type(pipe).load_lora_into_transformer(
            state, tf, adapter_name=f"lightning_{role}")
        report["experts"][role] = {"weight_name": weight_name,
                                   "keys": len(state)}
        log.info("%s: loaded %d LoRA keys from %s", role, len(state),
                 weight_name)

    pipe.fuse_lora(components=["transformer", "transformer_2"],
                   lora_scale=scale)

    for role, tf in targets:
        after = weight_fingerprint(tf)
        moved = [k for k in before[role]
                 if k in after and abs(after[k] - before[role][k]) > 1e-3]
        entry = report["experts"][role]
        entry["sampled"] = len(before[role])
        entry["moved"] = len(moved)
        if not moved:
            raise RuntimeError(
                f"{role}: fusing {entry['weight_name']} changed none of "
                f"{len(before[role])} sampled weights. The LoRA did not land - "
                f"most likely a key-format mismatch, which diffusers reports as "
                f"a warning rather than an error. An unfused model still renders "
                f"at 40 steps and only fails at 4, so this is checked here "
                f"rather than discovered as bad quality.")
        log.info("%s: %d of %d sampled weights moved", role, len(moved),
                 len(before[role]))
    return report


def fuse_lightning_expert(transformer, role: str, subdir: str,
                          scale: float = 1.0, repo: str = LIGHTNING_REPO,
                          limit: int = 8) -> dict:
    """Fuse one expert's Lightning LoRA into a bare transformer.

    The export and calibration stages load a single expert
    (`from_pretrained(subfolder="transformer"|"transformer_2")`) rather than a
    pipeline, so the pipeline-level `fuse_lightning` does not apply. The model
    class carries `load_lora_adapter` and `fuse_lora` from `PeftAdapterMixin` -
    checked against diffusers, not assumed - so one expert can be fused without
    materialising the other, which matters when the other is 28 GB.

    Same two guards as the pipeline path, for the same reason: a key-format
    mismatch is a warning in diffusers, and an unfused model exports and
    quantises perfectly well while producing a clip that is wrong only in ways
    a step count would be blamed for.
    """
    from diffusers import WanPipeline

    if role not in ("high_noise", "low_noise"):
        raise ValueError(f"role must be high_noise or low_noise, got {role!r}")

    weight_name = f"{subdir}/{role}_model.safetensors"
    state = WanPipeline.lora_state_dict(repo, weight_name=weight_name)
    if isinstance(state, tuple):
        state = state[0]
    raw = [k for k in state if k.startswith("diffusion_model.")]
    if raw:
        raise RuntimeError(
            f"{role}: {len(raw)} of {len(state)} LoRA keys still carry the "
            f"`diffusion_model.` prefix, so diffusers did not convert them to "
            f"its own module naming. Loading them would match nothing and "
            f"report success. First: {raw[0]}")

    params_before = sum(p.numel() for p in transformer.parameters())
    before = weight_fingerprint(transformer, limit=limit)
    transformer.load_lora_adapter(state, adapter_name=f"lightning_{role}")
    transformer.fuse_lora(lora_scale=scale)

    # Merge, then unload. `fuse_lora` folds the update into the base weights but
    # leaves the adapter modules attached, which shows up two ways: the
    # calibration enumerates 800 `lora_A`/`lora_B` modules that have no input
    # range because nothing routes through them, and the parameter count comes
    # back 14.60B against the base expert's 14.29B. `unload_lora` strips the
    # wrappers and keeps the merged weights - the standard merge-and-unload
    # idiom - so what gets exported and calibrated is a plain transformer whose
    # weights happen to be distilled.
    unloaded = False
    if hasattr(transformer, "unload_lora"):
        transformer.unload_lora()
        unloaded = True
    after = weight_fingerprint(transformer, limit=limit)
    params_after = sum(p.numel() for p in transformer.parameters())

    if unloaded and params_after != params_before:
        raise RuntimeError(
            f"{role}: after fuse and unload the parameter count is "
            f"{params_after / 1e9:.2f}B against {params_before / 1e9:.2f}B "
            f"before. Unloading should strip the adapter and leave the base "
            f"weights merged, so a changed count means either the adapter is "
            f"still attached or the merge was reverted with it.")
    if unloaded and any("lora" in n for n, _ in transformer.named_modules()):
        raise RuntimeError(
            f"{role}: adapter modules remain after unload_lora. They would be "
            f"carried into the export as dead weight and priced into the "
            f"keep-list.")

    moved = [k for k in before
             if k in after and abs(after[k] - before[k]) > 1e-3]
    report = {"repo": repo, "subdir": subdir, "role": role, "scale": scale,
              "weight_name": weight_name, "keys": len(state),
              "sampled": len(before), "moved": len(moved),
              "unloaded": unloaded, "params": params_after}
    if not moved:
        raise RuntimeError(
            f"{role}: fusing {weight_name} changed none of {len(before)} "
            f"sampled weights. The LoRA did not land, and an unfused model "
            f"exports and quantises without complaint - so this is checked "
            f"here rather than discovered as a bad clip after several hours of "
            f"pipeline.")
    log.info("%s: fused %s, %d LoRA keys, %d of %d sampled weights moved",
             role, subdir, len(state), len(moved), len(before))
    return report
