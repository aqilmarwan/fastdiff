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
        "joint_sequence": tokens + spec.text_len,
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
    text_len_max=512,
    text_len_padded=1985,          # measured in Phase 2; 19 real, 1,966 padding
    text_2_dim=1472,               # ByT5 glyph encoder, the legible-text stream
    text_2_len=256,
    transformer_inputs=("hidden_states", "timestep", "encoder_hidden_states",
                        "encoder_hidden_states_2"),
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
    keep_lists={
        "conservative": {
            "exact": ("x_embedder", "context_embedder", "proj_out"),
            "contains": ("norm1.linear", "norm1_context.linear",
                         "norm_out.linear", "time_text_embed", "time_proj"),
        },
        "aggressive": {
            "exact": ("x_embedder", "context_embedder", "proj_out"),
            "contains": ("norm_out.linear", "time_text_embed", "time_proj"),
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

    module_names = [n for n, _ in model.named_modules()]
    unmatched: dict = {}
    for label, keep in (spec.keep_lists or {}).items():
        miss_exact = [k for k in keep.get("exact", ()) if k not in module_names]
        miss_contains = [k for k in keep.get("contains", ())
                         if not any(k in n for n in module_names)]
        if miss_exact or miss_contains:
            unmatched[label] = {"exact": miss_exact, "contains": miss_contains}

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
