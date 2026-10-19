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
    latent_channels: int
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
    keep_exact: tuple[str, ...] = ()
    keep_contains: tuple[str, ...] = ()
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
        "latent": [1, spec.latent_channels, latent_f, latent_h, latent_w],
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
    latent_channels=32,
    vae_spatial_downsample=8,
    vae_temporal_downsample=4,
    patch_size=(1, 2, 2),
    text_dim=3584,                 # Qwen2.5-VL hidden size
    text_len=256,                  # profile opt point, a prompt-length decision
    text_len_max=512,
    text_len_padded=1985,          # measured in Phase 2; 19 real, 1,966 padding
    transformer_inputs=("hidden_states", "encoder_hidden_states", "timestep",
                        "guidance"),
    notes={
        "trim": "exported with a dynamic text axis and no attention mask, which "
                "is what makes Phase 3's 2.00x structural rather than a patch on "
                "diffusers' attention dispatcher",
        "verify": "transformer_inputs must be checked against the live forward "
                  "signature before the export - a diffusers internal has been "
                  "guessed wrong twice on this project",
    },
)

# Wan carries modulation as a bare per-block nn.Parameter plus one shared
# projection, which ModelOpt cannot quantise and therefore cannot get wrong: the
# keep-list costs 1.6% of the weight rather than Hunyuan's 33%. Its text is in
# cross-attention at under 0.5% of the forward, so there is no trim to make.
WAN22_A14B = VideoSpec(
    name="wan22-a14b-t2v",
    latent_channels=16,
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
)
