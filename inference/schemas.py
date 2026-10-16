"""API request/response models.

Field names are emitted in **camelCase** to match the frontend contract in
`web/lib/types.ts` exactly. A camelCase alias generator handles most fields; the
``*GB`` fields get explicit aliases because the frontend uppercases "GB".

The one exception is the OpenAI-compatible image-generation pair at the bottom
(:class:`ImageGenerationRequest` / :class:`ImageGenerationResponse`), which is
snake_case because it implements somebody else's wire contract -- the one NVIDIA
AIPerf speaks (``--endpoint-type image_generation``).
"""

from __future__ import annotations

from typing import Literal, Optional

from pydantic import BaseModel, ConfigDict, Field
from pydantic.alias_generators import to_camel

import config

# BF16 is the FLUX baseline precision. This is a pydantic Literal, so a catalog
# declaring a precision missing from this list 500s GET /variants rather than
# degrading, which is why it is widened before any FLUX catalog is added.
Precision = Literal["FP16", "BF16", "INT8", "FP8"]
Style = Literal["Base", "LoRA"]


class _Camel(BaseModel):
    model_config = ConfigDict(alias_generator=to_camel, populate_by_name=True)


class Variant(_Camel):
    """One entry of GET /variants -- display + benchmarked registry metrics."""

    id: str
    label: str
    precision: Precision
    style: Style
    base: str
    lora_name: Optional[str] = None
    size_gb: float = Field(alias="sizeGB")
    vram_gb: float = Field(alias="vramGB")
    steps_per_sec: float
    quality: int
    default_steps: int
    blurb: str
    licence: str
    #: The (width, height) pairs this variant's engines serve, from the bundle's
    #: metadata. Clients offer only these shapes.
    sizes: list[list[int]] = Field(default_factory=lambda: [[1024, 1024]])


class GenerationParams(_Camel):
    """POST /generate body. Also echoed back inside the result."""

    prompt: str = Field(min_length=1)
    negative_prompt: str = ""
    variant_id: str
    steps: int = Field(default=30, ge=1, le=60)
    guidance: float = Field(default=6.5, ge=0, le=20)
    seed: int = 0
    # The widest shape any engine serves is 1536 (21:9). Which sizes a variant
    # actually serves is the engine bundle's to say (metadata.json "sizes").
    width: int = Field(default=1024, ge=256, le=1536)
    height: int = Field(default=1024, ge=256, le=1536)
    #: Stream small previews of the image as it forms (``preview`` SSE events).
    #: Off by default, so clients that do not show them do not pay for them.
    preview: bool = False


def clamp_to_limits(params: GenerationParams) -> GenerationParams:
    """Enforce the server-side guard-rails on top of the per-field schema limits.

    Lives here, beside the model it clamps, because every serving front end has
    to apply it: the FastAPI app (both /generate and the OpenAI shim) and the
    RunPod handler, which cannot import main.py -- doing so would build the
    FastAPI app and a Registry at import time, and that worker deliberately
    defers all failable work to the first job.

    Steps are clamped. Sizes are not: a side over the limit raises ValueError.
    Clamping each side on its own used to turn a 1536x640 request into a
    1024x640 image -- a different shape from the one asked for, recorded and
    paid for as the one asked for (found 2026-10-16). Which sizes a variant
    serves is checked by its backend.

    Reads `config` at call time, not import time, so the limits stay
    monkeypatchable in tests.
    """
    for side, value in (("width", params.width), ("height", params.height)):
        if value > config.MAX_DIM:
            raise ValueError(f"{side} {value} is over this service's limit of {config.MAX_DIM}")
    return params.model_copy(update={"steps": min(params.steps, config.MAX_STEPS)})


class LatencyBreakdown(_Camel):
    cold_load: int
    denoise: int
    vae_decode: int
    total: int
    # Text encoding, when a plane measures it separately. Optional because the SDXL
    # plane folds its two small CLIP engines into the request and has never
    # reported them; FLUX runs a 4.7B T5 in torch, which is far too large to leave
    # out of a latency number.
    text_encode: Optional[int] = None


class Metrics(_Camel):
    cold: bool
    latency_ms: LatencyBreakdown
    throughput_steps_per_sec: float
    vram_peak_gb: float = Field(alias="vramPeakGB")


class UpscaleParams(_Camel):
    """POST /upscale body: enlarge an image 2x with the same engines (inference/upscale.py)."""

    #: The image to enlarge, as a data URL (PNG, WebP or JPEG). Up to 1536 on its long side.
    image: str = Field(min_length=32)
    prompt: str = Field(min_length=1)
    negative_prompt: str = ""
    variant_id: str
    seed: int = Field(default=1, ge=1)
    #: How far each tile of the super-resolved image goes back into the noise to
    #: refine it; 0, the default, is the super-resolution stage alone. The gate
    #: (2026-10-17, docs/media/review/round-1/README.md) found every refine
    #: strength softer and less faithful than super-resolution alone, so the
    #: refine is not what Upscale sells (inference/upscale.py).
    strength: float = Field(default=0, ge=0, le=0.6)
    steps: int = Field(default=30, ge=10, le=60)
    guidance: float = Field(default=6.5, ge=0, le=20)


class UpscaleResult(_Camel):
    image_url: str
    variant_id: str
    width: int
    height: int
    #: What it ran: the super-resolution pass, then tiles and the UNet calls
    #: across them (the cost of the upscale).
    tiles: int
    unet_calls: int
    super_resolution_ms: int = 0
    denoise_ms: int
    total_ms: int


class GenerationResult(_Camel):
    image_url: str
    variant_id: str
    params: GenerationParams
    metrics: Metrics


# --------------------------------------------------------------------------- #
# OpenAI-compatible image generation (POST /v1/images/generations)
#
# The shape NVIDIA AIPerf sends and parses for `--endpoint-type image_generation`
# (and what any OpenAI Images client sends). snake_case on purpose: it is their
# contract, not ours. fastdiff-only knobs ride along as extra top-level fields --
# AIPerf passes those through verbatim with `--extra-inputs name:value`.
# --------------------------------------------------------------------------- #


class ImageGenerationRequest(BaseModel):
    """``POST /v1/images/generations`` body.

    Unknown keys are ignored so the rest of the OpenAI Images surface we do not
    implement (``quality``, ``style``, ``background``, ``user``, ...) does not
    turn a benchmark run into a wall of 422s.
    """

    model_config = ConfigDict(extra="ignore")

    # --- OpenAI fields -----------------------------------------------------
    prompt: str = Field(min_length=1)
    model: Optional[str] = None          # the fastdiff variant id, e.g. "fp16-base"
    n: int = Field(default=1, ge=1)
    size: str = "1024x1024"              # "WIDTHxHEIGHT"
    response_format: Literal["b64_json", "url"] = "b64_json"
    stream: bool = False

    # --- fastdiff extensions (--extra-inputs) ------------------------------
    variant_id: Optional[str] = None     # explicit override, wins over `model`
    negative_prompt: str = ""
    steps: Optional[int] = None          # default: the variant's defaultSteps
    guidance: Optional[float] = None
    seed: int = 0


class ImageData(BaseModel):
    """One generated image. Exactly one of the two fields is set."""

    b64_json: Optional[str] = None
    url: Optional[str] = None


class FastdiffExtension(_Camel):
    """Non-OpenAI block carrying the server-measured numbers the shim would
    otherwise throw away. AIPerf ignores it; `--export-level raw` keeps it."""

    variant_id: str
    plane: str
    metrics: Metrics


class ImageGenerationResponse(BaseModel):
    model_config = ConfigDict(populate_by_name=True)

    created: int
    data: list[ImageData]
    fastdiff: FastdiffExtension
