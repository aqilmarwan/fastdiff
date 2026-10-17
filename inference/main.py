"""FastAPI entrypoint for the fastdiff inference service.

Exposes exactly the two endpoints the frontend contract in `web/lib/types.ts`
depends on, plus a health probe for Kubernetes and an OpenAI-compatible shim so
standard benchmark harnesses can drive the service:

* ``GET  /variants``  -- the precision x style catalog with registry metrics.
* ``POST /generate``  -- a generation, streamed back as Server-Sent Events.
* ``GET  /healthz``   -- liveness/readiness for the k8s deployment.
* ``POST /v1/images/generations`` -- OpenAI Images shape, non-streaming; the
  contract NVIDIA AIPerf speaks (``--endpoint-type image_generation``).

All the heavy lifting lives in :class:`pipelines.Registry`, which picks the real
CUDA backend or the CPU demo backend automatically. `Registry.run` is a blocking,
synchronous call whose ``emit`` callback fires from the worker thread; this module
bridges that to an async SSE stream via a thread + :class:`asyncio.Queue`.

Run with::

    uvicorn main:app --host 0.0.0.0 --port 8000
"""

from __future__ import annotations

import asyncio
import json
import logging
import time
from typing import AsyncGenerator

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import PlainTextResponse, StreamingResponse
from pydantic import ValidationError

import config
import gpu_metrics
from pipelines import Registry
from schemas import (
    FastdiffExtension,
    GenerationParams,
    ImageData,
    ImageGenerationRequest,
    ImageGenerationResponse,
    UpscaleParams,
    Variant,
    clamp_to_limits,
)

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s %(levelname)s %(name)s %(message)s",
)
log = logging.getLogger("studio.main")

app = FastAPI(
    title="fastdiff -- Inference",
    version="1.0.0",
    summary="Quantised SDXL variants, served with honest, server-side metrics.",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=config.CORS_ORIGINS,
    allow_methods=["GET", "POST", "OPTIONS"],
    allow_headers=["*"],
)

# One registry per process: owns the variant catalog and the (single) backend.
registry = Registry()
log.info("Serving %d variants on the %r plane", len(registry.variants()), registry.plane)

# One generation at a time, process-wide. The TRT execution context is
# single-threaded and the backend keeps engines in a shared LRU, so overlapping
# generations would interleave on one GPU and smear the latency distribution the
# whole project exists to measure.
#
# This is also what lets the container accept more than one concurrent input (see
# `max_inputs` in serverless/modal_app.py): a GPU telemetry scrape can be served
# while a generation is in flight, without the scrape being able to start a
# second generation.
_generating = asyncio.Lock()


async def _until_done(work: asyncio.Future) -> None:
    """Wait for a generation's worker thread to finish, whatever cancels this request.

    The thread cannot be interrupted, and it holds the GPU until it returns, so
    `_generating` must be held until then too. A client that goes away cancels
    the request: Starlette through an anyio cancel scope, which re-delivers the
    cancellation at every await inside it, and Modal through the task itself.
    Either one, unshielded, ends this wait early and releases the lock with the
    thread still running, and the next request then drives the same TensorRT
    contexts from a second thread (tests/test_cancellation.py). The cancellation
    still happens; it happens once the GPU is free.
    """
    import anyio

    cancelled = False
    with anyio.CancelScope(shield=True):
        while not work.done():
            try:
                await asyncio.shield(work)
            except asyncio.CancelledError:
                cancelled = True
    if cancelled:
        raise asyncio.CancelledError


# --------------------------------------------------------------------------- #
# Meta / health
# --------------------------------------------------------------------------- #


@app.get("/")
def root() -> dict:
    return {"service": "fastdiff-inference", "plane": registry.plane}


@app.get("/healthz")
def healthz() -> dict:
    """Liveness + readiness. Cheap and dependency-free so probes stay honest."""
    return {"status": "ok", "plane": registry.plane, "variants": len(registry.variants())}


@app.get("/gpu/metrics", response_class=PlainTextResponse)
async def gpu_telemetry() -> PlainTextResponse:
    """GPU telemetry in DCGM exposition format, for AIPerf to scrape.

    Deliberately **not** mounted at `/metrics`: AIPerf separately auto-probes that
    path for inference-server metrics, a different feature with a different
    schema, and it would try to parse this as one.

    503 when there is no GPU (the demo plane, or a box without NVML) rather than a
    page of zeros -- a scraper should see "nothing here", not fabricated telemetry.
    """
    try:
        samples = await asyncio.to_thread(gpu_metrics.collect)
    except RuntimeError as exc:
        return PlainTextResponse(f"# no GPU telemetry: {exc}\n", status_code=503,
                                 media_type=gpu_metrics.CONTENT_TYPE)
    if not samples:
        return PlainTextResponse("# no GPU telemetry: NVML reported no devices\n",
                                 status_code=503, media_type=gpu_metrics.CONTENT_TYPE)
    return PlainTextResponse(gpu_metrics.render(samples), media_type=gpu_metrics.CONTENT_TYPE)


# --------------------------------------------------------------------------- #
# Catalog
# --------------------------------------------------------------------------- #


@app.get("/variants", response_model=list[Variant], response_model_by_alias=True)
def variants() -> list[Variant]:
    """The servable precision x style matrix. Emitted in camelCase for the UI."""
    return registry.variants()


# --------------------------------------------------------------------------- #
# Generation (SSE)
# --------------------------------------------------------------------------- #


def _sse(event: dict) -> str:
    """Encode one event dict as an SSE frame (``data:`` line + blank separator)."""
    return f"data: {json.dumps(event)}\n\n"


async def _stream(params, job=None) -> AsyncGenerator[str, None]:
    """Run the (blocking) job -- a generation, or an upscale -- in a worker
    thread, yielding SSE frames.

    Events emitted by the backend -- ``status`` / ``progress`` -- flow straight
    through; the terminal ``done`` (with the full result) or ``error`` frame is
    appended once the worker finishes.
    """
    job = job or registry.run
    if not registry.has(params.variant_id):
        yield _sse({"type": "error", "message": f"unknown variant: {params.variant_id!r}"})
        return

    loop = asyncio.get_running_loop()
    queue: asyncio.Queue = asyncio.Queue()
    sentinel = object()

    def emit(event: dict) -> None:
        # Called from the worker thread -- hop back onto the event loop safely.
        loop.call_soon_threadsafe(queue.put_nowait, event)

    def worker() -> None:
        try:
            result = job(params, emit)
            emit({"type": "done", "result": result.model_dump(by_alias=True)})
        except Exception as exc:  # surface as an SSE error, never a 500 mid-stream
            log.exception("generation failed for variant %s", params.variant_id)
            emit({"type": "error", "message": str(exc)})
        finally:
            loop.call_soon_threadsafe(queue.put_nowait, sentinel)

    # Held for the whole generation, released even if the client disconnects
    # mid-stream (closing the generator unwinds this `async with`).
    async with _generating:
        task = loop.run_in_executor(None, worker)
        try:
            while True:
                event = await queue.get()
                if event is sentinel:
                    break
                yield _sse(event)
        finally:
            await _until_done(task)


@app.post("/generate")
async def generate(params: GenerationParams) -> StreamingResponse:
    try:
        params = clamp_to_limits(params)
    except ValueError as exc:
        raise HTTPException(422, str(exc)) from None
    return StreamingResponse(
        _stream(params),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "Connection": "keep-alive",
            "X-Accel-Buffering": "no",  # disable proxy buffering so frames flush live
        },
    )


@app.post("/upscale")
async def upscale(params: UpscaleParams) -> StreamingResponse:
    """Enlarge an image 2x with the same engines (decision 23): SSE, a progress
    event per tile, then the result."""
    return StreamingResponse(
        _stream(params, registry.upscale),
        media_type="text/event-stream",
        headers={"Cache-Control": "no-cache", "Connection": "keep-alive", "X-Accel-Buffering": "no"},
    )


# --------------------------------------------------------------------------- #
# OpenAI-compatible image generation
#
# `/generate` is an SSE stream shaped for the studio UI, which no standard
# benchmark harness can read. This shim speaks the OpenAI Images contract --
# request in, one JSON response out -- so NVIDIA AIPerf can drive the exact same
# backend with `--endpoint-type image_generation`, and the numbers it reports are
# of the same generations the UI would have run.
#
# Deliberately non-streaming: AIPerf's streaming path expects partial-image
# frames we do not produce, and end-to-end request latency is the metric that
# matters here anyway.
# --------------------------------------------------------------------------- #


def _parse_size(size: str) -> tuple[int, int]:
    """``"1024x1024"`` -> ``(1024, 1024)``. 400 on anything else."""
    parts = size.lower().split("x")
    if len(parts) != 2 or not all(p.strip().isdigit() for p in parts):
        raise HTTPException(400, f"invalid size {size!r}: expected WIDTHxHEIGHT, e.g. '1024x1024'")
    return int(parts[0]), int(parts[1])


def _resolve_variant(req: ImageGenerationRequest) -> str:
    """Map the OpenAI ``model`` (or the ``variant_id`` extra) onto a variant id."""
    wanted = req.variant_id or req.model
    if wanted is None:
        return registry.variants()[0].id
    if not registry.has(wanted):
        known = ", ".join(v.id for v in registry.variants())
        raise HTTPException(404, f"unknown model/variant {wanted!r}; served variants: {known}")
    return wanted


@app.post("/v1/images/generations", response_model=ImageGenerationResponse)
async def images_generations(req: ImageGenerationRequest) -> ImageGenerationResponse:
    if req.stream:
        raise HTTPException(400, "streaming is not supported here; use POST /generate for SSE")
    if req.n != 1:
        # One image per request keeps the latency distribution a per-image one,
        # which is the whole point of the measurement.
        raise HTTPException(400, f"n={req.n} is not supported: this service generates one image per request")

    variant_id = _resolve_variant(req)
    width, height = _parse_size(req.size)
    variant = registry.get(variant_id)

    try:
        params = GenerationParams(
            prompt=req.prompt,
            negative_prompt=req.negative_prompt,
            variant_id=variant_id,
            steps=req.steps if req.steps is not None else variant.default_steps,
            **({"guidance": req.guidance} if req.guidance is not None else {}),
            seed=req.seed,
            width=width,
            height=height,
        )
        params = clamp_to_limits(params)
    except (ValidationError, ValueError) as exc:
        raise HTTPException(400, f"invalid generation parameters: {exc}") from None

    try:
        async with _generating:
            work = asyncio.get_running_loop().run_in_executor(None, registry.run, params, lambda event: None)
            await _until_done(work)
            result = work.result()
    except Exception as exc:
        log.exception("generation failed for variant %s", variant_id)
        raise HTTPException(500, f"generation failed: {exc}") from None

    # `image_url` is a data URL; b64_json wants the payload without the prefix.
    _, _, b64 = result.image_url.partition("base64,")
    image = (
        ImageData(b64_json=b64 or result.image_url)
        if req.response_format == "b64_json"
        else ImageData(url=result.image_url)
    )

    return ImageGenerationResponse(
        created=int(time.time()),
        data=[image],
        fastdiff=FastdiffExtension(
            variant_id=variant_id,
            plane=registry.plane,
            metrics=result.metrics,
        ),
    )
