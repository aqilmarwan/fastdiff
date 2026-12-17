"""fastdiff FLUX.2 serving on Modal - a third app, on a third stack.

Separate from modal_flux_app.py for two independent reasons, either of which would
be enough. TensorRT plans are not portable across versions, and this plane needs a
newer Python stack than FLUX.1's: transformers >= 4.57 for the Mistral3 text
encoder and torchvision for its Pixtral processor, neither of which FLUX.1's image
can take without disturbing a working endpoint.

The third reason is the card. FLUX.2-dev is a 64.5 GB bf16 transformer plan beside
a 48 GB text encoder, and it peaks at 107.6 GB -- so this app needs an H200 where
FLUX.1 and SDXL are happy on an L40S. The FP8 variant peaks at 79.1 GB, which is
within a gigabyte of an 80 GB H100 and therefore not something to claim without
measuring it there.

    modal run serverless/modal_flux2_build.py::stage_encoders_flux2
    modal run --detach serverless/modal_flux2_build.py::export_flux2_onnx --precision bf16
    modal run --detach serverless/modal_flux2_build.py::build_flux2_engine \
        --engine bf16-flux2-dev --precision bf16
    modal deploy serverless/modal_flux2_app.py
"""

from __future__ import annotations

import os

import modal

app = modal.App("fastdiff-flux2-inference")

ENGINE_MOUNT = "/engines"
CATALOG = "/root/inference/flux2.yaml"
engines = modal.Volume.from_name("fastdiff-engines", create_if_missing=True)

# NGC TensorRT 24.12 (TRT 10.7) to match modal_flux2_build.py -- a plan built on one
# TRT version will not deserialise on another. No diffusers and no ModelOpt: this
# image serves prebuilt engines and runs one torch text encoder, nothing else.
serve_image = (
    modal.Image.from_registry("nvcr.io/nvidia/tensorrt:24.12-py3")
    .pip_install(
        "torch>=2.8,<2.10",
        # Mistral3ForConditionalGeneration, and torchvision because
        # PixtralProcessor refuses to instantiate without it even for text-only
        # prompts. Both are what FLUX.1's image cannot provide.
        "transformers>=4.57,<5.15",
        "torchvision",
        "sentencepiece>=0.2",
        "protobuf>=4.25",
        extra_index_url="https://download.pytorch.org/whl/cu128",
    )
    .pip_install(
        "fastapi>=0.115,<1.0",
        "uvicorn[standard]>=0.30",
        "pydantic>=2.7",
        "pyyaml>=6.0",
        "pillow>=10.3",
        "numpy>=1.26,<2.3",
        "httpx>=0.27",              # in-container warm-up via TestClient
        "nvidia-ml-py>=12.535",     # NVML behind GET /gpu/metrics
    )
    .env(
        {
            "PYTHONPATH": "/root/inference",
            "STUDIO_ENGINE_DIR": ENGINE_MOUNT,
            # FLUX.2 only: one architecture, one TensorRT version, one card.
            "STUDIO_CATALOGS": CATALOG,
            # A 64.5 GB plan plus a 48 GB encoder. One bundle is all that fits.
            "STUDIO_MAX_RESIDENT": "1",
            "STUDIO_CORS_ORIGINS": "https://centshot.ai,https://www.centshot.ai,https://fastdiff.vercel.app,http://localhost:3000",
            "PYTORCH_ALLOC_CONF": "expandable_segments:True",
        }
    )
    .workdir("/root/inference")
    .add_local_dir("inference", "/root/inference", copy=True)
)


@app.cls(
    image=serve_image,
    # H200, not H100: bf16 peaks at 107.6 GB measured. FP8 alone would fit an 80 GB
    # card with about a gigabyte to spare, but a benchmark whose product is a
    # precision comparison cannot put its two precisions on different hardware.
    gpu="H200",
    volumes={ENGINE_MOUNT: engines},
    # Zero by default, 1 only for a warm-p95 benchmark run. An idle warm H200 is
    # about $96 a day whether or not anyone generates, which is twice what
    # modal_app.py already refuses to pay for an L40S, and launch decision 9 of
    # docs/video-launch-prompt.md is "scale to zero, no idle GPU cost". Set
    # FASTDIFF_MIN_CONTAINERS=1 for a benchmark, and expect the cold start below.
    min_containers=int(os.environ.get("FASTDIFF_MIN_CONTAINERS", "0")),
    max_containers=1,      # one dedicated GPU; no cold scale-out mid-benchmark
    scaledown_window=600,
    # A cold start deserialises a 64.5 GB plan and loads a 48 GB encoder from the
    # volume; that measured 127 s for the engines alone, before the warm-up
    # generation. FLUX.1's 1200 s would be tight.
    timeout=3600,
)
@modal.concurrent(max_inputs=2)   # see modal_app.py: telemetry must not queue
class Flux2Inference:
    @modal.enter()
    def warm(self) -> None:
        """Deserialise the engines and load the encoder before real traffic."""
        from fastapi.testclient import TestClient

        from main import app as fastapi_app
        from warmup import warmup_request

        self._app = fastapi_app

        body = warmup_request(CATALOG, ENGINE_MOUNT, steps=4, guidance=4.0)
        if body is None:
            print("warm-up skipped: no catalog variant with a built bundle on the "
                  "volume -- the first request will pay the cold start")
            return

        print(f"warming {body['variantId']} at {body['width']}x{body['height']} ...")
        try:
            client = TestClient(fastapi_app)
            with client.stream("POST", "/generate", json=body) as r:
                if r.status_code != 200:
                    raise RuntimeError(f"HTTP {r.status_code}")
                for _ in r.iter_lines():
                    pass
            print(f"warm-up complete; {body['variantId']} resident")
        except Exception as exc:  # noqa: BLE001 - warm-up is best-effort
            # Loud, and naming the request. A silent warm-up failure is how the
            # FLUX.1 app came to claim a warm p95 it was not delivering.
            print(f"WARNING: warm-up FAILED for {body} -- the first real request "
                  f"will pay a cold start: {type(exc).__name__}: {exc}")

    @modal.asgi_app()
    def serve(self):
        return self._app
