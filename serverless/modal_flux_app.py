"""fastdiff FLUX serving on Modal - its own app, on its own TensorRT.

Separate from modal_app.py because TensorRT plans are not portable across
versions: the FLUX engines are built on TRT 10.7 (NGC 24.12) and the SDXL ones on
TRT 10.3 (NGC 24.08), so one process cannot serve both. Splitting the app is also
what keeps a 12B bf16 transformer from having to share a 48 GB card with the SDXL
bundles, and means nothing here can affect the live SDXL endpoint.

    modal run serverless/modal_flux_build.py::stage_encoders
    modal run --detach serverless/modal_flux_build.py::build_flux_variant \
        --engine bf16-schnell --precision bf16 --height 512 --width 512
    modal deploy serverless/modal_flux_app.py
"""

from __future__ import annotations

import modal

app = modal.App("fastdiff-flux-inference")

ENGINE_MOUNT = "/engines"
CATALOG = "/root/inference/flux.yaml"
engines = modal.Volume.from_name("fastdiff-engines", create_if_missing=True)

# NGC TensorRT 24.12 (TRT 10.7) to match modal_flux_build.py. transformers is not
# optional here as it is on the SDXL plane: FLUX runs T5 and CLIP in torch, from
# weights staged on the volume, until they are converted to engines.
serve_image = (
    modal.Image.from_registry("nvcr.io/nvidia/tensorrt:24.12-py3")
    .pip_install(
        "torch==2.5.1",
        "transformers>=4.46,<5",
        "sentencepiece>=0.2",       # T5 tokenizer
        "protobuf>=4.25",
        extra_index_url="https://download.pytorch.org/whl/cu124",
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
            # FLUX only: this app serves one architecture, on one TRT version.
            "STUDIO_CATALOGS": CATALOG,
            "STUDIO_MAX_RESIDENT": "1",
            "STUDIO_CORS_ORIGINS": "https://centshot.ai,https://www.centshot.ai,https://fastdiff.vercel.app,http://localhost:3000",
        }
    )
    .workdir("/root/inference")
    .add_local_dir("inference", "/root/inference", copy=True)
)


@app.cls(
    image=serve_image,
    gpu="L40S",
    volumes={ENGINE_MOUNT: engines},
    # Sharp scales to zero while traffic is low (gate 2, 2026-10-17): a warm
    # container is a second L40S at about $47 a day, whether or not anyone
    # generates. The cold start costs the first request at least 48 s, and the
    # studio says "Sharp is starting up" while it waits (lib/pricing/config.ts,
    # wakeSeconds). Set min_containers=1 again once Sharp's sales pay for it, or
    # for a warm-p95 benchmark run.
    min_containers=0,
    max_containers=1,      # one dedicated GPU; no cold scale-out mid-benchmark
    scaledown_window=600,  # ten idle minutes, so a session's later requests stay warm
    # Longer than the SDXL app's 600s: a cold start here deserialises a 23.8 GB
    # transformer plan and loads a 9.5 GB T5 in torch.
    timeout=1200,
)
@modal.concurrent(max_inputs=2)   # see modal_app.py: telemetry must not queue
class FluxInference:
    @modal.enter()
    def warm(self) -> None:
        """Deserialise the engines and load T5 before real traffic arrives.

        schnell is a four-step model, so the warm-up is a full generation rather
        than the SDXL plane's truncated two steps.
        """
        from fastapi.testclient import TestClient

        from main import app as fastapi_app
        from warmup import warmup_request

        self._app = fastapi_app

        # Was a hardcoded 512x512 with variantId bf16-schnell. The engines were
        # rebuilt at 1024, so every warm-up had been failing the resolution guard
        # and landing in the except below -- silently, since a skipped warm-up
        # still starts the container. The size now comes from the bundle.
        body = warmup_request(CATALOG, ENGINE_MOUNT, steps=4)
        if body is None:
            print("warm-up skipped: no built bundle for the first catalog variant "
                  "-- the first request will pay the cold start")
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
            # Loud, and naming the request: a silent warm-up failure is how this
            # app came to claim a warm p95 it was not delivering.
            print(f"WARNING: warm-up FAILED for {body} -- the first real request "
                  f"will pay a cold start: {type(exc).__name__}: {exc}")

    @modal.asgi_app()
    def serve(self):
        return self._app


# The catalog without the GPU (inference/catalog_app.py). This app scales to
# zero, and any request to FluxInference starts its L40S, so the web app reads
# /variants and /healthz here instead: a quarter of a CPU, mounting the engine
# volume only to read each bundle's sizes. Point the web app at both addresses:
#   INFERENCE_URLS=...,https://<ws>--fastdiff-flux-inference-fluxinference-serve.<region>.modal.run|https://<ws>--fastdiff-flux-inference-catalog.<region>.modal.run
catalog_image = (
    modal.Image.debian_slim(python_version="3.11")
    .pip_install_from_requirements("inference/requirements.txt")
    .env({
        "PYTHONPATH": "/root/inference",
        "STUDIO_ENGINE_DIR": ENGINE_MOUNT,
        "STUDIO_CATALOGS": CATALOG,
        "STUDIO_DEMO": "1",  # never a GPU plane here; nothing on this endpoint generates
    })
    .workdir("/root/inference")
    .add_local_dir("inference", "/root/inference", ignore=["engines", "loras", "tests", "**/__pycache__"])
)


@app.function(image=catalog_image, cpu=0.25, memory=512, volumes={ENGINE_MOUNT: engines}, scaledown_window=300)
@modal.concurrent(max_inputs=50)
@modal.asgi_app()
def catalog():
    from catalog_app import app as catalog_fastapi

    return catalog_fastapi
