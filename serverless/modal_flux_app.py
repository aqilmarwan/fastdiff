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
            "STUDIO_CATALOGS": "/root/inference/flux.yaml",
            "STUDIO_MAX_RESIDENT": "1",
            "STUDIO_CORS_ORIGINS": "https://fastdiff.vercel.app,http://localhost:3000",
        }
    )
    .workdir("/root/inference")
    .add_local_dir("inference", "/root/inference", copy=True)
)


@app.cls(
    image=serve_image,
    gpu="L40S",
    volumes={ENGINE_MOUNT: engines},
    min_containers=1,      # warm, for a stable warm p95 -- the benchmark's point
    max_containers=1,      # one dedicated GPU; no cold scale-out mid-benchmark
    scaledown_window=300,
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

        self._app = fastapi_app
        try:
            client = TestClient(fastapi_app)
            with client.stream(
                "POST",
                "/generate",
                json={
                    "prompt": "warmup",
                    "variantId": "bf16-schnell",
                    "steps": 4,
                    "seed": 1,
                    "width": 512,
                    "height": 512,
                },
            ) as r:
                for _ in r.iter_lines():
                    pass
            print("warm-up generation complete; FLUX engines resident")
        except Exception as exc:  # noqa: BLE001 - warm-up is best-effort
            print(f"warm-up skipped: {exc}")

    @modal.asgi_app()
    def serve(self):
        return self._app
