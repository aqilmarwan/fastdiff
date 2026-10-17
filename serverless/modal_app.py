"""fastdiff on Modal - serverless L40S, kept warm, TensorRT engines from a Volume.

Reuses inference/main.py's FastAPI app verbatim. Modal only supplies the L40S GPU,
a warm container (min_containers=1) for a stable p95, and the prebuilt engine
bundles on a persistent Volume. HF-free at serve time - engines run as .plan files.

Run everything from the REPO ROOT (paths below are repo-relative):

  # 0. one-time: store the read-only S3 key as a Modal secret
  modal secret create aws-s3-readonly \
      AWS_ACCESS_KEY_ID=... AWS_SECRET_ACCESS_KEY=... AWS_DEFAULT_REGION=ap-southeast-5

  # 1. one-time per engine: pull the bundle from S3 into the Volume
  modal run serverless/modal_app.py::sync_engines --engine fp16-base

  # 2. deploy the warm endpoint (prints the https URL)
  modal deploy serverless/modal_app.py
"""

from __future__ import annotations

import modal

APP_NAME = "fastdiff-inference"
ENGINE_MOUNT = "/engines"
S3_BUCKET = "quant-studio-engine-bucket"

app = modal.App(APP_NAME)

TAESD_COMMIT = "027d3ef404a04a141e60d5ec0fee149c2c8bdd74"
TAESD_URL = f"https://raw.githubusercontent.com/madebyollin/taesd/{TAESD_COMMIT}/taesdxl_decoder.pth"
TAESD_SHA256 = "a3956b8a7a763f251c7357aad6375dacdb6d971121c73e97a3069fc33a94fe1e"

# Persistent Volume holding the engine bundles (one dir per serving.engine).
engines = modal.Volume.from_name("fastdiff-engines", create_if_missing=True)

# Read-only S3 credentials (created in phase 0 from the IAM key). Used only by the
# one-time sync function, never by the serving container.
s3_secret = modal.Secret.from_name("aws-s3-readonly")

# Serving image: NGC TensorRT 10.3 (must match the engines' build-time TRT major)
# + torch + the API stack. transformers ships only for the offline CLIP tokenizer.
serve_image = (
    modal.Image.from_registry("nvcr.io/nvidia/tensorrt:24.08-py3")
    .pip_install(
        "torch>=2.4",
        "transformers>=4.44",
        extra_index_url="https://download.pytorch.org/whl/cu124",
    )
    .pip_install(
        "fastapi>=0.115,<1.0",
        "uvicorn[standard]>=0.30",
        "pydantic>=2.7",
        "pyyaml>=6.0",
        "pillow>=10.3",
        "numpy>=1.26,<2.3",
        "httpx>=0.27",  # for the in-container warm-up via TestClient
        "nvidia-ml-py>=12.535",  # NVML behind GET /gpu/metrics (AIPerf scrapes it)
    )
    .env(
        {
            "PYTHONPATH": "/root/inference",  # make main/pipelines importable
            "STUDIO_ENGINE_DIR": ENGINE_MOUNT,
            "STUDIO_MAX_RESIDENT": "1",
            "STUDIO_CORS_ORIGINS": "https://centshot.ai,https://www.centshot.ai,https://fastdiff.vercel.app,http://localhost:3000",
        }
    )
    # TAESD's decoder (MIT) for live previews (inference/previews.py), pinned to a
    # commit and checked by hash: a changed file fails the build, not a preview.
    .run_commands(
        "mkdir -p /root/previews",
        f"curl -fsSL -o /root/previews/taesdxl_decoder.pth {TAESD_URL}",
        f"echo '{TAESD_SHA256}  /root/previews/taesdxl_decoder.pth' | sha256sum -c -",
    )
    .workdir("/root/inference")
    .add_local_dir("inference", "/root/inference", copy=True)
)

# Lightweight CPU image for the S3 -> Volume sync (no GPU, no torch).
sync_image = modal.Image.debian_slim().pip_install("boto3>=1.34")


@app.function(
    image=sync_image,
    volumes={ENGINE_MOUNT: engines},
    secrets=[s3_secret],
    timeout=3600,
)
def sync_engines(engine: str = "fp16-base") -> None:
    """Download one engine bundle from S3 into the Volume. Run once per engine."""
    import pathlib

    import boto3

    s3 = boto3.client("s3")
    prefix = f"{engine}/"
    dest_root = pathlib.Path(ENGINE_MOUNT)
    paginator = s3.get_paginator("list_objects_v2")

    count = 0
    for page in paginator.paginate(Bucket=S3_BUCKET, Prefix=prefix):
        for obj in page.get("Contents", []):
            key = obj["Key"]  # e.g. "fp16-base/unet.plan"
            out = dest_root / key  # -> /engines/fp16-base/unet.plan
            out.parent.mkdir(parents=True, exist_ok=True)
            s3.download_file(S3_BUCKET, key, str(out))
            count += 1
            print(f"  {key} -> {out}")
    engines.commit()
    print(f"synced {count} objects for engine '{engine}' into the Volume")


@app.cls(
    image=serve_image,
    gpu="L40S",
    volumes={ENGINE_MOUNT: engines},
    # Scales to zero while traffic is low (2026-10-17, as Sharp's did at gate 2):
    # a warm container is an L40S at about $47 a day whether or not anyone
    # generates. The studio says a mode is starting up while a cold request
    # waits (lib/pricing/config.ts, wakeSeconds). Set min_containers=1 again once
    # traffic pays for it, or for a warm-p95 benchmark run.
    min_containers=0,
    max_containers=1,      # pin to ONE container: no cold scale-out, no per-request
                           # engine re-deserialize. A latency benchmark on "one
                           # dedicated GPU" must not bounce across cold containers.
    scaledown_window=600,  # ten idle minutes, so a session's later requests stay warm
    timeout=600,
)
# 2, not 1: a GPU telemetry scrape (GET /gpu/metrics, which AIPerf polls during a
# run) is a separate input, and at max_inputs=1 it would queue behind an in-flight
# generation -- delaying every telemetry sample by up to a full generation and
# adding the scrape to the measured latency. Generations themselves stay strictly
# serialized by the `_generating` lock in inference/main.py, which is what the
# single-threaded TRT context actually requires.
@modal.concurrent(max_inputs=2)
class Inference:
    @modal.enter()
    def warm(self) -> None:
        # The engine bundle is already on the Volume. Do a tiny generation so the
        # TRT engine is deserialized and resident in VRAM before real traffic.
        # INT8: it runs Draft and Fast, the modes most images are made in. One
        # bundle is resident (STUDIO_MAX_RESIDENT=1), so warming fp16 -- the old
        # benchmark reference -- made a cold Fast request load two bundles,
        # 136 s end to end (2026-10-17).
        from fastapi.testclient import TestClient

        from main import app as fastapi_app  # inference/main.py

        self._app = fastapi_app
        try:
            client = TestClient(fastapi_app)
            with client.stream(
                "POST",
                "/generate",
                json={
                    "prompt": "warmup",
                    "variantId": "int8-base",
                    "steps": 2,
                    "seed": 1,
                    "width": 1024,
                    "height": 1024,
                },
            ) as r:
                for _ in r.iter_lines():
                    pass
            print("warm-up generation complete; engine resident")
        except Exception as exc:  # noqa: BLE001 - warm-up is best-effort
            print(f"warm-up skipped: {exc}")

    @modal.asgi_app()
    def serve(self):
        return self._app



# The catalog without the GPU (inference/catalog_app.py), as the FLUX app has:
# this app scales to zero, and any request to Inference starts its L40S, so the
# web app reads /variants and /healthz here. Point it at both addresses:
#   INFERENCE_URLS=https://<ws>--fastdiff-inference-inference-serve.<region>.modal.run|https://<ws>--fastdiff-inference-catalog.<region>.modal.run,...
catalog_image = (
    modal.Image.debian_slim(python_version="3.11")
    .pip_install_from_requirements("inference/requirements.txt")
    .env({
        "PYTHONPATH": "/root/inference",
        "STUDIO_ENGINE_DIR": ENGINE_MOUNT,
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
