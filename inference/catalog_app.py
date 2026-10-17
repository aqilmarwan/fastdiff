"""The catalog alone: GET /variants and GET /healthz, without a GPU.

An app that scales to zero (Sharp's FLUX app, gate 2) cannot answer anything
without starting its GPU container -- on Modal, every request to the GPU
endpoint starts one -- and the web app reads the catalog on every studio visit
and every health check. Served from a CPU function instead
(serverless/modal_flux_app.py::catalog), the catalog never wakes it; the web app
is pointed here with a "generate-url|catalog-url" backend entry.

The answer is the same registry the GPU service serves, sizes included: the
registry reads them from the engine bundles' metadata, which this function
mounts read-only. Nothing here generates, so there is no demo output to mistake
for the real thing.
"""

from __future__ import annotations

from fastapi import FastAPI

from pipelines import Registry
from schemas import Variant

registry = Registry()

app = FastAPI(title="fastdiff -- catalog", version="1.0.0",
              summary="The variant catalog of a GPU service that may be asleep.")


@app.get("/variants", response_model=list[Variant], response_model_by_alias=True)
def variants() -> list[Variant]:
    return registry.variants()


@app.get("/healthz")
def healthz() -> dict:
    """Up means the catalog can be read; whether the GPU is warm is not asked."""
    return {"status": "ok", "plane": "catalog", "variants": len(registry.variants())}
