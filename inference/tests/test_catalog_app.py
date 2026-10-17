"""The catalog-only app (catalog_app.py) answers what the GPU service answers
for the catalog, and nothing else: it must never generate."""

from __future__ import annotations

from fastapi.testclient import TestClient

import catalog_app
import main


def test_serves_the_same_catalog_as_the_gpu_service():
    ours = TestClient(catalog_app.app).get("/variants").json()
    theirs = TestClient(main.app).get("/variants").json()
    assert ours == theirs


def test_cannot_generate():
    client = TestClient(catalog_app.app)
    response = client.post("/generate", json={"prompt": "x", "variantId": "int8-base"})
    assert response.status_code in (404, 405)
    assert client.get("/healthz").json()["plane"] == "catalog"
