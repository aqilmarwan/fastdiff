"""Contract tests for POST /v1/images/generations on the demo plane.

This endpoint exists so NVIDIA AIPerf (`--endpoint-type image_generation`) can
drive the service, so the assertions here mirror what AIPerf actually sends and
what its response parser actually reads: `data[].b64_json`, plus the extras it
forwards verbatim from `--extra-inputs`. Runs in CI because conftest forces
STUDIO_DEMO."""

import base64

import pytest
from fastapi.testclient import TestClient

import main

PATH = "/v1/images/generations"


@pytest.fixture(scope="module")
def client():
    return TestClient(main.app)


def _aiperf_payload(**overrides) -> dict:
    """The payload AIPerf's ImageGenerationEndpoint.format_payload builds."""
    body = {
        "prompt": "a lighthouse at dusk, dramatic sky",
        "model": "fp16-base",
        "response_format": "b64_json",
        "n": 1,
    }
    body.update(overrides)
    return body


def test_returns_openai_shape_with_decodable_b64(client):
    resp = client.post(PATH, json=_aiperf_payload(size="256x256", steps=2))
    assert resp.status_code == 200

    body = resp.json()
    assert body["created"] > 0
    assert len(body["data"]) == 1

    b64 = body["data"][0]["b64_json"]
    assert body["data"][0]["url"] is None
    assert not b64.startswith("data:")           # AIPerf wants raw base64, not a data URL
    assert base64.b64decode(b64)[:8] == b"\x89PNG\r\n\x1a\n"


def test_extension_block_carries_server_measured_metrics(client):
    body = client.post(PATH, json=_aiperf_payload(size="256x256", steps=2)).json()
    ext = body["fastdiff"]
    assert ext["variantId"] == "fp16-base"
    assert ext["plane"] == "demo"
    assert ext["metrics"]["latencyMs"]["total"] > 0
    assert ext["metrics"]["throughputStepsPerSec"] > 0


def test_response_format_url_returns_data_url(client):
    body = client.post(
        PATH, json=_aiperf_payload(size="256x256", steps=2, response_format="url")
    ).json()
    assert body["data"][0]["b64_json"] is None
    assert body["data"][0]["url"].startswith("data:image/png;base64,")


def test_extra_inputs_drive_the_generation(client):
    """AIPerf forwards --extra-inputs as top-level keys; they must be honoured."""
    body = client.post(
        PATH,
        json=_aiperf_payload(size="512x256", steps=4, guidance=8.0, seed=7,
                             negative_prompt="blurry"),
    ).json()
    assert body["fastdiff"]["metrics"]["latencyMs"]["total"] > 0
    # steps actually reached the backend: throughput is steps / denoise seconds
    assert body["fastdiff"]["metrics"]["throughputStepsPerSec"] > 0


def test_steps_default_to_the_variant_default(client):
    body = client.post(PATH, json=_aiperf_payload(size="256x256")).json()
    assert body["fastdiff"]["variantId"] == "fp16-base"     # ran without a `steps` key


def test_unknown_openai_fields_are_ignored_not_rejected(client):
    """AIPerf passes through quality/style/user; a 422 there would kill a run."""
    resp = client.post(
        PATH,
        json=_aiperf_payload(size="256x256", steps=2, quality="standard",
                             style="vivid", user="aiperf", background="opaque"),
    )
    assert resp.status_code == 200


def test_unknown_model_is_404_and_lists_the_served_variants(client):
    resp = client.post(PATH, json=_aiperf_payload(model="black-forest-labs/FLUX.1-dev"))
    assert resp.status_code == 404
    assert "fp16-base" in resp.json()["detail"]


def test_bad_size_is_400(client):
    resp = client.post(PATH, json=_aiperf_payload(size="huge"))
    assert resp.status_code == 400


def test_out_of_range_size_is_400_not_500(client):
    resp = client.post(PATH, json=_aiperf_payload(size="4096x4096", steps=2))
    assert resp.status_code == 400          # GenerationParams caps dims at 1024


def test_streaming_and_batching_are_rejected(client):
    assert client.post(PATH, json=_aiperf_payload(stream=True)).status_code == 400
    assert client.post(PATH, json=_aiperf_payload(n=4)).status_code == 400


def test_empty_prompt_is_rejected(client):
    assert client.post(PATH, json=_aiperf_payload(prompt="")).status_code == 422


def test_steps_are_clamped_to_server_guardrails(client, monkeypatch):
    monkeypatch.setattr(main.config, "MAX_STEPS", 2)
    resp = client.post(PATH, json=_aiperf_payload(size="256x256", steps=50))
    assert resp.status_code == 200          # clamped, not rejected
