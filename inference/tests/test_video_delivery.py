"""Delivering a rendered clip to the web app (video_delivery.py).

Runs the real ffmpeg and the real C2PA signer on a small generated clip; only
the network is faked -- the moderation service, the presigned storage and the
web app's callback -- through one httpx MockTransport that records every call.
"""

from __future__ import annotations

import base64
import hashlib
import hmac
import io
import json
import shutil
import subprocess
from pathlib import Path

import httpx
import pytest
from cryptography.hazmat.primitives import serialization
from cryptography.hazmat.primitives.asymmetric import ec, rsa
from PIL import Image

pytest.importorskip("c2pa")
if shutil.which("ffmpeg") is None:
    pytest.skip("ffmpeg is not installed", allow_module_level=True)

import video_delivery as delivery  # noqa: E402
from c2pa_cert import make_chain  # noqa: E402

SECRET = "contract-secret"
SUBMISSION = {
    "jobId": "4b1e0000-0000-4000-8000-000000000001",
    "variantId": "wan22-a14b-t2v-lightning",
    "task": "t2v",
    "prompt": "fog rolling over a harbour, one continuous shot",
    "seed": 7,
    "width": 320,
    "height": 180,
    "frames": 33,
    "fps": 16,
    "steps": 4,
    "startImageUrl": None,
    "outputs": {"clip": "https://storage.test/clip.mp4?sig=1", "poster": "https://storage.test/poster.webp?sig=2"},
    "callbackUrl": "https://app.test/api/internal/video-jobs/4b1e",
    "provenance": {"generator": "Centshot", "model": "Wan 2.2 A14B", "mode": "Cinema", "createdAt": "2026-10-20T09:00:00Z"},
}
METRICS = delivery.Metrics(cold=True, cold_start_seconds=140, gpu_seconds=62.4, render_seconds=61.9)


def verified(body: str, header: str) -> bool:
    """signature.ts's check, in Python: the same bytes, the same key, the same format."""
    parts = dict(part.split("=", 1) for part in header.split(","))
    expected = hmac.new(SECRET.encode(), f"{parts['t']}.{body}".encode(), hashlib.sha256).hexdigest()
    return hmac.compare_digest(parts["v1"], expected)


@pytest.fixture(scope="module")
def clip(tmp_path_factory: pytest.TempPathFactory) -> Path:
    path = tmp_path_factory.mktemp("clip") / "render.mp4"
    subprocess.run(
        ["ffmpeg", "-loglevel", "error", "-y", "-f", "lavfi", "-i", "testsrc=size=320x180:rate=16", "-frames:v", "33", "-pix_fmt", "yuv420p", "-c:v", "libx264", str(path)],
        check=True,
    )
    return path


@pytest.fixture(scope="module")
def credentials() -> delivery.ContentCredentials:
    return delivery.ContentCredentials(*make_chain("Centshot"))


class Network:
    """The outside world, recorded: a verdict from moderation, storage that keeps what it is sent, a callback endpoint."""

    def __init__(self, verdict: dict | None = None, *, moderation_status: int = 200, callback_statuses: list[int] | None = None):
        self.verdict = verdict or {"verdict": "allow", "reason": None, "scores": {"nsfw": 0.01}, "classifier": "Falconsai/nsfw_image_detection", "version": "abc+policy-2"}
        self.moderation_status = moderation_status
        self.callback_statuses = list(callback_statuses or [200])
        self.stored: dict[str, tuple[str, bytes]] = {}
        self.callbacks: list[tuple[dict, bool]] = []
        self.checked: list[list[bytes]] = []

    def __call__(self, request: httpx.Request) -> httpx.Response:
        if request.url.path == "/frames":
            assert request.headers["authorization"] == "Bearer mod-token"
            self.checked.append([base64.b64decode(frame) for frame in json.loads(request.content)["frames"]])
            return httpx.Response(self.moderation_status, json=self.verdict)
        if request.method == "PUT":
            self.stored[str(request.url)] = (request.headers["content-type"], request.content)
            return httpx.Response(200)
        body = request.content.decode()
        self.callbacks.append((json.loads(body), verified(body, request.headers[delivery.SIGNATURE_HEADER])))
        return httpx.Response(self.callback_statuses.pop(0) if self.callback_statuses else 200, json={})


def courier(network: Network, credentials: delivery.ContentCredentials | None) -> delivery.Delivery:
    return delivery.Delivery(
        callback_secret=SECRET,
        moderation_url="https://moderation.test",
        moderation_token="mod-token",
        credentials=credentials,
        http=httpx.Client(transport=httpx.MockTransport(network)),
    )


def test_signs_callbacks_exactly_as_the_web_app_checks_them():
    # Produced by web/lib/video/signature.ts signCallback(body, 1792500000000) with this secret.
    body = '{"jobId":"j1","callId":"c1","outcome":"succeeded"}'
    assert delivery.sign(body, SECRET, now=1792500000) == "t=1792500000,v1=88d39a6916f2c5ad848f531c721e3974099d4debc41fcd08bfbab3ad8e2f86da"


def test_reads_the_web_apps_submission():
    submission = delivery.Submission.from_json(SUBMISSION)
    assert (submission.clip_url, submission.poster_url) == (SUBMISSION["outputs"]["clip"], SUBMISSION["outputs"]["poster"])
    assert submission.provenance == delivery.Provenance("Centshot", "Wan 2.2 A14B", "Cinema", "2026-10-20T09:00:00Z")


@pytest.mark.parametrize(("total", "expected"), [(81, [0, 11, 23, 34, 46, 57, 69, 80]), (5, [0, 1, 2, 3, 4]), (0, [])])
def test_samples_frames_from_first_to_last(total, expected):
    assert delivery.sample_indices(total) == expected


def test_delivers_a_checked_labelled_credentialed_clip(clip, credentials):
    network = Network()
    outcome = courier(network, credentials).deliver(delivery.Submission.from_json(SUBMISSION), clip, METRICS, "call-1")
    assert outcome == "succeeded"

    # Eight frames were checked, each a real picture.
    assert len(network.checked[0]) == 8
    assert all(Image.open(io.BytesIO(frame)).size == (320, 180) for frame in network.checked[0])

    # The clip and poster went to the URLs they were signed for, as the types they were signed for.
    clip_type, mp4 = network.stored[SUBMISSION["outputs"]["clip"]]
    poster_type, poster = network.stored[SUBMISSION["outputs"]["poster"]]
    assert (clip_type, poster_type) == ("video/mp4", "image/webp")
    assert Image.open(io.BytesIO(poster)).format == "WEBP"

    delivered = clip.parent / "delivered.mp4"
    delivered.write_bytes(mp4)
    # Still the same clip, every frame of it, starting fast.
    assert delivery.frame_count(delivered) == 33
    assert mp4.find(b"moov") < mp4.find(b"mdat")
    # Says what made it, in the container's own metadata...
    tags = json.loads(subprocess.run(["ffprobe", "-v", "error", "-show_entries", "format_tags", "-of", "json", str(delivered)], capture_output=True, text=True).stdout)
    assert tags["format"]["tags"]["comment"] == "AI-generated by Centshot (Wan 2.2 A14B, Cinema mode), 2026-10-20T09:00:00Z"
    # ...and in C2PA content credentials that verify, signed by a certificate not (yet) on the trust list.
    credentials_read = delivery.read_credentials(delivered)
    assert credentials_read["state"] == "Valid"
    assert credentials_read["status"] == ["signingCredential.untrusted"]
    [actions] = [entry for entry in credentials_read["manifest"]["assertions"] if entry["label"].startswith("c2pa.actions")]
    action = actions["data"]["actions"][0]
    assert action["action"] == "c2pa.created"
    assert action["digitalSourceType"] == delivery.TRAINED_ALGORITHMIC_MEDIA
    assert action["softwareAgent"]["name"] == "Wan 2.2 A14B (Cinema)"
    assert credentials_read["manifest"]["claim_generator_info"][0]["name"] == "Centshot"

    # One signed callback, with what the web app records.
    [(body, signed)] = network.callbacks
    assert signed
    assert body == {
        "jobId": SUBMISSION["jobId"],
        "callId": "call-1",
        "metrics": {"cold": True, "coldStartSeconds": 140, "gpuSeconds": 62.4, "renderSeconds": 61.9},
        "outcome": "succeeded",
        "moderation": {"classifier": "Falconsai/nsfw_image_detection", "version": "abc+policy-2", "scores": {"nsfw": 0.01}},
    }


def test_withholds_a_blocked_clip_without_uploading_it(clip, credentials):
    network = Network({"verdict": "block", "reason": "Sexual content is not allowed.", "scores": {"nsfw": 0.97}, "classifier": "falconsai", "version": "v"})
    assert courier(network, credentials).deliver(delivery.Submission.from_json(SUBMISSION), clip, METRICS, "call-2") == "withheld"
    assert network.stored == {}
    [(body, signed)] = network.callbacks
    assert signed and body["outcome"] == "withheld"
    assert body["moderation"]["reason"] == "Sexual content is not allowed."


def test_fails_closed_when_the_check_cannot_run(clip, credentials):
    network = Network(moderation_status=503)
    assert courier(network, credentials).deliver(delivery.Submission.from_json(SUBMISSION), clip, METRICS, "call-3") == "failed"
    assert network.stored == {}
    [(body, _)] = network.callbacks
    assert body["outcome"] == "failed"
    assert "output check could not run" in body["error"]


def test_retries_a_callback_the_web_app_could_not_take(clip, credentials, monkeypatch):
    monkeypatch.setattr(delivery.time, "sleep", lambda seconds: None)
    network = Network(callback_statuses=[502, 503, 200])
    assert courier(network, credentials).deliver(delivery.Submission.from_json(SUBMISSION), clip, METRICS, "call-4") == "succeeded"
    assert [body["outcome"] for body, _ in network.callbacks] == ["succeeded"] * 3


def test_reports_a_prompt_the_engine_would_have_cut(credentials):
    network = Network()
    courier(network, credentials).fail(delivery.Submission.from_json(SUBMISSION), "call-5", None, "612 valid text positions, profile max 512", code=delivery.PROMPT_TOO_LONG)
    [(body, signed)] = network.callbacks
    assert signed
    assert body == {"jobId": SUBMISSION["jobId"], "callId": "call-5", "outcome": "failed", "error": "612 valid text positions, profile max 512", "errorCode": "prompt_too_long"}
    assert delivery.refusal(delivery.PROMPT_TOO_LONG, "612 > 512") == (422, {"error": {"code": "prompt_too_long", "message": "612 > 512"}})
    with pytest.raises(ValueError):
        delivery.refusal("made_up", "?")


def test_refuses_to_run_without_its_certificate(monkeypatch):
    monkeypatch.delenv("C2PA_SIGNING_CHAIN", raising=False)
    monkeypatch.delenv("C2PA_SIGNING_KEY", raising=False)
    with pytest.raises(RuntimeError, match="content credentials"):
        delivery.ContentCredentials.from_env()


@pytest.mark.parametrize(
    "curve, alg",
    [(ec.SECP256R1(), "ES256"), (ec.SECP384R1(), "ES384"), (ec.SECP521R1(), "ES512")],
    ids=["P-256", "P-384", "P-521"],
)
def test_signs_with_a_chain_on_any_c2pa_curve(clip, curve, alg):
    # The algorithm was hardcoded to ES256, so any other chain (ours is P-384 now,
    # and a bought one may be either) failed at the first clip.
    chain, key = make_chain("Centshot", curve=curve)
    assert delivery.signing_alg(key) == alg
    network = Network()
    outcome = courier(network, delivery.ContentCredentials(chain, key)).deliver(
        delivery.Submission.from_json(SUBMISSION), clip, METRICS, f"call-{alg}"
    )
    assert outcome == "succeeded"
    delivered = clip.parent / f"delivered-{alg}.mp4"
    delivered.write_bytes(network.stored[SUBMISSION["outputs"]["clip"]][1])
    assert delivery.read_credentials(delivered)["state"] == "Valid"


def test_refuses_a_key_c2pa_cannot_sign_with():
    rsa_key = rsa.generate_private_key(public_exponent=65537, key_size=2048).private_bytes(
        serialization.Encoding.PEM, serialization.PrivateFormat.PKCS8, serialization.NoEncryption()
    )
    with pytest.raises(ValueError, match="EC key on P-256, P-384 or P-521, not RSAPrivateKey"):
        delivery.signing_alg(rsa_key)
