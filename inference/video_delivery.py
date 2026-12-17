"""Deliver a rendered clip to the web app: the GPU side of the video contract.

The web app (web/lib/video/backend.ts) submits a job with everything a clip
needs to come home: presigned PUT URLs for the MP4 and its poster, a callback
URL, and the words to stamp on the file. This module is what a video serving
app calls once its frames are rendered, so every engine delivers the same way
(docs/video-launch-prompt.md, 9.1, 10.3 and 10.4):

1. **Check** eight frames sampled across the clip with the self-hosted
   moderation service (``/frames``; the worst frame decides). A blocked clip
   is never uploaded: the callback says ``withheld`` and the web app refunds.
   A check that cannot run fails the clip rather than deliver it unchecked.
2. **Stamp** the MP4: container metadata saying it is AI-generated and by
   what, then C2PA content credentials (a ``c2pa.created`` action with IPTC's
   ``trainedAlgorithmicMedia`` source type), signed last because it hashes
   the file. At launch the signing certificate is our own, not on the C2PA
   trust list (decision 25): readers verify it and report the signer as
   untrusted. A purchased certificate replaces it with no code change.
3. **Upload** the clip and a WebP poster of its first frame to the presigned
   URLs, with exactly the content types they were signed for.
4. **Call back**, signed ``t=<unix>,v1=<hex HMAC-SHA256("<t>.<body>")>`` with
   ``VIDEO_CALLBACK_SECRET``, as web/lib/video/signature.ts verifies it.

Anything that goes wrong after the render reports ``failed`` with a reason,
which refunds the creator; nothing here retries a render.

Needs ffmpeg on the path and ``requirements-video.txt``.
"""

from __future__ import annotations

import base64
import hashlib
import hmac
import io
import json
import os
import shutil
import subprocess
import tempfile
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable

import httpx
from PIL import Image

# IPTC's term for media a trained model made: what C2PA readers show as "AI-generated".
TRAINED_ALGORITHMIC_MEDIA = "http://cv.iptc.org/newscodes/digitalsourcetype/trainedAlgorithmicMedia"
SAMPLED_FRAMES = 8
SIGNATURE_HEADER = "x-signature"
# Failures the creator can act on; the web app words them (CLIP_REFUSALS in web/lib/video/backend.ts).
PROMPT_TOO_LONG = "prompt_too_long"
CLIP_REFUSALS = (PROMPT_TOO_LONG,)


def refusal(code: str, message: str) -> tuple[int, dict[str, Any]]:
    """The HTTP 422 a serving app returns from /submit for a clip the creator must change, e.g. a prompt
    whose valid text positions exceed the engine's profile max."""
    if code not in CLIP_REFUSALS:
        raise ValueError(f"not a refusal the web app knows: {code}")
    return 422, {"error": {"code": code, "message": message}}


# ------------------------------------------------------------------ contract


@dataclass(frozen=True)
class Provenance:
    """The words stamped on a clip, chosen by the web app (so a rebrand reaches them)."""

    generator: str
    model: str
    mode: str
    created_at: str


@dataclass(frozen=True)
class Submission:
    """A job as the web app submits it (VideoSubmission in web/lib/video/backend.ts)."""

    job_id: str
    variant_id: str
    task: str
    prompt: str
    seed: int
    width: int
    height: int
    frames: int
    fps: int
    steps: int
    start_image_url: str | None
    clip_url: str
    poster_url: str
    callback_url: str
    provenance: Provenance

    @classmethod
    def from_json(cls, body: dict[str, Any]) -> Submission:
        provenance = body.get("provenance") or {}
        return cls(
            job_id=body["jobId"],
            variant_id=body["variantId"],
            task=body["task"],
            prompt=body["prompt"],
            seed=int(body["seed"]),
            width=int(body["width"]),
            height=int(body["height"]),
            frames=int(body["frames"]),
            fps=int(body["fps"]),
            steps=int(body["steps"]),
            start_image_url=body.get("startImageUrl"),
            clip_url=body["outputs"]["clip"],
            poster_url=body["outputs"]["poster"],
            callback_url=body["callbackUrl"],
            provenance=Provenance(
                generator=provenance.get("generator", "unknown"),
                model=provenance.get("model", body["variantId"]),
                mode=provenance.get("mode", ""),
                created_at=provenance.get("createdAt", ""),
            ),
        )


@dataclass(frozen=True)
class Metrics:
    """What the render cost, as the web app records it (VideoMetrics)."""

    cold: bool
    cold_start_seconds: float
    gpu_seconds: float
    render_seconds: float

    def to_json(self) -> dict[str, Any]:
        return {
            "cold": self.cold,
            "coldStartSeconds": round(self.cold_start_seconds, 3),
            "gpuSeconds": round(self.gpu_seconds, 3),
            "renderSeconds": round(self.render_seconds, 3),
        }


def sign(body: str, secret: str, now: float | None = None) -> str:
    """The callback's signature header, exactly as signature.ts checks it."""
    timestamp = int(now if now is not None else time.time())
    digest = hmac.new(secret.encode(), f"{timestamp}.{body}".encode(), hashlib.sha256).hexdigest()
    return f"t={timestamp},v1={digest}"


# --------------------------------------------------------------------- media


def _ffmpeg(*args: str, stdin: bytes | None = None) -> bytes:
    if shutil.which("ffmpeg") is None:
        raise RuntimeError("ffmpeg is not installed")
    result = subprocess.run(["ffmpeg", "-hide_banner", "-loglevel", "error", "-y", *args], input=stdin, capture_output=True)
    if result.returncode != 0:
        raise RuntimeError(f"ffmpeg failed: {result.stderr.decode(errors='replace').strip()[-400:]}")
    return result.stdout


def frame_count(mp4: Path) -> int:
    result = subprocess.run(
        ["ffprobe", "-v", "error", "-count_packets", "-select_streams", "v:0", "-show_entries", "stream=nb_read_packets", "-of", "csv=p=0", str(mp4)],
        capture_output=True,
        text=True,
    )
    if result.returncode != 0 or not result.stdout.strip().isdigit():
        raise RuntimeError(f"cannot read the clip's frames: {result.stderr.strip()[-200:]}")
    return int(result.stdout.strip())


def sample_indices(total: int, count: int = SAMPLED_FRAMES) -> list[int]:
    """`count` frame indices spread evenly from the first frame to the last."""
    if total <= 0:
        return []
    if total <= count:
        return list(range(total))
    return sorted({round(i * (total - 1) / (count - 1)) for i in range(count)})


def sample_frames(mp4: Path, count: int = SAMPLED_FRAMES) -> list[bytes]:
    """JPEGs of `count` frames spread across the clip, first and last included."""
    indices = sample_indices(frame_count(mp4), count)
    select = "+".join(f"eq(n\\,{index})" for index in indices)
    with tempfile.TemporaryDirectory() as folder:
        _ffmpeg("-i", str(mp4), "-vf", f"select={select}", "-fps_mode", "passthrough", "-q:v", "2", f"{folder}/frame_%02d.jpg")
        return [path.read_bytes() for path in sorted(Path(folder).glob("frame_*.jpg"))]


def poster_webp(mp4: Path, quality: int = 85) -> bytes:
    """The first frame as WebP: the poster the site shows before the clip plays."""
    png = _ffmpeg("-i", str(mp4), "-frames:v", "1", "-f", "image2pipe", "-c:v", "png", "-")
    out = io.BytesIO()
    Image.open(io.BytesIO(png)).convert("RGB").save(out, "WEBP", quality=quality, method=6)
    return out.getvalue()


def label(provenance: Provenance) -> str:
    """The plain-words disclosure in the MP4's own metadata."""
    made = f"{provenance.model}, {provenance.mode} mode" if provenance.mode else provenance.model
    return f"AI-generated by {provenance.generator} ({made}){f', {provenance.created_at}' if provenance.created_at else ''}"


def write_metadata(src: Path, dest: Path, provenance: Provenance) -> None:
    """Copy the clip with its disclosure in the container metadata; streams untouched, fast start kept."""
    _ffmpeg(
        "-i", str(src), "-map", "0", "-c", "copy",
        "-metadata", f"comment={label(provenance)}",
        "-metadata", f"description={label(provenance)}",
        "-metadata", f"encoder={provenance.generator}",
        "-movflags", "+faststart",
        str(dest),
    )  # fmt: skip


# ------------------------------------------------------- content credentials


# C2PA's ECDSA algorithms, by the curve they are defined on.
_ALG_BY_CURVE = {"secp256r1": "ES256", "secp384r1": "ES384", "secp521r1": "ES512"}


def signing_alg(key_pem: bytes) -> str:
    """The C2PA algorithm a PEM private key signs with, read off its curve.

    Hardcoding one meant a chain on another curve (ours moved from P-256 to
    P-384, and a bought one may use either) failed at the first clip instead of
    signing. Anything that is not an EC key on a C2PA curve is refused here.
    """
    from cryptography.hazmat.primitives import serialization
    from cryptography.hazmat.primitives.asymmetric import ec

    key = serialization.load_pem_private_key(key_pem, password=None)
    if not isinstance(key, ec.EllipticCurvePrivateKey) or key.curve.name not in _ALG_BY_CURVE:
        what = key.curve.name if isinstance(key, ec.EllipticCurvePrivateKey) else type(key).__name__
        raise ValueError(f"C2PA signing needs an EC key on P-256, P-384 or P-521, not {what}")
    return _ALG_BY_CURVE[key.curve.name]


class ContentCredentials:
    """Signs C2PA manifests into MP4s with one certificate chain (PEM, leaf first) and its key."""

    def __init__(self, chain_pem: bytes, key_pem: bytes):
        import c2pa

        self._c2pa = c2pa
        alg = getattr(c2pa.C2paSigningAlg, signing_alg(key_pem))
        self._signer = c2pa.Signer.from_info(c2pa.C2paSignerInfo(alg, chain_pem, key_pem, None))

    @classmethod
    def from_env(cls) -> ContentCredentials:
        """From C2PA_SIGNING_CHAIN and C2PA_SIGNING_KEY (a Modal secret). Missing is an error: every clip carries credentials."""
        chain, key = os.environ.get("C2PA_SIGNING_CHAIN"), os.environ.get("C2PA_SIGNING_KEY")
        if not chain or not key:
            raise RuntimeError("C2PA_SIGNING_CHAIN and C2PA_SIGNING_KEY are not set: clips cannot carry content credentials")
        return cls(chain.encode(), key.encode())

    @staticmethod
    def manifest(provenance: Provenance, title: str) -> dict[str, Any]:
        return {
            "claim_generator_info": [{"name": provenance.generator}],
            "title": title,
            "format": "video/mp4",
            "assertions": [
                {
                    "label": "c2pa.actions",
                    "data": {
                        "actions": [
                            {
                                "action": "c2pa.created",
                                "digitalSourceType": TRAINED_ALGORITHMIC_MEDIA,
                                "softwareAgent": {"name": f"{provenance.model} ({provenance.mode})" if provenance.mode else provenance.model},
                                **({"when": provenance.created_at} if provenance.created_at else {}),
                            }
                        ]
                    },
                }
            ],
        }

    def stamp(self, src: Path, dest: Path, provenance: Provenance, title: str) -> None:
        builder = self._c2pa.Builder(json.dumps(self.manifest(provenance, title)))
        with src.open("rb") as source, dest.open("w+b") as target:
            builder.sign(self._signer, "video/mp4", source, target)


def read_credentials(mp4: Path) -> dict[str, Any]:
    """The active C2PA manifest and its validation, for tests and checks."""
    import c2pa

    with mp4.open("rb") as stream:
        store = json.loads(c2pa.Reader("video/mp4", stream).json())
    return {
        "manifest": store["manifests"][store["active_manifest"]],
        "state": store.get("validation_state"),
        "status": [entry.get("code") for entry in store.get("validation_status", [])],
    }


# ----------------------------------------------------------------- delivery


Post = Callable[..., httpx.Response]


@dataclass
class Delivery:
    """How a serving app reaches the outside world; one per container."""

    callback_secret: str
    moderation_url: str
    moderation_token: str
    credentials: ContentCredentials | None
    http: httpx.Client

    @classmethod
    def from_env(cls) -> Delivery:
        return cls(
            callback_secret=os.environ["VIDEO_CALLBACK_SECRET"],
            moderation_url=os.environ["MODERATION_URL"].rstrip("/"),
            moderation_token=os.environ["MODERATION_TOKEN"],
            credentials=ContentCredentials.from_env(),
            http=httpx.Client(timeout=httpx.Timeout(120.0, connect=10.0)),
        )

    def check(self, frames: list[bytes]) -> dict[str, Any]:
        response = self.http.post(
            f"{self.moderation_url}/frames",
            headers={"Authorization": f"Bearer {self.moderation_token}"},
            json={"frames": [base64.b64encode(frame).decode() for frame in frames]},
        )
        response.raise_for_status()
        return response.json()

    def put(self, url: str, data: bytes, content_type: str) -> None:
        response = self.http.put(url, content=data, headers={"Content-Type": content_type})
        if response.status_code >= 300:
            raise RuntimeError(f"storage refused the upload: {response.status_code}")

    def call_back(self, submission: Submission, payload: dict[str, Any], attempts: int = 4) -> None:
        """POST the signed outcome; retried with backoff, since a lost callback costs the creator a wait."""
        body = json.dumps(payload, separators=(",", ":"))
        for attempt in range(attempts):
            try:
                response = self.http.post(
                    submission.callback_url,
                    content=body,
                    headers={"Content-Type": "application/json", SIGNATURE_HEADER: sign(body, self.callback_secret)},
                )
                if response.status_code < 500:
                    if response.status_code >= 300:
                        raise RuntimeError(f"the web app refused the callback: {response.status_code} {response.text[:200]}")
                    return
            except httpx.TransportError:
                pass
            if attempt < attempts - 1:
                time.sleep(2**attempt)
        raise RuntimeError("the web app could not be reached with the callback")

    def fail(self, submission: Submission, call_id: str, metrics: Metrics | None, error: str, code: str | None = None) -> None:
        """Report a clip that never reached `deliver` -- a crashed render, or a prompt the encoder would
        have cut (`code=PROMPT_TOO_LONG`), which must fail rather than render. Refunds the creator."""
        if code is not None and code not in CLIP_REFUSALS:
            raise ValueError(f"not a refusal the web app knows: {code}")
        payload: dict[str, Any] = {"jobId": submission.job_id, "callId": call_id, "outcome": "failed", "error": error[:300]}
        if metrics is not None:
            payload["metrics"] = metrics.to_json()
        if code is not None:
            payload["errorCode"] = code
        self.call_back(submission, payload)

    def deliver(self, submission: Submission, mp4: Path, metrics: Metrics, call_id: str) -> str:
        """Check, stamp, upload and report one rendered clip, calling back exactly once. Returns the outcome."""
        base = {"jobId": submission.job_id, "callId": call_id, "metrics": metrics.to_json()}
        try:
            payload = {**base, **self._finish(submission, mp4)}
        except Exception as error:  # noqa: BLE001 -- every failure after the render is reported, so the creator is refunded
            # The web app logs this and tells the creator only that the clip could not be made.
            payload = {**base, "outcome": "failed", "error": str(error)[:300]}
        self.call_back(submission, payload)
        return payload["outcome"]

    def _finish(self, submission: Submission, mp4: Path) -> dict[str, Any]:
        frames = sample_frames(mp4)
        if not frames:
            raise RuntimeError("the clip has no frames")
        try:
            verdict = self.check(frames)
        except (httpx.HTTPError, ValueError) as error:
            # Fail closed: a clip nobody could check is not delivered.
            raise RuntimeError(f"the output check could not run ({error.__class__.__name__})") from error
        moderation = {key: verdict[key] for key in ("classifier", "version", "scores") if key in verdict}
        if verdict.get("reason"):
            moderation["reason"] = verdict["reason"]
        if verdict.get("verdict") == "block":
            # Never uploaded: a withheld clip leaves nothing in storage.
            return {"outcome": "withheld", "moderation": moderation}

        with tempfile.TemporaryDirectory() as folder:
            labelled = Path(folder) / "labelled.mp4"
            write_metadata(mp4, labelled, submission.provenance)
            final = labelled
            if self.credentials is not None:
                final = Path(folder) / "clip.mp4"
                self.credentials.stamp(labelled, final, submission.provenance, f"{submission.job_id}.mp4")
            self.put(submission.poster_url, poster_webp(final), "image/webp")
            self.put(submission.clip_url, final.read_bytes(), "video/mp4")
        return {"outcome": "succeeded", "moderation": moderation}
