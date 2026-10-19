"""The moderation service on Modal: self-hosted image checks on CPU.

docs/video-launch-prompt.md, section 10 and decision 18; docs/moderation.md
for the models, their licences and the measurements behind the policy.

Checks an uploaded start image before it can be animated, and a finished
clip's sampled frames before it is delivered. Images are sent as base64 bytes,
never as URLs, so the service fetches nothing on anyone's behalf. Scales to
zero; every model is baked into the image at its pinned revision.

  # one-time: the token the web app and the GPU apps present
  modal secret create moderation-token MODERATION_TOKEN=$(openssl rand -hex 32)
  modal deploy serverless/modal_moderation.py
"""

import modal

APP_NAME = "fastdiff-moderation"
WEIGHTS = "/weights"

app = modal.App(APP_NAME)


def bake_weights() -> None:
    """Download every model at its pinned revision into the image."""
    import urllib.request
    from pathlib import Path

    from huggingface_hub import snapshot_download
    from moderation_policy import AGE_MODEL, FACE_MODEL, NSFW_MODEL

    for name, revision in (NSFW_MODEL, AGE_MODEL):
        snapshot_download(name, revision=revision, allow_patterns=["*.json", "*.txt", "*.safetensors"])
    Path(WEIGHTS).mkdir(parents=True, exist_ok=True)
    url = f"https://huggingface.co/{FACE_MODEL[0]}/resolve/{FACE_MODEL[1]}/{FACE_MODEL[2]}"
    urllib.request.urlretrieve(url, f"{WEIGHTS}/{FACE_MODEL[2]}")  # nosemgrep: python.lang.security.audit.dynamic-urllib-use-detected.dynamic-urllib-use-detected -- a pinned https URL built from constants


image = (
    modal.Image.debian_slim(python_version="3.12")
    .pip_install("torch==2.5.1", extra_index_url="https://download.pytorch.org/whl/cpu")
    .pip_install(
        "transformers==4.46.3",
        "huggingface_hub==0.26.2",
        "safetensors==0.4.5",
        "opencv-python-headless==4.10.0.84",
        "numpy<2.2",
        "pillow==11.0.0",
        "fastapi==0.115.5",
    )
    .add_local_python_source("moderation_policy", copy=True)
    .run_function(bake_weights)
    .add_local_python_source("moderation_service")
)


@app.cls(image=image, cpu=2, memory=4096, min_containers=0, scaledown_window=300, secrets=[modal.Secret.from_name("moderation-token")])
class Moderation:
    @modal.enter()
    def load(self) -> None:
        from pathlib import Path

        from moderation_service import Moderator

        self.moderator = Moderator(Path(WEIGHTS))

    @modal.asgi_app()
    def web(self):
        import base64
        import binascii
        import hmac
        import os

        from fastapi import FastAPI, HTTPException, Request
        from pydantic import BaseModel, Field, ValidationError

        from moderation_policy import NSFW_MODEL, POLICY_VERSION, frames_verdict, image_verdict

        api = FastAPI(title="moderation")
        token = os.environ["MODERATION_TOKEN"]

        class ImageBody(BaseModel):
            image: str = Field(max_length=20_000_000, description="Base64 image bytes")

        class FramesBody(BaseModel):
            frames: list[str] = Field(min_length=1, max_length=16)

        async def parse(request: Request, model):
            # Checked by hand rather than by FastAPI's signature inspection, which could
            # not resolve models defined in this function and read every body as a
            # missing query parameter (all requests 422).
            header = request.headers.get("authorization")
            if not header or not hmac.compare_digest(header, f"Bearer {token}"):
                raise HTTPException(401, "unauthorised")
            try:
                return model.model_validate(await request.json())
            except (ValidationError, ValueError) as error:
                raise HTTPException(400, "invalid body") from error

        def decode(value: str) -> bytes:
            try:
                return base64.b64decode(value, validate=True)
            except (binascii.Error, ValueError) as error:
                raise HTTPException(400, "not base64") from error

        def score(data: bytes):
            from PIL import UnidentifiedImageError

            try:
                return self.moderator.score(data)
            except (UnidentifiedImageError, OSError) as error:
                raise HTTPException(400, "not an image") from error

        def answer(verdict):
            return {
                "verdict": verdict.verdict,
                "reason": verdict.reason,
                "scores": verdict.scores,
                "classifier": NSFW_MODEL[0],
                "version": f"{NSFW_MODEL[1][:12]}+policy-{POLICY_VERSION}",
            }

        @api.get("/healthz")
        def healthz():
            return {"ok": True}

        @api.post("/image")
        async def check_image(request: Request):
            body = await parse(request, ImageBody)
            return answer(image_verdict(score(decode(body.image))))

        @api.post("/frames")
        async def check_frames(request: Request):
            body = await parse(request, FramesBody)
            return answer(frames_verdict([score(decode(frame)) for frame in body.frames]))

        return api
