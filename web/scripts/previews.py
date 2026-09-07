"""Render one sample image per engine for the model cards.

    uv run --with pillow scripts/previews.py --url https://<app>.modal.run

Writes web/public/models/<variant-id>.jpg and prints the ids to paste into
WITH_PREVIEW in lib/models.ts.

Every engine gets the *same prompt at the same seed*. That is the whole point:
these variants differ only in the precision their weights are quantised to, so
rendering them from identical inputs turns the card grid into a visual argument
about what quantisation costs. Change the prompt if you like, but change it for
all of them or the comparison stops meaning anything.

Committed as static JPEGs rather than generated per request: a preview is the
same picture for everyone, forever, so paying a GPU for it on every page view
would be absurd, and a data URL would defeat CDN caching.

Engines with no bundle on the serving volume simply fail here and are skipped;
the card falls back to a tinted placeholder rather than a broken image.
"""

from __future__ import annotations

import argparse
import base64
import io
import json
import pathlib
import urllib.error
import urllib.request

PROMPT = "a lighthouse at dusk on a rocky coast, dramatic sky, long exposure"
NEGATIVE = "blurry, low quality, watermark"
SEED = 7
STEPS = 30
GUIDANCE = 6.5
SIZE = "1024x1024"          # the only shape these engines are built for

# Cards render at 176px, so 640 covers 2x displays with room to spare. Quality
# 82 is the usual point where JPEG artefacts stop being visible on photographic
# content; the files land around 60-90 KB each.
WIDTH = 640
QUALITY = 82

OUT = pathlib.Path(__file__).parent.parent / "public" / "models"


def post(url: str, payload: dict, timeout: int = 300) -> dict:
    request = urllib.request.Request(
        url,
        data=json.dumps(payload).encode(),
        headers={"Content-Type": "application/json"},
    )
    with urllib.request.urlopen(request, timeout=timeout) as response:
        return json.load(response)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--url", required=True, help="inference service base URL")
    args = parser.parse_args()
    base = args.url.rstrip("/")

    from PIL import Image

    with urllib.request.urlopen(f"{base}/variants", timeout=30) as response:
        variants = json.load(response)

    OUT.mkdir(parents=True, exist_ok=True)
    done: list[str] = []

    for variant in variants:
        vid = variant["id"]
        try:
            body = post(f"{base}/v1/images/generations", {
                "prompt": PROMPT, "model": vid, "negative_prompt": NEGATIVE,
                "size": SIZE, "steps": STEPS, "guidance": GUIDANCE,
                "seed": SEED, "n": 1, "response_format": "b64_json",
            })
        except urllib.error.HTTPError as error:
            detail = json.loads(error.read() or b"{}").get("detail", error.reason)
            print(f"  {vid:<12} skipped: {str(detail)[:80]}")
            continue

        raw = base64.b64decode(body["data"][0]["b64_json"])
        image = Image.open(io.BytesIO(raw)).convert("RGB")
        image = image.resize((WIDTH, round(WIDTH * image.height / image.width)), Image.LANCZOS)
        path = OUT / f"{vid}.jpg"
        image.save(path, "JPEG", quality=QUALITY, optimize=True, progressive=True)
        done.append(vid)
        print(f"  {vid:<12} {path.name}  {path.stat().st_size // 1024} KB")

    if done:
        listed = ", ".join(f'"{v}"' for v in done)
        print(f"\nPaste into WITH_PREVIEW in lib/models.ts:\n  {listed}")
    else:
        print("\nNo previews written -- no engine accepted a generation.")


if __name__ == "__main__":
    main()
