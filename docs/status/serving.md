# Status: serving

Owner: serving track. Rewritten at the end of every owner session. Last: 2026-12-17 (bootstrap, built from code and git log).

## Shipped
- API `inference/main.py`: `GET /`, `/healthz`, `/variants`, `/gpu/metrics`; `POST /generate` (SSE), `/upscale` (SSE), `/v1/images/generations` (OpenAI shim, n=1, no stream). One generation at a time; the lock is held until the worker stops, even on cancel (fff5753, 2026-10-17).
- Catalogs: SDXL `variants.yaml` (5 ids), FLUX.1 `flux.yaml` (bf16/fp8-schnell), FLUX.2 `flux2.yaml` (bf16/fp8-flux2-dev, non-commercial); `STUDIO_CATALOGS` dispatches by architecture (`pipelines.py` `Registry`, 2026-09-08/09).
- CPU catalog app `catalog_app.py` (49accfe, 2026-10-17): `/variants` and `/healthz` without waking a scale-to-zero GPU app.
- SDXL four shapes 1024x1024, 1344x768, 768x1344, 1536x640 (`config.py:89`); `/variants` sizes come from bundle metadata; an over-limit side is refused, not clamped (`schemas.py:72`), 2026-10-16.
- Live TAESD previews, opt-in `preview: true`, SDXL TensorRT only (`previews.py`, c6b1c82, 2026-10-16).
- Upscale 2x: Real-ESRGAN x2plus, then optional tiled refine at default strength 0, SDXL only (`upscale.py`, `esrgan.py`, 8ec888e, 2026-10-17).
- Video GPU-side delivery `video_delivery.py` (#45, 2026-10-20): 8-frame moderation, metadata + C2PA, presigned PUTs, HMAC callback, `prompt_too_long` refusal; `c2pa_cert.py`. No app calls it yet.
- Video temporal harness `video_score.py` + `video_backends.py` (2026-10-19); `trt_runtime.py` shared scratch + `free_engines` for the two Wan experts (b57695a, 98aef65, 2026-10-26).
- Health, origin/main 1d6735b, 2026-12-17: `STUDIO_DEMO=true pytest inference -q` 130 passed with CI's dependencies plus CPU torch (CI itself lacks torch: 3 fail, fixed in PR #67); `ruff check inference` clean.
- CI `ci-inference.yml` RED on main since 75d7ea7 (2026-10-27): 3 tests in `tests/test_trt_runtime.py` import torch, which CI does not install. Green locally only because torch is present.

## In progress
- PR #58 `feat/video-phase0` (open, 18 commits, last push 2026-10-29, mergeable, checks red: CI inference torch tests + Semgrep scan). Adds `inference/video.yaml` (Cinema T2V 1280x720, Wan 2.2 A14B + Lightning Seko-V2.0, FP8, 4 steps, 47.8 s, $0.0531/clip, `quality_gate: pending-founder`) and `serverless/modal_video_app.py` (async `submit`/`status` Modal functions, H200 `min_containers=0`, CPU catalog). Commit 72cd4b2 says it is deployed; not verified.
- Same PR scales FLUX.2 to zero (`FASTDIFF_MIN_CONTAINERS`, default 0); commit 3822976 says the deployed FLUX.2 app already runs that branch code.
- `origin/pr-29` (PR #29, closed 2026-08-16): 3 inference refactors, superseded on main by 70e2c53, ad4d088, 20330ea. Deletable.

## Blocked (on whom)
- Video gate item 4 (motion band, by-eye review of gate clips): founder (`video.yaml` `quality_gate: pending-founder`).
- Video gate item 2 (presigned R2 URLs; Modal secrets `video-backend`, `video-callback`, `moderation-token`, `c2pa-signing`): founder; none provisioned per PR #58.
- I2V, 720x1280, Quick (TI2V-5B) engines; p50/p95 over 10 clips and cold start: engines track, each on a founder GPU green-light.
- PR #58 merge: founder review. Until it lands, a redeploy of FLUX.2 from main brings back a warm H200 (~$96/day, `serverless/modal_flux2_app.py:82`).

## Next three
1. Green CI inference: `pytest.importorskip("torch")` in the 3 torch tests of `inference/tests/test_trt_runtime.py` (or CPU torch in `ci-inference.yml`); unblocks main and PR #58.
2. Video HTTP layer in `inference/` (FastAPI, as `catalog_app.py`): `POST /submit` (Bearer, camelCase body, umT5 512-token count, 422 `prompt_too_long`, spawn) and `GET /calls/{id}`; render hands off to `video_delivery.Delivery`. CPU-testable; makes PR #58 match `web/lib/video/backend.ts`.
3. Video catalog through the shared schema: extend `schemas.Variant` (task, frames, fps, `textBudgets`, `available`) so `video.yaml` loads in `Registry`/`catalog_app.py`, and reconcile ids with `web/lib/pricing/video.ts`.

## Drift: docs vs code
- README.md:30 says INT8/FP8 are FP16 fallbacks with no distinct latency; code: int8-base is SmoothQuant at 16.5 vs 12.3 steps/s (`inference/variants.yaml:46,38,54`).
- README.md:86,123,267,383 and RUNBOOK.md:17,36,60 say warm L40S `min_containers=1`, RUNBOOK.md:37 `scaledown_window=300`; code: 0 and 600 (`serverless/modal_app.py:122,126`).
- README.md:185 says five endpoints; code: also `POST /upscale`, `GET /` and SSE `preview` events (`inference/main.py:115,231`, `inference/schemas.py:69`).
- README.md:289-293 variant table (fp16 18.4 GB/7.8 it/s/98; int8 11.2/12.6/95 "calibration WIP"); code: 12.4/12.3/100 and 10.6/16.5/99 (`inference/variants.yaml:36-56`).
- README.md:401 says serving pins L40S; code: FLUX.2 runs on H200 (`serverless/modal_flux2_app.py:80`); README omits the FLUX catalogs.
- RUNBOOK.md:15-16,67 one app, one endpoint; code: web needs `generate|catalog` URL pairs (`serverless/modal_app.py::catalog`), plus `fastdiff-flux-inference`, `fastdiff-flux2-inference`.
- RUNBOOK.md:161 says `.github/workflows/ci.yml` is tests-only; code: no ci.yml; `ci-inference.yml`, `ci-python.yml`, `ci-web.yml`.
- video-serving.md:10 says a serving app calls `video_delivery.py`; code: PR #58 `serverless/modal_video_app.py` never imports it (no moderation, C2PA, callback).
- video-serving.md:15,18,94 and video-operations.md:27 say HTTP `POST /submit`, `GET /calls/{callId}` with Bearer; code: PR #58 `submit`/`status` are plain Modal functions, no route, no token (`modal_video_app.py:361,372`).
- video-serving.md:20-35 camelCase body, reply `{callId}`; code: snake_case kwargs (`job_id`, `put_url`, ...), reply `{job_id, call_id, variant, state}` (PR #58).
- video-serving.md:25 variantId `wan22-a14b-t2v-lightning` (as web expects); code: `cinema-t2v-720p` (PR #58 `inference/video.yaml`).
- video-serving.md:44,51 count tokens at submit, refuse 422; code: PR #58 `submit` counts nothing.
- video-serving.md:59-80 catalog carries `textBudgets` from `inference/schemas.py`; code: no `textBudgets` anywhere (`inference/schemas.py:33-51`).
- frontend-rebuild-prompt.md:28,56 1024x1024 only; code: SDXL serves 4 shapes (`inference/config.py:89`).
- frontend-rebuild-prompt.md:29,57,58 no VAE encoder, upscale or previews; code: `POST /upscale` and TAESD previews (`inference/upscale.py`, `inference/previews.py`).
- frontend-rebuild-prompt.md:25,59 warm GPUs, two apps; code: scale to zero, three image apps + CPU catalogs (`serverless/modal_flux2_app.py`).
- frontend-rebuild-prompt.md:542 `/variants` reports available, sizes, features; code: sizes only (`inference/schemas.py:51`).
- video-launch-prompt.md:20 Status "Not started"; code: `inference/video_delivery.py` merged (#45, 2026-10-20), Cinema T2V app in PR #58.
- video-launch-prompt.md:64 every Modal app has a CPU catalog, scale-to-zero; code: FLUX.2 has no catalog and main keeps `min_containers=1` (`serverless/modal_flux2_app.py:82`).
- frontend-rebuild-prompt.md:26 says SDXL engines are fp16-base, int8-base; code: `/variants` serves 5 SDXL ids (also fp8-base, fp16-lora, fp8-lora) with no availability flag. video-launch-prompt.md:99 says "benchmark first, serve later"; PR #58 serves.
- video-serving.md:97 states running/finished/failed/404, :139-146 four Modal secrets, :154 ffmpeg and `requirements-video.txt`; PR #58: succeeded/running/failed and never 404, only `huggingface-secret`, only imageio-ffmpeg.
- video-launch-prompt.md:228,555 "C2PA unsigned at launch"; code signs with a self-made cert when `C2PA_SIGNING_*` is set (`inference/video_delivery.py:221-265`): wording, not behaviour.
- PR #58 `inference/video.yaml` says serve with `STUDIO_CATALOGS=inference/video.yaml`, but `Registry` raises `KeyError: 'style'` on it (reproduced). Docstrings: `serverless/modal_app.py:4` says `min_containers=1`; `inference/main.py:3-11` "exactly the two endpoints", "Kubernetes".
