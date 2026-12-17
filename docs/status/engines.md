# Status: engines

Owner: engines track. Rewritten at the end of every owner session. Last: 2026-12-17 (bootstrap, built from code and git log).

## Shipped
- SDXL `fp16-base` + `int8-base` (ModelOpt SmoothQuant, adherence gate), 4 static shapes 1024x1024, 1344x768, 768x1344, 1536x640 (`pipelines/build_engines.py:59`, `serverless/modal_build.py::gate_variant`); metrics 2026-10-17 in `inference/variants.yaml`. Sold as Draft/Fast/Max.
- Upscale 2x on a Real-ESRGAN x2 engine (`serverless/modal_build.py::build_upscaler`, `inference/upscale.py`); TAESD step previews, SDXL only (`inference/previews.py`).
- FLUX.1-schnell `bf16-schnell` 1024 (+ `fp8-schnell`, slower on L40S): `inference/flux.yaml`, `serverless/modal_flux_app.py`; on sale as Sharp since 2026-10-17.
- FLUX.2-dev bf16 + fp8 (1.35x) on H200: `inference/flux2.yaml`, `serverless/modal_flux2_app.py`; off sale (non-commercial). On main its app is `min_containers=1` on an H200 (`:82`).
- Qwen-Image: Phase 0 only (`serverless/modal_qwen_build.py::qwen_config`, `docs/qwen-image-architecture.md`); no engine.
- SDXL and FLUX.1 apps scale to zero with CPU catalog functions (`serverless/modal_app.py:122`, `serverless/modal_flux_app.py:72`).
- Moderation: self-hosted CPU image check on Modal (`serverless/modal_moderation.py`, 2026-10-19).
- Video Phases 0-4 + transformer timing merged (PR #47, #54, #56): `inference/video_score.py`, `pipelines/model_probe.py`, `pipelines/video_engines.py`, `serverless/modal_{wan,hunyuan}_build.py`.
- Video result on main: FP8 vs verified-finite bf16 plans 1.199x Wan, 1.093x Hunyuan; TRT bf16 vs PyTorch 1.19x Wan; fp16 plans were 100% NaN and deleted (`docs/video-phase4-exports.md`).
- CPU checks 2026-12-17 on main: `pipelines/tests` 145 passed, `serverless/tests` 19 passed, ruff E4,E7,E9,F clean.

## In progress
- PR #58 `feat/video-phase0` (open, 18 commits, 2026-10-27 to 2026-10-29): Cinema T2V 1280x720 = Wan 2.2 A14B + Lightning Seko-V2.0 4-step, FP8 both experts, 47.8 s, $0.0531 a clip at $4/h (`inference/video.yaml`).
- Also on PR #58: async scale-to-zero H200 app `serverless/modal_video_app.py`, LoRA fuse guard, FLUX.2 `min_containers` 0 by env, attention discount in `docs/fp8-when-it-pays.md`.
- PR #58 CI red: Semgrep blocking at `serverless/modal_hunyuan_build.py:3328` (non-literal import), CI inference 3 torch-less fails in `inference/tests/test_trt_runtime.py`. Both also red on main (since 2026-10-27).
- Section 13 gate, Cinema T2V 1280x720 only: items 1 and 5 met; 3 partial (`p50_p95_clips`, `cold_start_seconds` null); 2 and 4 open. I2V, 720x1280, Quick absent.
- Hunyuan 1.5 FP8 plans built; owed mask-aware recalibration, and FP8 forces `pin_text` (no dynamic text axis).

## Blocked (on whom)
- Cinema launch: founder states the motion band (Seko-V2.0 -23.1% motion energy, t=-4.81) and does the by-eye review of seed 20261019 (`quality_gate: pending-founder`).
- PR #58 merge: founder review, after the CI fixes above.
- Async delivery: founder to create R2 and `VIDEO_CALLBACK_SECRET` secrets on Modal; the app writes to a Volume until then.
- Serving track: `web/lib/video/backend.ts` POSTs `{url}/submit` and GETs `/calls/{id}`; PR #58 exposes Modal functions only, id `cinema-t2v-720p` vs web `wan22-a14b-t2v-lightning`, and skips `inference/video_delivery.py` (moderation, C2PA, callback).
- Founder GPU green-light, per phase with estimate: p50/p95 over 10 clips, cold start, I2V, 720x1280, TI2V-5B, Hunyuan recalibration.
- Founder: Appendix A of `docs/video-launch-prompt.md` (serve, add TI2V-5B and I2V) never applied to `docs/video-engines-prompt.md`.

## Next three
1. Make PR #58 green on CPU (Semgrep finding; torch guard in `test_trt_runtime.py` with serving), then hand to the founder to merge.
2. Bring `serverless/modal_video_app.py` to the web contract (HTTP submit/status, 422 refusals, catalog ids) and deliver via `inference/video_delivery.py`; CPU tests with a fake render.
3. TI2V-5B Phase 0 on CPU (config, 1280x704x121 shapes, licence) plus the estimate for the one timed VAE decode that decides if Quick fits $0.025.

## Drift: docs vs code
- `docs/video-engines-prompt.md:134` says Phase 2 done, Phase 3+ awaits green-light; code: Phases 3-4 done on main (`docs/video-phase3-cheap-wins.md`, `docs/video-phase4-exports.md`), serving on PR #58.
- `docs/video-engines-prompt.md:38` says both Wan experts fit an H200 at 57.2 GB; code: TRT scratch 63.1 GiB/context, ~114 GiB shared (`docs/video-phase4-exports.md:1852`). Main.
- `docs/video-engines-prompt.md:205,214,528` say benchmark-only, T2V only, serving out of scope; code: `serverless/modal_video_app.py` serves (PR #58 only); Appendix A unapplied.
- `docs/video-launch-prompt.md:130` says Lightning 4-step projected 62 s, $0.068; code: measured Seko-V2.0 62.7 s $0.0696 PyTorch, 47.8 s $0.0531 FP8; V1.1 fails motion (PR #58 only).
- `docs/video-launch-prompt.md:840` says FP8 comes via ModelOpt's ONNX route; code: route closed, Q/DQ inserted by hand on the fp16 graph (`serverless/modal_wan_build.py::write_wan_fp8`), gated vs bf16 plans as fp16 plans are NaN. Main.
- `docs/video-launch-prompt.md:854` says Wan's floor unmeasured at any precision; code: 4-container bf16 floor, flicker +/-24% (`docs/wan22-architecture.md:357`; same doc :145). Main.
- `docs/video-launch-prompt.md:96` says Hunyuan 3,636 s/clip; code: trimmed 1,828.6 s, 64.0 GB (`docs/video-phase2-results.md:64`). Main.
- `docs/frontend-rebuild-prompt.md:27` says FLUX.1-schnell not on sale; code: Sharp mode on `bf16-schnell` (`web/lib/pricing/config.ts:98`). Main.
- `docs/frontend-rebuild-prompt.md:28-29` say 1024 only, no upscale, no previews; code: 4 SDXL shapes, Upscale 2x, TAESD previews (paths above). Main.
- `docs/frontend-rebuild-prompt.md:25` says warm GPUs, two Modal apps; code: SDXL/FLUX.1 `min_containers=0`, plus FLUX.2 and moderation apps. Main.
- `docs/frontend-rebuild-prompt.md:537-544` lists as open: wide profiles, FLUX on sale, previews, Upscale, `modal_media.py`, classifiers; code: all shipped (FLUX TAEF1 previews still not). Main.
- `README.md:30` says INT8/FP8 build as FP16 fallbacks; code: INT8 SmoothQuant gated and sold (`pipelines/build_engines.py:136`). Main.
- `README.md:289-293` says fp16 18.4 GB/7.8 it/s/98, int8 11.2/12.6/95; code: 12.4/12.3/100, 10.6/16.5/99 (`inference/variants.yaml`, 2026-10-17). Main.
- `README.md:86,123,267,383` say warm `min_containers=1`; code: 0 (`serverless/modal_app.py:122`; its docstring :4 also stale). Main.
- `README.md:364`, `pipelines/README.md:29` say `build_flow.py --sync` builds every variant; code: fp16 only (`pipelines/build_flow.py:102`). Main.
- `README.md:555` says run `serverless/plot_bench.py`; code: deleted 2026-08-03 (460c288). Main.
- `README.md:8,77` say SDXL only, FP16/INT8/FP8 x Base/LoRA; code: FLUX + video catalogs; `fp8-base`, `fp16-lora`, `fp8-lora` never built, 2026-07-13 placeholder metrics. Main.
- video-launch-prompt.md:980 cites the engine brief's "decision 8" for T2V first; it is decision 7 (E7 in `docs/decisions.md`).
- video-launch-prompt.md:84 says engine work lives on `feat/video-phase0`; Phases 0-4 merged via #47, #54, #56, only #58 remains.
- pipelines/README.md:3-7 the only place Hugging Face is used; code: FLUX and video build from HF in `serverless/modal_{flux,flux2,wan,hunyuan}_build.py`, and PR #58's video app runs diffusers at serve time.
- video-phase4-exports.md:1441 "FP8 does not pay on either video model", against its own correction at line 6 (fixed on PR #58).
