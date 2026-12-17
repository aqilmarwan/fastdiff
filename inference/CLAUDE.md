# inference: rules for this track (serving)

FastAPI serving app, deployed on Modal by the wrappers in `serverless/` (manually,
by the founder: `docs/RUNBOOK.md`). Engines are prebuilt TensorRT `.plan` files; no
Hugging Face or diffusers at serving time. Root `CLAUDE.md` has the cross-repo
rules. Several below read as bugs; **do not "fix" them.**

## TensorRT and the GPU
- `.plan` engines are device- and version-specific. `tensorrt==10.3.0` in
  `requirements-gpu.txt` must match the build-time TRT. Do not suggest bumps.
- Generations are serialized by the process-wide `_generating` lock in `main.py`,
  because the TRT execution context is single-threaded. Removing it is a
  correctness bug, not a perf win. It stays held until the worker thread returns,
  even when the client disconnects (`tests/test_cancellation.py`).
- LRU eviction (`pipelines.py`) must not bind the evicted bundle to a live local:
  `popitem` hands it back, and a live local keeps its engines on the card while the
  next one loads. `_free()` runs `gc.collect()` before `empty_cache()`.
- `trt_runtime.infer` moves feeds to the device as well as casting them, and checks
  `set_input_shape`'s return value. A CPU-resident timestep tensor caused a CUDA
  illegal memory access on FLUX.2. Scheduler outputs are Python floats: build
  tensors on the device.
- `warmup.py` derives the warm-up request from the catalog and returns `None`
  rather than guessing.

## Contracts
- The variant catalog is `variants.yaml` (plus `flux.yaml`, `flux2.yaml`). A
  quantised engine is listed only after passing its gate
  (`serverless/modal_build.py::gate_variant`); the UI never offers an engine that
  would fail.
- Every generation returns **measured** metrics: latency breakdown, steps/s, peak
  VRAM. Never a placeholder.
- Live previews (`previews.py`) are real TAESD decodes of the denoise, never a fake
  progress animation.
- Video serving meets `docs/video-serving.md`: `/submit` returns a `callId` at once
  and renders on the GPU's own time; both endpoints require the bearer token.
- **Prompt length: refuse, never truncate.** Count with the model's own tokenizer
  per text stream at `/submit`; over any max, 422 `prompt_too_long`
  (`video_delivery.refusal`). A prompt cut to fit would be billed for words the
  model never read.
- Clip delivery (`video_delivery.py`) encodes, stamps provenance (C2PA) and
  uploads to the presigned URLs it is given; its tests run the real encoder.

## Guard-rails and config
- `STUDIO_MAX_STEPS` and `STUDIO_MAX_DIM` (`config.py`) clamp steps and refuse
  oversize sides. CI does not pin them: a stale pin once made CI refuse a size
  production accepts. Tests that need a limit monkeypatch it (`tests/test_api.py`).
- `STUDIO_DEMO=true` forces the demo plane even with a GPU present. CI and
  local web development run on it.

## Verify
`ruff check .` from the repo root and `STUDIO_DEMO=true pytest inference -q` (needs
`ffmpeg`). For any change to output, decode the returned images or frames and
assert they are finite and non-constant. `/verify-serving` runs them.
