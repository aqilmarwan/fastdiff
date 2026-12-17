# pipelines: rules for this track (engines)

Offline engine builds: quantisation (ModelOpt), ONNX export, calibration, TensorRT
builds, the adherence gate, model probes. GPU only for real builds; everything
importable and testable on CPU. Root `CLAUDE.md` has the cross-repo rules. Several
below read as bugs; **do not "fix" them.**

## Quantisation
- **Only the UNet (or the video transformer) is quantised.** The VAE and text
  encoders stay FP16/bf16 deliberately. Quantising the convs, embeddings or norms
  renders solid black rather than failing loudly.
- SDXL INT8 is built with **SmoothQuant**. The first INT8 engine was fast, finite
  and wrong: it lost the subject of most prompts while scoring respectably
  (`docs/int8-prompt-adherence.md`). That is why the gate exists.
- FP8 pays according to the share of **weight** the high-precision keep-list
  excludes, not the card (`docs/fp8-when-it-pays.md`). A plan-size ratio near 1.0
  is the warning sign.
- `flux_engines.disable_fp8_on_fragile_layers` refuses to run when the keep-list
  matches fewer than `min_expected` layers, and warns (`model_probe.keep_list_warning`)
  when it covers a large parameter share. Keep both checks.

## The gate
- No engine reaches serving without passing its gate: SDXL through
  `adherence.py` and `serverless/modal_build.py::gate_variant` (CLIP within 1 point
  of fp16 on held-out prompts, and faster than fp16); video through the temporal
  harness (`inference/video_score.py`) against measured bf16 reference runs.
- Calibration prompts and scoring prompts must be **disjoint**, asserted by a test.
  No such test exists yet: the next change to a calibration or scoring set adds it.
  Both FLUX catalogs overlapped them, which flatters FP8.
- A metric that cannot be floored is reported as unfloored and **fails**, rather
  than passing by omission. `pixel_delta` is reported for video, never judged.

## Engineering patterns already paid for
- Heavy imports (torch, diffusers, tensorrt, modelopt) are lazy, inside functions,
  so the modules import on a laptop and in CI.
- One spec object per model family (`FluxSpec` pattern in `flux_engines.py`),
  generalised rather than forked per model.
- Write `dims.json` **before** an expensive export: a 64 GB export that dies
  afterwards costs the whole run.
- bf16 export uses the dynamo exporter; FP8 export pins `dynamo=False`, because
  dynamo raises `ConversionError` on ModelOpt Q/DQ.
- Strongly-typed FP8 plans are built **before** any weakly-typed plan in the same
  process, or the builder refuses "INT8 and FP8 together" on a network with no
  INT8 tensors (`only` parameter in `serverless/modal_flux2_build.py`).
- Measurements are pre-registered: write the prediction down before the GPU run,
  and say so when it is falsified.

## Money
- **No GPU run without the founder's approved budget**, per phase, with a written
  estimate first. Agents never `modal run`.
- Re-check a video model for a newer point release before downloading weights, and
  never bring up a different checkpoint than the docs and catalogs name.
- Licences go in the repo and the catalog.

## Verify
`ruff check .` from the repo root, and `pytest pipelines/tests -q` with CPU torch
(most tests import torch; CI does not run them yet). GPU steps: print the cost
estimate and stop. `/verify-engines` runs them.
