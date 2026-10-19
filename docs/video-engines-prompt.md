# Video engines: master prompt

> Hand this whole file to Claude Code at the repo root. It is written to be executed, not
> skimmed. Section 2 is locked and must not be re-litigated. Every phase in sections 4 to 11
> has an acceptance gate you must meet before moving on, and a stop-and-report condition.
>
> Drafted 2026-10-19 from the two FLUX bring-ups, `docs/fp8-when-it-pays.md`, a survey of the
> October 2026 open-weight video landscape, and two rounds of direction-setting with the
> founder.
>
> **Nothing in this file runs on a GPU until the founder green-lights spend.** That was an
> explicit decision, not an oversight. Phases 0 and 1 are CPU-only and may proceed; every
> later phase must be costed and approved first.

---

## Status

**Phase 0 is complete, 2026-10-19.** No GPU was used and no weights were
downloaded. Findings in `docs/wan22-architecture.md` and
`docs/hunyuan15-architecture.md`; the method and the anchor table in
`docs/fp8-when-it-pays.md`.

The headline: **the two models land on opposite sides of the FP8 question, and
the prediction is on record before any build.** Wan 2.2 holds 1.6% of its weight
out of FP8 and sits where FLUX.2 did; HunyuanVideo 1.5 holds 33.1% out under a
FLUX-style keep-list and sits worse than FLUX.1 did. Phase 0 also moved work out
of the later phases:

- The FP8 share and the plan-size floor are computable from config files alone
  (`pipelines/model_probe.py`), so section 8.5's gate can be checked before the
  export rather than after the build.
- The keep-list parameter-share guard section 8.4 asks for exists and is tested,
  as `keep_list_warning`. It fires on Hunyuan's conservative keep-list.
- Wan's two experts have **identical configs**, so section 8.2 needs one ONNX
  export and two builds rather than two of everything. The expert switch is a
  fixed timestep threshold, so it is known before denoising starts.
- Both Wan experts fit one H200 at bf16 (57.2 GB of 141 GB), which lowers the
  residency risk in section 14.2 without removing it.
- HunyuanVideo 1.5's distilled checkpoints are **official releases**, so Phase 3
  is a download rather than a hunt. But there is no `720p_t2v_distilled`, so at
  the target envelope the distilled comparison is confounded by resolution, and
  section 7 has to say which way it chose.
- Both models run true CFG as two separate batch-1 forwards, so section 8.3's
  unconditional-coverage question applies to both and batch stays 1.

**Phase 1 is complete, 2026-10-19,** also with no GPU. `inference/video_score.py`
holds the metrics and the verdict in plain numpy; `inference/video_backends.py`
holds clip loading, optical flow and CLIP, plus a CLI that scores a candidate
against a set of reference runs. 25 tests, and the acceptance gate runs end to
end on real frame directories with Farneback flow on a laptop.

What it establishes, and what it cost to get right:

- **Warp residual does the job the image path has no metric for.** On synthetic
  clips, a naive frame difference rates a cleanly *moving* clip as more changed
  (36.3) than a *flickering* one (22.8), so it would rank the healthy clip worse.
  The warp residual scores them 0.000 and 21.8.
- **The tolerance is a t-based prediction interval, after two wrong answers.**
  Using the observed range of the reference runs rejected clean reruns outright;
  a flat three sigma still rejected 3 in 30. `t(n-1) * s * sqrt(1 + 1/n)` gives
  **0 false failures in 30 and 0 missed injections in 120**, at four, six and
  eight reference runs, down to a flicker amplitude equal to the run-to-run
  noise.
- **Four reference runs is the minimum,** because pixel delta is measured against
  the first run and so yields only n-1 samples. A metric that cannot be floored
  is reported as unfloored and **fails**, rather than passing by omission.
- Section 5.1's "VBench subset" is **not** implemented and is not claimed. VBench
  numbers need its own package, DINO and an interpolation model; what exists here
  is four metrics of our own with stated definitions. Calling a proxy by a
  benchmark's name would make the catalogs unreadable against published figures.

**Phase 2 is substantially complete, 2026-10-19,** on a single H200. Two of
Phase 0's written-down predictions are falsified, which is what pre-registering
them was for:

- **The measured noise floor is exactly zero.** Four identical bf16 Hunyuan runs
  produce byte-identical PNGs - one checksum across four runs. Section 5's
  premise, that attention kernels scatter run to run, is false here. That is the
  strongest possible footing for an FP8 claim and it breaks the gate, because a
  zero tolerance fails a one-bit difference. The replacement is `widen_floor`:
  take the tolerance from a change known not to matter, measured, rather than
  from an invented epsilon.
- **Wan's expert split is 30/70, not the predicted 12/88.** The prediction forgot
  the scheduler's flow shift. The closed form now in `model_probe.py` reproduces
  the scheduler exactly and returns the wrong answer at shift 1.0, which pins the
  error. Both experts must now be quantised; leaving the high-noise one in bf16
  caps any speed-up at 1.43x.
- **Decision 3 is wrong about the VAE on latency and right on memory.** The 3D
  decoder is 0.6% of wall clock at 720p, so it is not worth an engine - but it
  OOMs at 145.7 GB on the locked 121-frame envelope, and tiling cuts that to
  17.7 GB. Tiling is a precondition of the envelope, not an option.
- **Hunyuan renders at shift 7.0, not 9.0,** settled by measurement and by
  looking at the frames, as section 4 insisted rather than guessed.
- `motion_energy` is new, because three temporal metrics all improve when a clip
  merely moves less and none of them could be read without it.

Both models have a measured envelope render, in `docs/video-phase2-results.md`,
and chasing the gap between them produced the two results that matter most.

**1. A 2.00x speed-up that is not quantisation at all.** At the envelope the two
transformers do the same arithmetic within 6% and HunyuanVideo 1.5 took 3.7x as
long, at 17% of an H200 against Wan's 54%. The cause was padded text: the prompt
is about 19 tokens, the stream is padded to 1,985, and that padding forces a
dense `[1, 1, 113585, 113585]` boolean mask - 12.45 GB, built once per attention
call, 54 layers deep - which drops the call off the flash path. Trimming the
padding is arithmetic-exact to **8.87e-06 relative, 450x below bf16 epsilon**,
and takes the clip from 3650.7 s to **1828.6 s** with peak VRAM from 88.4 GB to
64.0. Larger than the best FP8 result this repo has ever measured, and
distillation has not been tried yet. **Section 7's instinct to measure the cheap
wins before quantising was right, and underestimated how cheap they are.**

**2. Pixel-level comparison cannot judge video quality, measured.** The trim
above is provably the same arithmetic per attention call, exact to 450x below
bf16 epsilon, and the finished clip differs by **4.27% at 8 steps and 7.14% at
50**. `pixel_delta` is now reported and never judged. Section 5's design rests
on this argument and it is no longer theoretical.

It also leaves Phase 2 with one unresolved question that gates adopting the
trim: in both experiments the trimmed clip is **stiller** - motion energy down
10-15%, every temporal metric with it. Two samples agreeing is weak evidence,
but they span a 6x change in step count, and a systematically stiller model
would be a real regression. Settling it needs several renders each way compared
as distributions, which Phase 3 should do before building on the trim. The speed
result does not depend on it.

A third result constrains what the catalog can claim. Reproducibility is **not**
a property of the model: Hunyuan is byte-identical across containers, Wan is not
- three containers of four reproduce and one diverges by 9.885 of 255. Wan's
flicker gate is consequently **+/- 24% against Hunyuan's +/- 0.17%**, 140x wider,
so a 5% flicker regression would sit inside Wan's own bf16 floor. Either that
divergence is pinned or Wan's FP8 verdict has to be a coarse one.

Phase 2 is complete. Phase 3 onwards needs a green-light, and section 7 should
be re-read first: the cheap wins are cheaper than it assumed and the measurement
rules it hands to Phase 4 have changed.

---

## 0. Your role and the mission

You are extending this repo's quantised-inference work from images to video. Four
architectures have been through it already (SDXL, FLUX.1-schnell, FLUX.2-dev, and Qwen-Image
at Phase 0). Each one taught the repo something that is now written down, and your first
obligation is to not relearn any of it the expensive way.

The mission is **a defensible answer to "does FP8 pay on video, and where"**, with engines and
measurements good enough to serve from afterwards. Not a demo. The repo's credibility rests on
the fact that its published numbers have survived being attacked, including by itself: the
headline claim that Hopper's FP8 units explain FLUX.2's win was written down, tested, and
disproved by the same author. Hold that standard.

---

## 1. The two models, and why these two

### 1.1 Wan 2.2 T2V-A14B (Alibaba) - the primary

- **Licence: Apache-2.0.** The only current leader with no revenue ceiling and no MAU
  ceiling. Centshot is a paid product, so LTX-2.x Community (free under $10M revenue) and
  Tencent Community (under 100M MAU) are deferred constraints rather than absent ones.
  Wan has neither.
- **Mixture of experts.** A high-noise and a low-noise 14B expert, swapped at a sigma
  boundary, roughly 27B total with 14B active. This is the first model in the repo that is
  **two transformers**, which means two ONNX exports, two plans, and a residency problem
  that is probably harder than the latency problem. The LRU eviction bug fixed in
  `inference/pipelines.py` was found with one 64 GB bundle; this is two.
- **A falsifiable FP8 prediction is available before any build.** Wan's per-block modulation
  is believed to be a small `nn.Parameter(1, 6, dim)` with a time projection shared across
  blocks. If that holds, the keep-list costs almost no weight and this is FLUX.2's regime,
  so FP8 should pay. **Verify in Phase 0. Do not assume it.**

### 1.2 HunyuanVideo 1.5 (Tencent, ~8.3B) - the one that makes the work tractable

- **Size is the point.** It is the only top-tier video model where the bf16 transformer, a
  3D VAE and an LLM text encoder plausibly fit one H200 *with TensorRT build workspace left
  over*. The FLUX.2 FP8 export OOMed an H200 twice and had to be traced on CPU; an 8.3B
  model keeps the loop in hours instead of days.
- **Architecturally the contrast case.** MMDiT, dual-stream into single-stream, the FLUX.1
  family. If its modulation is per-block (`img_mod` / `txt_mod` per block, as Qwen-Image's
  is), the keep-list framework predicts the *bad* regime, and the pairing yields one model
  from each regime instead of two from the same one.
- **Licence: Tencent Community, commercial use under 100M MAU.** Usable, but it is a
  condition and must be recorded in the repo and surfaced in the catalog, the way FLUX.2-dev's
  non-commercial licence is.

### 1.3 Considered and not chosen

- **LTX-2.5 (22B, Lightricks).** Arguably the strongest model available, with synced audio
  and 4K. Rejected for this bring-up because it already ships an FP8 path and distilled
  few-step sampling, so our PTQ has the least headroom to add; audio doubles the engine
  surface; and the $10M revenue cap is a live business constraint. It is the right external
  baseline to measure against later, not the right thing to bring up.
- **MiniMax H3.** Licence excludes the US, EU, UK and South Korea. Unusable.
- **Veo, Sora, Kling, Seedance.** API-only, no weights, ruled out for the same reason
  FLUX 3 was.

---

## 2. Locked decisions

Decided with the founder on 2026-10-19. Do not reopen these.

1. **Models:** Wan 2.2 T2V-A14B and HunyuanVideo 1.5.
2. **Deliverable:** benchmark first, serve later. Engines and measurements are the product of
   this work; the serving app is a separate, later green-light.
3. **Quantisation scope:** transformer **and** 3D VAE decoder. The text encoder stays bf16.
4. **Target envelope:** 720p, 5 seconds, single H200. Tiling and offload are allowed to get
   there; dropping to 480p to make it easy is not.
5. **The temporal quality harness is a prerequisite, not a follow-up.** No FP8 engine is
   built before the harness exists and its noise floor is measured.
6. **The cheap wins are measured before PTQ.** Step distillation and caching get benchmarked
   on bf16 first. If they dominate, the quantisation target changes and the docs say so.
7. **T2V only for now.** I2V comes after the quantisation result is known.
8. **No GPU spend without an explicit green-light,** per phase, with an estimate first.

---

## 3. What already exists, and must be reused rather than rebuilt

Read these before writing anything. Each one is a bug that has already been paid for.

| Where | What it gives you |
|---|---|
| `pipelines/flux_engines.py` | The `FluxSpec` dataclass pattern: one spec object carries patching, latent channels, profiles, input names. Generalise it to a video spec (frames axis, temporal compression). Do **not** fork it per model. |
| `docs/fp8-when-it-pays.md` | The central result: FP8's payoff is set by the fraction of **weight** the high-precision keep-list excludes, not by the card. Plan-size ratio near 1.0 is the warning sign (0.82 bad, 0.51 good). FP8 tensor share is necessary but not sufficient. |
| `pipelines/flux_engines.py::disable_fp8_on_fragile_layers` | Keep-list application with `min_expected`, which refuses to run when the list matches too little. The doc notes it should **also** warn when the list covers a large share of parameters. Implement that here. |
| `serverless/modal_flux2_build.py::build_flux2_engine` | Strongly-typed FP8 plans must be built **before** any weakly-typed plan in the same process, or the builder reports "INT8 mode and FP8 mode aren't allowed to be enabled together" on a network with zero INT8 tensors. Keep the `only` parameter pattern. |
| `inference/pipelines.py` | LRU eviction must not bind the evicted bundle to a live local (`evicted_id, _ = popitem(...)` kept engines alive through `_free()`). `_free()` does `gc.collect()` before `empty_cache()`. |
| `inference/trt_runtime.py::infer` | Feeds are moved to device as well as cast, and `set_input_shape`'s return value is checked. A CPU-resident timestep tensor was one of the two causes of a CUDA illegal memory access on FLUX.2. Scheduler outputs are Python floats; build tensors on device. |
| `serverless/modal_flux2_build.py::export_flux2_onnx` | `dims.json` is written **before** the expensive export, because a 64 GB export that dies afterwards costs the whole run. The bf16 path uses the dynamo exporter; FP8 must pin `dynamo=False` because dynamo raises `ConversionError` on ModelOpt Q/DQ, which is why FP8 export needs a CPU trace. |
| `inference/warmup.py` | Shared warm-up request derived from the catalog, returning `None` rather than guessing. |
| `serverless/modal_qwen_build.py` | The Phase 0 template: `qwen_config` reads shape off config files with no weight download, materialises the transformer on the meta device for a parameter count, and prints collapsed module name shapes. Copy this shape. |
| `docs/int8-prompt-adherence.md`, `pipelines/adherence.py` | Why a quality gate exists at all: the first INT8 SDXL engine lost the subject of most prompts while scoring respectably. |

**Known flaw you must not repeat.** In both FLUX catalogs the calibration prompt set and the
scoring prompt set overlap, which flatters FP8. The video scoring set must be disjoint from
the calibration set, and that must be asserted by a test, not by discipline.

---

## 4. Phase 0: read the models, assume nothing (CPU only, approved)

Cost: near zero, no weights downloaded. This phase may proceed without further approval.

Write `serverless/modal_wan_build.py::wan_config` and
`serverless/modal_hunyuan_build.py::hunyuan_config` on the model of `qwen_config`. Both
FLUX bring-ups had every expensive failure traced to a shape or a constant that nobody had
read, and each of those failures rendered a plausible image rather than raising.

### 4.1 Questions Wan 2.2 must answer

- The MoE switch: what config key sets the expert boundary, is it a sigma threshold or a
  step index, and does it depend on the step count (FLUX.2's `compute_empirical_mu` did).
- Whether the two experts are architecturally identical. If they are, one ONNX export and
  two weight sets; if not, two of everything.
- Modulation: is it a per-block `nn.Parameter` plus a shared time projection, or per-block
  linear layers. **This single answer decides the FP8 prediction.**
- Text encoder: which umT5 variant, hidden size, whether a mask travels with the embeddings,
  and whether there is a pooled projection.
- Attention shape: cross-attention against a joint sequence, and whether text and image
  share a RoPE space.
- Frame conventions: the valid frame counts (likely 4n+1), fps, and how 5 seconds at 720p
  maps to a latent shape.
- VAE: compression ratios on all three axes, latent channel count, and whether normalisation
  is two scalars (FLUX.1), BatchNorm buffers (FLUX.2), or per-channel lists (Qwen-Image).
  A fourth convention is entirely possible.
- CFG: true CFG with two forwards, or a guidance embedding.
- Scheduler: flow matching with what shift, and whether shift depends on resolution or
  step count.

### 4.2 Questions HunyuanVideo 1.5 must answer

- Double-stream and single-stream block counts, and whether modulation is per-block.
- Text encoder: which LLM, which hidden layer is read, what chat template is applied, and
  how many template tokens are dropped from the front. FLUX.2 needed three specific hidden
  layers and a chat template, neither guessable, and transformers 5.x silently dropped
  `padding` and `max_length` through `apply_chat_template`, which produced a wrong
  conditioning length and a CUDA fault rather than an error.
- Whether a pooled CLIP embedding is also required.
- Guidance: embedded, distilled, or true CFG.
- Any sparse or sliding-window attention the model ships, since that changes both the ONNX
  graph and what TensorRT can fuse.
- VAE compression, latent channels, normalisation convention.

### 4.3 Acceptance gate

- `docs/wan22-architecture.md` and `docs/hunyuan15-architecture.md` exist, each stating every
  answer above with the config key or source line it came from, and marking anything still
  unknown as unknown.
- Each doc records, **in writing and before any engine exists**, a prediction of:
  - the plan-size ratio band (near 0.8 or near 0.5),
  - whether FP8 is expected faster or slower than bf16 on an H200,
  - the reasoning, in terms of the keep-list's parameter share.
- Both licences are recorded with their exact conditions.

**Stop and report if** either model's modulation structure cannot be determined from source.
That answer is the whole prediction, and guessing it defeats the purpose of the phase.

---

## 5. Phase 1: the quality harness, before any quantisation (CPU work, GPU for the noise floor)

This phase exists because **the repo's current quality metric cannot do this job.** CLIP has
saturated: bf16 and FP8 FLUX.2 both score 100, leaving mean pixel delta as the only signal
that anything changed. Video's characteristic quantisation damage is temporal - flicker,
colour drift, identity collapse across frames - and no per-frame metric can see any of it.

### 5.1 What to build

`inference/video_score.py`, with four layers:

1. **Fixed-seed mean pixel delta** against the bf16 reference. Carried over from the image
   path. Cheap, sensitive to everything, interpretable as nothing.
2. **Per-frame CLIP** against the prompt, reported as mean and minimum across frames. The
   minimum is the interesting one: adherence collapse usually starts in a few frames.
3. **Warped-frame LPIPS.** Estimate optical flow between consecutive frames, warp frame *t*
   onto *t+1*, and measure perceptual distance on the warped pair. This is the flicker
   detector, and it is the metric the image path has no analogue for.
4. **A VBench subset**, not the full suite: subject consistency, background consistency,
   motion smoothness, temporal flickering. Enough to be comparable with published numbers,
   small enough to run per build.

### 5.2 The noise floor, which both FLUX catalogs skipped

Before any FP8 engine exists, run the harness **bf16 against bf16**: same prompt, same seed,
two separate runs, and also same prompt with adjacent seeds. Record the spread of every
metric. **Any FP8 delta inside that spread is not a result,** and saying so in the docs is
worth more than a favourable number. Non-determinism in attention kernels and tiled VAE
decode means this floor will not be zero.

### 5.3 Prompt sets

- A **calibration set** and a **scoring set** that are disjoint, with a test asserting it.
- Motion-bearing prompts: subject motion, camera motion, both together.
- A static-scene control, so that a model that simply stops moving under quantisation is
  visibly distinguishable from one that stays faithful.
- Hard cases for temporal coherence: a face held across the clip, repeating texture, a
  rigid object rotating.

### 5.4 Acceptance gate

- The harness runs end to end on a pair of pre-rendered clips with no GPU.
- Unit tests cover each metric, including a synthetic clip with injected flicker that the
  warped-LPIPS metric is verified to catch, and a verified-failing test for each (the repo's
  standard: tests must be shown to fail against the pre-fix code).
- The measured noise floor is written into both architecture docs.

**Stop and report if** the noise floor is wide enough to swamp the effect size you expect
from FP8. That is a result about the method, and it changes the plan rather than being
worked around.

---

## 6. Phase 2: bf16 reference in torch (needs green-light)

Get one correct 720p, 5 second render out of diffusers for each model on an H200, before any
ONNX exists. Estimate the cost of this phase and get approval first.

Record, per model:

- step latency, and total denoise time,
- **VAE decode latency as a share of the total.** This number is the justification for
  Phase 6 existing at all. On images it was negligible; on video it may dominate.
- peak VRAM, with the breakdown across transformer, encoder and VAE,
- whether 720p x 121 frames decodes at all without tiling, and if tiling is needed, whether
  seams are visible,
- for Wan, the VRAM cost of holding both experts versus swapping them per step.

### 6.1 Acceptance gate

- A watchable 5 second clip from each model, scored by the Phase 1 harness, with the noise
  floor alongside it.
- The latency and VRAM table in each architecture doc.

**Stop and report if** 720p x 5s bf16 does not fit a single H200 even with tiling and
offload. The envelope was a founder decision and changing it is a founder decision.

---

## 7. Phase 3: the cheap wins, measured before PTQ (needs green-light)

Quantisation competes with two things that cost nothing to try, and on video both of them
report larger wins than FP8 does. Measuring them first is the difference between an honest
plan and a plan that optimises the wrong axis.

1. **Step-distilled variants.** Wan lightning LoRAs, Hunyuan's distilled checkpoint if it
   ships one. Record steps, latency and full harness score against the undistilled bf16.
2. **Caching.** TeaCache or first-block caching, with a threshold sweep. Record latency and
   harness score at each threshold. These skip transformer calls entirely, which is
   categorically a bigger lever than making each call cheaper.
3. **Attention backend.** FlashAttention-3 against whatever the reference uses, plus any
   sparse attention the model ships.

### 7.1 The decision point

Write the comparison table into both docs, then decide **in writing**:

- If distillation gives, say, 6x at acceptable quality, then **FP8 is quantising the
  distilled model**, not the base one, and the catalogs need a note that the numbers are not
  comparable with the FLUX entries.
- If caching gives 1.8x for free and FP8 gives 1.3x for a 30 GB plan and a day of builds,
  say that plainly in `docs/fp8-when-it-pays.md`. The repo's value is that it publishes the
  negative results.

**Stop and report** at this decision point regardless of the outcome. It changes what the
remaining phases quantise.

---

## 8. Phase 4: transformer ONNX exports (needs green-light)

Follow `export_flux2_onnx`'s discipline exactly:

- `dims.json` written **before** the export.
- bf16 uses the dynamo exporter, which traces over FakeTensors so export cost is roughly
  weights only.
- FP8 pins `dynamo=False`, because dynamo raises `ConversionError` on ModelOpt Q/DQ. The
  legacy exporter retains activations, so **calibrate on GPU, then move the model to CPU for
  the trace.** This is what made the FLUX.2 FP8 export possible at all.
- ModelOpt FP8 quantizers have no ONNX representation, so the existing 127/448 amax rescale
  into INT8 Q/DQ with an E4M3 zero-point rewrite applies unchanged. Reuse it.

### 8.1 The frames axis

Decide once, and record the reasoning: **frame count fixed per engine, or in the TensorRT
optimisation profile.** A profile over the time axis changes workspace size and kernel
selection, and a profile that is wide on both frames and resolution tends to pick kernels
that are good at neither. Recommendation for v1: **fix frames**, note the cost, and revisit
only with a measurement. FLUX engines are already per-resolution for the analogous reason.

### 8.2 Wan's MoE, the main engineering risk

- Two experts means two exports and two plans. If the experts are architecturally identical,
  export the graph once and build twice with different weights.
- **Residency is the problem to solve, not latency.** Work out, before building anything,
  whether both experts fit one H200 at bf16 (probably not) and at FP8 (possibly). If they do
  not, the swap at the sigma boundary becomes a load from the engines volume mid-generation,
  and that cost belongs in the headline latency, not a footnote.
- The catalog needs a bundle shape that can express "two plans, one logical variant". Extend
  the catalog schema rather than encoding it in a name.

### 8.3 Calibration

- Motion-bearing prompts from the calibration set, never the scoring set.
- **Per-expert for Wan.** Each expert only ever sees its own sigma range, so a single
  calibration loop over the full schedule covers neither correctly. Calibrate the high-noise
  expert on high-noise steps and the low-noise expert on low-noise steps.
- **Cover the unconditional pass.** If either model uses true CFG, the unconditional forward
  sees a distribution the conditional calibration set does not contain. This was flagged for
  Qwen-Image and never tested; test it here. An empty or negative prompt is not the same
  distribution as a descriptive one.

### 8.4 The keep-list, and the new guard

Start from the FLUX rationale (modulation and final projections in high precision), then do
the thing the FLUX bring-up did not:

- Compute the **parameter share** the keep-list excludes, not just the module count.
- Extend `disable_fp8_on_fragile_layers` to **warn above a threshold** on that share. The
  doc already identifies this as the missing guard: the failure mode at that end is silent
  and costs performance rather than quality, which is why it went unnoticed on FLUX.1 for an
  entire bring-up.
- Note that `min_expected` must be derived from the model, not scaled by depth. FLUX.2's
  keep-list count is depth-independent because modulation is shared, which broke an earlier
  assumption that it scaled with block count.

### 8.5 Acceptance gate

Per model and precision: plan built, **FP8 tensor count and plan-size ratio recorded**, and
the ratio compared against the Phase 0 prediction. Score the prediction honestly in the doc,
including when it is wrong.

**Stop and report if** the plan-size ratio comes out above 0.75. That is the documented
warning sign that the engine is mostly not quantised, and the right response is to question
the keep-list rather than to benchmark it and publish a disappointing number.

---

## 9. Phase 5: transformer engine measurement (needs green-light)

Transformer-only timing, encoders and VAE excluded, 30 iterations after warm-up, on the model
of `bench_schnell_on_hopper`. Then the full pipeline, so the share each component contributes
is visible.

Report: bf16 against FP8 latency, peak VRAM, plan size, FP8 tensor share, plan-size ratio,
every harness metric, and the noise floor beside them.

---

## 10. Phase 6: the 3D VAE decoder engine (needs green-light)

Scope decision from section 2: the VAE decoder is quantised too, because on video its decode
cost is a real share of the total rather than a rounding error.

- **Bake what can be baked.** `export_flux2_vae_decoder` puts the BatchNorm denorm, the
  unpatchify and the decode into one graph. Do the same with whatever normalisation
  convention Phase 0 found, plus the temporal unpacking.
- **Decide where tiling lives.** 121 frames at 720p through a 3D causal VAE will not decode
  in one piece. Either tiling is inside the exported graph, or the graph decodes a chunk and
  the runtime loops. Inside is faster and harder; outside is simpler and makes the seam a
  runtime concern. Pick one, record why, and **treat seam visibility as a harness metric**,
  since a seam is exactly the kind of artefact warped LPIPS should catch.
- **3D convolutions are the fragile part.** Hold the VAE to a stricter gate than the
  transformer: it must pass warped LPIPS and the flicker metric, not just pixel delta. A
  quantised VAE that flickers is worse than a bf16 one that is slower.
- **A bf16 VAE is an acceptable outcome.** The VAE is a small share of parameters and a large
  share of time, so if FP8 damages it, keep it bf16, say so, and report what that costs.

---

## 11. Phase 7: the write-up (CPU only)

1. Extend `docs/fp8-when-it-pays.md` with the video data points, and answer the question the
   doc's own closing section raises: **does the plan-size rule hold across MoE and across 3D
   convolutions, or is it an image-transformer rule?** Two new architectures from two
   different modulation regimes is the first real test it has had.
2. Score both Phase 0 predictions in public, wrong ones included.
3. Report **cold start and plan size as first-class numbers.** For a two-expert 14B MoE the
   volume footprint and the cold-container page-in are plausibly the binding product
   constraint, not step latency, and the image catalogs under-report both.
4. Update the catalogs, with licence conditions attached to each entry.

---

## 12. Out of scope until separately green-lit

- **Serving.** When it happens it is a **queue plus webhook**, not the current synchronous
  request shape. A 5 second clip is roughly 20 to 60 seconds of H200, which is 10 to 30x an
  image, and an HTTP request held open for that long is not a product.
- **Pricing.** The same 10 to 30x applies to the unit economics. Centshot's free tier and
  per-image pricing were set for images and need revisiting before a video endpoint is
  public. See `docs/pricing-draft.md`.
- **I2V.** Deferred by decision 7.
- **LTX-2.5 as an external baseline.** Worth doing once our own numbers exist.

**Note on the current state:** no Modal apps are running. `INFERENCE_URLS` in the web app
points at endpoints that no longer exist, so the site has no GPU backend at all right now.
Any phase from 2 onwards means bringing H200s up and billing them.

---

## 13. Guardrails

- **No GPU run without a green-light.** Estimate the cost of a phase, report it, wait.
- Commit and push at the end of every phase. Do not stop at a commit.
- Every test must be verified to fail against the pre-fix code before it counts as a test.
- Never use an em dash. Plain dash only.
- Never add an agent name as a commit co-author.
- Lint and test failures get fixed when you see them, including ones you did not cause.
- Licences go in the repo and in the catalog, not in your memory of this file.

## 14. Open risks, stated up front

1. **The harness may not be able to tell bf16 from FP8 either.** If the noise floor swamps
   the effect, the honest output is a documented null result plus a better method, and
   Phase 1 is deliberately placed early so this is discovered before the GPU spend.
2. **Wan's MoE may not fit.** Two 14B experts at bf16 is roughly 56 GB of weights before
   workspace. If neither residency nor swapping is viable on one H200, the model choice
   needs revisiting, and that is a founder call.
3. **FP8 may lose to caching and distillation on every axis.** That is a publishable result
   and Phase 3 is designed to find it early rather than after the engines are built.
4. **The 3D VAE may not survive FP8.** Expected, survivable, keep it bf16.
5. **Hunyuan's licence condition is a tripwire,** not a blocker. Record it where someone
   will see it before shipping.
6. **Version drift.** This file names Wan 2.2 and HunyuanVideo 1.5 as of October 2026. Video
   moves faster than the rest of the field. Re-check both for a newer point release before
   downloading weights, and do not silently bring up a different checkpoint than the one the
   docs and catalogs name.
