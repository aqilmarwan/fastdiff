# Phase 4: the ONNX exports, and the three decisions taken before building

Phase 4 of `docs/video-engines-prompt.md` section 8. Green-lit after the section
7.1 stop.

Section 8 asks for three things to be settled **before anything is built** - the
frames axis, Wan's expert residency, and the keep-list - because each one changes
what gets exported, and an export is the expensive step. All three are settled
here, on paper, with the arithmetic shown. Results get appended as they land.

## The baseline this phase measures against

Not the as-shipped pipeline. Phase 3 adopted the padded-text trim as the
reference for everything afterwards, and that decision does most of the work in
reading any number below:

| HunyuanVideo 1.5, 720p / 121f / 50 steps | seconds | peak VRAM |
|---|---|---|
| as shipped | 3636 | 88.4 GB |
| **trimmed, the Phase 4 reference** | **1818** | **64.0 GB** |

So FP8 on Hunyuan has to beat 1818 s, not 3636 s. FLUX.2's FP8 win was 1.35x; if
FP8 here lands anywhere near that it is still slower than simply not building a
12.45 GB attention mask, and `docs/fp8-when-it-pays.md` has to say so.

Wan has no equivalent trim - its text is in cross-attention at under 0.5% of the
forward - so its reference is the Phase 2 bf16 number unchanged: **984 s**, 77.9
GB, 536 TFLOP/s achieved (54.1% of peak).

## 8.1 The frames axis: fixed per engine

**Decision: frames fixed, resolution fixed. One engine per envelope point.**

The brief recommends this and asks for the reasoning recorded. The reasoning is
stronger than the brief's, and it is not the same argument that applies to an
image model:

A dynamic axis costs what the kernel selection costs across its range. For a
batch axis that is linear - twice the batch is twice the work in every kernel.
For the **time** axis on a video DiT it is not, because the frame count enters
the token count linearly and the token count enters self-attention
**quadratically**:

| frames | latent frames | tokens | attention work, relative |
|---|---|---|---|
| 1 | 1 | 3,600 | 0.001x |
| 49 | 13 | 46,800 | 0.18x |
| **121** | **31** | **111,600** | **1.00x** |

A profile spanning 1 to 121 frames spans a factor of **961 in the dominant term**.
TensorRT picks kernels at the opt point and tolerates the rest; there is no
tiling or tile-quantisation strategy that is good at both ends of a 970x range.
The FLUX engines are per-resolution for the same reason at a far smaller
dynamic range, and that decision has held.

**And the same test, applied to the text axis, gives the opposite answer.** Total
self-attention sequence is `tokens + text`, so moving Hunyuan's text length from
its real 19 to a 512 ceiling moves the dominant term by **0.89%**. So the text
axis is *dynamic* and the frames axis is pinned, from one criterion rather than
two conventions - and that is what removes the attention mask from the graph
entirely. Phase 3's 2.00x stops being a monkeypatch on diffusers' attention
dispatcher and becomes a property of the exported engine: variable-length
prompts, no padding, no mask, nothing to hide.

The cost, stated rather than hidden: **a 3-second clip has no engine.** It either
gets its own build or runs on the 5-second engine with padded frames, and padding
the time axis wastes quadratically - a 73-frame clip on the 121-frame engine does
2.7x the attention it needs. The locked envelope is a single point (720p, 5s), so
v1 pays nothing for this. A second duration is a second build, and that is the
number to quote when someone asks for 3-second clips later.

The token arithmetic also confirms the latent geometry independently of the
Phase 2 run: `(frames-1)/4 + 1` latent frames, `720/8 x 1280/8` spatially, a
`2x2` patch, giving 111,600 for Hunyuan and 75,600 for Wan - both exactly what
the instrumented run reported. The `dims.json` written before each export uses
these, derived, not copied from a log.

## 8.2 Wan's experts: co-resident, and that is measured not predicted

The brief calls residency "the problem to solve, not latency" and asks whether
both experts fit one H200. The Phase 0 prediction was yes at both precisions.
**Phase 2 already settled it for bf16 without anyone noticing:** the 77.9 GB peak
was measured with both experts loaded, because `WanPipeline` holds
`transformer` and `transformer_2` simultaneously. 57.2 GB of that is the two sets
of weights.

| | one expert | both | + activations | of 141 GB |
|---|---|---|---|---|
| bf16 | 28.6 GB | 57.2 GB | **77.9 GB, measured** | 55% |
| FP8 @ 98.3% | 14.5 GB | 29.1 GB | ~49.8 GB | 35% |

So **there is no mid-generation engine swap, at either precision**, and the
sigma-boundary cost the brief worried about does not exist. That removes the
phase's single largest engineering risk before any GPU time is spent, which is
exactly what the brief asked the arithmetic to do.

What remains real is the **build**, not the runtime. Two plans means two
TensorRT builds at 14.29B each, and the FLUX.2 FP8 export OOMed twice before it
was traced on CPU. The discipline from section 8 applies unchanged: FP8 pins
`dynamo=False`, calibrate on GPU, then move the model to CPU for the trace.

Since the configs are identical the graph is identical, so the export runs
**once** and the build runs twice against different weights. That is the brief's
own suggestion and the arithmetic supports it; whether TensorRT will rebind
weights into one plan is a separate question and not needed, because both plans
fit.

## 8.3 Calibration: per-expert, and the uncond pass

- **Per-expert for Wan.** The high-noise expert only ever sees timesteps at or
  above the boundary. From Phase 2's measurement that is **13 of 40 steps** - and
  that number came from the integer-timestep correction, not from `boundary_ratio`
  read naively, which gave 12. Calibration draws from each expert's own range.
- **The unconditional pass is in the calibration set.** Both models run true CFG
  as two separate batch-1 forwards, so half of all transformer calls see a
  distribution a conditional-only calibration set does not contain. This was
  flagged on Qwen-Image and never tested. It gets tested here, as an A/B: one
  FP8 build calibrated on conditional forwards only, one on both.
- Motion-bearing prompts from the calibration set, never the scoring set.

## 8.4 The keep-list: two builds for Hunyuan, one for Wan

The guard section 8.4 asks for is now wired into the build path, not just the
Phase 0 analysis: `disable_fp8_on_fragile_layers` computes the keep-list's
**parameter share** against the live model via `model_probe`, logs it with the
plan-ratio floor, and warns above 20%. It does not raise - a heavy keep-list is
sometimes the deliberate choice, and one of the two Hunyuan builds below is
deliberately at 33%.

| build | keep-list | held out | plan-ratio floor | guard |
|---|---|---|---|---|
| Hunyuan A | conservative, FLUX-style | 33.1% | 0.666 | **fires** |
| Hunyuan B | aggressive, modulation quantised | 0.3% | 0.502 | silent |
| Wan | shared modulation held back | 1.6% | 0.508 | silent |

**Hunyuan gets both builds.** Its modulation is 32.85% of its weight, which makes
it the only checkpoint in this repo where the open question in
`docs/fp8-when-it-pays.md` - is the modulation keep-list worth what it costs? -
has a consequential answer either way. Building only the conservative one would
confirm a prediction and learn nothing.

## The estimate

Per the brief's standing rule, the cost before the spend. H200 time, at the
measured rates from Phases 2 and 3:

| step | GPU time | note |
|---|---|---|
| Hunyuan bf16 export + build | ~0.6 h | dynamo traces over FakeTensors, so weights-only |
| Hunyuan FP8 calibrate (x2 keep-lists, x2 uncond A/B) | ~1.2 h | 4 calibration runs, ~20 min each |
| Hunyuan FP8 export + build (x2) | ~1.4 h | legacy exporter, CPU trace, two builds |
| Wan bf16 export + build | ~0.7 h | one graph, two plans |
| Wan FP8 calibrate, per-expert, x2 uncond A/B | ~1.0 h | |
| Wan FP8 export + build (x2 experts) | ~1.6 h | |
| contingency, at the historical rate | ~2.5 h | every phase so far has needed it |
| **total** | **~9 h** | |

The contingency line is not padding. Phase 2 lost an hour to a VAE OOM and Phase
3 lost one to a cache sweep calibrated at the wrong step count; a 35% allowance
is the measured rate on this project, not a guess.

No rendering is included. Phase 4's acceptance gate is a built plan with its FP8
tensor count and plan-size ratio recorded - latency and quality are Phase 5, and
scoring an engine against the temporal harness needs the four-or-more paired
seeds Phase 3 established, which is its own estimate.

## 8.5 Acceptance gate, and what would stop this phase

Per model and precision: plan built, FP8 tensor count and plan-size ratio
recorded, ratio compared against the Phase 0 prediction and scored honestly.

**Stop and report if a plan-size ratio comes out above 0.75.** Hunyuan A is
*predicted* to do exactly that, which is the one case where the stop is the
result rather than a problem: it tests the share-based method at the bad end,
where FLUX.1 sat. A ratio above 0.75 on **Wan**, predicted at 0.50-0.58, would
falsify the method outright and is the finding that would matter most.

## Results

Nothing built yet.
