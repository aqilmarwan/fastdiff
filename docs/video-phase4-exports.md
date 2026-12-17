# Phase 4: the ONNX exports, and the three decisions taken before building

Phase 4 of `docs/video-engines-prompt.md` section 8. Green-lit after the section
7.1 stop.

> ## CORRECTION, 2026-10-27: every fp16 plan output 100% NaN
>
> The quality gate, run for the first time against a built plan, found that the
> fp16 engines compute nothing. `verify_plan_numerics` confirmed it on each:
>
> | plan | output |
> |---|---|
> | Wan fp16 high_noise, low_noise | **100% NaN** |
> | HunyuanVideo 1.5 fp16 | **100% NaN** |
> | Wan bf16 high/low, Hunyuan bf16 | finite |
> | all four FP8 plans | finite |
>
> Both models are bf16-native. A **weakly-typed** fp16 TensorRT build lets
> attention accumulate in fp16, which overflows 65504 at 75,600 and 111,600
> tokens; PyTorch survives the same inputs because SDPA accumulates in fp32.
> The bf16 plan reproduces PyTorch's output statistics to ~1%.
>
> **Every speed number taken against an fp16 plan is withdrawn**, including the
> PyTorch -> TensorRT figures and every FP8-vs-fp16 ratio. The dead fp16 engines
> were also *faster* than the valid bf16 ones, because the fp16 attention
> kernels they selected are the ones that overflowed - so they flattered every
> comparison they appeared in, in both directions.
>
> **The plan-size results are unaffected.** Those are file sizes against an
> arithmetic floor and do not depend on what the engine computes.
>
> The structural cause: `benchmark_video_plans` fed random tensors and never
> inspected the output, and its FP8 pairing hardcoded fp16 as the denominator.
> It now probes every output and refuses to time a degenerate engine, and takes
> `reference_precision` (bf16 by default).
>
> **Re-measured, the phase's answer is the opposite of what it was.** Against
> bf16 engines each verified to compute:
>
> | | gain |
> |---|---|
> | FP8 on Wan 2.2 | **1.199x** (was reported 1.021x) |
> | FP8 on HunyuanVideo 1.5 | **1.093x** (was reported 0.939x) |
> | PyTorch -> TensorRT bf16, Wan | **1.18x** (was reported 1.31x) |
> | composed, Wan transformer | **1.41x** |
>
> FP8 pays on both models, and the plan-size ratio does predict speed once
> discounted by the attention share. The quality gate on four paired seeds
> returns a null result: no metric clears `t = 3.18`, and an earlier flicker
> flag taken from a single clip did not replicate.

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

### The spec gate, run on CPU before any export: four blocking findings

`verify_export_spec` materialises each transformer on the meta device from its
own config, reads `forward`'s real signature, and checks every field of the
`VideoSpec` that the live model can confirm. It downloads no weights and uses no
GPU. On its first run against Hunyuan it blocked, with four findings - **all four
of which would have produced a wrong engine rather than an error:**

| the spec said | the checkpoint says | what it would have cost |
|---|---|---|
| `forward` takes `guidance` | it does not; CFG is two forwards | `TypeError` at trace, the cheap one |
| `encoder_attention_mask` omitted | it is a **required** argument | trace with a default, not what serving sends |
| `patch_size` `(1,2,2)` | `patch_size` 1, `patch_size_t` 1 | wrong latent shape in `dims.json` |
| 32 input channels | **65** | an engine that binds the wrong input and renders |

The third and fourth are the interesting pair, because **they cancel in the token
count.** The draft spec gave Hunyuan an 8x VAE with a 2x2 patch where it really
has a 16x VAE with no patching; `8 x 2 == 16 x 1`, so the token count came out at
exactly the 111,600 that Phase 2 measured on an H200 and every test passed - while
the latent shape was `[1,32,31,90,160]` against the real `[1,65,31,45,80]`. A
token count is not a geometry check, and `test_latent_geometry_not_just_the_token_count`
now pins the geometry directly.

Every one of these facts was already correct in
`docs/hunyuan15-architecture.md`, read in Phase 0. They were wrong in the spec
because the spec was written from analogy with FLUX rather than from the document
that recorded them. **The lesson is not "read the config" - that was done. It is
that a constant copied out of a document needs a check that it was copied right.**
That check is now a function and costs nothing.

### After the fixes: both models agree on every checkable field

| | HunyuanVideo 1.5 720p T2V | Wan 2.2 A14B |
|---|---|---|
| transformer params | 8,326,608,160 | 14,288,491,584 per expert |
| binds | `[1, 65, 31, 45, 80]` | `[1, 16, 21, 90, 160]` |
| tokens | 111,600 | 75,600 |
| `forward` requires | hidden_states, timestep, encoder_hidden_states, **encoder_attention_mask** | hidden_states, timestep, encoder_hidden_states |
| second text stream | ByT5 glyph encoder, 1472 wide | none |
| two experts, one graph | n/a | **configs and module lists identical** |

**Section 8.2's plan is confirmed, not assumed.** The two Wan expert configs are
byte-equal and their module lists are identical, so one export serves both plans.
That was previously "the configs look identical"; it is now checked.

### The keep-lists, priced on the live model

Phase 0 computed these on a meta-device model. The build path now computes them
too, through the same `model_probe` code, and they agree exactly:

| build | keep-list holds | quantised | plan-ratio floor | Phase 0 said | guard |
|---|---|---|---|---|---|
| Hunyuan conservative | **33.14%** | 66.82% | **0.666** | 33.1%, 0.666 | **fires** |
| Hunyuan aggressive | 0.50% | 99.46% | 0.503 | 0.3%, 0.502 | silent |
| Wan, both experts | **1.63%** | 98.34% | **0.508** | 1.6%, 0.508 | silent |

The aggressive number moved from 0.30% to 0.50% because the keep-list was
changed, and the change is worth recording: the original aggressive list released
the per-block modulators **and** the timestep embedder at the same time. That
confounds the experiment with FLUX.1's known failure mode, so a bad result would
have answered neither question. The two lists now differ in exactly one thing -
whether `norm1.linear` and `norm1_context.linear` are quantised - and keeping the
timestep embedder safe in both costs **0.2% of the weight**, which is the price of
a clean comparison and is not worth arguing about.

Wan gets **one** build. Its aggressive variant holds back 0.0%, because its only
quantisable modulation module is the shared `time_proj`; a keep-list matching
nothing is the documented failure that renders noise, and
`disable_fp8_on_fragile_layers` raises on it by design. There is no second
experiment to run there.

### Five failed exports, and what each one taught

The bf16 export is five attempts deep, and **not one of the five failures was a
bug in the export code**. Each was a fact about the model that had to be
discovered, and four of the five would have shipped silently as a wrong engine
if the thing that caught them had not been there.

| attempt | died on | the fact underneath |
|---|---|---|
| 1 | `dynamic_axes` is not recommended under dynamo | torch 2.9 made dynamo the default and wants `dynamic_shapes`; the FP8 path still needs the old dialect |
| 2 | `inputs has 1 elements, but dynamic_shapes has 4` | the wrapper takes `*args`, so torch.export sees one pytree node holding a tuple |
| 3 | `layer_norm(): input must be Tensor, not NoneType` | `image_embeds` defaults to None and is consumed **unconditionally** |
| 4 | `GuardOnDataDependentSymNode: Eq(u0, 1)` | the forward reorders three conditioning streams with boolean indexing |
| 5 | the equivalence gate, at 1.5e-02 | the gate was measuring the wrong thing - see below |

Attempt 3 is the one worth dwelling on. `forward_requires` - the check that
caught four spec errors before any GPU ran - did not catch `image_embeds`,
because **a default of `None` says nothing about whether the body tolerates
`None`.** A signature is not a contract. The only way to know was to read the
body, which is now the third time on this project that reading beat inferring.

### What reading it found: 1,985 = 729 + 256 + 1000

HunyuanVideo 1.5 does not hand its blocks three conditioning streams. It
concatenates them in validity order,

    [valid_image, valid_byt5, valid_mllm, invalid_image, invalid_byt5, invalid_mllm]

with a matching mask - so **every masked position is already at the tail**. And
it decides which task it is running by inspecting a value:
`is_t2v = torch.all(image_embeds == 0)`, after which the 729-token vision stream
is multiplied by `0.0` and masked out entirely.

729 vision semantic tokens + 256 ByT5 + 1000 Qwen2.5-VL = **1,985**, which is
exactly the text positions Phase 2 measured inside the 12.45 GB attention mask
on an H200. Source-reading reproducing an independent measurement to the digit
is the check that the reading was right, and it is now a test.

Three consequences, and they are what Phase 4 is actually built on:

1. **The trim is a truncation.** Everything it removes was masked, so it is
   exact by construction rather than approximately right. Phase 3 got the same
   2.00x by patching diffusers' attention dispatcher to `index_select` inside
   5,400 attention calls; the engine does it once, from input shapes rather than
   from the mask's contents, so it survives into the graph.
2. **The mask is dropped, not set to all-ones.** diffusers builds it
   unconditionally, with no branch to skip:
   `mask.view(b,1,1,S).repeat(1,1,S,1) & ...` at `S = 113,585`. There is nowhere
   to put an all-ones short circuit, and leaving the ops in is worse than
   useless: in the T2V graph the mask would be a `torch.ones` constant, which
   ONNX constant-folding would fold into a 12.45 GB *constant baked into the
   engine*. The operations must be absent, not constant.
3. **A T2V engine and an I2V engine are different engines.** `image_embeds` is
   bound as zeros, which bakes the T2V branch in. That is what locked decision 8
   ("T2V first, I2V after") already implied; it is now a property of the
   artifact, recorded in `dims.json`, because feeding a real image to a T2V
   engine would take the T2V branch and ignore it in silence.

So the conditioning assembly is ours, and only that: the RoPE, the time
embedding, both context embedders, all 54 blocks, the output projection and the
unpatchify are the model's own modules in the model's own order.

### The gate that failed, and why it was the gate that was wrong

A bespoke graph needs a proof that it is the same model, and the first version
of that proof compared a full forward against bf16 epsilon. It failed at
**1.5e-02**, twice epsilon. Three measurements sorted out what that meant:

| measurement | result | what it rules out |
|---|---|---|
| control: pad the mllm stream to 1000 vs 500, same real tokens | **exactly 0.0** | there is no accumulation noise floor to normalise against, and masked positions are neutral *to the bit* |
| one block, latent stream | 4.0e-06 | the attention truncation |
| one block, text stream | 6.0e-04 | the stream assembly |
| ByT5 embedder | **exactly 0.0** | the unmasked embedder |
| token refiner | 4.4e-03 | the masked embedder - the worst component, still under epsilon |
| **one full forward, 54 blocks** | **1.5e-02** | nothing: it is 3.4x the worst component |

Every component is equivalent to within bf16 accumulation. One forward is not,
by a factor of 3.4. That is `docs/video-amplification.md`'s thesis arriving
somewhere new - **Phase 2 measured this same trim at 8.87e-06 per attention call
and the finished clip was 7.14% different** - and it means the structural claim
is testable per component and *not* testable on the output. So the gate is per
component, and the forward numbers are reported as context without a verdict.

One detail that decides where the gate may run: the token refiner comparison is
**exactly zero on CPU and 4.4e-03 on an H200**. The noise floor is a property of
the kernels, so a gate that passes on a laptop says nothing about the card that
serves, and this one runs on the card.

It also moved off the CPU for a plainer reason. For one revision the gate ran
inside the bf16 export on CPU, where two 8.33B forwards over a 9,185-token joint
sequence cost most of an hour - more than the export it was guarding. **A gate
nobody can afford to run is not a gate.** On an H200 it is a minute.

### Two bugs the gate found in itself

Both would have reported success:

- The maskless processor was installed by duck-typing any module with `to_q` and
  `add_q_proj`, which caught the token refiner's own attention - a module with a
  different processor, no `norm_q`, and no mask problem. It now matches the
  processor class it replaces, which is narrower and says what it means.
- Installing it mutates the model, and the gate uses one model for both arms. On
  the second frame count the "reference" was already maskless, so it compared the
  graph against itself and reported a perfect match. A green result that proves
  nothing is worse than a red one, so the processors are snapshotted and
  restored.

### Two more dtype failures, and both were the same mistake

| attempt | died on | the fact underneath |
|---|---|---|
| 6 | `inputs has 5 elements, but dynamic_shapes has 1` | the bespoke graph has named parameters where the generic wrapper has `*args` |
| Wan 1-2 | `Input type (float) and bias type (c10::BFloat16)` | `next(parameters()).dtype` reports float32 for a 99.8% bf16 model |

Attempt 6 is the mirror image of attempt 2, and its docstring had predicted it
exactly - "a parameter rather than a constant so that it stays wrong-proof if
the wrapper ever gains an explicit signature" - and then it was called with the
default. **A parameter nobody passes is a constant.** The nesting is read off the
module about to be traced now.

Wan's is the better finding, and it took one print after two wrong guesses:

    parameter dtypes {'torch.float32': 0.03, 'torch.bfloat16': 14.26} B
    first() torch.float32, patch_embedding weight bfloat16 bias bfloat16
    keep_in_fp32 ['rope', 'time_embedder', 'scale_shift_table', 'norm1', 'norm2', 'norm3']

diffusers keeps six of Wan's modules in fp32 deliberately, and one of them
iterates first. So `next(parameters()).dtype` - the usual idiom, and the one
`flux_engines` also uses - reports float32 for a model whose compute is 99.8%
bf16, and every dummy built from it was float32. `model_dtype` counts by
parameter instead. **It has not bitten on FLUX because neither FLUX transformer
declares `_keep_in_fp32_modules`, which is luck rather than design**, and worth
knowing before a third architecture arrives.

The two guesses spent before measuring both went into the timestep, and reading
Wan's embedder showed why they could not have worked: it already casts the
timestep to its own dtype. The timestep is per-spec now, recording what each
model actually does - Hunyuan's `time_embed` keeps whatever dtype it is given,
so a float32 timestep there makes the modulation float32 and attention fails
with `query.dtype: BFloat16 ... value.dtype: float`.

### And one decision that fell out of a failure

Wan then got **past** tracing and failed in FX decomposition, with
`Expected same OpOverload packet, got prim.device != aten.add`. Rather than
fight it: **Wan does not need the dynamic text axis at all.** That axis exists
for one reason, to make padding unnecessary so that no mask is needed, and Wan's
text reaches the blocks through *cross*-attention at a fixed 512 umT5 positions
with no joint mask anywhere. So it is exported static, with the legacy exporter,
which also lines its bf16 path up with the FP8 one the brief already pins to
`dynamo=False`.

The rule is now derived rather than configured: a model needs the dynamic axis
exactly when it has a mask to neutralise.

### The bf16 export, read back from disk

| | |
|---|---|
| directory | `hunyuanvideo15-720p-t2v-1280x720-121f-bf16` |
| size | **16.59 GB** against 16.65 GB of weights |
| nodes / distinct ops | 9,071 / 33 |
| RMSNorms decomposed | 216 |
| exporter | dynamo, on **CPU** |

```
hidden_states          [1, 65, 31, 45, 80]
timestep               [1]
encoder_hidden_states  [1, text_0, 3584]      <- dynamic
encoder_hidden_states_2 [1, text_1, 1472]     <- dynamic, independently
image_embeds           [1, 729, 1152]
noise_pred             [1, 32, 31, 45, 80]
```

Three things in that listing are the phase's results rather than decoration.
**65 channels in and 32 out** is the fact the spec gate caught before any GPU
ran. The **two independent symbolic text dimensions** are what make the engine
mask-free. And the largest initializer in the whole graph is a 12288x2048
modulation weight at 25.2M elements, against the **12.57 billion** a baked mask
would be - so the mask is genuinely absent rather than constant-folded, which
`inspect_onnx` now checks on every export.

The export cost 16.59 GB and no GPU, which settles the brief's claim about the
dynamo exporter: it traces over FakeTensors, so a bf16 export costs its weights
and nothing else.

## The route in section 8 does not reach the envelope, and here is the measurement

Wan's bf16 export then ran for over an hour on CPU with no output at all. The
cause is structural rather than a bug, and it invalidates part of the brief.

Section 8's FP8 recipe is the FLUX.2 one: calibrate with ModelOpt on GPU, pin
`dynamo=False`, trace on CPU. The reason for pinning the legacy exporter is
recorded in `build_engines.py` from 2024 - "the dynamo exporter mangles Q/DQ" -
with the note that it "needs to be retested". Both halves of that recipe are now
measured, and both fail at the locked envelope.

### The legacy exporter: correct, and 5x over the memory ceiling

It retains every activation, because it runs a real forward. Measured on the
largest container Modal offers, exporting Wan's 14.29B transformer at three
sequence lengths:

| frames | tokens | seconds | peak RSS | onnx |
|---|---|---|---|---|
| 1 | 3,600 | 193 | 153.2 GB | 31.6 GB |
| 5 | 7,200 | 284 | 216.1 GB | 34.6 GB |
| 13 | 14,400 | 728 | **342.1 GB** | 40.5 GB |

At 14,400 tokens - **19% of the envelope's 75,600** - peak RSS is 342.1 GB
against **Modal's hard ceiling of 344,064 MiB**. Time is not the problem: the
scaling factor is 0.94, so it is roughly linear in tokens and the full envelope
projects to about 64 minutes. Memory is, and it projects to **1,674 GB** - five
times the largest container that exists here.

Three functions in this repo were also asking for *more* than that ceiling,
including two FLUX.2 ones that predate this work and would fail at launch today.
`MAX_MEMORY_MIB` is now a named constant, because the limit is a property of the
platform and belongs somewhere other than inline in a decorator.

### The dynamo exporter: cheap, and cannot trace a quantised model at all

The retest the brief asks for, on torch 2.9.1 / ModelOpt 0.47.0, against a
two-layer Wan quantised with `FP8_DEFAULT_CFG`:

| exporter | result |
|---|---|
| legacy | **50 QuantizeLinear, 50 DequantizeLinear**, 2,102 nodes |
| dynamo | `GuardOnDataDependentSymNode: Could not guard on data-dependent expression Eq(u0, 1)` |

So the 2024 finding has changed shape. The legacy exporter carries ModelOpt's
Q/DQ **correctly** - that half is fine. What fails is dynamo, and it fails
*tracing* rather than mangling: it never gets as far as emitting Q/DQ. The
unquantised model traces past that same step, so the data-dependent expression
comes from ModelOpt's own quantizers.

Different mechanism, same consequence: **FP8 is pinned to the legacy exporter,
and the legacy exporter cannot reach the envelope.**

> A correction. The first run of this retest reported "dynamo still does not
> carry ModelOpt's Q/DQ", and it had not tested that. Both arms had died
> earlier - the legacy one on `aten::rms_norm`, because the test called
> `torch.onnx.export` directly and skipped `patch_norms_for_export`. The test
> now patches the norms and prints the **root cause** rather than the first 200
> characters, since torch's ONNX errors put the actual cause after several
> paragraphs of advice. "dynamo loses Q/DQ" and "dynamo cannot trace this" are
> different findings with different fixes, and only the first would have been
> about Q/DQ at all.

### The route that does work: quantise the graph, not the model

ModelOpt has an ONNX-side PTQ path, and it is in the installed stack once the
`[onnx]` extra is asked for rather than the `[torch]` one that modelopt 0.47
dropped:

    modelopt.onnx.quantization.quantize(
        onnx_path, quantize_mode='int8' | 'int4' | 'fp8',
        calibration_data=<numpy array or dict of arrays>, ...)

**`'fp8'` is one of the documented modes.** That changes the memory profile
completely, because quantising an ONNX file costs its *weights* rather than its
activations - and the bf16 ONNX already exists, verified, at 16.59 GB. It also
takes calibration as numpy arrays, which is exactly the shape of what
`capture_hunyuan_calibration` and `capture_wan_calibration` already record.

#### Proven, on a two-layer model, for pennies

Before spending GPU time capturing calibration for a 16.59 GB graph, the route
was run end to end on a model small enough to be free:

| | |
|---|---|
| input | fp16 ONNX, 1,789 nodes, 2.5 MB |
| output | 1,867 nodes, **80 QuantizeLinear / 80 DequantizeLinear** |
| zero-point dtypes | **`{'FLOAT8E4M3FN': 160}`** |
| inputs and output | preserved exactly |

**Every zero-point is FP8 E4M3 already.** That removes both of the workarounds
the torch route existed to perform: no forcing quantizers to 8 bits, no amax
rescale by 127/448 into INT8 Q/DQ, and no `convert_fp8_zero_points` rewrite
afterwards. `prepare_fp8_export` and `convert_fp8_zero_points` are simply not
needed here, which also removes the failure mode they guarded - that missing the
rewrite builds a perfectly good INT8 engine with nothing reporting it.

Four things learned getting there, each of which would have cost a real run:

1. **The reference dtype moves from bf16 to fp16.** ModelOpt's ONNX machinery is
   numpy-based and numpy has no bfloat16; a bf16 graph draws "Could not convert:
   BFLOAT16 to a corresponding NumPy type. The original ONNX type will be
   preserved", which is a polite way of saying the tensors are invisible to it.
   This is a **consequence, not a detail**: every Phase 2 and Phase 3 number was
   measured in bf16, so the engine's reference has to be re-measured in fp16 or
   the FP8 comparison is cross-dtype.
2. **It needs a GPU container.** TensorRT initialises during *preprocessing*,
   before calibration runs, so a CPU container dies with "CUDA initialization
   failure with error: 35" - a SIGABRT, not an exception, so no `try` can catch
   it. `calibration_eps=['cpu']` does not avoid it. An L4 is enough for a proof.
3. **Calibration arrays must be in the graph's dtype**, or onnxruntime rejects
   them with "Unexpected input data type. Actual: (tensor(float)), expected:
   (tensor(float16))" - after the GPU container has started.
4. **The ONNX gets bigger, not smaller** - 1.095x here - because the weights
   stay fp16 in the file and Q/DQ nodes are added on top. Compression happens at
   TensorRT build time, so **section 8.5's plan-size ratio must be measured on
   the built plan and never on the ONNX.** On this route the ONNX size carries
   no signal at all.

Two things to check before the full build, neither of them guessed:

- The mode dispatch has a head-size condition on the FP8 path (`if head_size >
  256 or head_size <= 8`). Both models are 128, so both should be inside it -
  but "should be" is how this phase got five failed exports, so it gets read.
- The keep-list has to be expressed as ONNX **node** names rather than torch
  module names. That is a translation, and `quantised_param_share` cannot score
  it the way it scores a module-name list, so the parameter-share guard needs an
  equivalent on the graph side or Phase 4's acceptance gate loses its signal.

### Both open questions, answered

**The head-size condition reads better than expected and worse than it looks.**
The full text, from `quantize`'s own source:

> (3) else when `quantize_mode == "fp8"`, if `head_size > 256` or
> `head_size <= 8` **or mha doesn't meet fp8 fMHA v2 pattern**, don't add Q/DQ
> layers to MatMuls in MHA pattern.

Both models run 128-dim heads, so the clause that was predicted is clear. The
clause that was not predicted is the third one, and it is about graph *shape*
rather than about the model - whether the exported attention still looks like
the pattern TensorRT fuses. A bespoke graph that assembles its own conditioning
and carries no mask is exactly the kind that might not.

**That one ratio decides most of section 8's answer.** Phase 2 priced attention
at 90% of Hunyuan's FLOPs and 72% of Wan's. FP8 shrinks weights, and if the
attention MatMuls are excluded then FP8 is acting on a tenth of Hunyuan's
arithmetic - in which case the honest answer to "does FP8 pay on video" is close
to no, whatever the plan-size ratio comes out at.

So it is measured rather than predicted, off the graph, by topology rather than
by any naming convention: **a projection MatMul consumes a weight; an attention
MatMul multiplies two activations.** On the bf16 Hunyuan export:

| | |
|---|---|
| nodes | 9,071 |
| MatMul | 774 |
| **of which multiply two activations** | **112** |

which is 54 double-stream blocks at two each, plus the token refiner. That is
now part of `inspect_onnx`, and `inspect_fp8_graph` reports how many of those
112 ended up behind a `DequantizeLinear` in the built FP8 graph.

A direct probe of ModelOpt's own `find_nodes_from_mha_to_exclude` was written
and then deleted rather than left half-working. It needs a calibration data
reader it cannot be handed yet, and it cannot run against a bf16 graph at all,
so it could never have answered before the fp16 export exists - and once that
exists, the real build answers the question on the real artifact. A function
whose name promises an answer it cannot reach is worse than no function.

**The keep-list travels, and it is checked twice.** `graph_keep_list` resolves a
module-name keep-list against an ONNX file, and the translation turns out to be
exact rather than approximate, because the exporter keeps the parameter names:
the Hunyuan graph's largest initializer is

    m.transformer_blocks.9.norm1.linear.weight     [12288, 2048]

which is the torch module name with the export wrapper's `m.` in front and
`.weight` behind. Strip both and the same `matches_keep_list` that drives the
torch path applies unchanged - one keep-list, two representations, no second
definition to drift.

Three details that each cost something to learn:

- `nodes_to_exclude` **supports regular expressions**, so node names are escaped
  and anchored. An unescaped block name would claim nodes nobody chose, because
  `.` matches any character.
- `use_external_data_format` must be `True`. A protobuf cannot exceed 2 GB and
  the graph is 16.59 GB, so without it the write fails at the very end.
- The first probe truncated `quantize`'s signature at 600 characters, which cut
  off exactly at `nodes_to_exclude`. A probe that reads a signature should not
  be the thing that hides it.

### The three gates, and the one that can fail for a good reason

| gate | catches |
|---|---|
| graph vs meta-model share | a keep-list that did not survive the move |
| zero-point dtype | an INT8 engine nothing reports as INT8 |
| kept nodes vs `DequantizeLinear` | a regex that matched nothing |

The first is the new one and the one worth stating. Both FP8 builds price the
same keep-list twice - once on the graph and once on a meta-device model, by the
code Phase 0 used - and refuse to build if the two disagree by more than a
point. The denominators differ on purpose: the torch share is over all
parameters and the graph share is over quantisable weights only, because a 1-D
initializer is not something FP8 shrinks, so the comparable pair is
kept-over-quantisable. If they disagreed, the build would be quantising
modulation while reporting that it is not, which is precisely the failure the
keep-list exists to prevent and precisely the one nothing else would mention.

### Wan's dynamo export: a torch bug, in one diffusers line

Wan's two bf16 graphs were blocked in FX decomposition:

    AssertionError: Expected same OpOverload packet,
                    got prim.device != aten.add
    ConversionError: Failed to decompose the FX graph for ONNX
                     compatibility. This is step 2/3

That had been read as the price of asking for dynamo when Wan did not need it,
and the static-text/legacy pairing was adopted instead. The cost probe then
removed that option: the legacy exporter needs 342 GB at 19% of this envelope
against Modal's 344 GB ceiling, and since FP8 moved to the ONNX route this file
is the *input* to the FP8 build rather than merely a reference. So the error had
to be fixed rather than avoided.

Diagnosed with three arms on a two-layer model, on CPU, in about a minute:

| arm | | |
|---|---|---|
| `uniform` | bf16 throughout | **exported** |
| `mixed` | diffusers' own `_keep_in_fp32_modules` applied | **FAILED** |
| `mixed_patched` | the same, with the patch | **exported** |

The failing node is diffusers' own, at `transformer_wan.py:714`:

```python
shift, scale = (self.scale_shift_table.to(temb.device)
                + temb.unsqueeze(1)).chunk(2, dim=1)
```

and the trace the diagnosis printed says the rest:

    traced_ops = ['prim.device.default', 'aten.add.Tensor', 'prim.device.default']

`find_compatible_op_overload` re-dispatches the op under a `TorchDispatchMode` to
discover which overload the promoted arguments select, and then takes
`traced_ops[0]`. Reading `.device` off a FakeTensor dispatches `prim.device`, so
`traced_ops[0]` is a metadata query rather than the operation, and the assertion
fires on the wrong element.

Why only Wan, and only as diffusers actually loads it: the pass runs on
mixed-dtype nodes, and `_keep_in_fp32_modules` keeps `rope`, `time_embedder`,
`scale_shift_table` and the norms in fp32 under a bf16 model. A bf16 Wan really
does add fp32 to bf16. The uniformly-bf16 copy of the same model exports clean,
which is how the trigger was identified rather than assumed.

The fix is the function's own stated intent - the first traced op whose overload
*packet* is the one being resolved - with torch's original left to raise when
there is none, so an unresolvable promotion still fails and still fails in
torch's words. Narrow enough to upstream.

**Not the alternative.** Casting the model to a single dtype would also silence
the pass, by changing the numbers the engine exists to reproduce. diffusers keeps
those modules in fp32 on purpose. Silence is the wrong kind of fix for an
assertion that is right to exist.

### The reference dtype moves, and that is a real consequence

`modelopt.onnx.quantization` is numpy-based and numpy has no bfloat16, so a bf16
graph fails with "Could not convert: BFLOAT16 to a corresponding NumPy type" and
ModelOpt's `high_precision_dtype` defaults to fp16 for everything it leaves
alone. **An FP8 engine on this route has an fp16 reference whether anyone chose
one or not**, while every Phase 2 and Phase 3 number is bf16. Comparing them
would be a cross-dtype comparison dressed up as a quantisation result, so the
reference has to be re-measured in fp16 before any FP8 number means anything.

`export_hunyuan_bf16` and `export_wan_bf16` are therefore `export_*_reference`
with a `precision` argument. The old names would have had to lie.

### The keep-list could not reach the layers it named, three ways

The graph-side gate was built so that section 8.5 would have a share to compare
against. The first thing it did was fail, and it failed for three independent
reasons. Each one alone would have produced a quantised modulation layer and a
build log reporting that it had not.

**1. The keep-list named containers.** `x_embedder` is an `nn.Module` holding a
Conv3d called `proj`. It owns no weight, nothing iterates it, and no initializer
carries its name. Same for `context_embedder`, whose layer is
`context_embedder.proj_in`. `time_proj` is worse and has no fix at all: on
Hunyuan it is the sinusoidal embedding and owns no weight at any depth, so there
was never anything there to hold in high precision.

**2. The spec gate agreed with all three**, because it compared patterns against
`model.named_modules()`, which includes containers. Three phases of checking
passed a keep-list in which three of eight patterns protected nothing, and
nothing looked wrong because the `contains` patterns matched enough modulation
to make every count plausible. That is the FLUX.2 failure exactly, from
`disable_fp8_on_fragile_layers`' own docstring: "reusing FLUX.1's list against
FLUX.2 matches four of seven patterns, which looks like success at build time
and only shows up as a degraded image an hour later."

The gate now compares against the modules that actually hold weights, and when a
pattern misses it says which kind of miss it is:

    'x_embedder': ['x_embedder.proj']
    'time_proj':  []

A pattern naming a container needs the child's name. A pattern with no
candidates at any depth is a pattern with nothing to protect, and the fix is to
delete it.

**3. The exporter renames most of the weights.** Measured on the two 720p graphs
as exported:

| | named weight initializers | share of weight |
|---|---|---|
| HunyuanVideo 1.5 | 118 | **33.4%** |
| Wan 2.2 (per expert) | **4** | **1.3%** |

and the survivors are not a random sample. They are exactly the modulation and
conditioning MLPs:

    1,358,954,496  transformer_blocks.N.norm1.linear
    1,358,954,496  transformer_blocks.N.norm1_context.linear
       16,777,216  context_embedder.token_refiner.refiner_blocks.N.norm_out.linear
        8,388,608  norm_out.linear
        7,340,032  context_embedder.time_text_embed.text_embedder.linear_1
          133,120  x_embedder.proj

The entire main data path - every attention projection, every FFN, and
`proj_out` - came back as `val_9711`. For Hunyuan that happens to cover most of
what the keep-list wants, which is the kind of luck that is worse than a
failure. It still loses `proj_out`, the output layer, which is precisely the
kind of layer a keep-list exists to protect. For Wan it loses everything.

Node names are no alternative. They come back as `node_linear_3` and
`node_MatMul_187`, with no module path at all, on both models.

The cause is `torch.onnx.export`'s own `optimize`, which renames every tensor it
rewrites. With it off, a two-layer probe keeps **100% of weight named over the
same 27 weight initializers** - including `proj_out`, every attention projection
and the FFN. So video exports now default to `optimize=False`. What is given up
is exporter-side graph tidying, which TensorRT redoes during its own build; what
is bought is a keep-list that can name what it protects. The reference graphs are
exported the same way on purpose, so the FP8 engine and the engine it is
compared against differ in precision and in nothing else.

#### The probe's first answer was right by accident, which is not right

The first run reported 100% named with `optimize=False` while the weight count
*fell* from 27 to 4. That should not have been believable and was not believed.
An unoptimised export puts a Transpose between a Linear's `[out, in]` weight and
its MatMul, so a detector looking only at direct GEMM consumers found four
weights in a graph with dozens and computed a share over the four. `graph_weights`
now follows Transpose, Reshape and Cast forward, and the honest answer is the
same one - 100%, over 27 initializers in both arms.

Same shape as the gate that compared a graph against itself, earlier in this
phase, and the same rule settles it: **a green result that proves nothing is
worse than a red one.**

#### Verified, on both models, on the real graphs

With `optimize=False`, re-exported and re-read:

| | named weight share | weight initializers | unmatched patterns |
|---|---|---|---|
| Hunyuan fp16 | **100%** | 780 | **none** |
| Wan fp16, per expert | **100%** | 407 | **none** |

and the keep-lists resolve to the shares Phase 0 predicted on a meta-device
model, by different code, on a different representation:

| build | kept share, measured on the graph | Phase 0 prediction | plan floor |
|---|---|---|---|
| Hunyuan conservative | 33.409% | 33.14% | 0.667 |
| Hunyuan aggressive | 0.591% | 0.50% | 0.503 |
| Wan, one keep-list | **1.629%** | **1.63%** | **0.5081** |

Wan agrees to three decimal places. The small Hunyuan differences are the
corrected patterns themselves - `x_embedder.proj`, `context_embedder.proj_in`
and `proj_out` now count, and `time_proj` no longer pretends to.

`proj_out` being in Wan's kept set at all is the point: 327,680 params, the
output layer, and unreachable on every graph exported before this.

The two Hunyuan builds now differ 56-fold in kept share with floors of 0.667
and 0.503, which is the consequential contrast section 8.4 exists to measure -
one build where the share-based method predicts FP8 cannot pay, and one where it
predicts it can, on the same checkpoint and the same calibration.

#### And the attention count checks the detector against itself

`activation_matmul` came back as **774** on the first unoptimised graph, against
112 on the optimised one. Not a finding about the model: with the optimiser off a
Linear's `[out, in]` weight reaches its MatMul through a Transpose, so neither
input is an initializer and the direct test counts every projection as
attention. The walk now goes backward through the same passthrough ops, and the
two graphs of the same model - 9,071 nodes optimised, 19,072 unoptimised - both
report **112**. A number that survives a change of graph shape is measuring the
model.

### And both calibration captures asked for a video they do not want

The Hunyuan capture died in the VAE decode, trying to allocate **179.46 GiB on a
139.79 GiB card**, after every forward it existed to record had already been
recorded. Phase 2 had already measured that this decode needs tiling - 145.7 GB
without, 44.6 GB with - and the capture simply did not enable it.

The better fix is not tiling. The capture wants transformer inputs; the decode is
waste at any memory cost, so both captures now pass `output_type="latent"`.
Tiling is enabled as well, so that a pipeline which ignores `output_type` still
decodes inside the card rather than taking the capture down with it.

### What the text streams really contain, and what the engine must be sent

`inspect_text_masks` read the pipeline's own `encode_prompt` on three ordinary
prompts:

| stream | positions | valid |
|---|---|---|
| Qwen2.5-VL (prompt) | 1000 | **20 / 17 / 19** |
| ByT5 (quoted lettering) | 256 | **0 / 0 / 0** |
| Wan umT5, for comparison | 512 | 15-16, and **1** for the uncond pass |

Phase 2's "about 19 real tokens in a stream padded to 1,985" is confirmed
exactly. The glyph stream is empty for every prompt this project has ever
rendered, because none asked for legible text.

Three things followed.

**The profile ceiling was a guess under a real allocation.** It was 512; the
encoder's own allocation is 1000. A profile ceiling below a length serving can
really send does not fail at build time - it fails on the first call, with the
output shape left at -1 and a negative allocation behind it. It is now 1000,
and the glyph stream has its own ceiling of 256 rather than inheriting the
first stream's. The text axis spans 0.89% of the attention cost over its whole
range, so carrying the true ceiling costs nothing measurable; there was never a
reason to carry a guess.

**Wan's case is different and benign.** Its umT5 stream is a fixed 512 and its
text rides in *unmasked* cross-attention, so diffusers attends all 512
positions including the ~496 empty ones - and the static-512 graph reproduces
that exactly. One hard architectural limit, not a profile choice.

**And the equivalence gate had never run the shape that ships.** It defaulted
the valid glyph count to the valid prompt count, so both the reference and the
candidate saw a glyph stream full of real tokens, which no prompt produces. Run
properly, at 20 valid prompt positions and an empty glyph stream:

| case | one forward differs | exact-change control |
|---|---|---|
| **20 valid, empty glyph - what ships** | **1.357e-02** | 0.000e+00 |
| 32 valid in both streams - the old default | 1.526e-02 | 0.000e+00 |

The shipping case is marginally *closer* than the case the gate used to run,
and both sit in the same regime: about 3x the worst component against a
component gate that passes (token refiner 4.443e-03 under a bf16 epsilon of
7.812e-03, ByT5 embedder exactly 0). So the graph handles an empty glyph stream
correctly, and the contract holds for the shape serving will really send.

The control being **exactly** 0.000e+00 in both is its own result, and a
stronger one than it looks: padding the prompt stream to two different widths
with the same tokens marked valid produces bit-identical output, so diffusers'
masking is neutral to the bit and the remaining difference is amplification
through 54 blocks rather than disagreement about the masked positions.

## The bill for `optimize=False`, and why it is still the right trade

Exporting without the dynamo optimiser is what lets the keep-list name the
layers it protects - without it, `proj_out` comes back as `val_9711` and the
output layer is quantised in silence. But the same flag turns off things
TensorRT depends on, and the FP8 build found them one assertion at a time.

| TensorRT refused | the real cause | the answer |
|---|---|---|
| `SequenceAt`, `SplitToSequence` (111 + 650 on Hunyuan) | `torch.chunk` lowering | fold the pair back into a plain `Split` |
| `ReduceMean`: "Axis input must be an initializer!" | axes from a `Constant` node | lift every `Constant` into the initializer list |
| the same assertion, again, after that | axes from `Reshape(initializer, initializer)` | evaluate the constant subgraph |

The first two are identities. Lifting a `Constant` into the initializer list
cannot change a number, because an initializer *is* a fixed tensor under a
name, which is what makes it safe to do in place on a 28.7 GB graph for the
cost of its 14 MB protobuf.

**The third one is not**, and that was the point at which patching further
would have been the wrong answer. `Reshape(const, const)` has to be *evaluated*,
and writing an operator evaluator for whichever shape ops looked safe is a
different class of change from moving tensors between lists.

### The optimiser is two things behind one flag, and they separate

    def optimize(self) -> None:
        """... performing constant folding and eliminating redundancies ..."""
        self.model = onnxscript_apis.optimize(self.model)

Constant folding is the half TensorRT needs. Rewriting and fusion is the half
that renames weights. And `onnxscript.optimizer` exposes
**`fold_constants`** on its own, alongside the full `optimize`.

Folding names only the constants it folds; it does not rewrite weights. So both
requirements hold at once, with a maintained implementation doing the
evaluation. Measured on Wan's fp16 graph:

| | |
|---|---|
| sequence groups folded | 0 (already done) |
| constants inlined after folding | **561** |
| **named weight share** | **100.0% -> 100.0%** |

The 561 are the Constant nodes `fold_constants` *creates* - it folds into
Constant nodes rather than initializers, which is why onnxscript ships
`LiftConstantsToInitializersPass` as a separate pass and why the sweep is still
needed after it.

`canonicalise_for_tensorrt` is the single entry point and measures the named
weight share before and after every time, reporting a drop as a finding rather
than a warning. If folding ever renames weights, `optimize=False` bought
nothing, and that has to surface as a blocked build instead of as a quietly
unprotected output layer.

### And the discovery loop is no longer a build

Each of those three refusals was one assertion inside a 30-minute FP8 build,
with no way to know how many more were queued behind it. `check_trt_parse`
parses and stops - no build, no tactic selection, no engine - on an L4, with
errors deduplicated by operator so 650 identical `SequenceAt` lines cannot hide
the second cause. The fixes were never the expensive part; finding out which
one was needed next was.

## The route runs the graph three times, and that is the real constraint

TensorRT accepting the graph was not the end of it. The FP8 build then died
twice on the same allocation:

    Failed to allocate memory for requested buffer of size 457228800000
    while running MatMul node 'node_MatMul_440'

**457 GB for one MatMul.** That is `75,600^2 x 40 heads x 2 bytes` - the entire
attention score matrix, materialised. onnxruntime's CUDA provider does not fuse
attention; PyTorch's SDPA does, which is why Phase 2 ran the whole pipeline in
77.9 GB and this cannot run one layer.

And ModelOpt executes the model **three times** before it writes anything: two
node-exclusion analyses and the calibration itself. The first analysis exists
for a reason worth quoting:

```python
elif quantize_mode in {"fp8", "int8"}:
    output_map = get_extended_model_outputs(...)   # executes the model
    seq_len   = bmm1_input.shape[-1]
    head_size = bmm1_input.shape[-2]
```

It appends an attention input as a graph output and runs a 28.7 GB transformer
at 75,600 tokens **to read two integers**, both of which are statically
derivable - Wan's head size is 128 and its sequence is pinned by section 8.1.

`disable_mha_qdq=True` short-circuits that one on a name match, and the log
confirms it got past ("Disabling QDQ for all MHA nodes"). The build then died in
the second analysis, `find_nodes_from_matmul_to_exclude` ->
`_exclude_matmuls_by_inference` -> the same `get_extended_model_outputs`. So
skipping one inference point does not help: executing this graph in
onnxruntime is unavoidable on this route.

### Which leaves the provider, and that is why `trt` is in the default list

All three inference points take `calibration_eps`, and the TensorRT provider
fuses attention. ModelOpt's own default is `['cpu', 'cuda:0', 'trt']`, and the
last entry is there for exactly this. Both builds now default to `trt`.

**`cuda:0` was a choice of mine and it is measured as unusable at this
envelope.** The two-layer proof that validated this whole route ran on `cpu`,
and could not have surfaced this: being too small to cost anything was the
point of that proof, and that is precisely the limit of what it proved.

### What `disable_mha_qdq` costs, and why the engine is still worth building

With it set, FP8 acts on the projections and leaves attention in high
precision. Phase 2 priced attention at **72% of Wan's FLOPs and 90% of
Hunyuan's**, so this engine's ceiling is low by construction. It is still worth
measuring, because it is a *floor* on what FP8 is worth for video from a real
plan rather than from an argument - and because the alternative requires that
shape lookup to stop being a forward pass, which means patching a third-party
internal to use ONNX shape inference instead of execution. That is the same
class of change as the type-promotion patch, and it is worth doing after there
is a number to improve on, not before.

## Both routes, measured, and the one line between them

The ONNX route's calibration is blocked at the envelope and the torch route's
export is blocked by a missing table entry. Both are now measured rather than
assumed, and they are worth stating side by side because the second is the
better engine.

| | ONNX route | torch route |
|---|---|---|
| calibration runs in | onnxruntime | **PyTorch** |
| attention there | **not fused** - 457 GB for one MatMul | fused; Phase 2 ran the whole pipeline in 77.9 GB |
| export cost | fine | dynamo traces over FakeTensors, roughly the weights |
| attention in FP8 | needs a 457 GB forward pass to read two integers | `export_fp8_mha` ships in ModelOpt |
| blocker | ModelOpt re-emits `reduction` after our strip; TRT EP autotuner also OOMs | **no ONNX lowering for `tensorrt.quantize_op`** |

### The device was load-bearing, and the first verdict was unqualified

"dynamo cannot trace a ModelOpt-quantised model" was reported twice in this
phase as measured. It was measured **on CPU**, and the frames show why that
mattered:

    CPU:   GuardOnDataDependentSymNode: Eq(u0, 1)
           tensor_quant.py:619, `if min_amax < 0:`
    CUDA:  DispatchError: No ONNX function found for
           <OpOverload(op='tensorrt.quantize_op', overload='default')>

`_tensor_quant` is the legacy Python fallback - its own comment says it
"support[s] cpu and amax with any shape" - and it contains a Python branch on a
tensor value. On CUDA the quantiser dispatches to a C++ extension instead and
**traces cleanly**. What is missing there is not tracing but a lowering:
ModelOpt ships `export_fp8`, `export_fp8_mha` and
`scaled_dot_product_attention` in `modelopt.torch.quantization.export_onnx`, as
symbolics for the *legacy* exporter. That is why legacy yields a correct 50/50
Q/DQ and dynamo yields nothing at all.

`torch.onnx.export`'s dynamo path accepts a `custom_translation_table`, so the
gap is one mapping from `torch.ops.tensorrt.quantize_op.default` to an
onnxscript function emitting QuantizeLinear/DequantizeLinear. Bounded, testable
on the two-layer model for pennies, and outside what Phase 4 was green-lit for -
so it is recorded here and not started.

### One conclusion retracted

A 458 GB allocation inside TensorRT's autotuner and a failed reference build
arrived together, and this document briefly had them as one finding: that
TensorRT cannot fuse our attention, and therefore no engine can be built. The
reference build had in fact failed earlier and for a mundane reason of mine -

    Input tensor encoder_hidden_states has static dimensions that don't match
    kMIN dimensions in profile index 0. [1,512,4096] vs [1,1,4096]

Wan traces its text axis static and `video_profiles` offered it a range.
TensorRT rejects that before selecting a single tactic, so that build was never
a test of fusion. **The fusion question is open**, and the fixed reference build
is what answers it. The profile rule now follows the export's own
`neutralised_inputs` decision, the test asserts the correspondence in both
directions, and the plan builders compute profiles from the spec instead of
trusting a file written hours earlier.

## The graphs do not build at the envelope, and that is not an FP8 problem

The **fp16 reference** plan - no quantisation anywhere in it - fails:

    Could not find any implementation for node
    {ForeignNode[...node__unsafe_view + node_view_411 + node_view_412]}
    cheapest tactic found: 917,554,176,000 bytes

917 GB is `75,600^2 x 40 heads x 4 bytes`: the attention score matrix in fp32.
TensorRT is not fusing this attention, so every tactic it can find materialises
that matrix, and none of them fit on any card that exists. Attention in these
graphs is **decomposed** - 774 MatMuls with Softmax between pairs, no single
attention op - so TensorRT has to pattern-match it, and the failing node is
wrapped in `__unsafe_view` and two `view` nodes sitting inside the pattern.

That is the residue `optimize=False` leaves behind, which inverts the trade made
for the keep-list: **a nameable graph that cannot be built is worth nothing.**

### Shape is not a usable anchor, measured

If the optimiser has to go back on, the keep-list needs an anchor that survives
it. Weight shape was the obvious candidate - Hunyuan's modulation is 54
identical 12288x2048 matrices - and it is exact if and only if the shapes of
protected weights never occur among unprotected ones. On a meta-device model:

| | colliding shapes | hot modules wrongly protected |
|---|---|---|
| Hunyuan conservative | 2 | **444** |
| Hunyuan aggressive | 2 | **444** |
| Wan conservative | 1 | **320** |

Wan's `condition_embedder.time_embedder.linear_2` is 5120x5120 and so are all
120 of `blocks.N.attn1.to_q/k/v`. A shape-anchored keep-list would hold 320
hot-path projections out of FP8 and report that it had protected seven modules.
Not usable, and it fails the same way on both models.

### What is left, in the order it should be tried

1. **Does an optimised graph build at all.** Being tested. If it does, the
   problem is well posed and the question becomes how to recover parameter
   names on a graph whose optimiser renamed them.
2. **Byte-identical matching.** The weights are the same tensors in both
   exports; only the names differ. Hashing every 2-D initializer in the
   nameable graph and in the buildable one recovers the mapping exactly, with
   a check that each kept weight found exactly one match. Costs a read of both
   files and nothing else.
3. **Emit attention as one op.** If the optimised graph also fails to build,
   pattern matching is the wrong thing to rely on. `torch.onnx.export`'s dynamo
   path takes a `custom_translation_table`, so
   `aten.scaled_dot_product_attention` could lower to a single node TensorRT
   recognises instead of to a decomposition it has to recognise. That makes
   fusion a non-question rather than a gamble - and it is the same mechanism
   the torch FP8 route needs for `tensorrt.quantize_op`.

If the optimised graph does not build either, the finding is larger than
anything about FP8: these models may not be buildable as single TensorRT
engines at 720p and five seconds, which reopens the envelope rather than the
method.

## Measured: FP8 pays on both video models, against a baseline that computes

**This section replaces one titled "FP8 does not pay on video, and the
plan-size ratio does not predict speed". That conclusion was drawn against fp16
engines whose output is 100% NaN** (see the correction at the top). Re-measured
against bf16 plans that were each verified finite first:

| engine | plan | plan ratio | **median ms** | vs bf16 | old, vs NaN fp16 |
|---|---|---|---|---|---|
| Wan high-noise bf16 | 28.60 GB | - | 10788.9 | - | - |
| Wan low-noise bf16 | 28.60 GB | - | 10764.7 | - | - |
| **Wan high-noise fp8** | 14.54 GB | 0.5083 | **9001.6** | **1.199x** | 1.021x |
| **Wan low-noise fp8** | 14.54 GB | 0.5083 | **8998.6** | **1.196x** | not timed |
| HunyuanVideo 1.5 bf16 | 16.62 GB | - | 10079.0 | - | - |
| **Hunyuan fp8 aggressive** | 8.38 GB | 0.5046 | **9219.3** | **1.093x** | 0.939x |
| **Hunyuan fp8 conservative** | 11.09 GB | 0.6680 | **9284.4** | **1.086x** | 0.939x |

Both fp16 plans were **refused** by the benchmark rather than timed, which is
the guard working:

    [bench] ...-fp16: REFUSED - output 'noise_pred' has 4838400 NaN, 0 inf,
    4838400 unique value(s). The engine runs and computes nothing; timing it
    would produce a reproducible meaningless number.

Wan's two bf16 experts agree to 0.22% and its two FP8 experts to 0.03%, which
is the internal check that the harness is stable - the experts are
architecturally identical and differ only in weights. Their speedups agree to
0.3% (1.199x and 1.196x), measured from separate references.

**Why the sign flipped.** The dead fp16 engines were *faster* than the valid
bf16 ones (Hunyuan 8800.5 against 10079.0), because a weakly-typed fp16 build
selects fp16 attention kernels - and those are exactly the kernels that
overflow. So the broken baseline was not merely wrong, it was **flattering**,
and it made FP8 look like a loss by about the same margin that FP8 actually
wins. A fast, reproducible, wrong denominator is the worst kind.

Transformer forward only, median of 20 after 3 warmups. Phase 2 priced the
transformer at 99.5% of Hunyuan's wall clock and 98.6% of Wan's, so this is
very nearly the whole generation.

**The noise band, measured rather than assumed, and per model.** Within one
container the spread over 20 iterations is under 0.4%. *Across* containers it is
wider, and how much wider is a property of the model rather than of the harness:

| plan | repeat medians | cross-container range |
|---|---|---|
| Hunyuan fp16 (NaN engine) | 8924.0 / 8860.5 / 8800.5 | **1.4%** |
| Wan high-noise fp16 (NaN engine) | 9250.8 / 9290.8 | **0.43%** |
| Hunyuan fp8 aggressive | 9302.2 / 9219.3 | **0.90%** |
| Wan high-noise fp8 | 9096.4 / 9001.6 | **1.05%** |

The first two rows were measured on engines that compute nothing, but they
remain valid as measurements of *timing* noise: container placement does not
care what the kernels produce. The last two are the same spread on engines that
do compute, and they agree - about 1%.

So there is no single threshold to apply. The rule this phase ended up using:
**compare against a reference median measured in the same container**, and treat
a gap as real only if it exceeds that model's own observed repeat range.
`benchmark_video_plans` times every plan in one container for exactly this
reason, and the three Hunyuan fp16 runs are why the rule exists - an earlier
draft of this section called a 0.8% Wan result a "gain" on the strength of two
numbers from two different containers.

**The plan halved and the engine did get faster.** Three engines within 0.01 of
the same plan ratio, all measured against references verified finite:

| engine | plan ratio | attention share | speedup |
|---|---|---|---|
| FLUX.2 (image) | 0.51 | lower | **1.35x** |
| Wan 2.2 high-noise | 0.5082 | 72% | **1.199x** |
| Hunyuan aggressive | 0.5046 | 90% | **1.093x** |

**The share predicts plan size to within 0.34% and predicts speed with a
discount set by the attention share.** Not "not at all" - that was this
document's conclusion for one day, and it was an artifact of three NaN
denominators. The ordering is exactly what Amdahl predicts: the more of the
model's time is attention, the less a weight-only format buys. FLUX.2 at the
same plan ratio gets 1.35x, Wan at 72% attention gets 1.199x, Hunyuan at 90%
gets 1.093x.

`docs/fp8-when-it-pays.md` therefore needs a discount term rather than a
boundary: the plan-size ratio gives the ceiling, and the attention share says
how much of it is reachable. Phase 2's instinct was still right in kind - "a
1.35x on the linear part of an 1.87 exponent is a small number" - it was just
not as small as a dead baseline made it look. `docs/fp8-when-it-pays.md` needs
that boundary stated: it is a reliable plan-size model and a reliable *image*
speed model, and neither of those makes it a video speed model.

Phase 2 said so, and this phase should have believed it: "FP8 shrinks *weights*
and at 111,600 tokens the pipeline is spending its time in *attention*... A
1.35x on the linear part of an 1.87 exponent is a small number."

### The cause: strongly-typed FP8 forces the model's own fp32 casts

Same model, same shapes, one weakly-typed fp16 build and one strongly-typed
FP8 build, read off the plans with EngineInspector. **Both rows are Wan
high-noise** - every dtype table in this document names its model, because
these two architectures produce deceptively similar counts and comparing across
them has already produced one wrong claim in this phase:

| Wan high-noise | layers | `Half` | `Float` | `FP8` |
|---|---|---|---|---|
| fp16 plan | 1,179 | **5,059 (92%)** | 254 (4.6%) | 0 |
| FP8 plan | 1,219 | 2,394 (39%) | **2,829 (46%)** | 723 |

Inserting Q/DQ moved roughly **2,575 tensors from fp16 into fp32**. The FP8
engine runs 46% of its tensors in the slowest precision available, where the
fp16 engine ran them in fp16.

TensorRT has no weakly-typed FP8 path, so an FP8 build must be
`strongly_typed`, and a strongly-typed network gets exactly the precisions the
graph declares. The graph declares fp32 wherever the *model* writes `.float()`
- and Wan writes it often: `FP32LayerNorm`, `scale_shift_table`, and
everything in diffusers' `_keep_in_fp32_modules`. A weakly-typed fp16 build is
free to demote all of that and does. A strongly-typed build must honour it.

So the FP8 engine is not "fp16 plus FP8 GEMMs". It is **"fp32 wherever the
model wrote `.float()`, plus FP8 GEMMs"**.

That was the obvious next lever, and it was worth pulling: if the fp32 was the
cost, removing it should have paid. **It did not** - see "Stripping the fp32"
below. The promotion is real, it is wasteful, and removing most of it changed
the latency by about a point of ratio. The fp32 was a symptom sitting next to
the cause, not the cause.

### Three explanations, two controls, and the one that survived

Candidates, in the order this document believed them:

1. **Amdahl alone.** Attention is 72% of Wan's FLOPs and 90% of Hunyuan's,
   capping any weight-only win near 1.16x. Withdrawn mid-phase on the grounds
   that a ceiling cannot explain a measured *loss* - then **reinstated**, once
   the other two had been falsified and the residual loss turned out to be
   small, invariant, and immovable.
2. **Q/DQ overhead.** Plausible: Hunyuan aggressive carries 3,080 extra
   quantise/dequantise ops against Wan's 1,600. The prediction was that the
   conservative build, with 662 quantised GEMMs instead of 770, would be
   measurably less bad.
3. **fp32 promotion.** The 46% `Float` measurement above. Falsified by the
   demotion experiment in the next section.

It is not. Conservative and aggressive land **1.3 ms apart in a 9,500 ms
forward** - 0.014% - with plans 2.68 GB apart and keep-lists differing 56-fold
in kept weight. The penalty is **invariant to how much of the model is
quantised**, which is what the fp32-promotion explanation predicts and what the
Q/DQ-overhead explanation cannot accommodate.

That invariance also settles section 8.4 as a *speed* question: the keep-list
choice does not move latency at all. It moves plan size and it moves quality,
and nothing else.

### Stripping the fp32: the experiment that closed the question

If a strongly-typed build honours every fp32 the graph declares, then the
graph should stop declaring it. `demote_fp32_in_graph` retypes fp32 to fp16
before Q/DQ insertion: `Cast`-to-FLOAT becomes FLOAT16, inline FLOAT
initializers are converted, external FLOAT initializers are converted by
rewriting the sidecar bytes, and FLOAT on inputs/outputs/value_info is retyped.
`stash_type` and int64 shape tensors are deliberately left alone.

What it rewrote:

| | Casts | inline weights | declarations | external weights |
|---|---|---|---|---|
| Wan high-noise | 963 | 325 | 3,862 | 127 (117.8 MB) |
| Hunyuan | 652 | 287 | 2,823 | 0 |

The engine changed in exactly one respect, which is what makes this a clean
experiment. Hunyuan aggressive, same model before and after:

| Hunyuan aggressive | layers | `Half` | `Float` | `FP8` |
|---|---|---|---|---|
| FP8, first build | 1,341 | 3,646 (48.5%) | **2,533 (33.7%)** | 1,329 (17.7%) |
| FP8, fp32 demoted | 1,341 | **4,739 (63.1%)** | **1,439 (19.2%)** | 1,329 (17.7%) |

fp32 nearly halved and the freed tensors became fp16. **FP8 coverage did not
change at all** - 1,329 tensors both times, and the same 1,341 layers. So
demotion did not unblock any new quantised execution; it only made the
*non*-GEMM arithmetic around it cheaper. That isolates the variable: the one
difference between these two engines is fp32-versus-fp16 on tensors FP8 never
touched.

For scale, Wan's fp16 engine runs **5,059 of 5,473 tensors (92%) in `Half` and
254 (4.6%) in `Float`** - so even the demoted FP8 engine carries four times the
fp32 of a weakly-typed fp16 build. The demotion is partial by design:
`stash_type` paths and TensorRT's own promotions are left alone.

**And the latency barely moved - which is the one part of this experiment the
NaN bug did not touch.** The FP8 engines are numerically sound, so their
absolute timings were always valid; only their *ratios* to the fp16 baseline
were corrupt. The demotion effect is the difference between two FP8 timings, so
it survives:

| engine | plan | before | after | change |
|---|---|---|---|---|
| Wan high-noise fp8 | 14.60 -> 14.54 GB | 9177.0 | 9096.4 | **0.9% faster** |
| Hunyuan aggressive fp8 | 8.41 -> 8.38 GB | 9505.2 | 9302.2 | **2.1% faster** |

Both are at or inside the ~1% cross-container repeat band measured on these
same plans, so demoting fp32 bought **nothing measurable**. Re-timed later in a
different container the demoted plans came back at 9001.6 and 9219.3, which is
another 1.0% and 0.9% away - the spread between containers is the same size as
the effect.

**The falsifiable prediction, and its outcome.** Stated before the rebuild: *if
the 46% fp32 was the cost, `Half` should return near 90% and the latency should
move toward the Amdahl ceiling; if it does not move, the fp32 was never the
cost.* `Half` went to 63%, not 90%, and the latency did not move outside the
noise band. **The second branch is what happened**, and that conclusion stands
independently of the baseline bug because both sides of it are FP8 timings.

What does *not* stand is what this section used to conclude from it. It read the
null result as "FP8's entire benefit is memory, not time", on the strength of
FP8 appearing to lose against fp16. Against a reference that computes, FP8 is
**1.199x on Wan and 1.093x on Hunyuan** - so FP8 buys both memory and time, and
the demotion simply is not where the time comes from.

The remaining untried lever is the `optimize=True` export, which would hand
TensorRT a fused attention pattern instead of a decomposition. On the corrected
picture that is a plausible route to a faster engine at *any* precision, and the
attention-in-FP8 lowering (`tensorrt.quantize_op`) is the one that could raise
the FP8 ceiling, because attention is the share Amdahl is discounting.

### TensorRT wins, and by less than the NaN engines claimed

The fp16 figures this section used to quote - 1.31x and 2.03x - came from
engines that compute nothing. Re-measured against bf16 plans verified finite,
with a PyTorch baseline taken in the **same envelope and the same container
configuration** as the engines (the quality-gate reference renders, rather than
Phase 2's separate run):

| | PyTorch, this envelope | TensorRT bf16 | gain |
|---|---|---|---|
| Wan high-noise | 12,664 ms (fp16) | 10,789 ms | **1.17x** |
| Wan low-noise | 12,582 ms (fp16) | 10,765 ms | **1.17x** |
| Hunyuan, trimmed | ~18,088 ms (Phase 3) | 10,079 ms | **1.79x** |

The Wan baseline is the per-call median from the five-container floor render at
1280x720/81f/40 steps, so it is a like-for-like comparison in everything but
the dtype of the reference (PyTorch fp16 against a bf16 engine; Phase 2's bf16
PyTorch figure of 12,106 ms is 4.6% away, and using it instead gives 1.12x).
The Hunyuan baseline is still Phase 3's trimmed estimate and is the weakest
number here - it is owed a same-envelope PyTorch render.

TensorRT still pays most where PyTorch was worst, which is the shape Phase 2
predicted: Hunyuan ran at 17% of an H200 (34% after the trim) against Wan's
54%, and that headroom is what the engine recovers.

**Phase 2's headline still partly inverts, by a smaller margin.** Per
transformer call Hunyuan is now faster than Wan - 10,079 ms against 10,789 -
having been 1.5x slower in PyTorch. Per clip Wan still wins, since Hunyuan runs
100 calls against Wan's 80 (1,008 s against 863 s), so "model choice is worth
3.7x" (1.86x after the trim) becomes about **1.17x** once both run as engines.
Most of what Phase 2 attributed to architecture was a PyTorch utilisation
problem, and that conclusion survives the correction intact.

### The answer to the brief

The brief asked for "a defensible answer to does FP8 pay on video, and where".
Measured against bf16 engines each verified to compute:

**FP8 pays on both video models: 1.199x on Wan 2.2 and 1.093x on
HunyuanVideo 1.5, on top of TensorRT's own 1.19x over PyTorch.** The two
compose: Wan goes from 12,848 ms per call in PyTorch to 9,002 ms as an FP8
engine, a **1.43x** end-to-end on the transformer, which is 98.6% of its wall
clock.

**And where** is the useful half of the answer. The gain is the plan-size
ratio discounted by the attention share, because FP8 shrinks weights and
attention has no weights:

| | plan ratio | attention share | FP8 gain |
|---|---|---|---|
| FLUX.2 (image) | 0.51 | lower | 1.35x |
| Wan 2.2 | 0.5083 | 72% | **1.199x** |
| HunyuanVideo 1.5 | 0.5046 | 90% | **1.093x** |

So the keep-list rule predicts the ceiling and the attention share predicts how
much of it is reachable. That is a sharper tool than this phase expected to
produce, and it was nearly lost: for one day this document concluded the
opposite, from three baselines that were 100% NaN.

The fp32 demotion is settled separately and negatively - it bought nothing
measurable, and both sides of that comparison were FP8 timings, so it is
unaffected by the baseline bug.

What remains untried is the `optimize=True` export and the attention-in-FP8
lowering (`tensorrt.quantize_op`). The second is now the interesting one: the
attention share is exactly what is discounting the FP8 gain, so quantising
attention is the only lever that attacks the term in the denominator.

## Plan sizes: four engines, four predictions, all within 0.34% of their floors

| engine | kept share | floor | **measured ratio** | above floor | plan |
|---|---|---|---|---|---|
| Wan 2.2 high-noise | 1.63% | 0.5081 | **0.5102** | +0.0021 | 14.60 GB |
| Wan 2.2 low-noise | 1.63% | 0.5081 | **0.5102** | +0.0021 | 14.60 GB |
| Hunyuan aggressive | 0.59% | 0.5030 | **0.5064** | +0.0034 | 8.41 GB |
| Hunyuan conservative | **33.4%** | **0.6670** | **0.6680** | **+0.0009** | 11.09 GB |
| Wan high-noise, fp32 demoted | 1.63% | 0.5081 | **0.5082** | **+0.0000** | 14.54 GB |
| Hunyuan aggressive, fp32 demoted | 0.59% | 0.5030 | **0.5046** | +0.0017 | 8.38 GB |

Every floor was computed in Phase 0 from a meta-device model, before a byte was
exported, from weight counts alone. Every plan landed within **0.34%** of it,
across **two architectures** and a **56-fold range of kept weight**. The two
demoted engines landed closer still - Wan's **+0.0000** is the floor exactly,
which makes sense: demoting fp32 removed the last weights that were not being
counted at one byte. Wan's two
experts agree to four decimal places, which is the internal check that the
pipeline is deterministic - they are architecturally identical.

So `docs/fp8-when-it-pays.md` is a decision tool, not a retrospective
observation. Whether FP8 is worth attempting on a new architecture can be
answered by counting weights on a meta device, before any export exists.

### Two questions, and conflating them was a defect

Hunyuan's conservative build gave the **tightest prediction of the four**,
+0.0009, and it is the one engine where FP8 is least likely to pay. Those facts
are not in tension, and the verdict function was reporting them as one:

* **How far above the floor** a plan lands says whether the share predicted the
  plan.
* **How low the floor is** says whether FP8 has anything left to win, and that
  is set by the keep-list rather than by the build.

A floor of 0.667 leaves FP8 at most 33% of the weight to remove. FLUX.1's floor
was 0.666 and FP8 came out *slower* there. The first version of this verdict
said Hunyuan conservative was "as close to its floor as FLUX.2, where FP8 paid
1.35x" - true of the prediction, badly misleading about the engine. The report
now carries `share_predicted_the_plan` and `floor_leaves_room` separately.

### What that means for the two models

**Wan: FP8 pays, at either expert.** 1.63% kept, floor 0.508, measured 0.5102 -
FLUX.2 territory, where FP8 returned 1.35x. The remaining question is a
benchmark.

**Hunyuan: only if its modulation can be quantised.** Its per-block modulation
is 33% of the weight, so protecting it puts the floor at 0.667 and leaves FP8
a third of the model to work on - the FLUX.1 position, which was slower. The
aggressive build at 0.5064 is the only viable FP8 Hunyuan, and it is viable
*only if* the temporal quality harness accepts quantised modulation. That is
now a quality question with a measured engine behind it rather than a
speculation.

That is a sharper answer to the brief's "does FP8 pay on video, and where" than
a single number: **it pays on Wan either way, and on Hunyuan only by giving up
the protection FLUX.1 taught us to keep.**

### Q/DQ and a dynamic text axis cannot be built together

Both Hunyuan FP8 plans first failed, identically, on the same node:

    Failed to find fallback kernel. tactics.size() 24
    ForeignNode[val_175 + ONNXTRT_ShapeShuffle_96...node_view_616 + ...]

Identical for a keep-list holding 118 modules and one holding 10, which rules
out the number of fp16/FP8 boundaries. Hunyuan's fp16 reference builds. Wan's
FP8 plans build. The one structural difference is the **dynamic text axis** -
Wan's umT5 is a static 512 - and the failing node is a shape-shuffle subgraph
full of views, which is exactly where a dynamic dimension lives. Pinning the
text profile builds immediately, at 64 GiB and at 100 GiB alike, so it is not
workspace.

**This has a cost and is not a free fix.** Hunyuan's dynamic text axis exists so
that padding is unnecessary and no attention mask is needed, which is what
bought Phase 3's 2.00x. An FP8 Hunyuan engine must either pad the text back,
surrendering part of that, or build one plan per text length. Nobody should
promise an FP8 Hunyuan engine without knowing the dynamic axis is unavailable.

## How it was measured: FP8 pays on Wan, and the share predicted the plan

| | |
|---|---|
| FP8 plan | **14,597,782,172 bytes (14.60 GB)** |
| fp16 reference plan | 28,609,494,932 bytes (28.61 GB) |
| **plan-size ratio** | **0.5102** |
| predicted floor | 0.5081 |
| **above the floor** | **+0.0021** |
| quantised weight share | 98.37% |
| build | 287 s, strongly typed, 64 GiB workspace |

Phase 0 predicted "0.50 to 0.58 against a floor of 0.508, and that FP8 pays",
from a meta-device model before a single byte was exported. The measured ratio
is **0.5102** - inside the band, and **closer to its floor than FLUX.2 was**:

| | floor | measured | above floor | FP8 was |
|---|---|---|---|---|
| FLUX.1 | 0.666 | 0.82 | +0.15 | slower |
| FLUX.2 | 0.503 | 0.51 | +0.01 | **1.35x faster** |
| **Wan 2.2 high-noise** | **0.508** | **0.5102** | **+0.002** | to be benchmarked |

So the keep-list rule in `docs/fp8-when-it-pays.md` has now predicted the plan
on a third architecture and in a second modality. The prediction was made on
weights alone, before the export existed, and the plan came in 0.2% above the
arithmetic floor. **The speed question is now a benchmark rather than an
argument.**

### What this engine does and does not quantise

400 GEMMs on both operands, 7 held by the keep-list, none skipped for want of
an activation range. 800 QuantizeLinear and 800 DequantizeLinear, 1,600
zero-points, every one FLOAT8E4M3FN.

**Attention is not quantised here.** These graphs decompose attention into
MatMuls with no weight behind either operand, which this pass correctly leaves
to TensorRT's own fMHA path. Phase 2 priced attention at 72% of Wan's FLOPs, so
this is a *floor* on what FP8 is worth for this model rather than its ceiling -
and a floor measured from a real plan, which is worth more than a projection
from a share.

### How the scales were obtained, after the obvious route closed

ModelOpt's ONNX path cannot run these graphs. Three attempts, and the decisive
one is that onnxruntime partitions the graph between execution providers and the
partition cuts the attention pattern, so TensorRT cannot fuse what it is handed;
no workspace setting repairs a bisected pattern. ModelOpt needs three executions
of the full graph - two exclusion analyses and the calibration - and onnxruntime
cannot deliver one.

So the two halves were separated and each done where it is cheap:

* **Scales in PyTorch.** `capture_quant_amax` replays the eight already-captured
  calibration forwards and records per-module weight and input amax. Attention
  fuses there - Phase 2 ran the entire pipeline in 77.9 GB, against 457 GB for a
  single MatMul under onnxruntime. 407 modules, widest activation range 73.6 on
  the cross-attention queries against weights near 0.1, a 700x spread between
  the two operands of one GEMM and the reason each gets its own scale.
* **Q/DQ in the graph.** `insert_fp8_qdq` wraps both operands of every
  quantisable GEMM the keep-list does not hold, with scale `amax / 448` and raw
  E4M3 zero-points. On CPU, with no onnxruntime anywhere in it.

Three defects surfaced on the way, each caught by a gate that already existed:

1. The insertion looked for weights among a GEMM's *direct* inputs and found 4
   in a 407-weight graph, because `optimize=False` puts a Transpose between
   every Linear's weight and its MatMul. The same bug, in the same graph shape,
   as one already fixed in `attention_matmuls` - and the backward walk that
   fixed it was sitting in the same file.
2. `min_expected` was the number of nodes the keep-list *holds* (7) rather than
   the number it does not (400). A floor of 7 would have passed a run that
   quantised almost nothing.
3. `DequantizeLinear` takes its output type from its scale, so fp32 scales
   emitted fp32 into an fp16 graph and the first bias add failed at parse with
   "SUM must have same input types. But they are of types Float and Half."

## Where Phase 4 stands

### Built

| plan | fp16 | bf16 | weights |
|---|---|---|---|
| HunyuanVideo 1.5 | **16.61 GB** | **16.62 GB** | 16.6 GB |
| Wan 2.2 high-noise | **28.61 GB** | **28.60 GB** | 28.7 GB |
| Wan 2.2 low-noise | **28.61 GB** | **28.60 GB** | 28.7 GB |

Six plans: both models, both precisions, both Wan experts. bf16 and fp16 agree
to within 0.03%, which is what two two-byte formats should produce and is a
useful consequence: **the plan-size ratio is insensitive to which reference it
is taken against**, so only the *quality* comparison needs the fp16 baseline.
Section 8.5's denominator does not depend on the dtype question at all.

Plus six FP8 plans, four first-build and two with the graph's fp32 demoted:

| FP8 plan | kept share | first build | fp32 demoted |
|---|---|---|---|
| Wan high-noise, conservative | 1.63% | 14.60 GB | **14.54 GB** |
| Wan low-noise, conservative | 1.63% | 14.60 GB | not built |
| Hunyuan, aggressive | 0.59% | 8.41 GB | **8.38 GB** |
| Hunyuan, conservative | 33.4% | 11.09 GB | not built |

**Twelve plans in all.** The two demoted engines were not rebuilt for their
siblings because the latency result closed the question - demotion bought about
a point of ratio and left Hunyuan slower than fp16, so building Wan low-noise
and Hunyuan conservative again would only confirm a plan size already predicted
to four decimal places.

All six reference plans come from the **unoptimised** graphs, so every parameter
name survives and the keep-list still reaches `proj_out`. Three unquantised plans each weighing
essentially their own weights is the cross-check that the whole
export-canonicalise-build pipeline is sound, and it is the first end-to-end
confirmation this phase has had.

One workspace figure covers both models. Hunyuan's joint sequence is 112,112
against Wan's 76,112, so its unfused score matrix would be 806 GB against
Wan's 917 GB - different head counts, 16 at dim 2048 against 40 at 5120 - and
64 GiB of workspace admits a fused tactic for both. Section 8.5 now has its
denominators.

### Verified

* Six reference graphs - Hunyuan bf16/fp16, Wan bf16/fp16 per expert - all
  canonical, 100% of weight carrying a parameter name.
* Wan parses in TensorRT at both precisions: 21,246 layers fp16, 21,326 bf16.
* Keep-lists resolving to Phase 0's predicted shares, Wan to three decimals
  (1.6288% on the graph against 1.6288% on a meta model, drift 0.00e+00).
* Both calibration captures, each Wan expert only on its own side of the
  integer boundary.
* The equivalence gate on the shape that ships, empty glyph stream included.

### The bug the plan build found

TensorRT refused Hunyuan's graph at parse with a single error:

    node 11316, node_mul_9061, Mul (parseNode): INVALID_NODE
    ITensor::getDimensions: broadcast dimensions must be conformable

`fold_split_to_sequence` derived a split's arity from how many `SequenceAt`
nodes read it. Where a graph consumes only some pieces - and Hunyuan's does -
a `chunk(6)` over a 12288 axis became `Split(num_outputs=2)`, cutting
6144-wide pieces instead of 2048-wide. Nothing upstream objected; it surfaced
hundreds of nodes later.

Arity now comes from the split specification: explicit sizes give it outright, a
scalar chunk gives it with a static extent, and with neither the fold declines.
Unread pieces take an empty output name, which is how ONNX spells "not
produced", so a partially consumed split keeps its real arity - a case the old
rule could not express and silently corrupted.

Two things to carry from how it was found. Wan parsed and that was generalised
to both models without checking Hunyuan, which is the same unqualified
generalisation as the CPU-only dynamo verdict. And the fold writes **in place**
- chosen so repairing a 16.6 GB graph costs a 14 MB write - which means a
destructive pass with a bug in it leaves no recoverable artifact. Hunyuan had to
be re-exported, not repaired.

### The ONNX FP8 route is closed at this envelope

Three attempts, three distinct causes eliminated:

| attempt | outcome |
|---|---|
| `calibration_eps=cuda:0` | 457 GB for one MatMul; ORT does not fuse attention |
| `eps=trt`, 8 GiB workspace | same allocation, same failure |
| `eps=trt`, **64 GiB** workspace | `ONNXTRT_Broadcast` subgraph, no implementation |

The last is decisive and different in kind. A **direct** TensorRT build of the
whole graph succeeds - that is the 28.61 GB plan - while ORT's provider fails on
a subgraph *it* partitioned, with a broadcast node it inserted at the boundary.
ORT splits the graph between execution providers and the split cuts the
attention pattern apart, so TensorRT cannot fuse what it is handed. No workspace
setting repairs a bisected pattern.

And ModelOpt needs that inference: two exclusion analyses plus calibration, all
on the full graph. `disable_mha_qdq` skips one; the other is unconditional.

### Two routes remained; the first was built

1. **Scales from PyTorch, Q/DQ inserted here. Built, and it is what produced
   every FP8 plan above.** `capture_quant_amax` takes per-module weight and
   input amax with hooks in PyTorch, where attention fuses and Phase 2 already
   ran the whole pipeline in 77.9 GB; `insert_fp8_qdq` then writes
   QuantizeLinear/DequantizeLinear onto both operands of every quantisable GEMM
   the keep-list misses, using the weight names `optimize=False` preserves. No
   third-party inference anywhere. This is the route that closed the phase.
2. **The torch route's missing lowering** - one `custom_translation_table` entry
   for `tensorrt.quantize_op`, which also unlocks `export_fp8_mha` and therefore
   **attention** in FP8. Still unbuilt, and it is the only remaining route that
   could change the verdict rather than confirm it: every FP8 result here
   quantises projections while attention stays in fp16, and attention is where
   the time goes. It is new infrastructure and outside what Phase 4 was
   green-lit for.

### Rendering through a plan: the shim, and what reading the call site changed

`benchmark_video_plans` feeds an engine random tensors, which answers "how fast"
and deliberately not "is it the same clip". Closing the second question needs
the engine standing where the diffusers transformer stands, inside the real
pipeline, so the VAE, the scheduler and the text encoders are the ones the
reference used and precision is the only variable.

`EngineTransformer` is that stand-in. It refuses far more than it coerces,
because every input it could mishandle produces a video rather than an
exception: a dropped mask makes the engine attend to padding, a wrong envelope
broadcasts, a positional call feeds the right name the wrong tensor.

**The interface was read, not assumed.** The first draft carried a hand-written
list of "what the pipelines probably pass", which is the species of guess that
has cost this project an expensive failure in every phase. CPU-only, no weights:
`inspect_transformer_call_site` parses the installed diffusers source and
reports the actual call. Two things it found that the guess had wrong:

| | guessed | measured |
|---|---|---|
| Hunyuan's conditioning | passed by keyword | arrives via `**cond_kwargs`, built from `guider_inputs` |
| `cache_context` | not modelled | **required** - both loops wrap the call in it |
| Wan's call site | `self.transformer(...)` | `current_model(...)`, rebound per step |

The exact calls, from diffusers' source:

    # WanPipeline, per step, after selecting the expert by timestep
    current_model = self.transformer if t >= boundary_timestep else self.transformer_2
    with current_model.cache_context("cond", step_index=i, sigma=..., num_inference_steps=...):
        noise_pred = current_model(hidden_states=..., timestep=...,
                                   encoder_hidden_states=...,
                                   attention_kwargs=..., return_dict=False)[0]

    # HunyuanVideo15Pipeline, per guider batch
    with self.transformer.cache_context(context_name):
        guider_state_batch.noise_pred = self.transformer(
            hidden_states=..., image_embeds=..., timestep=...,
            attention_kwargs=..., return_dict=False, **cond_kwargs)[0]

Three consequences worth recording:

1. **`cache_context` is mandatory and correctly a no-op here.** What it caches
   is block-level activation reuse across steps; a plan has no blocks to reuse,
   because the engine *is* the whole forward. Accepting the call and discarding
   the hint is exact rather than approximate - there is no caching being skipped.
2. **Classifier-free guidance does not double the batch.** Both loops call the
   transformer once per conditioning and combine afterwards, so a plan with a
   batch-1 profile is sufficient. The shim still names guidance if a doubled
   batch ever arrives, because the opposite assumption would broadcast.
3. **Wan's two experts are two separate stand-ins**, bound to `transformer` and
   `transformer_2`, selected by `t >= boundary_ratio * num_train_timesteps`.
   One shim over one plan would silently render the whole trajectory with the
   wrong expert for part of it.

### The mask-free engine cannot take an arbitrary prompt, and the shim says so

The most consequential thing reading the call site surfaced. Hunyuan's loop
passes `encoder_attention_mask` and `encoder_attention_mask_2` - the real
`prompt_embeds_mask` from the text encoder, which for any prompt shorter than
the padded width is **not** all-ones.

Those two arguments are exactly the ones this phase *neutralised* to get Phase
3's mask-free fast path. The engine cannot see them. So handing it a padded
prompt means it attends to the padding and renders a clip that looks fine and is
not the reference, with nothing downstream to catch it.

`EngineTransformer._verify_neutral` refuses that case and names both legitimate
remedies: trim the conditioning to its valid prefix so the mask really is
all-ones (what the engine was built for), or rebuild with the masks bound and
give up the fast path. A `mask_tolerance` exists for a caller who has *measured*
that a particular padding is harmless, and defaults to zero.

This tightens the FP8 verdict rather than changing it. The Hunyuan FP8 plan
already could not carry a dynamic text axis; now it is clear that it also
requires the valid token count to equal the length it was exported at. Combined
with being 5.4% slower than fp16, there is no envelope in which that plan is the
right thing to serve. **The quality gate's first job is therefore to establish
the prompt-length policy for the fp16 engines**, which have no such constraint,
rather than to score an FP8 plan that cannot take the prompts.

### The quality gate: what it costs, and why the floor has to be cross-container

The harness itself already existed from Phase 3 (`inference/video_score.py`:
metrics, `reference_profile`, `judge`) along with its scoring functions
(`serverless/modal_video_score.py`). What was missing was a render that goes
*through* a plan, which `render_wan_through_plans` now provides.

**The floor is cross-container, and this halves the cost.** The first estimate
assumed six seeds per configuration. `measure_noise_floor` already records why
that is the wrong shape:

> four runs in one process are byte-identical, and the same config rendered from
> a separate `modal run` is not. The cross-container floor is the one an FP8
> comparison has to clear, because an FP8 candidate is never built in the same
> process as its reference.

Runs inside one container would produce a near-zero floor and fail every honest
candidate. So the floor is N *containers* at one seed, not N seeds in one
container - which needs `MIN_REFERENCE_RUNS = 4` single-run containers rather
than six multi-run ones, because `pixel_delta` is taken against the first run
and n runs give n-1 samples of it. Both renders gained a `run_offset` so
separate containers write distinct run indices under one tag, which is the
layout `compare` reads.

Measured per-clip costs at the envelope, from this phase's own numbers (both
pipelines call the transformer twice per step, which Phase 2's totals confirm:
984 s / 12.106 s = 81 calls for Wan's 40 steps):

| per clip | calls | through the engine | PyTorch |
|---|---|---|---|
| Wan | 80 | 743 s + 12 s VAE = **12.6 min** | 984 s = **16.4 min** |
| Hunyuan | 100 | 880 s + 16 s VAE = **14.9 min** | 1829 s = **30.5 min** |

So Tier A - Wan's fp16 floor, its fp16 engine, and its FP8 engine - is about
**3 GPU-hours**, not the 4.7 first quoted. The reduction is entirely the floor's
shape.

**The reference is rendered at fp16, not bf16.** `render_wan` gained a
`precision` parameter for this. Comparing an fp16 engine against Phase 2's bf16
reference would make dtype a second variable beside quantisation, and this is
the re-baseline recorded as owed above. It is a parameter rather than a second
function so the two renders cannot drift in any other respect.

**One confound to record rather than hide.** The Wan FP8 plans on the volume are
a mismatched pair: the high-noise plan is the fp32-demoted rebuild (14.54 GB)
while the low-noise plan is the first build (14.60 GB), because only the
high-noise expert was rebuilt once the latency question was settled. For a
*latency* comparison that is irrelevant - they were timed separately. For a
*quality* comparison it is a second variable, so either the low-noise plan is
rebuilt demoted to match, or the FP8 verdict is reported with the mismatch
stated. The fp16 pair has no such problem, which is another reason to run the
fp16 gate first: if the fp16 engine does not reproduce the PyTorch reference,
the FP8 question does not arise.

### Measured: a plan's weights are not its footprint, and two Wan experts do not fit

The first gate render died, and the cause is a property of these plans rather
than of the render:

    Error Code 2: OutOfMemory (Requested size was 67790131712 bytes.)

**Each Wan plan at 720p asks TensorRT for 63.1 GiB of activation scratch**, on
top of 25.4 GiB of weights (26.6 GB, as the plan file measures). Units are
spelled out because mixing them is how a memory budget goes wrong: the raw
figure is 67,790,131,712 bytes, which is 67.8 **GB** and 63.1 **GiB**, and an
H200's 141 GB is 131.3 GiB. So two resident experts need:

| | weights | scratch | total |
|---|---|---|---|
| two contexts, each its own | 2 x 25.4 GiB | 2 x 63.1 GiB | **~177 GiB** |
| two contexts, one buffer | 2 x 25.4 GiB | 1 x 63.1 GiB | **~114 GiB** |

An H200 offers 139.79 GiB to the process, so the first does not fit and the
second does, with the measured denoise peak at **82.0 GB**.

This corrects a figure this project has been carrying since Phase 0: "both Wan
experts fit one H200 at bf16 (57.2 GB of 141 GB)". That counted **weights**, in
PyTorch, where the caching allocator shares activation memory between the two
modules. TensorRT reserves fixed scratch per execution context, so the engine
footprint is not the plan size and is not what Phase 0 measured.
`benchmark_video_plans` never saw it because it times one plan at a time.

The fix is a property of the model, not a trick: the experts **never run
concurrently**, because the denoising loop selects one per step by comparing the
timestep against `boundary_ratio * num_train_timesteps`. So one activation
buffer serves both, which is what `load_engines_sharing_scratch` does - the same
reasoning that already licensed one buffer across a single engine's profiles,
extended across engines, with the non-concurrency condition stated as the
caller's to guarantee rather than assumed.

It also means the swap strategy Phase 0 contemplated is unnecessary: the doc
anticipated that "an engine that cannot hold both experts can load the
high-noise one first, finish with it, and swap exactly once". With a shared
buffer there is nothing to swap.

**The second defect the same incident exposed.**
`create_execution_context()` returns `None` when it cannot allocate, rather
than raising. Unchecked, the 63.1 GiB failure surfaced from inside `infer()` as

    AttributeError: 'NoneType' object has no attribute 'set_input_shape'

which names neither the memory nor the engine. That is the third time in this
repo that an unchecked TensorRT return has turned a clear resource failure into
a confusing one - `inference/trt_runtime.py` already carries comments about the
dtype mapping and the `set_input_shape` return for exactly this reason. It now
raises with the scratch it asked for, the card's free memory, and the remedy.

**For serving, when that phase comes:** the number to budget is the activation
scratch, not the plan size, and one shared buffer per model is the difference
between two experts fitting and not.

This probably narrows FP8's remaining argument, and the word is "probably"
because only the fp16 scratch has been measured. The FP8 plans halve the
weights (14.54 GB against 27.3 GB each); *if* their scratch is also 63.1 GiB,
the resident footprint goes 122 GB -> 97 GB, a 1.26x rather than the 1.97x the
weights alone imply. That conditional is worth resolving rather than assuming:
FP8 kernels are different kernels and may well ask for a different workspace.
`render_wan_through_plans` prints the shared scratch it allocated, so the FP8
gate render measures it as a side effect.

### The gate render's memory, and a lesson about where to look

Six runs and five wrong explanations, so the whole thing is written out. Every
number measured on one H200 (139.79 GiB) at the 81-frame envelope.

**The engine side, which is healthy:**

| step | measured |
|---|---|
| denoise, both plans resident, shared scratch | **82.0 GB peak**, 58 GB spare |
| `close()` both engines | **releases 116.6 GiB**, 125.7 free |
| text encoder moved off the card | **+12.5 GiB**, 138.2 free |

**The VAE decode, isolated in a fresh container with a synthetic latent of the
shape the plan emits** (`probe_wan_vae_decode_memory`):

| frames | dtype | tiling off | tiling on |
|---|---|---|---|
| 49 | fp16 | 9.9 GiB | 1.2 GiB |
| 49 | fp32 | 18.5 GiB | 2.4 GiB |
| 81 | fp16 | 10.1 GiB | 1.9 GiB |
| 81 | fp32 | **18.9 GiB** | **3.9 GiB** |

All eight fit easily. The decode costs at most 18.9 GiB, tiling saves about 5x,
and the frame count barely matters - 49 to 81 adds 0.2 GiB untiled. This also
retires the apparent conflict with Phase 2: its ~20 GB of headroom is exactly
an untiled fp32 decode, so Phase 2 was never anomalous.

**The cause was a missing `torch.no_grad()`.** `WanPipeline.__call__` carries
`@torch.no_grad()`, so the pipeline's own decode inherits it. Lifting the decode
out of the pipeline - which the engines' residency forces - silently dropped it,
and the VAE then retained an autograd graph across 21 latent frames and every
tile: **3.9 GiB became 137 GiB**.

That also explains the two measurements that made no sense at the time. fp32
versus fp16 and tiled versus untiled both looked irrelevant, all landing near
137 GB, because graph retention dominated both axes. Two real effects were
invisible underneath a bug.

**Five explanations, each refuted by the next measurement:**

1. the plans are too large - no, 82 GB peak with 58 GB spare
2. the engines leak - no, `close()` returns 116.6 GiB
3. tiling is missing - it was already on, and the traceback is inside
   `tiled_decode`
4. fp32 is pathological - no, fp32 tiled is 3.9 GiB
5. the dtype is the variable - no, fp16 failed identically

Two of those were asserted in a commit message or this document *before* the
measurement that refuted them, and twice while that measurement was already
running. The isolating probe settled it in one run and should have been built
after the second failure, not the sixth. The tell was available throughout:
every explanation was local and plausible, and none of them distinguished this
render from a known-good baseline. **When nothing separates your case from one
that works, stop theorising and build the comparison.**

A smaller one from the same stretch: the monitor watching that probe sat silent
for its full 30 minutes on a run that had already succeeded, because the filter
stripped only `m`-terminated ANSI codes and Modal's `\x1b[2K` survived to
prefix every line, so `^\[vmem\]` never matched. Silence from a monitor is not
evidence of silence from the job.

### The quality gate, run at last: the bf16 engine renders, and adds flicker

The gate is what found the NaN plans, and on a valid engine it produces a
result rather than a refusal. Both clips at 1280x720/81f/40 steps, seed
20261019, same VAE (fp32, tiled), same scheduler, same text encoder - the only
difference is which object the denoising loop calls:

| | PyTorch bf16 | TensorRT bf16 |
|---|---|---|
| frame 0 statistics | mean 156.97, 256 unique | **mean 157.23, 256 unique** |
| expert split | 26 high / 54 low | 26 high / 54 low |
| transformer, per call | 12,848 / 12,755 ms | **10,789 / 10,765 ms** |
| per clip | 1,036.5 s | **884 s** |

The seed study below rendered the reference four times, which gives a better
baseline than this one clip:

| seed | high-noise | low-noise | per clip |
|---|---|---|---|
| 20261019 | 12,848 | 12,755 | 1,036.5 s |
| 20261020 | 12,725 | 12,686 | 1,030.2 s |
| 20261021 | 12,722 | 12,635 | 1,027.7 s |
| 20261022 | 12,523 | 12,444 | 1,011.6 s |
| **mean** | **12,705** | **12,630** | **1,026.5 s** |

So **PyTorch bf16 -> TensorRT bf16 is 1.18x per call and 1.16x per clip**,
against a four-seed mean rather than a single draw - the same correction this
document keeps having to make. Same dtype on both sides, same envelope, same
container configuration. The 1.17x quoted earlier against an fp16 PyTorch
baseline is within 1% of it, and the cross-container spread on the reference
is 3.2%, which is itself larger than the difference between those two figures.

The clip is real - not the black frames the fp16 engine produced - and its
frame statistics are indistinguishable from the reference's. The temporal
metrics are not:

| metric | PyTorch bf16 | TensorRT bf16 | delta |
|---|---|---|---|
| **motion_energy** | 13.5849 | 13.5876 | **+0.02%** |
| jerk | 9.3687 | 9.7825 | +4.42% |
| warp_residual | 9.9813 | 11.0051 | **+10.26%** |
| flicker | 4.8740 | 5.7441 | **+17.85%** |
| pixel_delta | - | 21.64 of 255 | 8.49% |

**This is a different signature from everything Phase 3 catalogued**, and the
difference is what makes it worth taking seriously. Phase 3's rule was that
every lever trades motion for time, and that flicker, jerk and warp all
*improve* when motion is traded away - which is why `motion_energy` is reported
and never scored:

| lever | motion_energy | the quality-looking metrics |
|---|---|---|
| trim padded text (exact arithmetic) | -3.5%, n.s. | improve |
| caching @ 0.020 | -31.9%, t=-3.62 | improve |
| CFG distillation | -49.7%, t=-7.32 | improve |
| **TensorRT bf16 engine** | **+0.02%** | **worse** |

The engine keeps all the motion and degrades temporal consistency. Phase 3
predicted that an approximation "will cost motion too"; this one does not cost
motion, it adds flicker. That is a mode the harness was built to catch and the
catalogue did not anticipate.

**One clip was not a finding, and it did not replicate.** The paired study ran
four seeds both ways. Nothing clears the threshold, and flicker reversed:

| metric | mean delta | relative | split | paired t |
|---|---|---|---|---|
| warp_residual | +0.2111 | +2.65% | 1 down / 3 up | +0.52 |
| **flicker** | +0.0765 | **+1.74%** | **3 down / 1 up** | +0.29 |
| jerk | +0.5009 | +6.11% | 1 down / 3 up | +1.30 |
| motion_energy | +0.6393 | +5.69% | 0 down / 4 up | +1.34 |

Three degrees of freedom need `t = 3.18` two-tailed at p = 0.05. **The largest
statistic is 1.34.** Per seed:

| metric | 20261019 | 20261020 | 20261021 | 20261022 |
|---|---|---|---|---|
| flicker | **+0.8701** | -0.1981 | -0.2214 | -0.1448 |
| warp_residual | **+1.0238** | -0.8569 | +0.0680 | +0.6093 |
| jerk | +0.4138 | -0.1102 | +0.0868 | **+1.6134** |
| motion_energy | +0.0027 | +0.3312 | +0.1706 | **+2.0529** |

The first column is the clip the previous version of this section was written
from, and on flicker it is **four times the magnitude of any other seed, with
all three others going the other way**. The +17.85% was one draw of a chaotic
process. That is now the third time in this project that a confident
single-sample read dissolved under pairing - the trim's apparent motion loss
and caching's 42-52% were the first two - and the pattern is consistent enough
to state as a rule: **on this harness, a single pair of clips carries no
information about a systematic change.**

**So the conclusion is a null result:** across four paired seeds the bf16
engine's temporal fidelity is indistinguishable from PyTorch's, and the earlier
flicker flag is withdrawn.

Two honest caveats on the null. Four seeds at this threshold can only detect a
fairly large effect, so this rules out a gross regression rather than
establishing equivalence; and `motion_energy` is the one metric where all four
seeds moved the same way (+5.69%, t=1.34), driven mostly by seed 20261022's
+2.05. That is not significant and is not being reported as an effect, but it
is the direction worth watching if the study is ever widened - and it is
*opposite* to Phase 3's prediction that an approximation would cost motion.

What the gate does establish, without needing statistics: the engine renders a
real clip, its frame statistics match the reference's, and it selects the same
26/54 expert split - so the trajectory boundary and both plans are wired
correctly.

Two things the single clip does establish, because they are not statistical:
the engine renders a real clip at all, and it selects the same 26/54 expert
split as the model - so the trajectory boundary and both plans are wired
correctly.

### Can these engines be served? Not yet, and the reason is a price

Asked 2026-10-27. The answer is governed by `docs/video-launch-prompt.md`, whose
decision 4 is "no video mode launches at a price that is not below the cheapest
comparable seller", and whose section 13 instructs: *if the measured cost cannot
be priced under the cheapest comparable, that mode does not launch; report and
stop, with the numbers.* So here are the numbers, at the $4-an-H200-hour rate
that document uses:

| | per clip | GPU cost |
|---|---|---|
| Wan A14B, PyTorch bf16 | 1,025 s | $1.139 |
| Wan A14B, **bf16 engine** | 875 s | **$0.972** |
| Wan A14B, **FP8 engine** | 733 s | **$0.814** |
| Hunyuan 1.5, bf16 engine | 1,024 s | $1.138 |
| Hunyuan 1.5, FP8 engine | 938 s | $1.042 |

The line to beat for Cinema T2V is **$0.10** a clip (Replicate's
`wan-2.2-t2v-fast` at 720p). The best engine this phase built is **8.1x over
it**, so serving it would ship the one thing on the product that is not cheap.
That is not a near miss to be argued about; it is the gate doing its job.

**What closes the gap is distillation, and this phase's work makes it cheaper
than the launch doc projected.** Wan2.2-Lightning is a 4-step distillation
run without CFG, so a clip is 4 transformer calls rather than 80:

| | per clip | GPU cost |
|---|---|---|
| Lightning 4-step on the **bf16** engine | 56 s | $0.062 |
| Lightning 4-step on the **FP8** engine | **49 s** | **$0.054** |

The launch doc projected 62 s and $0.068 by scaling the PyTorch run. On the FP8
engine the projection is **$0.054, a 21% improvement on that**, and comfortably
under the $0.10 line. These remain projections scaled by call count - the gate
requires a measurement - but the FP8 result is now the reason to expect the
measurement to land under the line rather than on it.

**Four locked decisions also stand between these engines and serving**, and they
are not technical gaps this phase can close by building more:

1. **Hunyuan 1.5 is not a launch model** (decision 2, a fast-follow with its own
   gate), so "serve every model" would ship something a decision excludes.
2. **The launch models are Wan A14B *Lightning-distilled* and Wan TI2V-5B**
   (decisions 3 and 4). Neither exists here: these engines are undistilled, and
   TI2V-5B has never been exported.
3. **T2V only, 16:9 only.** The gate requires T2V *and* I2V at both
   1280x720 and 720x1280.
4. **Async jobs, scale to zero** (decision 9), with the submit/status/callback
   contract of section 9.1. The image serving plane is synchronous streaming; at
   733 s a clip, video cannot use it.

Of section 13's five gate items, this phase delivers part of one: the quality
harness ran against a bf16 reference over four paired seeds and returned a null
result. It does **not** deliver the served app, the async contract, p50/p95 over
ten clips, cost per clip in a catalog, or motion energy *scored* against a
stated band rather than reported.

**So the honest status: the engines are benchmark artifacts, and the benchmark
is what they were commissioned for** (decision 2 of the engine prompt,
"benchmark first, then serve"). The next thing worth building is the Lightning
4-step engine, because it is the only one of these numbers that can be sold.

### Shipping: the three dead plans are gone, and Lightning is the path

**The NaN plans are deleted.** `wan22-a14b-t2v-1280x720-81f-fp16-high_noise`,
its low-noise twin and `hunyuanvideo15-720p-t2v-1280x720-121f-fp16` are off the
engines volume. They rendered black video, and sitting beside the good plans
under near-identical names they were a trap for any catalog written later. The
seven that remain are every plan `verify_plan_numerics` passed. The graphs are
still on `/onnx`, so an fp16 plan can be rebuilt - but it would need to be
**strongly typed**, because a weakly-typed build of a bf16-native model is what
produced the NaN in the first place.

**Lightning, verified rather than cited.** `find_lightning_loras` read the Hub:

| repo | licence | per-expert LoRAs |
|---|---|---|
| **`lightx2v/Wan2.2-Lightning`** | **apache-2.0** | T2V and I2V, high and low |
| `Osrivers/Wan2.2-Lightning` | creativeml-openrail-m | mirrors |
| `magespace/...-T2V-...-Diffusers` | none declared | - |

Only the first is usable: gate item 5 wants the licence recorded, and the other
two either carry the wrong one or none. The files confirm the shape that matters,
`{high,low}_noise_model.safetensors` per task, so the fuse is **two targeted
loads, not one** - the high-noise LoRA on both experts would render most of the
trajectory with the wrong distillation and still produce a plausible clip.

`fuse_lightning` therefore takes the target transformer explicitly
(`load_lora_into_transformer` accepts one - read off diffusers, not assumed) and
**refuses to continue if the fuse changed no weights**. That guard exists
because diffusers reports a LoRA key-format mismatch as a *warning*: an unfused
model renders correctly at 40 steps and only collapses at 4, where the step
count would take the blame. It fingerprints sampled weights before and after and
raises on a no-op. Two tests cover the accept and the refuse.

**Why this is the only configuration worth building.** Lightning is 4 steps
without CFG, so a clip is 4 transformer calls instead of 80:

| | per clip | GPU at $4/hr | against the $0.10 line |
|---|---|---|---|
| 40-step FP8 engine (measured) | 733 s | $0.814 | **8.1x over** |
| Lightning 4-step on FP8 (projected) | 49 s | **$0.054** | under |

**The risk is motion, and it is not speculative.** Gate item 4 exists because
dropping CFG cost HunyuanVideo 1.5 **49.7% of its on-screen motion**
(t = -7.3, four paired seeds). Lightning drops CFG. Every lever this project has
measured that skips work in the denoising loop cost motion roughly in proportion
to what it skipped, and an arithmetic-exact speed-up cost none. So the expected
outcome is a fast, cheap engine that has to clear a motion band to launch - and
if 4 steps fails it, 8 steps is already over the line at $0.122. That is the
decision the gate is designed to force, and it should be reached with a
measurement rather than an argument.

### The Lightning gate: the price passes, and the motion result was my bug

> **RETRACTION WITHDRAWN, same day, after testing it.** The motion numbers
> below stand. The retraction immediately under this line was itself wrong, and
> both errors are left in place because the sequence is the lesson.
>
> The hypothesis was that the wrong sampler caused the motion loss. It is
> falsified. Re-rendered with Lightning's own settings - euler,
> `FlowMatchEulerDiscreteScheduler` at shift 5.0, cfg 1 - the flow is
> **identical**:
>
> | | full res | half | quarter |
> |---|---|---|---|
> | bf16 reference | 18.45 | 31.85 | 34.93 |
> | Lightning, UniPC + shift 3.0 | 2.04 | 2.03 | 1.90 |
> | **Lightning, euler + shift 5.0** | **2.05** | **2.13** | **2.05** |
>
> All three of Lightning's documented settings are now matched - cfg 1, euler at
> shift 5.0, and the 2+2 expert split its step-2-of-4 rule implies - and the
> motion is still about a ninth of the reference's. **So the motion loss is a
> property of the 4-step distillation, not of my configuration**, and the
> original gate verdict holds: Cinema does not launch at 4 steps.
>
> **Two errors, opposite directions, same cause.** The first was concluding from
> a run whose sampler I had not read. The second was retracting a measured
> result on the strength of a hypothesis I had not tested - and the right move,
> which I had written down earlier in this session and did not follow, was to
> name the confound, test it, and leave the finding standing until the test came
> back. A measurement is not refuted by a plausible story about it.
>
> Also worth keeping: the model card's claim that the model "retains excellent
> motion dynamics" at 4 steps does not hold on this prompt, seed set and
> envelope. That is a disagreement with the authors, measured four ways, not a
> reason to assume our setup is wrong a third time.

---

> **The superseded retraction, kept for the record.** The motion numbers below
> were measured with the wrong sampler. Lightning's published workflow sets
> `ModelSamplingSD3: 5.0` - a flow-match **shift of 5.0** - and samples with
> **euler** on the `simple` schedule. This checkpoint ships
> `UniPCMultistepScheduler` with **`flow_shift = 3.0`**, and I used the default
> without reading either. At four steps the shift decides where every step
> lands, so the wrong schedule under the wrong solver is enough on its own to
> produce a sharp, nearly static clip.
>
> The model card states "despite the reduction to just 4 steps, the model
> retains excellent motion dynamics". When a published claim and a measurement
> disagree by 86%, the measurement's configuration is the thing to check first,
> and I wrote the conclusion up instead.
>
> **Two signals in my own data said so and were read the wrong way.** The clip
> was 2 to 3x *sharper* than the reference, which is not what an
> under-converged sample looks like. And 8 steps moved the flow from 2.04 to
> 2.12 - a genuine step-count problem would have moved. Both pointed at "the
> sampler is in the wrong regime"; both were read as "the distillation is bad".
>
> A second setting is still unverified: Lightning switches experts at **step 2
> of 4**, a fixed half, while diffusers switches on `boundary_ratio` 0.875 by
> timestep. The 4-step run gave 2+2 by luck and the 8-step run gave 3+5, which
> does not match Lightning's rule. If the corrected run still shows low motion,
> that boundary is the next thing to fix - not the next conclusion to draw.
>
> **What stands from this section:** the price measurements, which do not depend
> on the sampler being right - $0.069 a clip at 4 steps and $0.127 at 8, both
> measured. What is withdrawn: every motion number and the inference that
> Cinema cannot launch at 4 steps.


Measured 2026-10-27, four paired seeds against the bf16 full-step reference at
the same seeds, 1280x720 / 81f.

**The price is settled on a measurement rather than a projection.** Lightning
4-step runs without CFG, which the render verified rather than assumed - 4
transformer calls for 4 steps, 2 high-noise and 2 low-noise:

| seed | seconds | GPU at $4/hr |
|---|---|---|
| 20261019 | 64 | $0.0711 |
| 20261020 | 62 | $0.0688 |
| 20261021 | 62 | $0.0689 |
| 20261022 | 62 | $0.0690 |

**$0.069 a clip against a $0.10 line**, in PyTorch, before the FP8 engine takes
another quarter off. The launch doc projected 62 s and $0.068 by scaling the
full-step run, which is within 2%.

**And the quality gate fails, decisively, on the metric it was built to
protect:**

| metric | mean delta | relative | split | paired t |
|---|---|---|---|---|
| **motion_energy** | -9.6764 | **-86.15%** | **4 down / 0 up** | **-9.71** |
| jerk | -7.5030 | -91.55% | 4 down / 0 up | -9.99 |
| warp_residual | -4.1900 | -52.70% | 4 down / 0 up | -3.79 |
| flicker | -1.2278 | -27.90% | 4 down / 0 up | -3.69 |

Three degrees of freedom need `t = 3.18`. Motion energy clears it five-fold in
the wrong direction.

**Note what a careless reading would conclude.** Flicker, warp residual and
jerk all fell, and on those metrics lower is better - three of four metrics
"improved". They improved because the clip stopped moving. This is exactly the
trade Phase 3 catalogued and exactly why `motion_energy` is reported and never
scored, and why the launch gate requires it *scored* here.

**Two checks that nearly sent this the wrong way, and the one that settled it.**
Raw frame differences are *unchanged* - |f80-f0| is 67.9 for Lightning against
58.7 for the reference - and the Lightning clip is **2 to 3x sharper**
(laplacian variance 286/224/188 against 120/55/85). Neither is consistent with
"a still clip", and on that basis the metric looked like an artifact of
high-frequency detail defeating a coarse-to-fine tracker.

Optical flow at three scales settles it:

| | full res | half | quarter |
|---|---|---|---|
| bf16 reference | 18.45 | 31.85 | 34.93 |
| Lightning 4-step | **2.04** | **2.03** | **1.90** |

The reference's flow *rises* as the image is coarsened, which is what large
displacements do. Lightning's is flat at about 2 px per frame at every scale. A
tracking artifact would recover at coarse scale; this does not. **The motion
loss is real** - 9 to 17x less coherent displacement - and the high pixel deltas
are content that *changes without displacing*: sharp, churning texture on a
nearly static shot. Measuring change and calling it motion is the mistake that
check was for.

**So Cinema does not launch at 4 steps** (decision 4, and gate item 4's motion
band). The remaining question is whether more steps buy the motion back inside
the price, and this is where the FP8 work changes the arithmetic the launch doc
used:

| Lightning steps | PyTorch | on the FP8 engine | against $0.10 |
|---|---|---|---|
| 4 | $0.069 | ~$0.053 | under, **fails motion** |
| 6 | ~$0.098 | ~$0.073 | under |
| 8 | $0.127 | **~$0.093** | **under** |

The doc rejected 8 steps at $0.122, scaled from the PyTorch run. On the FP8
engine it is about $0.093 - under the line. So the gate's question is no longer
"4 steps or nothing"; it is how many steps restore the motion band while
staying under ten cents, and FP8 is what buys those steps.

### The variant was the variable: Seko-V2.0 has 4.8x the motion of V1.1

> **The 2x2 below tested the wrong axis.** It varied step count and sampler -
> neither of which mattered - while holding the checkpoint fixed at
> `Seko-V1.1`. The repo ships four usable 4-step T2V LoRAs, and they are not
> alike:
>
> | variant | flow, full / half / quarter | share of reference | cost |
> |---|---|---|---|
> | bf16 reference, 40 steps | 18.45 / 31.85 / 34.93 | - | $0.97 |
> | **Seko-V2.0** | **9.85 / 12.66 / 12.56** | **53%** | **$0.0707** |
> | 250928 | 4.90 / 5.22 / 5.12 | 27% | $0.0709 |
> | Seko-V1.1 | 2.05 / 2.13 / 2.05 | 11% | $0.0707 |
>
> **Seko-V2.0 carries 4.8x the motion of V1.1 at identical cost** - same four
> transformer calls, same 64 s, same seven cents. So "Cinema does not launch on
> Wan2.2-Lightning" was wrong as written: it was true of V1.1, which is one of
> four checkpoints and not the newest.
>
> Four configurations of one LoRA turned out to be worth less than one
> configuration of four LoRAs. The 2x2 was rigorous about the axes I had already
> thought of, which is the easy kind of rigour - and the fingerprints should have
> hinted at it, since each variant moves a different number of sampled weights
> (V1.1 6/8 and 6/8, the others 5/8 and 7/8, 7/8 and 7/8). Different module
> coverage means genuinely different LoRAs, not relabels.
>
> V2.0 at 53% of the reference's flow is in the territory Phase 3 measured for
> CFG distillation (-49.7%), which was recorded as a real cost rather than a
> disqualifying one. Whether it clears the gate's motion band is the paired test
> below, not this single-clip flow.

### The superseded 2x2: step count and sampler, neither of which mattered

Four configurations, four paired seeds each, against the bf16 full-step
reference at the same seeds. Sixteen clips.

| steps | sampler | motion_energy | paired t | clip cost |
|---|---|---|---|---|
| 4 | UniPC, shift 3.0 (default) | -86.15% | -9.71 | $0.069 |
| 4 | **euler, shift 5.0 (Lightning's own)** | **-85.12%** | **-9.34** | $0.070 |
| 8 | UniPC, shift 3.0 | -86.07% | -9.24 | $0.127 |
| 8 | **euler, shift 5.0** | **-84.88%** | **-9.04** | $0.123 |

Three degrees of freedom need `t = 3.18`. Every corner clears it three-fold in
the wrong direction, 4 of 4 seeds in every arm, and the whole 2x2 spans **1.3
percentage points**. Doubling the steps does nothing. Using Lightning's own
sampler does nothing.

**So the motion loss is a property of the distillation.** Not of the step
count, not of the sigma schedule, not of the solver, and not of the engine -
these are PyTorch renders, so TensorRT and FP8 are not involved at all.

**The price was never the binding constraint.** Both step counts clear the
$0.10 Cinema T2V line, and on the FP8 engine 8 steps lands near $0.093. The
engine track delivered the cost; what fails is the distilled model's motion.

### The rule that predicted this, now confirmed at an extreme

Phase 3 measured three levers and drew a rule from them. Lightning is a fourth
point, five times further out than any of the others, and it holds:

| lever | transformer calls skipped | motion cost |
|---|---|---|
| trim padded text (arithmetic-exact) | 0% | -3.5%, n.s. |
| caching @ 0.020 | 34% | -31.9% |
| CFG distillation | 50% | -49.7% |
| **Wan2.2-Lightning 4-step** | **95%** (4 calls against 80) | **-85%** |

"Every optimisation that skips computation in the denoising loop costs motion,
roughly in proportion to how much it skips. The one that skips nothing costs
nothing." Lightning skips 95% of the calls and costs 85% of the motion.

Phase 3 also predicted the failure mode precisely: *"its quality gate must watch
`motion_energy` or it will read a quantised model's stillness as an improvement
in temporal stability."* In all four arms, flicker, jerk and warp residual
**improved** - by up to 93% - because the clip stopped moving. A gate scoring
those three would have passed every corner of this 2x2.

### What this means for the launch

Decision 4 of `docs/video-launch-prompt.md` says a mode that cannot be priced
under the cheapest comparable does not launch. The inverse case is now the live
one: Cinema **can** be priced under market and cannot meet the motion band.

- **Cinema does not launch on Wan2.2-Lightning**, at any step count or sampler
  setting tested. This is the gate's "report and stop, with the numbers".
- **The blocker is the distilled checkpoint**, so it is not addressable from the
  engine track. The levers left are a different distillation, more steps than 8
  (which exits the price line without evidence the motion returns, since 4 to 8
  moved it 1.3 points), or launching Cinema undistilled above market, which
  decision 4 forbids.
- **The model card's claim does not hold here.** "Despite the reduction to just
  4 steps, the model retains excellent motion dynamics" is contradicted on this
  prompt, these four seeds and this envelope, by sixteen clips across four
  configurations. Recorded as a disagreement with the authors rather than a
  reason to keep assuming our setup is wrong - that assumption was tested twice
  and cost three GPU runs.

### Two errors in reaching this, both mine

Worth keeping because they were opposite and had the same cause.

1. **Concluded before reading the config.** The first verdict came from a run
   whose sampler was diffusers' default, not Lightning's. Two signals in my own
   data said so - the clip was 2 to 3x *sharper* than the reference, and 8 steps
   moved the flow by 4% - and both were read as evidence about the distillation
   rather than about the sampler.
2. **Retracted a measurement on an untested hypothesis.** Having found the
   sampler mismatch, I withdrew the finding before testing whether it mattered.
   It did not. The correct move, which this document had already written down
   earlier in the phase, was to name the confound, test it, and leave the
   finding standing until the test returned. **A measurement is not refuted by a
   plausible story about it.**

### Seko-V2.0 is the launch candidate: 13.7x for 23% of the motion

Four variants, four paired seeds each, same prompt and seeds, against the bf16
full-step reference. Cost is identical across all of them - four transformer
calls, 62 to 64 s, about seven cents - so this is a pure quality comparison.

| variant | motion_energy | paired t | jerk | warp_residual | flicker |
|---|---|---|---|---|---|
| **Seko-V2.0** | **-23.12%** | -4.81 | -49.24% | -16.44% (n.s.) | **-3.37% (n.s., 2/2)** |
| 250928 | -61.30% | -11.47 | -76.61% | -33.11% | -21.31% |
| Seko-V1.1 | -85.12% | -9.34 | -90.83% | -56.42% | -37.09% |

**V2.0 retains 3.7x the motion of V1.1 at the same price**, and its profile is
qualitatively different rather than merely better. Flicker is *unchanged* - two
seeds up, two down, `t = -0.34` - and warp residual does not clear the
threshold. That is what a clip which genuinely moves looks like. In every V1.1
arm those two metrics "improved" by 26 to 56%, which was the signature of a
clip that had stopped moving.

**Set against every trade this project has measured:**

| lever | speed | motion cost |
|---|---|---|
| trim padded text (arithmetic-exact) | 2.00x | -3.5%, n.s. |
| **Lightning Seko-V2.0, 4 steps** | **13.7x** | **-23.1%** |
| caching @ 0.020 | 1.43x | -31.9% |
| CFG distillation | 1.96x | -49.7% |
| Lightning Seko-V1.1, 4 steps | 13.7x | -85.1% |

V2.0 is the best trade in the table. Phase 3 recorded caching as a shippable
cost - "caching is real and it is not free: 1.43x for about a third of the
on-screen motion" - and V2.0 keeps more motion than caching at nearly ten times
the speed-up.

**The price, for the record:** $0.069 a clip measured in PyTorch, and about
$0.053 on the FP8 engine, against the $0.10 Cinema T2V line. The engine track's
contribution is real but no longer decisive - V2.0 clears the line in PyTorch
alone.

**What is decided and what is not.** Measured: V2.0 is the only variant whose
motion is in shippable territory, and the price clears. Not decided: whether
-23.1% passes the gate's motion band. That band is the founder's to state, and
gate item 4 also requires a by-eye review asking "does it move as much as the
reference?" - which no metric settles and which this track cannot perform. The
reference, V2.0 and V1.1 clips for seed 20261019 have been handed over for it.

**How close this came to being missed.** The phase concluded "Cinema does not
launch on Wan2.2-Lightning" after testing V1.1 alone, then spent four
configurations and sixteen clips varying step count and sampler - neither of
which mattered - while holding the checkpoint fixed. The answer was one
directory name away the whole time. Rigour along the axes already in mind is
the cheap kind; the useful question was "what else varies that I have not
varied", and the fuse fingerprints were already answering it, since each
variant moves a different set of sampled weights.

### The V2.0 engine, built and measured: $0.0531 a clip

Lightning Seko-V2.0 fused into both experts, calibrated on the fused weights,
exported, quantised, built, verified and timed. Every artifact variant-scoped
by a `v20` tag.

**Structurally identical to the base model, which is the point.** Lightning
changes weight values, not architecture, so equality here is the evidence that
the fuse landed in the weights and the adapters stayed out of the graph:

| | base | V2.0 high | V2.0 low |
|---|---|---|---|
| graph | 28.7 GB | 28.7 GB | 28.7 GB |
| keep-list share | 1.6288% | 1.6288%, drift 0 | same |
| weight initializers | 407 | 407 | 407 |
| GEMMs quantised | 400 / 7 held / 0 skipped | same | same |
| plan | 14.54 GB | 14.54 GB | 14.54 GB |
| ratio vs 0.5081 floor | +0.0000 | **+0.0002** | **+0.0002** |

Five Wan plans have now landed within 0.0002 of a floor computed in Phase 0
from a meta-device model, and these two carry *distilled* weights the floor
never saw. Reasonable - the floor counts parameters, and distillation changes
their values - but it is a genuine out-of-sample confirmation.

**Measured, and both plans passed the health probe rather than being refused:**

| plan | median ms | vs bf16 |
|---|---|---|
| bf16 high / low | 10731.6 / 10676.3 | - |
| **FP8 v20 high / low** | **8974.1 / 8930.5** | **1.196x / 1.195x** |

The two experts agree to 0.001x on speedup, measured against separate
references.

**Cost per clip at $4 an H200-hour.** Lightning is 4 steps without CFG, so a
clip is 2 high-noise calls, 2 low-noise, and one VAE decode:

| | per clip | GPU cost | against the $0.10 line |
|---|---|---|---|
| bf16 full-step reference, 40 steps | 875 s | $0.972 | **9.7x over** |
| Lightning V2.0, PyTorch | 62.7 s | $0.0696 | under |
| Lightning V2.0, TensorRT bf16 | 54.8 s | $0.0609 | under |
| **Lightning V2.0, TensorRT FP8** | **47.8 s** | **$0.0531** | **1.88x under** |

**18.3x cheaper than the full-step reference**, and the $0.053 this document
has been projecting is now a measurement. The PyTorch figure also validates the
earlier end-to-end render: 62.7 s here against 63 s measured with the text
encoder included.

**Keep the proportions honest.** The engine is a 24% cost reduction on a
configuration that already cleared the line in PyTorch at $0.0696. What
unblocked video was the *checkpoint* - Seko-V2.0 over V1.1, eighteen minutes of
GPU, motion from -85% to -23%. The engine buys margin and satisfies the gate's
requirement that cost per clip be measured rather than projected; it is not
what decided whether Cinema can ship.

### Still owed regardless

* **The fp16 quality re-baseline**, which the estimate did not include because
  it assumed bf16 throughout. A full reference clip per model on an H200. The
  *speed* comparisons above are already fp16-vs-fp16 and same-container, so this
  is owed for the quality gate rather than for the latency numbers; bf16 and
  fp16 plans agree to 0.03%, so the plan-size ratios never depended on it.
* **Hunyuan's mask-aware recalibration.** Its scales were captured over padded
  conditioning - all-ones masks across 1,000 Qwen positions of which 17 to 20
  carry real tokens - so the amax values include padding. The plan ratio is
  unaffected (it counts weights), but any quality claim about Hunyuan FP8 is
  not yet supportable.
* **Hunyuan's dynamic text axis is unavailable under FP8.** Q/DQ plus a dynamic
  text dimension cannot be built - identical failure at 118 and at 10 kept
  modules - so `pin_text` is required, which costs the mask-free dynamic axis
  and therefore part of Phase 3's 2.00x. Either pad the text or build one plan
  per length.

### An accounting of what this phase got wrong

Worth keeping, because the pattern is more useful than the individual errors.

* **An unmeasured constant beat three theories.** 8 GiB of TensorRT workspace,
  set for SDXL and never revisited, produced "Could not find any
  implementation" - a message naming neither workspace nor attention. It was
  blamed on quantisation, then on TensorRT's fusion capability, then on
  `optimize=False`. The reference plan built the moment the workspace reached
  64 GiB.
* **Two verdicts were reported without their scope.** "dynamo cannot trace a
  quantised model" was true only on CPU. "The graphs parse" was checked on Wan
  and asserted of both.
* **A proof sized to be free could not discover a cost.** The two-layer CPU
  proof validated the ONNX route's mechanism and said nothing about its
  feasibility at the envelope, which was the harder question.
* **Numbers from two models were compared twice.** First a claim that Hunyuan's
  2,823 fp32 declarations "matched" Wan's 2,829 `Float` tensors - a coincidence
  between unrelated quantities. Then, worse, a dtype table whose `fp16` and
  `FP8 before` columns were Wan while its `FP8 demoted` column was Hunyuan,
  which produced a confident and entirely false mechanism: that demotion had
  doubled FP8 coverage from 723 to 1,329 tensors and "unblocked FP8 tactic
  selection on neighbouring kernels". Hunyuan's coverage was 1,329 both before
  and after. The fix is structural rather than attentional: **every dtype table
  in this document now names its model in the header.**
* **A measurement was compared against a baseline from another container.**
  Wan's first FP8 result was reported as a 1.008x "gain" against an fp16 median
  taken from a different run. Repeat runs put Hunyuan's cross-container spread
  at 1.4%, which is larger than most of the effects being chased.
* **A benchmark read a stale artifact, and only an incidental print caught it.**
  Both the first demoted benchmark and its inspection started before the Modal
  volume commit propagated, so they timed the previous plan. The only reason it
  surfaced is that `benchmark_video_plans` prints the plan's byte size beside
  its timing, and 8.41 GB did not match the 8.38 GB just built. A measurement
  that reports only a number cannot be audited; **every timing in this document
  is printed next to the size of the artifact it timed.**
