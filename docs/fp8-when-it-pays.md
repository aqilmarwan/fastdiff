# When FP8 pays, and why it mostly isn't the card

This repo produced two opposite FP8 results and, for a while, two catalogs whose
headlines contradicted each other:

* FLUX.1-schnell on an L40S: FP8 **1.93x slower** than bf16 at 1024x1024.
* FLUX.2-dev on an H200: FP8 **1.35x faster** than bf16.

Hardware and architecture had changed together, so neither result explained the other.
The obvious reading - "Ada's FP8 is weak, Hopper's is real" - was written down in
`inference/flux2.yaml` as one of two candidate explanations. It is now measured, and it
is the **wrong** one.

## The experiment

Hold the architecture fixed and move only the card. The schnell ONNX exports that
produced the L40S plans are device-agnostic, so both precisions were rebuilt and timed on
an H200 - transformer only, no encoders, no VAE, no scheduler, 30 iterations after a
warm-up:

    modal run --detach serverless/modal_flux_build.py::bench_schnell_on_hopper

| FLUX.1-schnell transformer, 1024x1024 (4096 tokens) | bf16 | fp8 | ratio |
|---|---|---|---|
| L40S (Ada, SM89) | ~400 ms/call | ~770 ms/call | **1.93x slower** |
| H200 (Hopper, SM90) | **131.7 ms/call** | **201.9 ms/call** | **1.53x slower** |

Hopper is roughly 3x faster than Ada in absolute terms for both precisions, and it does
narrow the FP8 penalty - 1.93x to 1.53x. **But it does not flip it.** FLUX.1's FP8 engine
is still half again slower than its bf16 one on the same card where FLUX.2's FP8 engine is
faster than its bf16 one.

So the card is a second-order effect. The first-order term is the model.

## What actually differs: how much of the model is quantised

Both engines contain a similar *fraction of FP8 tensors*, which is what made this
confusing - the obvious metric says they are equally quantised:

| | FP8 tensors | plan size ratio |
|---|---|---|
| FLUX.1-schnell | 649 of 5543 (11.7%) | 19.5 / 23.8 = **0.82** |
| FLUX.2-dev | 480 of 4506 (10.7%) | 33.0 / 64.5 = **0.51** |

The tensor counts are nearly identical; the *weight* coverage is not remotely. That gap
is the whole result, and it comes from the high-precision keep-list.

FLUX.1's keep-list holds `norm1.linear` and `norm1_context.linear` out of FP8. Those are
the AdaLayerNormZero modulators, and they are `d -> 6d` **per block**, in every one of its
57 blocks - a large share of all the weights in the model. FLUX.2 hoists modulation into
three *shared* top-level modules (`double_stream_modulation_img.linear`,
`double_stream_modulation_txt.linear`, `single_stream_modulation.linear`), so the same
safety rationale costs three matrices instead of 114.

The consequence: FLUX.1's "FP8 engine" leaves most of its weights in bf16, pays the
quantise/dequantise overhead at every boundary, and gets tensor-core FP8 kernels for only
a minority of its compute. It is not that FP8 is slow - it is that not enough of the model
is in FP8 to pay for the conversions.

## The practical rule

**Ask what fraction of the weights the keep-list excludes, before attributing a
quantisation result to the hardware.** A plan-size ratio near 1.0 is the warning sign: it
means the quantised engine is mostly not quantised, and its latency will reflect that
whatever card it runs on.

Both numbers are cheap to get and neither requires a benchmark run:

* plan size versus the bf16 plan (`0.82` bad, `0.51` good),
* FP8 tensor share from `inspect_engine` - necessary but *not* sufficient, as the near-identical
  11.7% and 10.7% above demonstrate.

### The discount: the plan ratio is a ceiling, attention says how much is reachable

Phase 4 of `docs/video-engines-prompt.md` measured two video transformers at
essentially FLUX.2's plan ratio and got smaller gains, in an order that makes the
rule sharper rather than weaker:

| | plan ratio | attention share of FLOPs | FP8 gain |
|---|---|---|---|
| FLUX.2-dev (image) | 0.51 | lower | **1.35x** |
| Wan 2.2 A14B (video) | 0.5083 | 72% | **1.199x** |
| HunyuanVideo 1.5 (video) | 0.5046 | 90% | **1.093x** |

FP8 shrinks **weights**, and attention has no weights - it is activation against
activation. So the plan-size ratio sets the ceiling and the attention share sets
how much of that ceiling is reachable. At 90% attention there is very little
weight-linear work left for FP8 to accelerate, and the gain collapses toward 1.0
even with a near-perfect keep-list.

**Use both numbers.** A plan ratio of 0.5 on a model whose time is 90% attention
is not the same prospect as 0.5 on an image model, and reading only the ratio
would have predicted 1.35x for Hunyuan instead of 1.09x.

A caution, because this nearly went the other way: for one day Phase 4 concluded
that the plan ratio predicts speed *not at all* on video, from fp16 baselines
that were later found to output 100% NaN. The lesson is not about FP8 - it is
that a quantisation comparison needs its **baseline** verified to compute, not
just its candidate. `verify_plan_numerics` and the health probe in
`benchmark_video_plans` exist for that.

`disable_fp8_on_fragile_layers` already refuses to run when the keep-list matches too
little. The opposite end - a list covering a large fraction of the model's *parameters* -
is silent and costs performance rather than quality, which is why it went unnoticed on
FLUX.1 for the whole bring-up. That guard now exists as
`pipelines/model_probe.py::keep_list_warning`, and it fires above a 20% parameter share.
Folding it into `disable_fp8_on_fragile_layers` itself is Phase 4 of
`docs/video-engines-prompt.md`.

## Both numbers are computable before the build

Written when both came from a finished TensorRT plan. They do not have to. The keep-list is
applied by module name, and parameter counts come off a meta-device model with no weights
downloaded, so the share is computable in seconds - `pipelines/model_probe.py`, Phase 0 of
`docs/video-engines-prompt.md`.

Run against the two architectures whose outcome is already measured, the method reproduces
the story it was derived from:

| | params | modulation | keep-list holds | quantised | plan floor | measured ratio | outcome |
|---|---|---|---|---|---|---|---|
| FLUX.1-schnell | 11.89B | per-block | **18.5%** | 81.4% | 0.593 | **0.82** | 1.53x slower |
| FLUX.2-dev | 32.22B | shared | **2.5%** | 97.5% | 0.513 | **0.51** | 1.35x faster |

The floor is `1 - share/2`: two bytes per parameter become one for the quantised fraction.
It is a floor rather than an estimate, since a real plan also carries scales, fused
constants and whatever TensorRT keeps in high precision.

**And the gap between floor and measurement is a second finding.** FLUX.2 came in *on* its
floor, within the 0.1 GB the plan sizes are quoted to, so essentially all of its quantisable
weight really did end up in FP8. FLUX.1 came in **0.23 above** its floor. Its keep-list
accounts for 18.5% of the model; something else is keeping roughly another 45% out of FP8 in
the finished engine, and nothing here explains what. That is now the most interesting open
question in this document, because it means FLUX.1's FP8 engine is even less quantised than
its keep-list implies, and the candidates - kernels TensorRT declined to run in FP8, bf16
weight copies retained for fallback, Q/DQ boundaries the builder could not fuse - are
distinguishable with `EngineInspector` on a plan that already exists.

## The video predictions, recorded in advance

Phase 0 of the video bring-up applied the method to two architectures before building
anything, which makes them the first real test of it rather than a restatement:

| | params | modulation | keep-list holds | quantised | plan floor | prediction |
|---|---|---|---|---|---|---|
| Wan 2.2 T2V-A14B (per expert) | 14.29B | shared, 1.1% | 1.6% | 98.3% | 0.508 | **FP8 pays** |
| HunyuanVideo 1.5, conservative | 8.33B | per-block, 32.9% | **33.1%** | 66.8% | 0.666 | **FP8 loses** |
| HunyuanVideo 1.5, aggressive | 8.33B | per-block, 32.9% | 0.3% | 99.7% | 0.502 | FP8 pays, if quality survives |

Wan carries its per-block modulation as a bare `nn.Parameter`, which ModelOpt cannot
quantise at all, plus one shared `5120 -> 30720` projection. Hunyuan carries it as
`transformer_blocks.N.norm1.linear` and `norm1_context.linear` - FLUX.1's exact module names
- across 54 blocks, which is 32.9% of the model.

Two architectures, two cards' worth of nothing: the prediction is made from parameter share
alone, and if the two land on opposite sides as stated, the rule survives contact with video
and with mixture-of-experts. If they land together, the rule is about image transformers and
this document should say so. See `docs/wan22-architecture.md` and
`docs/hunyuan15-architecture.md`.

The aggressive row is also the experiment the last section of this document asks for, moved
onto a model where it matters more: drop modulation from the keep-list and see whether
quality survives. On FLUX.1 that would recover 18.5%; on Hunyuan it recovers 33%.

## What this does not establish

The measurement is transformer-only and at one resolution. It says nothing about whether
a *better* FLUX.1 keep-list would flip the result - that is the obvious follow-up and it
is cheap, since the ONNX exports already exist: drop `norm1.linear` from the keep-list,
rebuild, and see whether quality survives and latency improves. If it does, FLUX.1's
published FP8 numbers are a statement about one conservative keep-list rather than about
the model.
