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

`disable_fp8_on_fragile_layers` already refuses to run when the keep-list matches too
little. It should probably also warn when the list covers a large fraction of the model's
*parameters* - the failure mode at that end is silent and costs performance rather than
quality, which is why it went unnoticed on FLUX.1 for the whole bring-up.

## What this does not establish

The measurement is transformer-only and at one resolution. It says nothing about whether
a *better* FLUX.1 keep-list would flip the result - that is the obvious follow-up and it
is cheap, since the ONNX exports already exist: drop `norm1.linear` from the keep-list,
rebuild, and see whether quality survives and latency improves. If it does, FLUX.1's
published FP8 numbers are a statement about one conservative keep-list rather than about
the model.
