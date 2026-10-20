# Phase 2: both models at the locked envelope, bf16, one H200

Measured 2026-10-19. 720p, five seconds, single H200, true CFG, bf16. Frame
counts differ because the models differ: Wan runs at 16 fps and HunyuanVideo 1.5
at 24, so five seconds is 81 frames against 121.

| | HunyuanVideo 1.5 | Wan 2.2 A14B |
|---|---|---|
| frames / fps | 121 / 24 | 81 / 16 |
| steps | 50 | 40 |
| tokens | 111,600 | 75,600 |
| active params per call | 8.33B | 14.29B |
| transformer, per call | 36176 ms | 12106 ms |
| transformer share | 99.5% | 98.6% |
| VAE decode | 15.96 s (0.4%) | 11.69 s (1.2%) |
| peak VRAM | 88.4 GB | 77.9 GB |
| **total per clip** | **3636 s** | **984 s** |
| **per second of video** | **721 s** | **194 s** |

## The headline: model choice is worth 3.7x, FP8 at best 1.35x

Wan delivers the same five seconds **3.69x faster end to end, 2.95x per step**,
while running a *larger* transformer - 14.29B active against 8.33B. The best FP8
result this repo has ever measured, on FLUX.2-dev, was 1.35x. **The choice
between these two models is worth more than quantising either of them.**

That reframes the deliverable. The brief asks for "a defensible answer to does
FP8 pay on video, and where", and the honest Phase 2 answer is that it is the
second question to ask. The first is which model, and the second is how many
steps.

## And the gap is larger than sequence length explains

Within HunyuanVideo 1.5, going from 46,800 to 111,600 tokens moved the per-call
cost by 5.09x, an exponent of **1.87** - attention dominating, with a linear
remainder. Across the two models, Hunyuan has 1.476x Wan's tokens and costs
2.99x per call, an exponent of **2.81**. Sequence length does not account for
it, and neither does parameter count, which points the other way.

## It is not arithmetic. It is hardware utilisation.

Pricing the FLOPs settles it. Counting a multiply-add as two FLOPs, over the
video stream only, with modulation excluded because it maps one vector per block
rather than one per token:

| | HunyuanVideo 1.5 | Wan 2.2 A14B |
|---|---|---|
| tokens | 111,600 | 75,600 |
| params applied **per video token** | 2.72B | **11.95B** |
| linear FLOPs | 6.07e14 | 1.81e15 |
| attention FLOPs | 5.51e15 | 4.68e15 |
| attention share | 90% | 72% |
| **total FLOPs** | **6.12e15** | **6.49e15** |
| measured per call | 36.18 s | 12.11 s |
| **achieved** | **169 TFLOP/s** | **536 TFLOP/s** |
| **H200 utilisation** | **17.1%** | **54.1%** |

**The two models do the same arithmetic - within 6% - and one takes three times
as long.** Hunyuan is not doing more work; it is using the card three times
worse. The whole gap is utilisation.

> **Half of it has since been recovered.** The cause was padded text forcing a
> dense attention mask; trimming it is arithmetic-exact and takes the envelope
> clip from 3650.7 s to **1828.6 s**, utilisation from 17.0% to **34.1%**, and
> peak VRAM from 88.4 GB to 64.0 GB. HunyuanVideo 1.5 is now 1.86x slower than
> Wan rather than 3.71x. See `docs/video-amplification.md`. The table below is
> the as-shipped measurement, kept because the FP8 argument it supports is
> unchanged and because the prediction it falsified was made against it.

That also explains the 2.81 exponent, which was never a real scaling law: it was
two different utilisation regimes being fitted as though they were one curve.

Note what the per-token column says about parameter count. HunyuanVideo 1.5 has
8.33B parameters but applies only **2.72B** to each video token: 32.85% of its
weight is modulation, which runs once per block, and most of the rest is the
text stream, which runs over a few hundred conditioning tokens. Wan applies
11.95B per video token, 4.4x more, and is still 3x faster. **Parameter count is
close to meaningless as a cost model for these architectures**, which is worth
remembering before any FP8 speed-up is projected from weight size.

### Why 17%, and what to test

Hypotheses, in the order Phase 3 should try them:

1. **Attention masks force a slow path.** Hunyuan's forward takes
   `encoder_attention_mask` *and* `encoder_attention_mask_2`, one per
   conditioning stream, and joins text to video in double-stream blocks. A
   masked attention call commonly falls out of the flash path onto a kernel that
   materialises scores - at 111,600 tokens that is catastrophic and would look
   exactly like this. Wan keeps text in **cross-attention** and leaves video
   self-attention unmasked. This is the first thing to check and the cheapest.
2. **Shape.** 16 heads at dim 2048 against 40 heads at 5120. Fewer heads is less
   parallelism to spread over an H200's SMs, and a narrower model makes every
   GEMM smaller in two of three dimensions while the sequence carries the rest.
3. **Block count.** 54 double-stream blocks is 108 attention-and-FFN pairs
   against Wan's 40, so roughly 2.7x the kernel launches for 0.94x the work.
4. **The 65-channel input**, whose last 33 channels are structurally zero on the
   T2V path - `prepare_cond_latents_and_mask` says so itself. Patch embedder
   only, so it cannot be 3x, but it is free to remove.

Hypothesis 1 is worth stating as a prediction before it is tested, in this doc's
own spirit: **if Hunyuan's video self-attention is running masked, forcing it
onto an unmasked flash path is worth more than FP8 and distillation combined.**
If it is already unmasked, the cause is shape, and shape is not fixable - in
which case Wan is simply the better engine and the catalog should say so.

### Tested: the prediction was right, and for a reason it did not name

The attention is masked, and the mask hides nothing but padded text - 1,966
positions of 113,585, carrying a prompt of about 19 tokens in a stream padded to
1,985. The prediction said "forcing it onto an unmasked flash path"; the actual
move is to trim the padding, after which no mask is needed. **2.00x, exact to
8.87e-06 relative per attention call, 450x below bf16 epsilon.** More than FP8's
best measured result and distillation has not been tried yet. The finished clip
is nonetheless 7.14% different and measurably stiller, which
`docs/video-amplification.md` records as unresolved; the speed result stands on
its own.

Hypothesis 1 therefore accounts for half the gap. Hypotheses 2 and 3 - 16 heads
at dim 2048, and 108 attention-and-FFN pairs against Wan's 40 - are left holding
the remaining 1.86x, and both are shape, which is not fixable. If that stands,
Wan is the faster engine by a clear margin and the catalog should say so.

## What this does to the FP8 case

Phase 0 predicted FP8 pays for Wan (98.3% of weight quantised, plan-size floor
0.508) and loses for Hunyuan under a FLUX-style keep-list (66.8%, floor 0.666).
Nothing in Phase 2 contradicts that - it is a prediction about weights, and
Phase 2 measured time and memory.

But Phase 2 does change what a win would be worth. At a 99% transformer share
the Amdahl ceiling is high, so there is room; the problem is that FP8 shrinks
*weights* and at 111,600 tokens the pipeline is spending its time in *attention*,
whose cost is set by sequence length and precision of the attention kernel, not
by the size of the projection matrices. A 1.35x on the linear part of an 1.87
exponent is a small number.

The two cheap wins Decision 6 sequenced first attack the right term:

- **Distillation** cuts the step count directly, and both models ship official
  distilled checkpoints. 50 steps to 8 would be 6.25x, against FP8's 1.35x.
- **Caching** exploits redundancy between adjacent steps, again on step count
  rather than weight precision.

Decision 6 was made before any of this was measured and it looks better now than
it did then.

## Residency, and what it unlocks

Both models fit one H200 at the envelope with large margins: 88.4 GB and 77.9 GB
of 141 GB. For Hunyuan that margin exists only because of VAE tiling, which took
peak from 115.8 GB to 44.6 GB at 49 frames and made the 121-frame decode possible
at all - it OOMs at 145.7 GB without.

The margin is the point. The FLUX.2 FP8 export OOMed twice during the TensorRT
build and had to be traced on CPU. Here there is 50-60 GB free with the pipeline
resident, so Phase 4's largest known risk is substantially retired.

## Quality, by eye

Both clips are correct: a recognisable retriever, coherent gait across the full
five seconds, consistent anatomy and collar, no flicker or morphing. Neither
needed a second attempt.

They differ in how they read the prompt - "a golden retriever running through
shallow surf, water spraying, side view":

- **Hunyuan** gets *golden* right, a clearly yellow retriever in warm low light,
  but renders "shallow surf" as wet sand with very little standing water.
- **Wan** gets *surf* right, with real waves, spray and depth, but its dog is
  reddish-brown and reads closer to a fox-red Labrador than a golden retriever.

Neither is wrong and the difference is not a quality ranking. It is a reason the
scoring prompts must stay fixed across every comparison, which
`inference/video_score.py` enforces by keeping scoring and calibration prompt
sets disjoint and asserting it.

## What Phase 2 still owes

- Wan noise floor and tolerance. Hunyuan's is measured and is **exactly zero**,
  byte-identical across four runs, with the gate's tolerance taken from VAE
  tiling instead. Wan uses an fp32 VAE and a second-order multistep solver, so
  it does not inherit that result and has to be measured.
- Hunyuan's envelope clip was rendered at shift 9.0, before shift 7.0 was shown
  to be better. It is valid as a timing measurement, which is what it was for,
  but the quality reference should be re-rendered at 7.0.
