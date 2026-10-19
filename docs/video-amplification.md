# A difference 450x below bf16 resolution becomes a 4.3% clip

Measured 2026-10-19, HunyuanVideo 1.5, 480p, 25 frames, 8 steps, one H200.

This is the most consequential thing Phase 2 found, and it was found by
accident, while trying to make the model faster.

## What was changed

HunyuanVideo 1.5's attention processor builds a dense `[1, 1, seq, seq]` boolean
mask:

```python
attention_mask = F.pad(attention_mask, (seq_len - attention_mask.shape[1], 0), value=True)
self_attn_mask_1 = attention_mask.view(b, 1, 1, seq_len).repeat(1, 1, seq_len, 1)
attention_mask = (self_attn_mask_1 & self_attn_mask_1.transpose(2, 3)).bool()
```

At 480p with 25 frames that mask is 12,905 wide and hides **1,966 positions** -
all of them padded text. The prompt is about 19 tokens; the text stream is padded
to 1,985. At the 720p envelope the same mask is **12.45 GB**, built once per
attention call, 54 layers deep, 100 calls per clip.

Since every False is padding, the padded keys and values can be dropped and the
mask with them, which puts the call back on the flash path. That is
`render_hunyuan --trim-padded-text`.

## It is exactly the same arithmetic

A kept query's mask row is `base & base[i]`, and `base[i]` is True for a kept
query, so the row is `base` - precisely the set trimming keeps. Softmax over the
same keys is the same number, and `verify_trim_equivalence` confirms it on the
measured shapes:

| | |
|---|---|
| kept | 10,939 of 12,905 |
| max absolute difference | 0.000244 |
| mean absolute difference | 1.12e-07 |
| **relative mean difference** | **8.87e-06** |
| bf16 epsilon | 3.91e-03 |

The disagreement is **450x smaller than bf16 can represent**. It is reduction
order, nothing else.

## And the clip is 4.3% different

Same prompt, same seed, same steps, same weights:

| | baseline | trimmed | change |
|---|---|---|---|
| pixel_delta | - | **10.89 of 255** | **4.27%** |
| motion_energy | 5.2736 | 4.5022 | **-14.63%** |
| jerk | 5.2504 | 4.5085 | -14.13% |
| warp_residual | 11.8094 | 11.4803 | -2.79% |
| flicker | 6.6055 | 6.4131 | -2.91% |

A relative difference of 9e-06 in one attention call becomes a 4.3% difference
in the finished video. The denoising trajectory is chaotic: 54 layers, 16
transformer calls, 8 steps, each one feeding the next.

## What this does to the FP8 programme

Three consequences, and they are not small.

**1. Pixel delta is worthless as an FP8 quality metric.** If a change 450x below
bf16 resolution moves it by 4.3%, FP8's per-operation error - which is orders of
magnitude larger - will move it further, and the number will say nothing about
whether the video is good. Only metrics that describe the clip rather than
compare it pixelwise can survive. That is what `inference/video_score.py` was
built around, for reasons that were theoretical when it was written and are now
measured.

**2. The gate's tolerance must come from a change at the same depth.** The
tolerance currently in use for HunyuanVideo 1.5 was measured from VAE tiling:
warp residual +/- 0.0068, flicker +/- 0.0166. That was a defensible way to get a
non-zero floor, and it is **far too tight to judge anything that touches the
transformer**. Tiling changes the decoder, which runs once, at the end, with
nothing downstream to amplify it. An attention change runs 5,400 times before
the first pixel exists. A tolerance has to be measured from a perturbation
entering the pipeline at the same point as the one being judged, and the tiling
floor cannot judge the trim, let alone FP8.

**3. Reproducibility is a property of the kernel schedule, not of the model.**
HunyuanVideo 1.5 is byte-identical across containers and Wan 2.2 is not. That
now reads as Wan's kernel selection varying between processes, amplified the
same way - not as Wan being a sloppier model. The two facts have one mechanism.

## At 50 steps it is worse, not better

Three frames of the envelope pair, at indices 0, 60 and 120, look like the same
sample: same composition, same lighting, same gait phase. That reading was
recorded here and it was wrong. The measurement:

| | 8 steps, 480p | 50 steps, 720p |
|---|---|---|
| pixel_delta | 10.89 (4.27%) | **18.21 (7.14%)** |
| motion_energy | -14.63% | -10.15% |
| warp_residual | -2.79% | **-9.14%** |
| flicker | -2.91% | **-12.98%** |
| jerk | -14.13% | -7.58% |

More steps means more compounding, as the obvious guess had it. Three frames out
of 121 can look alike while the clip differs throughout, and eyeballing a
contact sheet is not a measurement - the whole reason this repo has a metric
harness.

### The trimmed clip looked stiller twice, and it was not

Every temporal metric moved the same way in both experiments, motion energy with
them: the trimmed clip was **stiller** both times, by 10-15%. Two samples
agreeing is what a coin does half the time, but the magnitudes were large and
the agreement spanned a 6x change in step count, and a systematically stiller
model would be a real regression. So it was tested properly - six seeds rendered
both ways and paired, so a difference cannot be six different samples:

| metric | mean delta | split | paired t |
|---|---|---|---|
| warp_residual | **+1.99%** | 4 down / 2 up | +0.56 |
| flicker | -2.14% | 4 down / 2 up | -0.47 |
| motion_energy | -3.53% | **3 down / 3 up** | -0.61 |
| jerk | +0.22% | **3 down / 3 up** | +0.05 |

**No systematic effect.** Every `|t|` is under 0.65 where five degrees of freedom
needs about 2.57 to mean anything, the signs scatter rather than agree, and
warp residual moved *up* on average here after moving down in both single pairs.
The per-seed scatter is as large as the deltas the two anecdotes showed, which
is exactly what it means for those anecdotes to have been ordinary draws.

So the stillness was the sampler's own variability, seen twice, and the trim is
clear: **exact per attention call, 2.00x at the envelope, and no measurable bias
in the clips it produces.** Six pairs cannot rule out a small effect, but it
rules out one the size of what prompted the question.

The sequence of errors here is the point. A contact sheet said "identical" and
was wrong. A metric diff said "stiller" twice and was also wrong, in the
opposite direction. Only the paired design answered it, and it needed twelve
renders costing four minutes of H200 time.

## And the speed-up at the envelope

| | masked | trimmed |
|---|---|---|
| transformer per call | 36314 ms | **18106 ms** |
| total per clip | 3650.7 s | **1828.6 s** |
| peak VRAM | 88.4 GB | **64.0 GB** |
| H200 utilisation | 17.0% | **34.1%** |

Six seeds each way at 480p, discarding the first run's cold start, give the
same shape at a smaller shape: transformer **722 ms masked against 450 ms
trimmed, 1.60x**, with run-to-run spread of 1 ms either side. The win grows with
sequence length, as it must, since the mask grows quadratically while
everything else does not.

**2.00x, and 24.4 GB.** 5,400 attention calls trimmed from 113,585 tokens to
111,619 - the same 1,966 padded positions as at 480p, because the text padding
is a fixed width. The speed result is independent of the quality question above:
it is the same arithmetic per call, measured, whatever the trajectory does with
it.

Against Wan 2.2 at the same envelope, HunyuanVideo 1.5 was 3.71x slower and is
now **1.86x**. The gap that `docs/video-phase2-results.md` called structural
was half padding.

## What is still open

- Whether the 14.6% motion drop seen at 8 steps is systematic or one sample of
  a distribution. It does not appear at 50 steps, which is the envelope and the
  configuration that matters, but a distilled model runs at 8.
- Whether the trim should be a monkeypatch at all. It is one here because that
  was the cheapest way to measure it. A real implementation trims
  `encoder_hidden_states` once in the pipeline rather than re-deriving the keep
  indices in all 5,400 attention calls, which would also remove the 12.45 GB
  mask construction this still pays for.

## Wan does not have this problem, and the arithmetic says why

Wan 2.2 keeps text in **cross-attention** rather than concatenating it into the
self-attention sequence. So padding costs `video x text` rather than
`(video + text)^2`, and it never needs a mask over the video tokens - which is
why `attention_mask` is a parameter Wan's transformer never assigns.

Bounding it at the most pessimistic padded length, against Wan's 6.49e15 FLOPs
per forward at the envelope:

| padded text | cross-attention FLOPs | share of the forward |
|---|---|---|
| 19 (unpadded) | 1.18e12 | 0.018% |
| 226 | 1.40e13 | 0.216% |
| 512 | 3.17e13 | **0.489%** |

Even at 512 the whole cross-attention stack is under half a percent, so Wan's
text padding is worth nothing to chase whatever its length turns out to be.
This is the architectural difference that mattered most in Phase 2, and it is
not the one anyone would have predicted: joint attention over text and video
costs 2x when the text is padded, and cross-attention does not.
