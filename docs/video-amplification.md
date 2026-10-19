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

## At 50 steps it does not happen

The obvious worry about the 8-step result is that more steps means more
compounding. The envelope render settles it the other way: 121 frames at 720p,
50 steps, shift 7.0, trimmed against masked, and the two clips are the **same
sample**. Same composition, same lighting, same gait phase at every frame index
checked, differing only in water detail.

So the amplification is a property of how far the trajectory is from
convergence, not of how many chances it has to compound. At 8 steps the
sampler is nowhere near its attractor and a sub-epsilon nudge picks a different
one; at 50 it is close enough that the same nudge is absorbed.

That is a useful thing to know before Phase 3 reports on distillation, which
exists to cut exactly this step count. **A distilled model is more sensitive to
numerical change than the model it came from**, so an FP8 result measured at 8
steps will look worse than the same engine at 50 for reasons that have nothing
to do with the quantisation.

## And the speed-up at the envelope

| | masked | trimmed |
|---|---|---|
| transformer per call | 36314 ms | **18106 ms** |
| total per clip | 3650.7 s | **1828.6 s** |
| peak VRAM | 88.4 GB | **64.0 GB** |
| H200 utilisation | 17.0% | **34.1%** |

**2.00x, and 24.4 GB.** 5,400 attention calls trimmed from 113,585 tokens to
111,619 - the same 1,966 padded positions as at 480p, because the text padding
is a fixed width.

Against Wan 2.2 at the same envelope, HunyuanVideo 1.5 was 3.71x slower and is
now **1.86x**. The gap that `docs/video-phase2-results.md` called structural
was half padding.

## What is still open

- Whether the 14.6% motion drop seen at 8 steps is systematic or one sample of
  a distribution. It does not appear at 50 steps, which is the envelope and the
  configuration that matters, but a distilled model runs at 8.
- Whether Wan carries the same padding cost. Its text goes through
  cross-attention rather than the self-attention sequence, so the mask question
  is different and the 1,966 tokens are much cheaper, but it has not been
  measured.
