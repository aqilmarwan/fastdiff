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

## What is still open

- Whether the 14.6% motion drop is systematic or one sample of a distribution.
  It is a single pair of clips and the trajectory is chaotic, so a different
  sample is expected; a *consistently stiller* model would be a real regression.
  Settling it needs several trimmed and untrimmed renders, compared as
  distributions rather than as a pair.
- Whether the difference shrinks at 50 steps, where the trajectory is better
  converged, or grows, since there are more steps to compound through.

Neither changes the speed result, which is arithmetic-exact and measured.
