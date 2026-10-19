# Phase 3: the cheap wins, and which of them exist at the envelope

Section 7 of the brief expected distillation and caching to report larger wins
than FP8, and sequenced them first on that basis. The first thing Phase 3 found
is that the distillation available for this envelope is not the distillation
section 7 was imagining.

## What the authors actually ship

None of it is in a config file. The diffusers conversions carry **byte-identical
configs** for base and distilled, and a model card that says
`num_inference_steps=50` for both, which is a copy-paste of the base card. The
authoritative source is the `tencent/HunyuanVideo-1.5` README:

| Model | CFG Scale | Flow Shift | Inference Steps |
|---|---|---|---|
| 480p T2V | 6 | 5 | 50 |
| 720p T2V | 6 | **9** | 50 |
| 720p I2V | 6 | 7 | 50 |
| 480p T2V **CFG** Distilled | **1** | 5 | **50** |
| 480p I2V **Step** Distilled | 1 | 7 | **8 or 12** |
| 720p T2V CFG Distilled | 1 | 9 | 50 - **not released** |

> **"the cfg distilled model we provided, must use 50 steps to generate correct
> results."** - the authors, in bold, in their own README.

So there are two different distillations and they are not interchangeable:

- **CFG distillation** removes classifier-free guidance. The step count is
  unchanged at 50; the win is that each step costs **one** transformer call
  instead of two. The authors quote **2x**, which is exactly what dropping true
  CFG gives and no more.
- **Step distillation** cuts 50 steps to 8 or 12, quoted at up to **6x**. It
  exists for **480p image-to-video only**.

## The finding that matters: neither is available at the locked envelope

Decision 4 locked 720p, 5 seconds, text-to-video. At that envelope:

- `720p_t2v_distilled` is **"Coming soon"** in the authors' own weights table.
- `720p_t2v_distilled_sparse` is **"Coming soon"**.
- Step distillation does not exist for T2V at any resolution.

**The cheap win section 7 expected to dominate cannot be bought today.** Phase 0
had already noticed there was no `720p_t2v_distilled` and recorded the
consequence as "the distilled comparison is confounded by resolution". That was
too mild: it is not confounded, it is **unavailable**, and the 6x figure that
makes distillation sound decisive belongs to a different modality.

What that leaves at the envelope is measured in `docs/video-amplification.md`
and below:

| lever | status at 720p T2V | measured |
|---|---|---|
| trimming padded text | available now | **2.00x**, exact per call |
| CFG distillation | not released | 2x claimed, measured here at 480p |
| step distillation | does not exist for T2V | - |
| sparse attention | not released | - |
| caching | needs no weights | pending |
| FP8 | Phase 4 | 1.35x is the repo's best, on images |

Caching is therefore the only remaining lever of section 7 that can be applied
at the envelope without waiting on a release, which raises its priority well
above where section 7 put it.


## CFG distillation: 1.96x, and the mechanism is exactly what it says

480p, 25 frames, 50 steps, shift 5, four paired seeds, at the authors' own
settings for each variant:

| | transformer calls | ms per call | total |
|---|---|---|---|
| base, CFG 6 | **100** | 450 | 46.1 s |
| distilled, CFG 1 | **50** | 449 | **23.5 s** |

**1.96x**, and the per-call cost differs by 0.2%. Nothing got cheaper; half the
calls stopped happening, because true CFG is two unbatched forwards per step and
guidance 1 needs only the conditional one. The authors say 2x and they mean it
literally.

This is the cleanest result in Phase 3 so far, and it is also the one that says
least about the model: any pipeline running true CFG gets exactly 2x from
turning guidance off. The distilled weights are not what makes it fast - they
are what makes it *correct* at guidance 1, which is a quality claim and is
tested against a control below rather than assumed.

### Why it stacks with the trim, and what that would be worth

The two levers are independent: the trim halves the cost of a transformer call,
CFG distillation halves the number of calls. If `720p_t2v_distilled` ships,

| | per clip at the envelope |
|---|---|
| as shipped | 3650.7 s |
| + trim (measured) | 1828.6 s |
| + CFG distillation | **~932 s** |

**3.92x**, against the 1.35x that is this repo's best measured FP8 result. Both
halves are mechanical - fewer calls, cheaper calls - and neither needs a
calibration set, an ONNX export or a TensorRT build.

That is the number Phase 4 has to argue against, and it is not available yet:
the 720p checkpoint is unreleased, so today the envelope has the trim alone.


## What CFG distillation costs: half the motion

The speed-up is real and so is the price, and reading the temporal metrics
without the diagnostic beside them would have got it exactly backwards.

Three arms, 480p, 25 frames, 50 steps, shift 5, four paired seeds each, scored
against the base model at the authors' CFG 6:

| | calls | time | warp_residual | jerk | **motion_energy** |
|---|---|---|---|---|---|
| base, CFG 6 | 100 | 46.1 s | - | - | - |
| **distilled, CFG 1** | 50 | 23.5 s | -33.6% (t=-5.0) | -44.8% (t=-7.7) | **-49.7% (t=-7.3)** |
| base, CFG 1 *(control)* | 50 | 23.5 s | -74.2% (t=-7.1) | -85.4% (t=-11.6) | **-75.7% (t=-13.6)** |

Every one of those is 4 seeds down of 4, and the `t` values are an order of
magnitude past the 3.18 that three degrees of freedom need. **These are not
noise, unlike every other comparison in Phase 2 and 3.**

### The control is why this is interpretable

Base weights at guidance 1 get the *identical* 1.96x - 50 calls, same per-call
cost. If speed were the whole story the distilled weights would be pointless.
The frames say what they actually buy:

- **base at CFG 6**: sharp, wet fur, visible spray, waves breaking.
- **distilled at CFG 1**: sharp, coherent gait, correct anatomy. A good clip.
- **base at CFG 1**: a washed-out, semi-transparent ghost of a dog over flat
  sand. Unusable, and the classic no-guidance collapse.

So the distilled weights buy **correctness at guidance 1**, which is exactly
what they claim, and the 2x comes from guidance being off rather than from
them.

### And the trap the harness was built for

Read the first two columns alone and CFG distillation looks like a free
*improvement*: warp residual down a third, jerk down nearly half. Both are
"lower is better" metrics. Shipping on that reading would have been easy.

`motion_energy` says what actually happened: **the clip moves half as much.** A
clip with half the motion has less to stutter and less for optical flow to fail
to explain, so it wins on every temporal metric by moving less. This is the
confound `inference/video_score.py` added `motion_energy` for, after the
HunyuanVideo shift comparison made it uninterpretable - and here it is the
difference between a correct reading and a wrong one.

**What is not settled** is how much of that 50% is worse animation and how much
is a calmer scene. The distilled clip renders shallower, flatter water where
the base renders breaking surf, and motion energy counts the sea as well as the
dog. The gait itself looks sound. Distinguishing the two needs a motion measure
restricted to the subject, which the harness does not have.

**The usable claim: CFG distillation is 1.96x for a large, highly significant
reduction in on-screen motion.** It is not free, and anything that sells
five-second clips should know that before adopting it. The same caution applies
to any CFG-distilled checkpoint, including Wan Lightning.


## Caching: the first sweep produced 9x and rubbish

Section 7.2 asks for caching with a threshold sweep, on the argument that
skipping a transformer call entirely beats making each call cheaper. First-block
caching is implemented in `_enable_first_block_cache`: run block 0, compare its
output with the previous step's, skip the other 53 blocks when the relative
change is below a threshold. Block 0 is 1/54 of the forward, so measuring the
real signal costs almost nothing.

It is verified inert. At threshold 1e-6 it skips 0 of 100 calls and produces a
clip **byte-identical** to the uncached control, across containers. Whatever the
sweep shows is the skipping, not a bug in the machinery.

480p, 25 frames, 50 steps:

| threshold | skipped | time | speed-up | pixel delta |
|---|---|---|---|---|
| off | 0% | 48.3 s | 1.00x | - |
| 0.05 | 76% | 15.3 s | 3.16x | **50.4 of 255 (19.8%)** |
| 0.08 | 94% | 7.7 s | 6.27x | **52.8 (20.7%)** |
| 0.12 | 98% | 5.3 s | 9.11x | **56.0 (22.0%)** |
| 0.20 | 98% | 5.4 s | 8.94x | - |

**Every one of those is destroyed.** Not degraded - the frames contain no dog at
all, just a yellow smear over a pale beach. For scale, the arithmetic-exact trim
moves pixel delta 7.1% and Wan's cross-container noise moves it 3.9%; these are
20% and up.

### Two mistakes, both mine

The thresholds were read off first-block deltas measured at **8 steps**, where
consecutive steps are far apart (0.059 to 0.081), and then applied at **50**,
where they are not. At 50 steps nearly every comparison falls under 0.05, so
nearly everything skipped. A threshold is not a property of the model; it is a
property of the model *at a step count*, and carrying one across is the same
class of error as carrying a flow shift across a resolution.

The second is structural and more interesting. A cached prediction goes stale:
the scheduler keeps advancing the latent while the velocity it is being handed
stops tracking it. **The signal cannot see this happening** - it compares
consecutive first-block outputs, and those stay close precisely while the cached
output drifts away from what the current latent needs. So the failure is
self-reinforcing: skipping makes the signal look safer, which causes more
skipping. 98% skip rates are that runaway, not a threshold choice.

The fix for the second is a cap on consecutive skips, which forces the model
back in before the two diverge, and is why real implementations carry one. Both
are now in, and the sweep is being re-run at 0.002 to 0.020 with a 2-skip cap.

**Recorded before the re-run:** the honest prior is that caching lands far below
section 7.2's expectation. Skipping 50% of calls at 50 steps means reusing a
velocity across a tenth of the trajectory, and nothing in this model's step
deltas suggests that is safe. If it gives 1.3x within the noise floor that is a
real result; if it gives 3x it will be because the clip stopped moving, which is
a thing this harness now checks for by default.

### The re-run, with the cap

| threshold | skipped | time | speed-up | pixel delta | motion_energy |
|---|---|---|---|---|---|
| 0.002 | 0% | 48.2 s | 1.00x | - | - |
| 0.005 | 0% | 48.3 s | 1.00x | - | - |
| 0.010 | 12% | 43.2 s | 1.12x | 15.6% | **-52.0%** |
| 0.020 | 34% | 33.8 s | **1.43x** | 15.1% | **-42.8%** |

The prior was right about the magnitude: **1.43x**, not the 3x section 7.2
hoped for, and the cap bounds the skip rate at 66% however high the threshold
goes.

It was wrong about what failure looks like. The frames are **not** destroyed -
at 12% and 34% skipping the clips are sharp, the anatomy is correct, the gait
is sound. They are *different* clips: calmer water, less spray, a drier-looking
beach. That is the same chaotic divergence the trim showed, not the collapse
the 76%-and-up sweep produced.

Which leaves the question this project keeps having to answer properly. A 42-52%
motion drop on **one sample** is exactly the shape of evidence that turned out
to be noise for the trim, and exactly the shape that turned out to be real for
CFG distillation. Guessing which from a single pair has been wrong twice.

### Paired, four seeds each way, threshold 0.020

| metric | mean delta | split | paired t |
|---|---|---|---|
| **motion_energy** | **-31.9%** | **4 down / 0 up** | **-3.62** |
| jerk | -29.9% | 4 down / 0 up | -2.61 |
| warp_residual | -25.8% | 4 down / 0 up | -2.23 |
| flicker | -57.7% | 4 down / 0 up | -1.33 |

Three degrees of freedom need `t = 3.18` two-tailed at p = 0.05. **Motion energy
clears it**; the others do not, though every metric is 4 of 4 seeds down.

**So caching is real and it is not free: 1.43x for about a third of the
on-screen motion.** The single-sample 42-52% was an overestimate, as single
samples have been throughout, but the effect it pointed at is there.

## The pattern across every lever measured

| lever | speed | what it skips | motion cost |
|---|---|---|---|
| trim padded text | **2.00x** | nothing - same arithmetic | **-3.5%**, n.s. (6 seeds) |
| caching @ 0.020 | 1.43x | 34% of transformer calls | **-31.9%**, t=-3.62 |
| CFG distillation | 1.96x | 50% of transformer calls | **-49.7%**, t=-7.32 |

Read down the last two columns. **Every optimisation that skips computation in
the denoising loop costs motion, roughly in proportion to how much it skips.
The one that skips nothing costs nothing.**

That is a more useful rule than any individual number here, and it is not what
the brief expected. Section 7 framed the cheap wins as free speed to be measured
before quantisation; what they actually are is a **trade of motion for time**,
priced differently by each method. A still video is cheap. The whole difficulty
is that the metrics which look like quality - flicker, jerk, warp residual - all
*improve* when motion is traded away, so the trade is invisible without a
measure that is reported and never scored.

### A prediction for Phase 4, recorded now

FP8 is an approximation of the same computation, so by this rule **FP8 will cost
motion too**, and its quality gate must watch `motion_energy` or it will read a
quantised model's stillness as an improvement in temporal stability.

If FP8 turns out to cost motion at a worse rate per unit of speed-up than
caching does - 1.35x for more than a third - then it is dominated by a cache
that needs no calibration set, no ONNX export and no TensorRT build, and
`docs/fp8-when-it-pays.md` should say so plainly.

## Section 7.1: the decision, in writing

Section 7.1 requires a written decision at this point, and a stop.

1. **FP8 will be quantising the base model, not a distilled one.** There is no
   distilled checkpoint for 720p text-to-video and none announced with a date.
   The catalog entries will be comparable with the FLUX ones in that respect.
2. **The trim is adopted as the baseline.** 2.00x, arithmetic-exact per call, no
   measurable quality cost at six paired seeds. Every later measurement,
   including the FP8 reference, is taken against the trimmed pipeline. A proper
   implementation - trimming `encoder_hidden_states` once in the pipeline rather
   than re-deriving keep indices in 5,400 attention calls - belongs in Phase 4
   with the engine work.
3. **Caching is not adopted, and is kept as a priced fallback.** 1.43x for a
   third of the motion is a bad trade when 2.00x is available for nothing. It
   becomes interesting only if a step-distilled checkpoint lands and the step
   count drops far enough that the trade changes.
4. **The honest headline for `docs/fp8-when-it-pays.md`**: on video, the largest
   measured win was **not quantisation and not on anyone's list** - it was
   2.00x from deleting padding that forced an attention mask. Any FP8 result on
   these models has to be reported against that baseline, not against the
   as-shipped pipeline, or it will claim credit for work the trim did.

**Stopping here as section 7.1 requires.** Phase 4 needs its own green-light.

