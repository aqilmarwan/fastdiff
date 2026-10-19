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
