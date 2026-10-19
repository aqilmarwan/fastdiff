# HunyuanVideo 1.5, read off the checkpoint

Phase 0 of `docs/video-engines-prompt.md`. Read from config files and the
diffusers source on 2026-10-19, no weights, no GPU.

    modal run serverless/modal_hunyuan_build.py::find_hunyuan_repos
    modal run serverless/modal_hunyuan_build.py::hunyuan_config
    modal run serverless/modal_hunyuan_build.py::inspect_hunyuan_pipeline

## Which checkpoint, and why the question needed asking

`tencent/HunyuanVideo-1.5` is the official release and **is not a diffusers
checkpoint.** Its `config.json` names classes from Tencent's own `hyvideo`
package (`HunyuanVideo_1_5_Pipeline`, `AutoencoderKLConv3D`, a `TextEncoder`
wrapper, a `VisionEncoder`, a byT5 glyph encoder), and it packs **eleven**
transformer checkpoints into subfolders of one repo. Pointing `from_config` at it
fails with "diffusers has no `HunyuanVideo_1_5_DiffusionTransformer`", which
reads like a version problem and is not one.

The diffusers conversions are separate repos, one per variant:

| variant | repo |
|---|---|
| **720p T2V** (the target) | `hunyuanvideo-community/HunyuanVideo-1.5-Diffusers-720p_t2v` |
| 480p T2V | `...-480p_t2v` |
| 480p T2V distilled | `...-480p_t2v_distilled` |
| 720p / 480p I2V | `...-720p_i2v`, `...-480p_i2v` |
| I2V distilled, step-distilled | `...-720p_i2v_distilled`, `...-480p_i2v_distilled`, `...-480p_i2v_step_distilled` |

Two findings here, both landing on Phase 3 of the plan:

- **Distillation is an official checkpoint, not a LoRA to hunt for.** It sits
  beside the base model and is a download. The official repo also ships a
  `720p_i2v_distilled_sparse` variant and `720p_sr_distilled` /
  `1080p_sr_distilled` upsamplers, so sparse attention and super-resolution are
  shipped options rather than research directions.
- **There is no `720p_t2v_distilled`.** At the target envelope the distilled
  comparison exists only for image-to-video. Phase 3 either compares at 480p and
  argues the result transfers, or compares 720p T2V base against 480p T2V
  distilled and says plainly that resolution is confounded.

**Licence: Tencent Community, commercial use under 100M MAU.** Usable, and a
condition. It belongs in the catalog entry, the way FLUX.2-dev's non-commercial
licence does.

## The transformer

`HunyuanVideo15Transformer3DModel`, **8.33B parameters, 16.7 GB bf16.** All three
T2V variants are identical in shape, including the distilled one.

| | |
|---|---|
| `num_layers` | 54 |
| `num_attention_heads` x `attention_head_dim` | 16 x 128 = 2048 |
| `mlp_ratio` | 4.0 |
| `patch_size` / `patch_size_t` | 1 / 1 (no patching: the VAE does all of it) |
| `in_channels` / `out_channels` | **65** / 32 |
| `rope_axes_dim` | `[16, 56, 56]`, sums to the 128 head dim |
| `rope_theta` | 256.0 |
| `num_refiner_layers` | 2 (a token refiner inside `context_embedder`) |
| `text_embed_dim` | 3584 (Qwen2.5-VL) |
| `text_embed_2_dim` | 1472 (ByT5 glyph encoder) |
| `target_size` | 960 |
| `use_meanflow` | false |

**`in_channels` is 65 and the output is 32.** The pipeline builds its input as

    latent_model_input = torch.cat([latents, cond_latents_concat, mask_concat], dim=1)

which is 32 + 32 + 1. For text-to-video `cond_latents_concat` and `mask_concat`
are **zero tensors**: `prepare_cond_latents_and_mask` says so in its own
docstring. So half the patch embedder's input is structurally zero on the T2V
path, and the engine still has to bind all 65 channels. Worth noting as a
possible optimisation later and as a binding fact now - an engine built for 32
channels would be wrong in a way that renders.

**Forward signature:**

    hidden_states, timestep, encoder_hidden_states, encoder_attention_mask,
    timestep_r=None, encoder_hidden_states_2=None, encoder_attention_mask_2=None,
    image_embeds=None, attention_kwargs=None, return_dict=True

Richer than Wan's: **two conditioning streams, each with its own attention
mask.** The second is the ByT5 glyph encoder, which is what lets this model
render legible text. `timestep_r` relates to `use_meanflow`, which is false here.

## Modulation, and why FP8 is the interesting question

| | |
|---|---|
| regime | **per-block** |
| modulation share of all weights | **32.85%** |
| the two modules | `transformer_blocks.N.norm1.linear` (1.359B), `transformer_blocks.N.norm1_context.linear` (1.359B) |

Those are **FLUX.1's exact module names**, and together they are 2.72B of 8.33B
parameters. This is FLUX.1's regime, more so than FLUX.1: FLUX.1's keep-list held
18.5% of its weights out of FP8 and FP8 came out 1.53x slower on an H200.

So the keep-list here is not a detail to inherit. It is the decision, and both
options are priced:

| keep-list | quantised | held out | plan-ratio floor | guard |
|---|---|---|---|---|
| **conservative** (FLUX-style: modulation held in high precision) | 66.8% | **33.1%** | **0.666** | fires |
| **aggressive** (modulation quantised too) | 99.7% | 0.3% | **0.502** | silent |

The conservative keep-list's floor, 0.666, is already worse than FLUX.1's 0.593,
and FLUX.1's real plan came in at 0.82. The new guard in
`model_probe.keep_list_warning` fires on it, which is the whole point of having
added the guard: `docs/fp8-when-it-pays.md` identified this failure mode as
silent and costing performance rather than quality, and it went unnoticed on
FLUX.1 for a whole bring-up.

## Everything else that decides the video

**Conditioning, which is the FLUX.2 trap again.** Two encoders:
`Qwen2_5_VLTextModel` (hidden 3584, so the 7B Qwen2.5-VL) and a
`T5EncoderModel` with a `ByT5Tokenizer`. The primary stream is read as

    tokenizer.apply_chat_template(...)
    model(..., output_hidden_states=True).hidden_states[-(num_hidden_layers_to_skip + 1)]

with `num_hidden_layers_to_skip = 2`, so the **third-from-last** hidden layer,
and `prompt_template_encode_start_idx = 108`, so **108 template tokens are
cropped from the front**. Neither is guessable, and the FLUX.2 version of this
mistake produced a CUDA fault rather than an error because transformers 5.x
silently dropped `padding` and `max_length` through `apply_chat_template`.

**CFG is a component.** The converted repo has a `guider/` folder holding
`ClassifierFreeGuidance` with `guidance_scale: 6.0`, `guidance_rescale: 0.0`,
`start: 0.0`, `stop: 1.0`. The loop calls `guider.prepare_inputs`, then runs the
transformer **once per condition** and lets the guider combine. Two separate
batch-1 forwards, as on Wan. The `start`/`stop` fields mean guidance can be
scheduled over a sub-range, which is an optimisation Phase 3 can measure for
free: no CFG means half the forwards.

**Scheduler, with a discrepancy worth carrying.**
`FlowMatchEulerDiscreteScheduler`, `shift: 9.0`, `use_dynamic_shifting: false`,
and the loop builds `sigmas = linspace(1.0, 0.0, steps + 1)[:-1]`. But the
official `tencent/HunyuanVideo-1.5` config records **`flow_shift: 7.0`**. One of
the two is what the model was tuned with and the other is a conversion choice.
**Do not pick by preference.** Render both in Phase 2 and compare, because a
wrong shift is a plausible video, not an error.

**VAE.** `AutoencoderKLHunyuanVideo15`: `latent_channels` 32,
`spatial_compression_ratio` **16**, `temporal_compression_ratio` 4,
`scaling_factor` 1.03682, `block_out_channels [128, 256, 512, 1024, 1024]`. The
denorm is `latents / scaling_factor`, a **single scalar** - FLUX.1's convention,
the simplest of the four seen so far. 16x spatial compression inside the VAE with
`patch_size: 1` in the transformer is the mirror image of Wan's 8x plus a 2x2
patch, and both land at 16 pixels per token.

**Frames.** `__call__` defaults to 121, `prepare_latents` to 129; latent frames
are `(num_frames - 1) // 4 + 1`. At 24 fps, 121 frames is 5.04 seconds.

## Sequence length

At 720x1280, 121 frames: latent `[1, 32, 31, 45, 80]`, and with no patching

    31 latent frames x 45 x 80 = 111,600 tokens

versus Wan's 75,600 for the same 5 seconds, because Wan runs 16 fps and this runs
24. Per second of video they are within a few percent of each other.

## Residency

| | bf16 |
|---|---|
| transformer | 16.7 GB |
| Qwen2.5-VL text encoder | ~15 GB |
| ByT5 encoder | ~1 GB |
| VAE | ~1 GB |
| total | **~34 GB** |

Which is the reason this model is in the plan. A 141 GB H200 holds the whole
pipeline four times over, so there is headroom for the TensorRT build workspace
that OOMed the FLUX.2 FP8 export twice and forced a CPU trace.

## Predictions, recorded before anything is built

1. **With the conservative keep-list, FP8 loses, by more than FLUX.1 did.**
   Plan-size ratio above 0.75, latency worse than bf16 on an H200. The floor is
   0.666 against FLUX.1's 0.593, and FLUX.1 measured 0.82 and ran 1.53x slower.
2. **With the aggressive keep-list, the plan-size ratio lands near 0.50 to 0.55
   and FP8 is faster than bf16.** This is the experiment
   `docs/fp8-when-it-pays.md` leaves open and has never run, and this model is
   the right place to run it because its modulation is a third of the weight, so
   the answer is consequential either way.
3. **The aggressive keep-list costs measurable quality.** Modulation scales the
   whole residual stream, which is why it was kept out of FP8 in the first place.
   The prediction is that the damage shows up as temporal instability rather than
   per-frame artefacts, which is precisely what the Phase 1 harness exists to
   see and what CLIP cannot.
4. **Wan and Hunyuan land on opposite sides.** Same cards, same harness, same
   calibration method, opposite verdicts, predicted in advance from parameter
   share alone. If that holds, the rule in `docs/fp8-when-it-pays.md` survives
   contact with video and with MoE. If both land the same way, the rule is about
   image transformers and the doc should say so.

## Open, and deliberately not guessed

- Which `shift` the model was trained with, 7.0 or 9.0.
- Whether the 33 zero channels on the T2V path can be removed from the engine
  without retraining the patch embedder. Probably not, but it is 33/65 of that
  layer's input.
- What the byT5 glyph stream contributes, and whether it can be dropped for
  prompts with no quoted text. If it can, that is a cheap win on a second input.
- Whether `720p_i2v_distilled_sparse`'s sparse attention is expressible in a
  TensorRT engine at all. Sparse attention is the one optimisation on this list
  that attacks the 111,600-token sequence rather than the weights.

## Phase 2: measured, bf16, single H200

720x1280, 49 frames, 50 steps, shift 9.0, guidance 6.0, seed 20261019, VAE
tiling off. Four identical runs.

| bucket | calls | ms per call | share |
|---|---|---|---|
| transformer | 100 | 7105 | **99.3%** |
| vae_decode | 1 | 4330 | 0.6% |
| text_encode | 2 | 33 | 0.0% |
| unaccounted | | | 0.03% |

Total **715 s per clip**, peak VRAM **115.8 GB**, weights load in 36-106 s.
100 transformer calls for 50 steps confirms true CFG as two unbatched forwards,
which Phase 0 read off the source and this measures.

**Decision 3 is wrong about the VAE, on latency.** The 3D decoder is 0.6% of the
wall clock, not the third that put it in scope. Quantising the transformer alone
caps the achievable speed-up at 1.0/(1-0.993) = 141x, so the decoder is not worth
an engine. It stays in scope for one reason only, below.

### The decoder is a memory problem, not a latency one

The 121-frame reference render completed all 50 denoising steps and then died in
the VAE, trying to allocate 53 GiB inside a single `F.normalize`. An hour of H200
time bought nothing. Because decoder cost depends only on latent shape, that
question never needed a denoising run at all - `probe_vae_decode` answers it in
two minutes by handing the decoder the shape the pipeline would have:

| frames | latent | tiling | peak VRAM | decode |
|---|---|---|---|---|
| 49 | `[1,32,13,45,80]` | off | 84.5 GB | 5.25 s |
| 49 | `[1,32,13,45,80]` | **on** | **8.7 GB** | 6.60 s |
| 121 | `[1,32,31,45,80]` | off | **145.7 GB - OOM** | - |
| 121 | `[1,32,31,45,80]` | **on** | **17.7 GB** | 15.8 s |

Tiling cuts peak decoder memory by **9.7x at 49 frames and 8.2x at 121**, and
costs 26% more decode time, which is 0.6% of 0.6%. **The locked envelope of 720p
and 5 seconds is unreachable without tiling**, on a card with 141 GB. So tiling
is not an option to weigh, it is a precondition, and it should be on by default
rather than passed per render.

The general lesson is cheaper than the hour it cost: a decoder OOM is the most
expensive failure in this pipeline, because it lands after every step of
denoising is already paid for. Probe the decoder standalone before committing a
long render to a new shape.

Measured end to end at 49 frames, tiling changes the **whole pipeline's** peak,
not just the decoder's:

| | peak VRAM | vae_decode | total |
|---|---|---|---|
| tiling off | 115.8 GB | 4.33 s (0.6%) | 715 s |
| tiling on | **44.6 GB** | 6.68 s (0.9%) | 725 s |

**71.2 GB freed for 1.4% more wall clock.** That is the headline, and it is not
really about the VAE at all: it decides whether a TensorRT FP8 build has room to
work. The FLUX.2 FP8 export OOMed twice during the build and had to be traced on
CPU; here the same card has 96 GB free with the pipeline resident. Phase 4's
largest known risk is substantially retired by a flag.

### The noise floor is exactly zero, and that was not expected

The premise behind `inference/video_score.py` was that attention kernels and
tiled VAE decode are not bit-deterministic, so repeated bf16 runs scatter, and
until that scatter is bounded no FP8 quality claim means anything. Four identical
runs say otherwise:

| metric | mean | tolerance |
|---|---|---|
| warp_residual | 16.5721 | **0.0000** |
| flicker | 9.9963 | **0.0000** |
| jerk | 6.9103 | **0.0000** |
| pixel_delta | 0.0000 | **0.0000** |

Not merely equal to the printed precision. The concatenated PNG bytes of all 49
frames hash to `3e43c0bcabe535fa` in every one of the four runs: **one distinct
checksum across four runs**, 47,181,602 bytes each.

Four runs in one container would not have been enough to claim this. Kernel
autotuning picks an algorithm on the first call and every later run inherits it,
so a within-process result says only that the model is reproducible given a warm
container, while an FP8 candidate always runs in a different process from its
bf16 reference. Re-rendering the identical config from a separate `modal run` as
`floor720b` gives the **same digest**, so the claim survives the stronger test:
bf16 HunyuanVideo 1.5 on an H200, same seed, tiling off, is byte-deterministic
**across containers**.

Wan 2.2 is not, checked the same way. That asymmetry is in
`docs/wan22-architecture.md`.

That is a better result than a small floor, and a worse one for the harness.

Better, because it means every difference an FP8 candidate shows is attributable
to the quantisation. There is no kernel noise to argue about and no need to
average runs - the strongest possible position from which to make a quality
claim, and one neither FLUX catalog can make.

Worse, because a tolerance of exactly zero makes the gate infinitely strict: a
candidate differing in the last bit of one pixel would be reported as a
regression. A zero floor is a real measurement, so the fix is not to widen it
arbitrarily but to measure tolerance against a change that is known not to
matter. VAE tiling is exactly such a change - a memory optimisation, same seed,
same prompt, same weights, no claim to better output.

### The tolerance, measured from tiling

`measure_tolerance` renders `tile720` against the `floor720` reference and takes
the movement as the floor:

| metric | expected | tolerance | relative |
|---|---|---|---|
| warp_residual | 16.5721 | **0.0068** | 0.04% |
| flicker | 9.9963 | **0.0166** | 0.17% |
| jerk | 6.9103 | **0.0656** | 0.95% |
| pixel_delta | 0.0 | **0.2632** | - |

Tight enough to be useful: a gate at 0.04% of warp residual will see almost any
real quantisation damage. And it is a measured number rather than a chosen one,
which is the property that matters when the catalog has to defend it.

Checked against the only comparison available, `shift7` clears every tolerance by
a wide margin - warp residual by **95x**, flicker by 43x, jerk by 4.2x. The gate
is sensitive without being trigger-happy.

### Tiling leaves no seams

Tiling can only serve as the irrelevant-change benchmark if it is actually
irrelevant, and tiled VAE decode's characteristic failure is a grid of thin
seams, which a mean pixel difference cannot see: a few columns out of 1280
disappear into an average that content edges already dominate.

`seam_spikes` looks for what a seam actually is - a one-to-three-pixel spike
against a locally smooth background - and `looks_periodic` asks whether the
detections repeat at a fixed spacing, as tile boundaries must. On frame 24:

    column  positions [625, 626, 627, 970, 971]  gaps [1, 1, 343, 1]  periodic=False
    row     positions [203, 204, 632, 633]       gaps [1, 428, 1]     periodic=False

Two clusters per axis, 343 and 428 apart - two different spacings, so no grid -
and they sit on the water splash and the dog's ear, the sharpest gradients in the
frame. Mean difference 0.24 of 255 (0.1%), maximum 9 (3.5%), concentrated on
edges. The difference is numerical, from different reduction orders in the tiled
convolutions, not structural. **Tiling is safe at 720p**, and the frames confirm
it by eye.

### Shift 7.0, not 9.0

Phase 0 refused to guess between the diffusers conversion's `flow_shift: 9.0`
and the official `tencent/HunyuanVideo-1.5` config's `7.0`, on the grounds that
a wrong shift produces a plausible video rather than an error. Both were rendered
at 720p, 49 frames, 50 steps, identical seed and prompt:

| metric | shift 9.0 | shift 7.0 | change |
|---|---|---|---|
| warp_residual | 16.5721 | 15.9276 | **-3.9%** |
| flicker | 9.9963 | 9.2895 | **-7.1%** |
| jerk | 6.9103 | 6.6332 | **-4.0%** |
| motion_energy | 6.9320 | 6.8004 | -1.9% |
| pixel_delta | - | 25.10 | a different clip, as expected |

Three temporal metrics moved the same way, which is the result that needed
guarding: **a clip that simply moves less wins on all three at once**, because
there is less to flicker and less to stutter. That is why `motion_energy` now
exists in the harness - the comparison was uninterpretable without it. Motion
differs by 1.9% while the temporal metrics improve by 3.9 to 7.1%, so the gain is
two to four times larger than the confound and is not an artefact of stillness.

The frames agree. At matched frame indices, shift 7.0 produces visibly more water
spray under the paws and more surf texture - the prompt asks for "water spraying"
- and holds the front legs separate through the fastest part of the gait where
shift 9.0 smears them into the body.

**That conclusion was "render at shift 7.0", and it is retracted.**

Two things undo it. The first is the authors' own table, found in Phase 3 in the
`tencent/HunyuanVideo-1.5` README and not in any config file:

| Model | CFG Scale | Flow Shift | Inference Steps |
|---|---|---|---|
| 480p T2V | 6 | 5 | 50 |
| **720p T2V** | 6 | **9** | 50 |
| 720p I2V | 6 | **7** | 50 |

The 7.0 that Phase 0 read out of the official repo is the **image-to-video**
value. For 720p text-to-video the authors say 9.0, which is what the diffusers
conversion carries, so the conversion was right and the "conversion choice"
reading was wrong.

The second is methodology, and it matters more. That comparison was **one clip
per shift.** Section "The trimmed clip looked stiller twice, and it was not" in
`docs/video-amplification.md` shows what a single pair is worth here: a
difference of 10-15% on temporal metrics, seen twice, vanished to 3 down / 3 up
with a paired t of -0.61 once six seeds were rendered each way. The shift
comparison's deltas - warp residual -3.9%, flicker -7.1%, jerk -4.0% - are
*smaller* than the ones that turned out to be noise.

The paired study has now reported. Four seeds per shift, 720p, 49 frames, 50
steps, same seeds both sides:

| metric | mean delta, 7.0 against 9.0 | split | paired t |
|---|---|---|---|
| warp_residual | -2.99% | 3 down / 1 up | -0.97 |
| jerk | -3.27% | 3 down / 1 up | -0.56 |
| flicker | -2.66% | 3 down / 1 up | -0.48 |
| motion_energy | -0.32% | 3 down / 1 up | -0.05 |

**No significant difference.** Three degrees of freedom need about `t = 3.18` to
clear p = 0.05 and the largest here is 0.97. There is a consistent hint - all
four metrics negative, 3 of 4 seeds down on each - but at this sample size that
is what noise looks like, and the effect if real is about 3%, against the 3.9 to
7.1% the single pair appeared to show.

**Conclusion: use 9.0, the authors' value.** Not because 7.0 was shown worse,
but because nothing was shown, and an unsupported measurement is not grounds to
override the people who trained the model. Establishing a 3% effect would need
roughly an order of magnitude more seeds, and it is not worth the GPU time for a
parameter the authors have already chosen.

The visual reading that accompanied the original claim - more water spray at
7.0, less smearing of the front legs - was three frames of one clip against
three of another, which is the same error in a different medium.


## Phase 2: the 121-frame envelope, with tiling

1280x720, 121 frames, 50 steps, shift 9.0, tiling on - the locked envelope, and
the render that OOMed without tiling.

| bucket | calls | ms per call | share |
|---|---|---|---|
| transformer | 100 | 36176 | **99.5%** |
| vae_decode | 1 | 15956 | 0.4% |
| text_encode | 2 | 578 | 0.0% |

Total **3636 s per clip**, 60.6 minutes, peak VRAM **88.4 GB**.

The transformer cost scales far worse than the frame count. 49 frames to 121 is
2.47x more frames and **2.38x more tokens** (46,800 to 111,600), but the per-call
cost went from 7105 ms to 36176 ms - **5.09x**. Pure quadratic attention would
predict 5.69x and a purely linear cost 2.38x, so the measured exponent is

    log(5.0916) / log(2.3846) = **1.87**

Attention dominates but has not quite swallowed everything; the remaining 0.13
is the feed-forward and projection work that scales linearly. Two points fix a
line through two unknowns and no more, so this is an estimate from the only two
shapes measured, not a law - but it is enough to say which term is in charge.

That is the single most consequential number in Phase 2, and it points away from
quantisation. Weight precision attacks the linear part of the cost; at 111,600
tokens the pipeline is spending its time in attention, which FP8 weights do not
shrink. **Phase 3's cheap wins - fewer steps through distillation, and caching -
attack the step count and the sequence directly**, which is why Decision 6
sequenced them first and why that decision now looks better than when it was
made.


### Shift 7.0 at the envelope costs nothing

The envelope re-rendered at the shift that won the quality comparison: 3650.7 s
against shift 9.0's 3635.8 s, transformer 36314 ms per call against 36176, peak
VRAM 88.4 GB either way. **0.4% apart**, which is within the spread of two runs
and well inside any claim this project would make.

So the shift is a free choice on latency and is settled on quality alone. Every
later reference render uses 7.0.


## Phase 3: the cheap wins, measured

Full working in `docs/video-phase3-cheap-wins.md`. The table section 7.1 asks
for, at 480p with 50 steps, four paired seeds per arm:

| lever | speed | what it skips | motion cost |
|---|---|---|---|
| trim padded text | **2.00x** | nothing - same arithmetic | -3.5%, not significant |
| caching @ 0.020 | 1.43x | 34% of transformer calls | **-31.9%**, t=-3.62 |
| CFG distillation | 1.96x | 50% of transformer calls | **-49.7%**, t=-7.32 |
| step distillation | - | - | does not exist for T2V |

**Every optimisation that skips computation in the denoising loop costs motion,
roughly in proportion to how much it skips. The one that skips nothing costs
nothing.** Flicker, jerk and warp residual all *improve* when motion is traded
away, so the trade is invisible without `motion_energy`, which is reported and
never scored.

Adopted: the trim, as the baseline for every later measurement including FP8.
Not adopted: caching, kept as a priced fallback. Unavailable: distillation at
the 720p text-to-video envelope.
