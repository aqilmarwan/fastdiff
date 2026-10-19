# Wan 2.2 T2V-A14B, read off the checkpoint

Phase 0 of `docs/video-engines-prompt.md`. Everything here was read from config
files or from the diffusers source on 2026-10-19, with no weights downloaded and
no GPU. Where a value came from is named, because on both FLUX bring-ups every
expensive failure was a constant nobody had read, and each one rendered a
plausible image rather than raising.

    modal run serverless/modal_wan_build.py::wan_config
    modal run serverless/modal_wan_build.py::inspect_wan_pipeline

**Repo:** `Wan-AI/Wan2.2-T2V-A14B-Diffusers`, Apache-2.0, no revenue or MAU
condition. The `-Diffusers` suffix matters: `Wan-AI/Wan2.2-T2V-A14B` is Wan's own
checkpoint format, with `high_noise_model/` and `low_noise_model/` folders and a
bundled umT5, and none of the component layout below.

## The mixture of experts

| | |
|---|---|
| `boundary_ratio` | **0.875** (`model_index.json`) |
| boundary timestep | `0.875 * 1000 = 875` |
| expert selection | `transformer` for `t >= 875`, `transformer_2` for `t < 875` |
| configs identical | **yes**, byte for byte apart from nothing |

Three consequences, and the third is the one that matters:

1. **One ONNX graph, two weight sets.** The expert configs are identical, so the
   export happens once and the build runs twice. This is much better than it
   could have been.
2. **The switch is deterministic and known before denoising starts.** It depends
   only on the timestep schedule, not on the data, so serving can compute the
   switch index up front. Nothing like FLUX.2's `compute_empirical_mu`, which
   depended on the step count.
3. **The high-noise expert runs for a minority of steps.** With the default
   `linspace` schedule over 1000 train timesteps, `t >= 875` covers the first
   eighth of the trajectory: about 5 steps of 40. So one 28.6 GB engine does 12%
   of the work and the other does 88%. If both cannot be resident, the cheap
   answer is to load the high-noise expert first, finish with it, and swap once -
   a single mid-generation load rather than a per-step one.

## The transformer

`WanTransformer3DModel`, **14.29B parameters, 28.6 GB bf16, per expert**
(57.2 GB for the pair).

| | |
|---|---|
| `num_layers` | 40 |
| `num_attention_heads` x `attention_head_dim` | 40 x 128 = 5120 |
| `ffn_dim` | 13824 |
| `patch_size` | `[1, 2, 2]` - no temporal patching, 2x2 spatial |
| `in_channels` / `out_channels` | 16 / 16 (no conditioning channels for T2V) |
| `text_dim` | 4096 (umT5-xxl) |
| `qk_norm` | `rms_norm_across_heads` |
| `cross_attn_norm` | true |
| `rope_max_seq_len` | 1024 |

**Forward signature**, which is what the ONNX inputs have to be:

    hidden_states, timestep, encoder_hidden_states,
    encoder_hidden_states_image=None,   # I2V only
    return_dict=True, attention_kwargs=None

Three real inputs for T2V. Simpler than either FLUX: no pooled projection, no
guidance input, no position-id tensors (RoPE is computed inside the module), no
attention mask. The timestep is `t.expand(batch)`, a scalar per batch element -
note `expand_timesteps` exists for the I2V and TI2V variants and produces a
per-token timestep instead, which would change the binding.

## Modulation, and why FP8 should pay

The decisive question, counted by parameter mass rather than read off a name
list (`pipelines/model_probe.py::modulation_report`):

| | |
|---|---|
| regime | **shared** |
| modulation share of all weights | **1.11%** |
| per-block | `blocks.N.scale_shift_table`, a bare `nn.Parameter` of `[1, 6, dim]` |
| shared | `condition_embedder.time_proj`, one `5120 -> 30720` Linear, 157M params |

Two things follow. The per-block part is a bare parameter, not a Linear, so
ModelOpt cannot quantise it whatever the keep-list says and keeping it safe is
free by construction. The shared part is a single matrix, so holding it in high
precision costs 1.1% of the model rather than FLUX.1's 18.5%.

This is FLUX.2's regime, reached by a different mechanism.

## Everything else that decides the image

**CFG is real and unbatched.** `do_classifier_free_guidance` is
`guidance_scale > 1.0` with a default of 5.0, and the loop runs the conditional
and unconditional passes as **two separate batch-1 forwards**, then combines:
`noise_uncond + scale * (noise_pred - noise_uncond)`. So batch stays 1 for the
engine profile, and the step cost doubles. Wan 2.2 also takes a separate
`guidance_scale_2` for the low-noise stage, defaulting to the same value.

**The scheduler is not flow-match-Euler.** `UniPCMultistepScheduler` with
`prediction_type: flow_prediction`, `use_flow_sigmas: true`, `flow_shift: 3.0`,
`solver_order: 2`, `solver_type: bh2`, `time_shift_type: exponential`,
`use_dynamic_shifting: false`. A second-order multistep solver keeps state
between steps, which is new here: both FLUX pipelines were single-step Euler.
Nothing in the engine changes, but a reimplementation must carry the solver
history or it will quietly produce a worse image.

**The VAE is a third normalisation convention.** `AutoencoderKLWan`, `z_dim` 16,
`base_dim` 96, `dim_mult [1, 2, 4, 4]` so 8x spatial, `temperal_downsample
[false, true, true]` so 4x temporal (note the spelling in the config, it is
`temperal`). `latents_mean` and `latents_std` are **per-channel lists of 16**,
and the denorm is `latents / latents_std + latents_mean` - a divide, not a
multiply. FLUX.1 used two scalars, FLUX.2 used BatchNorm buffers, Qwen-Image used
per-channel lists; this is Qwen-Image's convention with Wan's own arithmetic.

**Frames.** Default 81. `(num_frames - 1)` must be divisible by 4 or the pipeline
rounds it, and `num_latent_frames = (num_frames - 1) // 4 + 1`. At 16 fps, 81
frames is 5.06 seconds, which is the target envelope.

**Text encoder.** `UMT5EncoderModel` from `google/umt5-xxl`: `d_model` 4096,
`d_ff` 10240, 24 layers, vocab 256384, gated-GELU. Roughly 5.7B parameters, so
about 11.4 GB bf16. Decision 3 keeps it bf16.

## The sequence length, which is the real cost

At 720x1280 with 81 frames the latent is `[1, 16, 21, 90, 160]`, and after the
2x2 spatial patch the transformer sees

    21 latent frames x 45 x 80 = 75,600 tokens

against FLUX.1's 4096 at 1024x1024. **18.5x the sequence, with attention
quadratic in it.** Both the picture and the problem: video latency is dominated
by a sequence length that no amount of weight quantisation touches, which is
exactly why Phase 3 measures caching and distillation before Phase 4 quantises
anything.

Incidentally Wan reaches 16 pixels per token the same way FLUX.1 does, 8x in the
VAE and 2x2 in the loop, so `FluxSpec.pixels_per_token` generalises unchanged.

## Residency

| | bf16 | FP8 (predicted) |
|---|---|---|
| two experts | 57.2 GB | ~28.6 GB |
| umT5 encoder | 11.4 GB | 11.4 GB (stays bf16) |
| VAE | ~1 GB | ~1 GB |
| total | **~70 GB** | **~41 GB** |

Both experts fit one 141 GB H200 at bf16 with room for activations, so the
residency risk named in the plan is lower than feared. It is not zero: plans
carry more than weights, and 75,600 tokens of activations at 40 layers is not
small. Phase 2 measures it.

diffusers also already wraps each forward in `cache_context("cond" | "uncond",
step_index, sigma, num_inference_steps)`, so first-block and similar caches are
built in and Phase 3 can measure them without writing any.

## Predictions, recorded before anything is built

Scored in Phase 4 and 7, wrong answers included.

1. **Plan-size ratio lands in 0.50 to 0.58.** The floor from the share is 0.508,
   and FLUX.2 came in at its floor (0.513 floor, 0.51 measured). Wan's keep-list
   holds back 1.6%, FLUX.2's 2.5%.
2. **FP8 is faster than bf16 on an H200.** Nearest measured architecture by
   quantised share is FLUX.2-dev at 97.5% against Wan's 98.3%, and FLUX.2 was
   1.35x faster. A ratio above 0.75 would falsify the share-based method
   outright, not just this prediction.
3. **Both experts are co-resident at FP8, and at bf16.** 57.2 GB of 141 GB.
4. **FP8 quality damage is larger here than on FLUX.2 at equal coverage,**
   because 98.3% coverage includes the entire cross-attention stack that carries
   the umT5 conditioning, and because the unconditional pass sees a distribution
   the conditional calibration set does not contain. This is a prediction about
   the *need for per-expert and uncond calibration*, not about a number.

## Open, and deliberately not guessed

- Whether the two experts can share one TensorRT engine with swapped weights, or
  need two plans. The configs are identical, so the graph is; whether the runtime
  can rebind weights is a TensorRT question for Phase 4.
- What `rope_max_seq_len: 1024` constrains. It is far below 75,600, so it is
  presumably per-axis. Read the RoPE implementation before building a profile.
- Whether the UniPC solver's multistep history interacts with an engine swapped
  mid-trajectory. The expert changes at step ~5; the solver carries state across
  that boundary.

## Phase 2: the expert split prediction was wrong, by 2.4x

Prediction 3 above said the high-noise expert runs "about 5 steps of 40", 12% of
the work against 88%. A 480p smoke render of 8 steps logged:

    expert split: high-noise 6 calls (42.1% of transformer time), low-noise 10 calls

Six calls is **3 steps of 8**, not 1. The prediction is falsified, and the reason
is a single omission: it read `boundary_ratio: 0.875` straight off the timestep
axis, as though timesteps descended linearly from 1000. They do not. The
scheduler config recorded two lines above the prediction says
`flow_shift: 3.0`, and the shift pushes every sigma up before it becomes a
timestep:

    shifted(x) = s*x / (1 + (s-1)*x)

so the expert boundary `b` in shifted space corresponds to an unshifted sigma of

    x >= b / (s - b*(s-1))

With `b = 0.875` and `s = 3.0` that threshold is **0.70**, not 0.875, so the
high-noise expert owns roughly **30% of the trajectory**, not 12.5%. At `s = 1`
the formula returns 0.875 and 12.5% exactly - which is the prediction, and
confirms the error was precisely "assumed no shift" rather than an arithmetic
slip.

### And then the closed form was wrong by one step

The sigma-space form above predicted **12** high-noise steps of 40. The 720p
envelope render measured **13**. The gap is the boundary step, and it is not a
rounding nicety:

| | sigma | timestep |
|---|---|---|
| step 11 | 0.887892 | 887 |
| **step 12** | **0.875156** | **875** |
| step 13 | 0.861879 | 861 |

The pipeline does not compare sigmas. `WanPipeline.__call__` computes
`boundary_timestep = boundary_ratio * num_train_timesteps` and selects the
high-noise expert when `t >= boundary_timestep`, where `t` comes from
`scheduler.timesteps` - **integers**. Step 12 truncates to exactly 875, which is
the boundary, so `>=` puts it on the high-noise side. In continuous sigma space
0.875156 against 0.875 is a margin of 0.000156 and the comparison went the other
way for the same reason it should not have been made there at all.

Getting the ladder right mattered too. The raw sigmas run `linspace(1, 1/1000,
steps+1)[:-1]`, starting at 1.0 rather than 0.999, and timesteps are
**truncated**, not rounded. Checked against the live scheduler at 40 steps:
sigmas agree to 1.0e-6, and truncation reproduces every timestep (bar index 0,
where exact arithmetic gives 1000 and the scheduler's float32 gives 999 - far
above any boundary). **Rounding disagrees at 9 of the first 16, including the
boundary step itself.**

This was only caught by rendering at a second step count. At 8 steps no step
lands near the boundary, so the wrong comparison agreed with the measurement and
looked confirmed.

`pipelines/model_probe.py::expert_step_split` now reproduces both renders:

| steps | high-noise steps | share | CFG calls | measured |
|---|---|---|---|---|
| 8 | 3 | 37.5% | 6 / 10 | **6 / 10** |
| 40 | **13** | 32.5% | 26 / 54 | **26 / 54** |
| 50 | 16 | 32.0% | 32 / 68 | - |

The 480p smoke render's *time* share, 42.1%, ran well above its 37.5% call share
because the high-noise expert goes first and absorbs cold-start cost: 913 ms per
call against the low-noise expert's 753 ms, for identical shapes and identical
configs. At 720p, with the warm-up amortised over longer calls, the two agree -
12189 ms against 12106 ms, a 0.7% gap, and a 32.6% time share against a 32.5%
call share. **The experts are the same cost per call, as identical configs
imply**, and a timing run must discard its first steps before any per-expert
claim.

### What the correction costs

The 12/88 split made a swap strategy attractive: pay one weight load to let a
single engine do 88% of the work. At 30/70 it is much weaker, and three
downstream conclusions change:

- **Both experts must be quantised and both must be calibrated.** Leaving the
  high-noise expert in bf16 would forfeit 30% of the denoising, capping any
  speed-up at 1.43x however good the FP8 engine is.
- **Prediction 3 of the residency section is now load-bearing.** Both experts
  co-resident at 57.2 GB of 141 GB was previously a convenience; with 30% of the
  work on the other side of the boundary it is the only sensible plan.
- **The solver boundary matters more.** UniPC is second-order and carries state
  across the switch, which now happens at step 13 of 40 rather than step 5.

## Phase 2: measured, bf16, single H200

832x480, 25 frames, 8 steps, seed 20261019, fp32 VAE, tiling off.

| bucket | calls | ms per call | share |
|---|---|---|---|
| transformer_low_noise | 10 | 753 | 48.9% |
| transformer_high_noise | 6 | 913 | 35.6% |
| text_encode | 1 | 1152 | 7.5% |
| vae_decode | 1 | 1042 | 6.8% |
| unaccounted | | | 1.2% |

Total 15.4 s, peak VRAM **77.7 GB**, weights load in 642 s - 70 GB of them, and
the reason the Modal volume exists. 16 transformer calls for 8 steps confirms
true CFG as two unbatched forwards; one text encode against Hunyuan's two
confirms Wan has a single conditioning stream.

Transformer share is **84.5%** here against Hunyuan's 99.3%, but the comparison
is not fair: this is 25 frames at 480p and 8 steps. Attention is quadratic in
sequence length, so the transformer's share rises with resolution and frame
count while the VAE's falls. Wan at the locked 720p envelope will look like
Hunyuan's 99%, not like this. The honest reading of this table is that **the VAE
decoder's 6.8% is an upper bound, measured at the smallest shape in the plan.**

## Phase 2: the 720p envelope

1280x720, 81 frames, 40 steps, seed 20261019, fp32 VAE, tiling on. Wan runs at
16 fps, so five seconds is 81 frames where HunyuanVideo 1.5 needs 121 at 24.

| bucket | calls | ms per call | share |
|---|---|---|---|
| transformer_low_noise | 54 | 12106 | 66.4% |
| transformer_high_noise | 26 | 12189 | 32.2% |
| vae_decode | 1 | 11690 | 1.2% |
| text_encode | 1 | 1264 | 0.1% |
| unaccounted | | | 0.1% |

Total **984 s per clip**, peak VRAM **77.9 GB**, weights load in 102 s from the
cache volume against 642 s cold.

Transformer share is **98.6%**, which settles the question the 480p smoke render
left open: its 84.5% was an artefact of the small shape, exactly as predicted
above. The VAE decoder is 1.2% here and Decision 3's premise does not hold for
either model.


## Phase 2: the noise floor, also exactly zero

720x1280, 49 frames, 40 steps, fp32 VAE, tiling on, four identical runs.

| metric | mean | tolerance |
|---|---|---|
| warp_residual | 10.0079 | **0.0000** |
| flicker | 3.8980 | **0.0000** |
| jerk | 7.9647 | **0.0000** |
| motion_energy | 8.7623 | - |
| pixel_delta | 0.0000 | **0.0000** |

Byte-identical: one checksum across four runs, 44,690,264 bytes each.

**And that number is wrong, in the way that matters.** All four runs share a
process. Kernel autotuning picks an algorithm on the first call and every later
run in the container inherits it, so four matching digests prove only that the
model is reproducible *given a warm container*. An FP8 candidate is always built
and run in a different process from its bf16 reference, so the claim that has to
hold is across containers - and rendering the identical config again as
`floor720b`, from a separate `modal run`, produced a **different clip**:

    within floor720:    identical   (4 runs, one digest)
    across containers:  DIFFERS     (floor720 vs floor720b)

HunyuanVideo 1.5, checked the same way, is identical across containers too. Wan
is not, and the difference between the two models is the interesting part: Wan
decodes through an **fp32** VAE with tiling, runs a **second-order multistep**
solver carrying state across steps, and takes the unmasked flash attention path
whose kernel selection is heuristic. Hunyuan's masked attention goes down a
chunked, deterministic route.

So Wan's noise floor is **not** zero, and the four-run figure above is the floor
for the wrong question. The usable floor is the cross-container spread.

### The cross-container floor, from four separate containers

Four identical renders, each from its own `modal run`, scored against the first:

| container | pixel_delta | flicker |
|---|---|---|
| floor720 | - | 3.8980 |
| floor720b | **9.8855** | 4.1903 |
| floor720c | 0.0000 | 3.8980 |
| floor720d | 0.0000 | 3.8980 |

**Three of four reproduce exactly and one diverges.** Wan's non-determinism is
occasional rather than constant, which is worse for a gate than steady noise
would be: the spread is a mixture of "identical" and "9.885 away", not a
distribution scattered about a mean.

The t-based prediction interval assumes roughly normal values and says so
loudly when they are not:

| metric | expected | tolerance | relative |
|---|---|---|---|
| warp_residual | 10.0087 | 0.0107 | 0.11% |
| jerk | 7.9737 | 0.1169 | 1.47% |
| flicker | 3.9711 | **0.9544** | **24.03%** |
| pixel_delta | 3.2952 | 65.4090 | 1985% |

A tolerance of +/- 65 on a 0-255 scale is not a number anyone should use, and it
is not a bug in the interval - it is three samples of `(9.885, 0, 0)` being
asked for a normal spread. Two things follow, both now in the harness:
`pixel_delta` is no longer judged at all, and `reference_profile` reports the
observed range beside the interval so a bimodal sample cannot pass for a
wide-but-ordinary one.

### What that costs Wan

Hunyuan's gate is tight because Hunyuan reproduces: flicker +/- 0.17%. Wan's is
+/- 24% on the same metric, **140x wider**, because one container in four
disagrees with the others.

That is a real and measured disadvantage for this programme, and it is about
measurement rather than video quality. Fine FP8 quality claims are simply not
available for Wan at this level of reproducibility: a 5% flicker regression
would sit inside its own bf16 floor. Either the source of the divergence is
found and pinned - a fixed attention backend and a fixed kernel selection are
the obvious suspects - or Wan's FP8 verdict has to be a coarse one.

Run-to-run timing is as tight as the pixels: 471.1, 470.7 s and the same peak
VRAM of 74.6 GB on every run, with the expert split landing on 26/54 calls each
time, exactly as `expert_step_split` predicts.

### Against HunyuanVideo 1.5, with the usual caveat

At matched resolution and length, Wan's clip **moves 26% more** (motion energy
8.76 against 6.93) while scoring **40% lower warp residual** and **61% lower
flicker**. Jerk is 15% higher.

That is the direction that cannot be faked by stillness - a clip that moves more
has more opportunity to flicker, not less - but these are two different videos,
not one video rendered two ways, so content confounds it. The harness is built
for within-model comparison, where seed and prompt are held fixed and the only
variable is precision. Read this as suggestive and not as a ranking.


### Tiling is optional here, unlike Hunyuan

At 720p and 49 frames, with everything else held fixed:

| | peak VRAM | vae_decode |
|---|---|---|
| tiling off | 89.2 GB | 4.02 s |
| tiling on | **74.6 GB** | 7.07 s |

14.6 GB saved, against the **71.2 GB** the same flag saves HunyuanVideo 1.5.
Wan's VAE compresses 8x spatially where Hunyuan's compresses 16x, so Wan's
latent is 90x160 against 45x80 - four times the spatial extent - but its decoder
is far smaller, and the untiled decode fits comfortably. For Wan tiling is a
choice; for Hunyuan at the envelope it is the difference between rendering and
an OOM.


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

These were measured on HunyuanVideo 1.5. Wan carries no padded-text
cost to trim - its text is in cross-attention, under 0.5% of the
forward - so the 2.00x does not transfer, and its own cheap wins are
unmeasured.

Adopted: the trim, as the baseline for every later measurement including FP8.
Not adopted: caching, kept as a priced fallback. Unavailable: distillation at
the 720p text-to-video envelope.
