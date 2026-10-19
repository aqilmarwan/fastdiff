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
