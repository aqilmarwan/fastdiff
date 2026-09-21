# FLUX.2-dev vs FLUX.1-schnell: what actually differs

All of this is read off the real checkpoint and the real reference implementation, not
from documentation:

    modal run serverless/modal_flux2_build.py::flux2_config              # configs
    modal run serverless/modal_flux2_build.py::inspect_pipeline          # signatures + source
    modal run serverless/modal_flux2_build.py::inspect_pipeline_details  # mu, ids, decode

Every difference below is one that renders a plausible image when it is wrong. None of
them raises. That is why they were read rather than assumed - the FLUX.1 bring-up lost
days to exactly this class of bug.

## The shape

| | FLUX.1-schnell | FLUX.2-dev (measured) |
|---|---|---|
| pipeline | `FluxPipeline` | `Flux2Pipeline` |
| text encoder | T5-XXL 4.7B + CLIP | **`Mistral3ForConditionalGeneration`** (~24B, a VLM) |
| tokenizer | `CLIPTokenizer` + `T5TokenizerFast` | **`PixtralProcessor`**, via `apply_chat_template` |
| `joint_attention_dim` | 4096 | **15360 = 5120 x 3** |
| pooled projection | 768 (CLIP) | **absent** - not a config key, not a forward argument |
| `guidance` forward arg | absent (guidance-distilled) | **present, and always passed** |
| `axes_dims_rope` | 3 axes | **4 axes** `[32,32,32,32]` |
| position ids | rank 2 `[S, 3]` | **rank 3 `[B, S, 4]`** |
| transformer `patch_size` | 2 | **1** |
| transformer `in_channels` | 64 | **128** (= 32 latent ch x 4) |
| hidden / heads | 3072 / 24 | **6144 / 48** (head dim 128) |
| blocks | 19 dual + 38 single | **8 dual + 48 single** |
| params | 12B | **32.2B = 64.4 GB bf16** |
| VAE | `AutoencoderKL`, 16 ch | `AutoencoderKLFlux2`, **32 ch**, own 2x2 patchify |
| latent denorm | `(x / 0.3611) + 0.1159` | **per-channel BatchNorm statistics** (see below) |
| scheduler shift | `shift 1.0`, dynamic off | **`shift 3.0`, `use_dynamic_shifting: true`** |
| `max_sequence_length` | 256 | **512** |
| steps | 4, distilled | **50 default**, `guidance_scale 4.0` |

## Sequence length: 16 pixels per token

Confirmed three independent ways - from the configs, from `prepare_latents`, and from the
reference's own inline comments. `vae_scale_factor = 2**(len(block_out_channels)-1) = 8`,
and `prepare_latents` does

    height = 2 * (H // (vae_scale_factor * 2))      # H=1024 -> 128
    shape  = (B, 32 * 4, height // 2, width // 2)   # (B, 128, 64, 64)
    pack   -> (B, 64*64, 128)                       # 4096 tokens

so **1024 tokens at 512x512 and 4096 at 1024x1024** - the same counts as FLUX.1, reached
by a different route. FLUX.1 packs 2x2 inside the denoise loop; FLUX.2's VAE has already
patchified, and `_pack_latents` is only a flatten-and-transpose:

    latents.reshape(B, C, H*W).permute(0, 2, 1)     # [B,C,H,W] -> [B,H*W,C]

**FLUX.1's `pack_latents`/`unpack_latents` (`inference/flux_runtime.py:149-166`) must not
be reused.** Their 2x2 channel shuffle would silently scramble the image.

## Latent denormalisation uses BatchNorm statistics, not a scalar

FLUX.2's VAE config has neither `scaling_factor` nor `shift_factor`; it has
`batch_norm_eps` and `batch_norm_momentum`. The reference denormalises per channel from
the VAE's own running statistics, immediately before decode:

    latents = self._unpack_latents_with_ids(latents, latent_ids)
    mean = self.vae.bn.running_mean.view(1, -1, 1, 1)
    std  = torch.sqrt(self.vae.bn.running_var.view(1, -1, 1, 1) + config.batch_norm_eps)
    latents = latents * std + mean
    latents = self._unpatchify_latents(latents)
    image = self.vae.decode(latents, return_dict=False)[0]

Two consequences for the bundle. The 128-long `running_mean` and `running_var` vectors are
**checkpoint state, not config**, so they have to be written into `metadata.json` at build
time or baked into the exported VAE graph - serving cannot recover them from a config file
the way it recovers FLUX.1's two scalars. And `_unpatchify_latents` runs *before*
`vae.decode`, so it belongs inside the exported decoder wrapper rather than in the
serving loop.

## Timestep shift: a different formula, and it depends on step count

FLUX.1 uses `calculate_shift`, a linear interpolation in sequence length
(`inference/flux_runtime.py:49-58`). **That function does not exist in the FLUX.2 module.**
FLUX.2 uses `compute_empirical_mu(image_seq_len, num_steps)`, a piecewise fit that
interpolates between a 10-step and a 200-step line and takes a different branch above 4300
tokens:

    a1, b1 = 8.73809524e-05, 1.89833333        # the 10-step line
    a2, b2 = 0.00016927,     0.45666666        # the 200-step line
    if image_seq_len > 4300: mu = a2*seq + b2
    m_200, m_10 = a2*seq + b2, a1*seq + b1
    a = (m_200 - m_10) / 190.0
    mu = a*num_steps + (m_200 - 200.0*a)

Note `mu` depends on the **step count**, which FLUX.1's never did. Reusing
`calculate_shift` would shift the entire sigma schedule and change every image, with
nothing in the logs.

## Position ids: rank 3, four columns, and text differs from image

    _prepare_latent_ids:  cartesian_prod([0], arange(H), arange(W), [0]) -> (B, H*W, 4)
    _prepare_text_ids:    cartesian_prod([0], [0], [0], arange(L))       -> (B, L, 4)

Image tokens vary along axes 1 and 2 (H, W); text tokens vary along axis 3 (L); axis 0 (T)
is reserved for time and is zero for text-to-image. FLUX.1's all-zero rank-2 `[L, 3]`
text ids have no FLUX.2 equivalent.

## Text conditioning: three hidden layers, interleaved per token

    hidden_states_layers = (10, 20, 30)                  # of 40
    out = torch.stack([output.hidden_states[k] for k in layers], dim=1)   # [B,3,S,5120]
    out.permute(0, 2, 1, 3).reshape(B, S, 3 * 5120)                       # [B,S,15360]

The stack-permute-reshape is equivalent to `torch.cat([h10, h20, h30], dim=-1)` -- checked,
not assumed (`pipelines/tests/test_flux2_logic.py`). An earlier version of this note claimed
a plain `cat` would be wrong; it is not, because permuting `[B,3,S,D]` to `[B,S,3,D]` and
flattening the last two axes lays each token's three layers out in exactly the order `cat`
produces. The reference's form is kept anyway, since matching it costs nothing and removes
the question.

Prompts go through `tokenizer.apply_chat_template` with a `SYSTEM_MESSAGE` and
`padding="max_length", max_length=512` - not a plain tokenizer call, so the staged encoder
must carry the processor and that system message.

**Layers 31-40 and the LM head are never read**, and neither is the Pixtral vision tower
for text-to-image. Truncating the encoder to 31 layers is lossless and saves roughly 13 GB.

## Module names - and why the FP8 keep-list cannot be reused

The FLUX.1 keep-list (`pipelines/flux_engines.py:214-224`) is `x_embedder`,
`context_embedder`, `proj_out` exact, plus `time_text_embed`, `norm_out.linear`,
`norm1.linear`, `norm1_context.linear` by substring. Against FLUX.2's real
`named_modules()`, **three of those seven match nothing**:

| FLUX.1 pattern | FLUX.2-dev |
|---|---|
| `x_embedder`, `context_embedder`, `proj_out`, `norm_out.linear` | present |
| `time_text_embed` | **renamed `time_guidance_embed`** |
| `norm1.linear`, `norm1_context.linear` | **gone** - `transformer_blocks.N.norm1` has no `.linear` child |

FLUX.2 hoists modulation to the top level and *shares it across blocks*:
`double_stream_modulation_img.linear`, `double_stream_modulation_txt.linear`,
`single_stream_modulation.linear`. So the FLUX.2 keep-list is

* exact: `x_embedder`, `context_embedder`, `proj_out`, `pos_embed`
* contains: `time_guidance_embed`, `norm_out.linear`,
  `double_stream_modulation_img.linear`, `double_stream_modulation_txt.linear`,
  `single_stream_modulation.linear`

`disable_fp8_on_fragile_layers` only raises when **zero** layers match
(`pipelines/flux_engines.py:245-250`), so four-of-seven looks like success and ships as
quality loss. The FLUX.2 filter must assert a plausible count, not a non-zero one.

**The keep-list count does not scale with depth.** Because modulation is shared rather
than per-block, the list matches the same ~11 modules on a 6-block toy and on the real
56-block model - measured on both. FLUX.1's list, whose `norm1.linear` is per block, grows
with depth. So a `min_expected` for FLUX.2 must be a fixed number (10), not one scaled from
a small model; guessing 20 by extrapolation failed on the real checkpoint.

Because the modulation is shared rather than per-block, keeping it out of FP8 costs almost
nothing here - unlike FLUX.1, where `norm1.linear` is `d -> 6d` in every block and the
keep-list is a large part of why FP8 only shrank the plan by 18%.

Attention is also restructured: single blocks fuse q/k/v and the MLP into
`attn.to_qkv_mlp_proj`. Any layer-name logic needs rechecking, not porting.

## Transformer inputs

FLUX.1's six were `hidden_states, timestep, encoder_hidden_states, pooled_projections,
img_ids, txt_ids`. FLUX.2's forward drops `pooled_projections` and adds `guidance`, which
the pipeline always passes (`torch.full([1], guidance_scale)`, expanded to batch):

    hidden_states, encoder_hidden_states, timestep, img_ids, txt_ids, guidance

`_add_explicit_profile` (`pipelines/build_engines.py:622-641`) raises `KeyError` on any
network input missing from the profile table, so a forgotten `guidance` fails at build
time rather than silently. That tripwire is worth keeping.

The forward also takes `kv_cache`, `kv_cache_mode`, `num_ref_tokens` and
`ref_fixed_timestep` for image-reference editing; none is needed for text-to-image.

## Toolchain

Verified importable together by `check_deps`:

    torch 2.9.1+cu128   diffusers 0.40.0   transformers 5.14.1
    nvidia-modelopt 0.46.0   tensorrt 10.7.0 (FP8 DataType present)

The FLUX.1 build image caps `transformers<4.52` because ModelOpt 0.23-0.30 imports
`transformers.modeling_utils.Conv1D`. ModelOpt 0.46 *requires* `transformers>=4.57` and
`torch>=2.8`, so moving the whole stack forward resolves the conflict instead of fighting
it - which is why FLUX.2 gets its own image rather than an edit to FLUX.1's.

## Measured: the export is weights-dominated, not token-dominated

bf16 export of the 32B transformer at 512x512, on an H200:

    transformer loaded:  65.3 GB of 150.1 GB
    after export:        65.3 GB of 150.1 GB
    transformer.onnx:    64.5 GB

Peak VRAM never rose above the weights. That is a **qualitative** change from
FLUX.1, where FP8 export at 4352 tokens needed ~64 GB of retained intermediates on
top of 24 GB of weights and OOMed an 80 GB H100. The cause is torch 2.9, which
makes the dynamo exporter the default: `torch.export` traces symbolically over
FakeTensors instead of running a real forward and holding every activation, so
export cost collapses to roughly weights plus graph.

Consequences worth planning around rather than re-deriving:

* Export memory barely scales with sequence length, so **1024x1024 should export as
  easily as 512x512** - the opposite of the FLUX.1 experience, where resolution was
  the binding constraint.
* The H200 was chosen for export headroom that turned out not to be needed. An
  80 GB H100 would likely have exported this too.
* FP8's fake-quant trace was the other half of FLUX.1's export cost. Symbolic
  tracing should remove most of that as well, but ModelOpt's quantizers have to
  survive `torch.export` for it to matter - and the FLUX.1-era note in
  `flux_engines.py` says dynamo mangled ModelOpt Q/DQ back on torch 2.4. That is
  now the open question for FP8, and it is one `smoke_flux2` can answer cheaply.

## Sizing, and why H100 does not fit

Transformer 32.2B = **64.4 GB** bf16, read from dev's own config. Mistral3 measures **24.0B = 48.0 GB** bf16 (counted at staging, not estimated) (~35 GB
truncated to the 31 layers actually read). Serving totals at 1024x1024:

| config | plan | encoder | other | total | H100 80 GB | H200 141 GB |
|---|---|---|---|---|---|---|
| bf16, encoder resident | 64.4 | 48 | ~4 | **116** | no | yes |
| bf16, encoder truncated | 64.4 | 35 | ~4 | **103** | no | yes |
| fp8 (x0.82 measured), truncated | 52.8 | 35 | ~4 | **92** | no | yes |
| bf16, encoder in its own container | 64.4 | 0 | ~4 | **68** | **yes** | yes |

**No configuration with a resident text encoder fits an 80 GB H100 - not even FP8.** Either
serve on H200, or move the encoder into its own container, which is cheap in bandwidth: the
conditioning tensor is `[1, 512, 15360]` bf16 = **15.7 MB**.

Note the FP8 ratio: FLUX.1 measured 19.5/23.8 = **0.82**, not the 0.5 a naive
"FP8 is half of bf16" would suggest, because a Q/DQ graph carries full-precision weights and
only 11.7% of tensors ended up FP8. FLUX.2 should do better - its keep-list is cheap
because modulation is shared - but 0.82 is the only ratio this toolchain has produced, so
it is what the table budgets.


## Measured: FP8 wins on Hopper, where it lost on Ada

512x512, 28 steps, guidance 4.0, H200, warm, 6 prompts, through the real serving
backend:

| variant | CLIP | pixel delta | denoise | steps/s | peak VRAM | plan |
|---|---|---|---|---|---|---|
| bf16 | 33.74 | 0.00 | 4313 ms | 6.49 | 107.6 GB | 64.5 GB |
| fp8 | 33.80 | 6.87 | **3185 ms** | **8.79** | **79.1 GB** | **33.0 GB** |

**This is the opposite of the FLUX.1 result**, where FP8 on an L40S was 1.4x slower at
512x512 and 1.93x slower at 1024x1024, for 4% less VRAM. Here it is 1.35x faster for 26%
less VRAM at the same CLIP score.

Two things changed at once - card and architecture - and that confound has since been
resolved by rebuilding schnell's FP8 engine on this same H200: it is **still 1.53x
slower** there. Hopper narrows the penalty and does not flip it, so the cause is the
keep-list, not the hardware. Full write-up in **docs/fp8-when-it-pays.md**. The two
candidates, with the verdict:

* **Hopper vs Ada.** H200 has real FP8 tensor-core kernels; Ada's FP8 support is weak for
  these shapes, which is what the FLUX.1 investigation ruled the other explanations out to
  arrive at.
* **A cheaper keep-list.** FLUX.2 shares modulation across blocks, so holding it in high
  precision costs almost nothing. The plan shrinks to **0.51** of bf16, where FLUX.1's only
  reached 0.82 because its per-block `norm1.linear` is `d -> 6d` in every one of 57 blocks.

Genuinely FP8, checked rather than labelled: 480 FP8 tensors of 4506 descriptors (10.7%)
via the TensorRT inspector.

Two honest caveats. Both variants score `quality: 100` because CLIP cannot separate them,
and the scoring prompts are the ones FP8 calibrated on, which flatters it - the 6.87 mean
pixel delta is the real measure of what moved. And FP8's 79.1 GB peak is within a gigabyte
of an 80 GB H100, which makes H100 plausible but is far too close to claim without
measuring it there.

## A build-order hazard worth knowing

The first FP8 build failed with `INT8 mode and FP8 mode aren't allowed to be enabled
together` - an error that names no layer, on a network the parser reports as 465 FP8
tensors and **zero** INT8 ones, from an ONNX with FLOAT scales and E4M3 zero-points
throughout and no INT8 cast or initializer anywhere.

The cause was the neighbouring build. `build_flux2_engine` built the weakly-typed bf16 VAE
first, in the same process, and that leaves state which breaks the strongly-typed FP8 build
after it. The identical network built cleanly on its own in `diag_flux2_parse`.

Strongly-typed plans are therefore built first, and `build_flux2_engine --only <plan>`
builds them one at a time when that is not enough. Finding it took asking the *parser* what
it saw rather than re-reading the graph - the same move that separated "the plan is bad"
from "something is feeding it badly" when serving faulted.
