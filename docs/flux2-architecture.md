# FLUX.2 vs FLUX.1: what actually differs

Read off the real checkpoints with
`modal run serverless/modal_flux2_build.py::flux2_config`, not from documentation.
Numbers below are from `black-forest-labs/FLUX.2-klein-4B` (ungated, Apache-2.0), which
shares the FLUX.2 architecture with `FLUX.2-dev`. **Dev's own configs are still unread -
its repo is gated and the account is not yet on the authorized list**, so anything marked
*(dev TBD)* must be re-read before it is relied on.

## The shape

| | FLUX.1-schnell | FLUX.2 (klein-4B, measured) |
|---|---|---|
| text encoder | T5-XXL 4.7B + CLIP | `Qwen3ForCausalLM`, hidden 2560 x 36 layers |
| `joint_attention_dim` | 4096 | **7680 = 2560 x 3** - three hidden layers concatenated |
| pooled projection | 768 (CLIP) | **absent** - no `pooled_projection_dim` key at all |
| `axes_dims_rope` | 3 axes | **4 axes** `[32,32,32,32]` |
| transformer `patch_size` | 2 | **1** |
| transformer `in_channels` | 64 | **128** |
| VAE | `AutoencoderKL`, 16 ch | `AutoencoderKLFlux2`, **32 ch**, own `patch_size: [2,2]` |
| VAE spatial downsample | 8x | 8x, then its own 2x2 patchify |
| pixels per token | 16 (8 x 2 in the loop) | **16 (8 x 2 in the VAE)** - same number, different place |
| `vae_scaling_factor` | 0.3611 | **null** |
| `vae_shift_factor` | 0.1159 | **null** |
| blocks (dual + single) | 19 + 38 | 5 + 20 (klein-4B) |
| `guidance_embeds` | false | false (klein-4B); *(dev TBD)* |

Sequence length works out the same - 1024 tokens at 512x512, 4096 at 1024x1024 - but by a
different route. FLUX.1 packs 2x2 in the denoise loop; FLUX.2's VAE emits the packed
layout directly and the transformer patch is 1. **`pack_latents`/`unpack_latents`
(`inference/flux_runtime.py:149-166`) therefore do not apply to FLUX.2** and using them
would silently transpose the image.

**The VAE has no scaling or shift factor.** FLUX.1 serving does
`(latents / 0.3611) + 0.1159` before decode (`inference/flux_pipelines.py:259`). FLUX.2
has neither constant in its config, so how `Flux2Pipeline` normalises latents must be read
out of the reference pipeline before the VAE is wired up. Getting this wrong renders a
plausible, wrongly-exposed image with nothing in the logs.

## Module names - and why the FP8 keep-list cannot be reused

The FLUX.1 keep-list (`pipelines/flux_engines.py:214-224`) is
`x_embedder`, `context_embedder`, `proj_out` exact, plus `time_text_embed`,
`norm_out.linear`, `norm1.linear`, `norm1_context.linear` by substring. Against FLUX.2's
real `named_modules()`, **three of those seven patterns match nothing**:

| FLUX.1 pattern | FLUX.2 |
|---|---|
| `x_embedder`, `context_embedder`, `proj_out`, `norm_out.linear` | present |
| `time_text_embed` | **renamed `time_guidance_embed`** |
| `norm1.linear`, `norm1_context.linear` | **gone** - `transformer_blocks.N.norm1` has no `.linear` child |

FLUX.2 hoists modulation out of the blocks to the top level:
`double_stream_modulation_img.linear`, `double_stream_modulation_txt.linear`,
`single_stream_modulation.linear`. So the FLUX.2 keep-list is

* exact: `x_embedder`, `context_embedder`, `proj_out`, `pos_embed`
* contains: `time_guidance_embed`, `norm_out.linear`,
  `double_stream_modulation_img.linear`, `double_stream_modulation_txt.linear`,
  `single_stream_modulation.linear`

This is the failure mode `disable_fp8_on_fragile_layers` cannot catch: its guard
(`pipelines/flux_engines.py:245-250`) only raises when **zero** layers match. Four of
seven matching looks like success and renders as quality loss. The FLUX.2 filter must
assert a plausible count, not a non-zero one.

Attention is also restructured - single blocks fuse to `attn.to_qkv_mlp_proj` rather than
separate q/k/v - so any layer-name-based logic needs rechecking, not porting.

## Toolchain

Verified importable together by
`modal run serverless/modal_flux2_build.py::check_deps`:

    torch 2.9.1+cu128   diffusers 0.40.0   transformers 5.14.1
    nvidia-modelopt 0.46.0   tensorrt 10.7.0 (FP8 DataType present)

The FLUX.1 build image caps `transformers<4.52` because ModelOpt 0.23-0.30 imports
`transformers.modeling_utils.Conv1D`. That cap is far too old for Qwen3. ModelOpt 0.46
*requires* `transformers>=4.57` and `torch>=2.8`, so moving the whole stack forward
resolves the conflict instead of fighting it - which is why FLUX.2 gets its own image
rather than an edit to FLUX.1's.

## Unresolved for dev, and it is a 40 GB question

klein-4B's `model_index.json` names `Qwen3ForCausalLM` as the text encoder, with
`joint_attention_dim 7680 = 2560 x 3`. **That is klein's `Flux2KleinPipeline`, and dev
uses `Flux2Pipeline`, which may not be the same encoder.** Secondary sources describe
dev's encoder as Mistral Small 3.1 24B with `joint_attention_dim 15360 = 5120 x 3`, which
would be 48 GB resident in bf16 rather than a 4B Qwen3's 8 GB.

That difference decides whether dev can be served on an 80 GB H100 at all, so it is not
something to design around either way until the gate opens and `flux2_config` reads dev's
own `model_index.json` and `text_encoder/config.json`.

Note klein-4B's `vae/config.json` carries `_name_or_path: black-forest-labs/FLUX.2-dev`,
so the VAE at least is shared and the 16-pixels-per-token figure should hold for dev.

## Sizing

`Flux2Transformer2DModel` on the meta device from diffusers' **default** config is
32.2B parameters, 64.4 GB in bf16 - consistent with FLUX.2-dev's announced 32B, though it
is diffusers' default rather than dev's own config and is *(dev TBD)* until the gate opens.
klein-4B's transformer is 3.9B / 7.8 GB.

At 64.4 GB of bf16 weights plus a resident Qwen3 encoder, **dev does not fit an 80 GB
H100 in bf16**; FP8 at ~32 GB does. See the plan's Phase 4.
