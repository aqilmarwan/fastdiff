# Qwen-Image: what differs from the three architectures already here

Read off `Qwen/Qwen-Image` and the reference `QwenImagePipeline`, not from documentation:

    modal run serverless/modal_qwen_build.py::qwen_config
    modal run serverless/modal_qwen_build.py::inspect_qwen_pipeline

Apache-2.0 on the 1.0 checkpoint. **Qwen-Image-2.1 dropped that for a research licence
barring commercial use**, so the version is not interchangeable.

## Why this model

Two properties the existing three planes do not have.

**True classifier-free guidance.** SDXL runs CFG as a batch of 2; FLUX.1 is
guidance-distilled and FLUX.2 guidance-embedded, both batch 1. Qwen-Image runs a real
conditional and unconditional pass and combines them:

    comb_pred = neg_noise_pred + true_cfg_scale * (noise_pred - neg_noise_pred)

Two *separate* forwards, not a batched pair - so the engine stays batch 1 and is called
twice per step. That also poses a quantisation question none of the others do: the
unconditional pass sees conditioning the calibration set will not contain unless it is
put there deliberately.

**Text that can be read.** The benchmark's quality metric has saturated - bf16 and FP8
FLUX.2 both score 100 because CLIP cannot separate them, leaving mean pixel delta as the
only evidence anything changed. Qwen-Image renders legible text, so quantisation damage
can be OCR'd and counted in characters. It is the first quality measure here capable of
failing.

## The shape

| | FLUX.2-dev | Qwen-Image |
|---|---|---|
| params | 32.2B / 64.4 GB | **20.4B / 40.9 GB** |
| blocks | 8 dual + 48 single | **60** |
| hidden / heads | 6144 / 48 | **3072 / 24** (head dim 128) |
| text encoder | Mistral3 24B VLM | **Qwen2.5-VL-7B**, hidden 3584 x 28 layers |
| `joint_attention_dim` | 15360 (= 5120 x 3) | **3584** - one layer, not concatenated |
| which encoder layer | 10, 20, 30 | **the last one** |
| pooled projection | absent | **present** |
| guidance | embedded input | **true CFG, two forwards** |
| text attention mask | none | **`encoder_hidden_states_mask`, a real input** |
| position ids | `img_ids`/`txt_ids` tensors | **none - RoPE built inside from `img_shapes`** |
| `axes_dims_rope` | 4 axes | **3** |
| patch / in_channels | 1 / 128 | **2 / 64** (like FLUX.1) |
| VAE | `AutoencoderKLFlux2`, 2D, 32 ch | **`AutoencoderKLQwenImage`, 3D temporal, 16 ch** |
| latent denorm | BatchNorm running buffers | **per-channel `latents_mean`/`latents_std` config lists** |
| pixels per token | 16 | **16** (8x VAE, then patch 2) |

## Three things that will bite

**`img_shapes` is not a tensor.** The forward takes
`img_shapes = [[(1, H // 8 // 2, W // 8 // 2)]] * batch_size` - a nested list of tuples,
used to build RoPE internally. There are no `img_ids`/`txt_ids` inputs to feed. Since
these engines are built per resolution anyway, it bakes into the export wrapper as a
constant; the engine's tensor inputs are then `hidden_states`, `encoder_hidden_states`,
`encoder_hidden_states_mask` and `timestep`.

**The text mask makes fixed padding safe - and mandatory.** `_get_qwen_prompt_embeds`
formats the prompt into `prompt_template_encode`, takes `hidden_states[-1]`, drops the
first `prompt_template_encode_start_idx` tokens of template prefix, then re-pads to the
longest prompt *in the batch*. That length is data-dependent and a static engine cannot
have it. But unlike FLUX.2, Qwen-Image carries an attention mask into the transformer, so
padding to a fixed length is exactly equivalent provided the mask goes with it. Feeding
the embeddings without the mask would be silently wrong.

**A third latent-normalisation convention.** FLUX.1 used two scalars, FLUX.2 used the
VAE's BatchNorm running buffers, and Qwen-Image uses per-channel lists from the VAE
config, applied to a 5D latent because the VAE is a video VAE decoding one frame:

    latents = self._unpack_latents(latents, height, width, vae_scale_factor)
    latents_mean = torch.tensor(vae.config.latents_mean).view(1, z_dim, 1, 1, 1)
    latents_std  = 1.0 / torch.tensor(vae.config.latents_std).view(1, z_dim, 1, 1, 1)
    latents = latents / latents_std + latents_mean
    image = vae.decode(latents, return_dict=False)[0][:, :, 0]

Note the trailing `[:, :, 0]`: the decoder returns `[B, C, T, H, W]` and a still image is
frame zero. As with FLUX.2, the whole tail - denormalise, unpatchify, decode, take the
frame - belongs inside the exported VAE graph, so serving does no latent arithmetic and
cannot apply the wrong convention.

## Sizing

40.9 GB of transformer plus a ~15 GB Qwen2.5-VL-7B encoder is ~56 GB bf16 - comfortable
on an H200. If FP8 reaches a plan ratio like FLUX.2's 0.51 rather than FLUX.1's 0.82,
the quantised variant lands near 21 GB of plan, which with the encoder would be the first
model in this repo large enough to be interesting that still fits a 48 GB L40S.

## A prediction, made before building it

`docs/fp8-when-it-pays.md` argues that FP8's payoff is decided by how much of the model's
*weight* the keep-list excludes, and that per-block modulation is what sank FLUX.1. The
module names settle which regime Qwen-Image is in, and the answer is FLUX.1's:

    transformer_blocks.N.img_mod        <- per block, x60
    transformer_blocks.N.txt_mod        <- per block, x60
    time_text_embed                     <- FLUX.1's name, not FLUX.2's time_guidance_embed
    img_in, proj_out, pos_embed, norm_out.linear

Modulation is **per block**, as in FLUX.1, not shared as in FLUX.2. So the framework
predicts, in advance:

> Applying the same conservative keep-list rationale to Qwen-Image will hold 120
> per-block modulation matrices out of FP8, land the plan ratio near FLUX.1's 0.82 rather
> than FLUX.2's 0.51, and make FP8 **slower** than bf16 - on Hopper, where FLUX.2's FP8 is
> faster.

That is falsifiable and cheap to check: the plan ratio is known as soon as the engine
builds, before any benchmark runs. If it comes out near 0.5 the framework is wrong and
something other than modulation coverage is doing the work.

If it comes out near 0.8 as predicted, the interesting experiment is the one FLUX.1 never
got: quantise `img_mod`/`txt_mod` anyway and measure whether quality actually suffers.
The keep-list is a *hypothesis* about which layers are fragile - stated as one in
`pipelines/flux_engines.py` and never tested - and on a model with readable text there is
finally a quality metric sharp enough to test it with.
