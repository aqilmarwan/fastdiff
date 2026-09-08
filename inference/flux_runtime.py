"""FLUX serving primitives: the flow-matching scheduler and latent packing.

The SDXL sibling of this module is trt_runtime.py, and this file deliberately
mirrors its shape: same four-member scheduler surface, same "pure torch, no
engines" rule, so both are unit-testable on CPU with no GPU and no TRT. The
engine wrapper itself (`TRTEngine`) is architecture-agnostic and is imported
from trt_runtime rather than duplicated.

What differs from SDXL, and why each one is load-bearing:

* **Flow matching, not epsilon.** Sigmas run linearly 1 -> 0, `init_noise_sigma`
  is 1.0, `scale_model_input` is the identity, and the update is a velocity step
  `x + (sigma_next - sigma) * v`. Feeding SDXL's variance-preserving scheduler a
  FLUX transformer produces a plausible-looking but wrong image with no error
  anywhere, which is the expensive kind of bug.
* **Packed latents.** FLUX's transformer is a DiT over a *sequence*, so the
  16-channel latent is 2x2 patchified to `[B, (H/2)*(W/2), 64]` before the
  denoise loop and unpacked before the VAE. A packing bug scrambles the image
  while keeping it finite, so `pack`/`unpack` are round-trip tested.
* **RoPE position ids.** `img_ids` / `txt_ids` replace SDXL's `time_ids`.
  `prepare_latent_image_ids` returns rank 2 `[S, 3]`, matching diffusers 0.31;
  it moved from `[B, S, 3]` around 0.31/0.32, so the export wrapper asserts the
  rank rather than trusting it.

Scheduler constants are passed in rather than hardcoded: they belong to the
checkpoint, are recorded in the bundle's metadata.json at build time, and a wrong
`shift` is a silent quality regression rather than a crash. The defaults here are
FLUX.1-schnell's published values and MUST be confirmed against the checkpoint's
own scheduler/scheduler_config.json when the bundle is built.
"""

from __future__ import annotations

import math

# T5 and CLIP run in torch for now (see the FLUX backend), so a bundle carries
# only these two engines. Prefer metadata.json["engines"] where it is present.
FLUX_ENGINE_FILES = ("transformer", "vae_decoder")

# FLUX VAE, from the checkpoint's vae/config.json. Unlike SDXL there is a shift
# term as well as a scale, and dropping it is a washed-out image, not a crash.
FLUX_VAE_SCALE = 0.3611
FLUX_VAE_SHIFT = 0.1159
FLUX_LATENT_CHANNELS = 16
FLUX_VAE_DOWNSAMPLE = 8
FLUX_PATCH = 2  # 2x2 patchify on top of the VAE's 8x, so 16 px per token


def calculate_shift(image_seq_len: int, base_seq_len: int = 256, max_seq_len: int = 4096,
                    base_shift: float = 0.5, max_shift: float = 1.15) -> float:
    """Resolution-dependent timestep shift `mu` (diffusers' calculate_shift).

    Only used when the checkpoint sets `use_dynamic_shifting`. Larger images get a
    larger shift, which spends more of the schedule at high noise.
    """
    m = (max_shift - base_shift) / (max_seq_len - base_seq_len)
    b = base_shift - m * base_seq_len
    return image_seq_len * m + b


class FlowMatchEulerScheduler:
    """Flow-matching Euler, matching diffusers' FlowMatchEulerDiscreteScheduler.

    Same member surface as trt_runtime.EulerScheduler (`set_timesteps`,
    `init_noise_sigma`, `scale_model_input`, `step`) and the same `step_index`
    convention, so a denoise loop can hold either without knowing which.

    `shift` and `use_dynamic_shifting` come from the checkpoint. FLUX.1-schnell
    ships shift=1.0 with dynamic shifting off; FLUX.1-dev turns it on.
    """

    def __init__(self, num_train_timesteps: int = 1000, shift: float = 1.0,
                 use_dynamic_shifting: bool = False, base_shift: float = 0.5,
                 max_shift: float = 1.15, base_image_seq_len: int = 256,
                 max_image_seq_len: int = 4096) -> None:
        self.num_train_timesteps = num_train_timesteps
        self.shift = shift
        self.use_dynamic_shifting = use_dynamic_shifting
        self.base_shift = base_shift
        self.max_shift = max_shift
        self.base_image_seq_len = base_image_seq_len
        self.max_image_seq_len = max_image_seq_len
        self.sigmas = None
        self.timesteps = None

    def set_timesteps(self, steps: int, device: str = "cuda",
                      image_seq_len: int | None = None):
        """Build the sigma/timestep tables. Returns the timesteps fed to the model.

        `image_seq_len` (the packed latent's sequence length) is required when the
        checkpoint uses dynamic shifting, because the shift depends on resolution.
        """
        import torch

        # The ramp runs between the schedule's own sigma_max and sigma_min, and for a
        # static shift those extremes are themselves already shifted: diffusers applies
        # the shift once in __init__ (deriving sigma_min/sigma_max from the training
        # table) and then again in set_timesteps. Reproduce both passes or the tail of
        # the schedule drifts -- at shift=3 the final sigma is 0.0089, not 0.0030.
        # shift=1.0 is the identity, so FLUX.1-schnell hides this; FLUX.1-dev would not.
        sigma_min = 1.0 / self.num_train_timesteps
        if not self.use_dynamic_shifting:
            sigma_min = self.shift * sigma_min / (1.0 + (self.shift - 1.0) * sigma_min)
        # the shift maps 1.0 to 1.0, so sigma_max is 1.0 either way
        sigmas = torch.linspace(1.0, sigma_min, steps, dtype=torch.float32)

        if self.use_dynamic_shifting:
            if image_seq_len is None:
                raise ValueError(
                    "image_seq_len is required when the checkpoint sets "
                    "use_dynamic_shifting; it is the packed latent sequence length."
                )
            mu = calculate_shift(image_seq_len, self.base_image_seq_len,
                                 self.max_image_seq_len, self.base_shift, self.max_shift)
            sigmas = math.exp(mu) / (math.exp(mu) + (1.0 / sigmas - 1.0))
        else:
            sigmas = self.shift * sigmas / (1.0 + (self.shift - 1.0) * sigmas)

        self.timesteps = (sigmas * self.num_train_timesteps).to(device)
        # Trailing zero so the final step lands exactly on a clean sample.
        self.sigmas = torch.cat([sigmas, torch.zeros(1)]).to(device)
        return self.timesteps

    @property
    def init_noise_sigma(self) -> float:
        """1.0: flow matching starts from unit-variance noise, unscaled."""
        return 1.0

    def scale_model_input(self, sample, step_index: int):
        """Identity. Kept so the loop is shaped like the SDXL one.

        SDXL divides by sqrt(sigma^2+1) here; doing that to a FLUX latent silently
        shrinks it and degrades the image.
        """
        return sample

    def step(self, model_output, step_index: int, sample):
        """One Euler step on a velocity prediction."""
        sigma = self.sigmas[step_index]
        sigma_next = self.sigmas[step_index + 1]
        return sample + (sigma_next - sigma) * model_output


def pack_latents(latents):
    """`[B, C, H, W]` -> `[B, (H/2)*(W/2), C*4]`, the DiT's token sequence."""
    b, c, h, w = latents.shape
    if h % FLUX_PATCH or w % FLUX_PATCH:
        raise ValueError(f"latent {h}x{w} is not divisible by the {FLUX_PATCH}x{FLUX_PATCH} patch")
    x = latents.view(b, c, h // 2, 2, w // 2, 2)
    x = x.permute(0, 2, 4, 1, 3, 5)
    return x.reshape(b, (h // 2) * (w // 2), c * 4)


def unpack_latents(latents, height: int, width: int,
                   vae_downsample: int = FLUX_VAE_DOWNSAMPLE):
    """Inverse of `pack_latents`. `height`/`width` are in PIXELS, as in diffusers.

    The token grid is pixels / (vae_downsample * patch), so the caller passes the
    image size and the VAE's downsample factor rather than the latent size.
    """
    b, _, c = latents.shape
    h = height // (vae_downsample * FLUX_PATCH)
    w = width // (vae_downsample * FLUX_PATCH)
    x = latents.view(b, h, w, c // 4, 2, 2)
    x = x.permute(0, 3, 1, 4, 2, 5)
    return x.reshape(b, c // 4, h * 2, w * 2)


def prepare_latent_image_ids(height: int, width: int, device="cuda", dtype=None):
    """RoPE position ids for the image tokens: `[S, 3]`, S = (H/2)*(W/2).

    `height`/`width` are LATENT dims. Rank 2, matching diffusers 0.31 -- it was
    `[B, S, 3]` in some versions, and feeding the wrong rank to the engine is a
    scrambled image rather than an error, so callers should assert the rank.
    """
    import torch

    ids = torch.zeros(height // 2, width // 2, 3)
    ids[..., 1] = ids[..., 1] + torch.arange(height // 2)[:, None]
    ids[..., 2] = ids[..., 2] + torch.arange(width // 2)[None, :]
    ids = ids.reshape((height // 2) * (width // 2), 3)
    return ids.to(device=device, dtype=dtype) if dtype else ids.to(device=device)


def prepare_text_ids(seq_len: int, device="cuda", dtype=None):
    """RoPE position ids for the text tokens: all zeros, `[seq_len, 3]`."""
    import torch

    ids = torch.zeros(seq_len, 3)
    return ids.to(device=device, dtype=dtype) if dtype else ids.to(device=device)
