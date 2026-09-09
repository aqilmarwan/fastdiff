"""FLUX.2 scheduling, packing and position ids.

A sibling of flux_runtime.py rather than an extension of it. FLUX.2 shares the
word "flow matching" with FLUX.1 and almost nothing else: a different shift
formula that also depends on step count, a pack that is a transpose rather than a
2x2 shuffle, rank-3 position ids with four columns, and no VAE scale or shift at
all. Branching one module on a flag would put both models one wrong branch away
from a plausible, subtly wrong image.

Every constant and formula here was read from the reference implementation, not
inferred. See docs/flux2-architecture.md for where each one came from.
"""

from __future__ import annotations

import math

# transformer.plan takes the packed latent straight from the denoise loop;
# vae_decoder.plan does BatchNorm denormalisation, unpatchify and decode itself.
FLUX2_ENGINE_FILES = ("transformer", "vae_decoder")

# Read off FLUX.2-dev's own config rather than assumed.
FLUX2_LATENT_CHANNELS = 32
FLUX2_PACKED_FEATURES = 128        # 32 channels x the VAE's own 2x2 patchify
FLUX2_PIXELS_PER_TOKEN = 16        # 8x VAE compression, then that 2x2
FLUX2_ID_COLUMNS = 4               # axes_dims_rope has four entries
FLUX2_MAX_SEQUENCE_LENGTH = 512
FLUX2_HIDDEN_LAYERS = (10, 20, 30)  # which Mistral3 layers are read


def compute_empirical_mu(image_seq_len: int, num_steps: int) -> float:
    """The sigma shift, copied verbatim from Flux2Pipeline.

    FLUX.1's `calculate_shift` is a linear interpolation in sequence length and
    does not exist in the FLUX.2 module at all. This is a piecewise fit between a
    10-step and a 200-step line, and unlike FLUX.1's it depends on the **step
    count** as well as the resolution. Using the wrong one shifts the entire noise
    schedule and changes every image, with nothing in the logs to say so.
    """
    a1, b1 = 8.73809524e-05, 1.89833333        # the 10-step line
    a2, b2 = 0.00016927, 0.45666666            # the 200-step line

    if image_seq_len > 4300:
        return float(a2 * image_seq_len + b2)

    m_200 = a2 * image_seq_len + b2
    m_10 = a1 * image_seq_len + b1

    a = (m_200 - m_10) / 190.0
    b = m_200 - 200.0 * a
    return float(a * num_steps + b)


class Flux2FlowMatchScheduler:
    """FlowMatchEulerDiscreteScheduler with dynamic shifting, for one resolution.

    FLUX.2-dev ships `use_dynamic_shifting: true`, so the sigma schedule is warped
    by `mu` -- which is why this cannot reuse FLUX.1's scheduler, where schnell has
    dynamic shifting off and a static shift of 1.0.

    The velocity step itself is the same as FLUX.1's and is the easy part:
    `x + (sigma_next - sigma) * v`.
    """

    # Flow matching starts from unscaled noise.
    init_noise_sigma = 1.0

    def __init__(self, num_train_timesteps: int = 1000, time_shift_type: str = "exponential",
                 **_ignored):
        self.num_train_timesteps = num_train_timesteps
        self.time_shift_type = time_shift_type
        self.sigmas: list[float] = []

    @staticmethod
    def scale_model_input(sample, *_):
        """Identity. Present so the denoise loop reads like the FLUX.1 one."""
        return sample

    def set_timesteps(self, num_steps: int, image_seq_len: int) -> list[float]:
        """Return timesteps in 0..1000, and store the sigmas alongside them.

        The base sigmas come from the pipeline, not the scheduler's own default:
        `np.linspace(1.0, 1/num_steps, num_steps)`. They are then warped by mu.
        """
        mu = compute_empirical_mu(image_seq_len, num_steps)
        base = [1.0 - i * (1.0 - 1.0 / num_steps) / (num_steps - 1) if num_steps > 1
                else 1.0 for i in range(num_steps)]

        if self.time_shift_type == "exponential":
            # diffusers' time_shift_exponential with sigma=1.0:
            #     exp(mu) / (exp(mu) + (1/t - 1) ** 1.0)
            e = math.exp(mu)
            shifted = [e / (e + (1.0 / t - 1.0)) if t < 1.0 else 1.0 for t in base]
        else:
            shifted = [mu * t / (1.0 + (mu - 1.0) * t) for t in base]

        self.sigmas = [*shifted, 0.0]
        self.mu = mu
        return [s * self.num_train_timesteps for s in shifted]

    def step(self, velocity, step_index: int, sample):
        """One Euler step along the flow. Returns the new latents."""
        sigma = self.sigmas[step_index]
        sigma_next = self.sigmas[step_index + 1]
        return sample + (sigma_next - sigma) * velocity.to(sample.dtype)


def pack_latents(latents):
    """`[B, C, H, W] -> [B, H*W, C]`. A transpose, not FLUX.1's 2x2 shuffle.

    FLUX.2's VAE has already patchified, so the transformer's patch size is 1 and
    there is nothing left to fold into the channel axis. Reusing FLUX.1's
    `pack_latents` here produces the right shape and a scrambled image.
    """
    b, c, h, w = latents.shape
    return latents.reshape(b, c, h * w).permute(0, 2, 1)


def unpack_latents(packed, height: int, width: int):
    """`[B, H*W, C] -> [B, C, H, W]`, the exact inverse of pack_latents.

    The result feeds vae_decoder.plan directly: denormalisation and unpatchify are
    baked into that graph, so nothing is rescaled here.
    """
    b, _, c = packed.shape
    h = height // FLUX2_PIXELS_PER_TOKEN
    w = width // FLUX2_PIXELS_PER_TOKEN
    return packed.permute(0, 2, 1).reshape(b, c, h, w)


def prepare_latent_ids(height: int, width: int, device="cuda", dtype=None):
    """Image position ids, `[1, H*W, 4]` -- `cartesian_prod(T=[0], H, W, L=[0])`.

    Four columns because `axes_dims_rope` has four entries, and rank 3 because
    that is what the reference builds. FLUX.1's rank-2 three-column ids would be
    rejected by the engine, which is the one good outcome in this family of bugs.
    """
    import torch

    h = height // FLUX2_PIXELS_PER_TOKEN
    w = width // FLUX2_PIXELS_PER_TOKEN
    ids = torch.cartesian_prod(torch.arange(1), torch.arange(h),
                               torch.arange(w), torch.arange(1))
    return ids.unsqueeze(0).to(device=device, dtype=dtype)


def prepare_text_ids(seq_len: int, device="cuda", dtype=None):
    """Text position ids, `[1, L, 4]` -- `cartesian_prod([0], [0], [0], arange(L))`.

    Text varies along the *fourth* axis where image tokens vary along the second
    and third. FLUX.1's all-zero text ids have no equivalent here.
    """
    import torch

    ids = torch.cartesian_prod(torch.arange(1), torch.arange(1),
                               torch.arange(1), torch.arange(seq_len))
    return ids.unsqueeze(0).to(device=device, dtype=dtype)


def stack_hidden_states(hidden_states, layers=FLUX2_HIDDEN_LAYERS):
    """Three Mistral3 layers -> `[B, S, 3 * 5120]`, laid out as the reference does.

    This is stack-on-a-new-axis, permute, flatten -- which works out identical to
    `torch.cat([h10, h20, h30], dim=-1)`, verified in
    pipelines/tests/test_flux2_logic.py rather than assumed either way. The
    reference's form is kept because matching it costs nothing, and because the
    equivalence is a property of this particular layout rather than something to
    rely on if the layer count or the axis order ever changes.
    """
    import torch

    out = torch.stack([hidden_states[k] for k in layers], dim=1)   # [B, 3, S, D]
    b, n, s, d = out.shape
    return out.permute(0, 2, 1, 3).reshape(b, s, n * d)
