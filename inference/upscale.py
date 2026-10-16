"""Upscale 2x: SDXL tiled img2img on the serving engines (docs/frontend-rebuild-
prompt.md, decision 23 and 18.4.5).

The image is enlarged with Lanczos, cut into overlapping 1024x1024 tiles, and
each tile is pushed back a little way into the noise (``strength``) and
denoised again with the same prompt -- enough for the model to draw real
detail at the new size, not enough to change what is there. Tiles are blended
with feathered edges so no seam shows. It is a product feature with its own
price: what it costs is what it ran, tiles times steps.

The layout and blending are plain functions, tested on a laptop
(inference/tests/test_upscale.py); `run` needs the engines.
"""

from __future__ import annotations

import math
from typing import Callable

TILE = 1024
OVERLAP = 128


def tile_starts(length: int, tile: int = TILE, overlap: int = OVERLAP) -> list[int]:
    """Start offsets that cover `length` with tiles overlapping by at least `overlap`,
    spread evenly so every seam gets about the same overlap."""
    if length <= tile:
        return [0]
    count = math.ceil((length - overlap) / (tile - overlap))
    step = (length - tile) / (count - 1)
    return [round(i * step) for i in range(count)]


def feather(size: int, start: int, total: int, tile: int = TILE, overlap: int = OVERLAP):
    """1-D blend weights for a tile along one axis: a linear ramp over the overlap
    on each side that has a neighbour, flat 1 elsewhere."""
    import torch

    weights = torch.ones(size)
    ramp = torch.linspace(0, 1, overlap + 2)[1:-1]
    if start > 0:
        weights[:overlap] = ramp
    if start + tile < total:
        weights[-overlap:] = torch.flip(ramp, dims=[0])
    return weights


def layout(width: int, height: int) -> list[tuple[int, int]]:
    """(left, top) of every tile for an image of this size."""
    return [(x, y) for y in tile_starts(height) for x in tile_starts(width)]


def run(bundle, encode: Callable, image, prompt: str, negative: str, seed: int, steps: int,
        strength: float, guidance: float, emit: Callable) -> tuple:
    """Upscale `image` (PIL RGB) 2x. Returns (PIL image, denoise_ms, tiles, unet_calls).

    `encode(bundle, prompt, negative)` is the backend's own text conditioning, so
    the tiles see exactly what a generation would.
    """
    import time

    import torch
    from PIL import Image

    from metrics import cuda_sync
    from pipelines import VAE_SCALE
    from trt_runtime import EulerScheduler

    width, height = image.width * 2, image.height * 2
    big = image.resize((width, height), Image.LANCZOS)
    source = torch.from_numpy(__import__("numpy").asarray(big).copy()).permute(2, 0, 1).float().div(127.5).sub(1)

    prompt_embeds, pooled = encode(bundle, prompt, negative)
    time_ids = torch.tensor([[TILE, TILE, 0, 0, TILE, TILE]] * 2, device="cuda", dtype=torch.float16)
    gen = torch.Generator(device="cuda").manual_seed(int(seed))

    canvas = torch.zeros(3, height, width)
    weight = torch.zeros(1, height, width)
    tiles = layout(width, height)
    start_step = min(steps - 1, int(round(steps * (1 - strength))))
    calls = 0
    cuda_sync()
    began = time.perf_counter()
    for index, (left, top) in enumerate(tiles):
        emit({"type": "progress", "tile": index + 1, "tiles": len(tiles)})
        crop = source[:, top:top + TILE, left:left + TILE].unsqueeze(0).to("cuda", torch.float16)
        latent = bundle.vae_encoder.infer({"image": crop})["latent"].float() * VAE_SCALE

        sched = EulerScheduler()
        timesteps = sched.set_timesteps(steps)
        noise = torch.randn(latent.shape, generator=gen, device="cuda", dtype=torch.float32)
        latents = latent + noise * sched.sigmas[start_step]
        for i in range(start_step, steps):
            model_in = sched.scale_model_input(torch.cat([latents, latents]), i)
            out = bundle.unet.infer({
                "sample": model_in,
                "timestep": timesteps[i].expand(2).to(torch.float16),
                "encoder_hidden_states": prompt_embeds,
                "text_embeds": pooled,
                "time_ids": time_ids,
            })["noise_pred"]
            uncond, cond = out.chunk(2)
            latents = sched.step(uncond + guidance * (cond - uncond), i, latents)
            calls += 1

        decoded = bundle.vae.infer({"latent": latents / VAE_SCALE})["images"][0].float().cpu()
        wy = feather(TILE, top, height)
        wx = feather(TILE, left, width)
        mask = (wy[:, None] * wx[None, :]).unsqueeze(0)
        canvas[:, top:top + TILE, left:left + TILE] += decoded * mask
        weight[:, top:top + TILE, left:left + TILE] += mask
    cuda_sync()
    denoise_ms = (time.perf_counter() - began) * 1000.0

    blended = (canvas / weight.clamp(min=1e-6)).clamp(-1, 1)
    array = ((blended + 1) * 127.5).round().byte().permute(1, 2, 0).numpy()
    return Image.fromarray(array, "RGB"), denoise_ms, len(tiles), calls
