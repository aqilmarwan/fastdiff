"""Live denoise previews: small real images of a generation as it forms.

Every few steps the serving loop decodes the predicted clean image -- the
latent minus sigma times the predicted noise -- with TAESD, a tiny VAE decoder
(MIT, madebyollin/taesd), and emits it as an SSE ``preview`` event. The studio
shows those frames as each image resolves (docs/frontend-rebuild-prompt.md,
decision 22). They are what the engine actually has at that step, never an
animation standing in for progress.

TAESD is vendored here as a few lines of torch rather than imported from
diffusers: serving stays free of Hugging Face libraries, and the architecture
is small enough to read. The weights file is pinned by commit and checked by
hash where the serving image is built (serverless/modal_app.py).

Opt-in per request (``preview: true``): API clients that do not ask pay
nothing for it.
"""

from __future__ import annotations

import base64
import io
import os
from pathlib import Path
from typing import Optional

#: Where the decoder weights live in the serving image.
WEIGHTS = Path(os.getenv("STUDIO_PREVIEW_WEIGHTS", "/root/previews/taesdxl_decoder.pth"))

#: Decode a preview every this many steps (and never on the last step, which the
#: real VAE decodes anyway). Tuned so previews cost a few percent of the run.
EVERY = int(os.getenv("STUDIO_PREVIEW_EVERY", "4"))

#: Longest side of an emitted preview, px. Small on purpose: it is a glimpse,
#: upscaled and softened on the client, and it crosses the network every few steps.
SIZE = 256

#: WebP quality for previews.
QUALITY = 60


def _decoder(latent_channels: int = 4):
    """TAESD's decoder (madebyollin/taesd, taesd.py), as a plain nn.Sequential so
    the published state dict loads with strict=True."""
    import torch
    from torch import nn

    def conv(n_in, n_out, **kwargs):
        return nn.Conv2d(n_in, n_out, 3, padding=1, **kwargs)

    class Clamp(nn.Module):
        def forward(self, x):
            return torch.tanh(x / 3) * 3

    class Block(nn.Module):
        def __init__(self, n_in, n_out):
            super().__init__()
            self.conv = nn.Sequential(conv(n_in, n_out), nn.ReLU(), conv(n_out, n_out), nn.ReLU(), conv(n_out, n_out))
            self.skip = nn.Conv2d(n_in, n_out, 1, bias=False) if n_in != n_out else nn.Identity()
            self.fuse = nn.ReLU()

        def forward(self, x):
            return self.fuse(self.conv(x) + self.skip(x))

    return nn.Sequential(
        Clamp(), conv(latent_channels, 64), nn.ReLU(),
        Block(64, 64), Block(64, 64), Block(64, 64), nn.Upsample(scale_factor=2), conv(64, 64, bias=False),
        Block(64, 64), Block(64, 64), Block(64, 64), nn.Upsample(scale_factor=2), conv(64, 64, bias=False),
        Block(64, 64), Block(64, 64), Block(64, 64), nn.Upsample(scale_factor=2), conv(64, 64, bias=False),
        Block(64, 64), conv(64, 3),
    )


class Previewer:
    """Loaded once per process; decodes a latent to a small WebP data URL."""

    def __init__(self, weights: Path = WEIGHTS, device: str = "cuda") -> None:
        import torch

        self.device = device
        self.decoder = _decoder().to(device)
        # nosemgrep: trailofbits.python.pickles-in-pytorch.pickles-in-pytorch -- sha256-pinned at image build (modal_app.py); weights_only=True loads tensors only, never pickled code
        state = torch.load(weights, map_location=device, weights_only=True)
        self.decoder.load_state_dict(state, strict=True)
        self.decoder.eval().half()

    def decode(self, latents):
        """Latents in the denoiser's space (as the UNet sees them; no VAE scaling)
        to an RGB tensor in [0, 1], shape (3, H, W)."""
        import torch

        with torch.inference_mode():
            image = self.decoder(latents[:1].to(self.device, torch.float16))
        return image[0].clamp(0, 1)

    def data_url(self, latents) -> str:
        """Decode, shrink to SIZE on the long side and encode as WebP."""
        import torch.nn.functional as F
        from PIL import Image

        # Shrink the latent so TAESD decodes straight to preview size: its cost
        # scales with its output, and decoding 512px to throw most of it away
        # cost 20 ms a preview, about 10% of a 30-step run (measured 2026-10-16).
        h, w = latents.shape[-2:]
        factor = max(1, (max(h, w) * 8) // SIZE)
        if factor > 1:
            latents = F.avg_pool2d(latents.float(), factor)
        image = self.decode(latents)
        array = (image.permute(1, 2, 0).float().cpu().numpy() * 255).astype("uint8")
        picture = Image.fromarray(array, "RGB")
        picture.thumbnail((SIZE, SIZE))
        buffer = io.BytesIO()
        picture.save(buffer, format="WEBP", quality=QUALITY)
        return "data:image/webp;base64," + base64.b64encode(buffer.getvalue()).decode("ascii")


_previewer: Optional[Previewer] = None


def previewer() -> Optional[Previewer]:
    """The process-wide previewer, or None when the weights are not installed
    (previews then simply do not happen; generation is unaffected)."""
    global _previewer
    if _previewer is None and WEIGHTS.is_file():
        _previewer = Previewer()
    return _previewer


def wants_preview(step: int, total: int) -> bool:
    """Whether to emit a preview after `step` (1-based) of `total`."""
    return step < total and step % EVERY == 0
