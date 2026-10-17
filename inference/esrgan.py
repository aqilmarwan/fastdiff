"""Real-ESRGAN x2plus: the learned 2x super-resolution stage of Upscale
(docs/frontend-rebuild-prompt.md, 18.4.5, approved at gate 1 on 2026-10-17).

SDXL's tiled img2img cannot sharpen a resized image on its own: at low noise it
smooths a 2x-zoomed tile, and at high noise it redraws it (docs/media/gate-1.md).
A super-resolution network trained for exactly this step makes the sharp 2x base;
the SDXL tile pass, if it is used at all, only refines it.

The architecture is RRDBNet as published with Real-ESRGAN
(https://github.com/xinntao/Real-ESRGAN, BSD-3-Clause, Copyright (c) 2021 Xintao
Wang), vendored rather than installed: basicsr pins old torch and torchvision
versions the serving image does not have. The weights are pinned by hash and
fetched at build time; serving runs the TensorRT engine built from them
(serverless/modal_build.py::build_upscaler), never this module's torch path.
"""

from __future__ import annotations

WEIGHTS_URL = "https://github.com/xinntao/Real-ESRGAN/releases/download/v0.2.1/RealESRGAN_x2plus.pth"
WEIGHTS_SHA256 = "49fafd45f8fd7aa8d31ab2a22d14d91b536c34494a5cfe31eb5d89c2fa266abb"
#: Engine bundle directory under the engine dir, next to the SDXL bundles.
BUNDLE = "realesrgan-x2"
SCALE = 2


def build_model():
    """RRDBNet for x2plus: 23 residual-in-residual dense blocks, 64 features, 32
    growth channels. x2 folds the input 2x2 into channels (pixel unshuffle), so
    the body runs at half the input size and two nearest-neighbour 2x steps
    bring it to twice the input size."""
    import torch
    from torch import nn
    from torch.nn import functional as F

    class ResidualDenseBlock(nn.Module):
        def __init__(self, feat: int = 64, grow: int = 32) -> None:
            super().__init__()
            self.conv1 = nn.Conv2d(feat, grow, 3, 1, 1)
            self.conv2 = nn.Conv2d(feat + grow, grow, 3, 1, 1)
            self.conv3 = nn.Conv2d(feat + 2 * grow, grow, 3, 1, 1)
            self.conv4 = nn.Conv2d(feat + 3 * grow, grow, 3, 1, 1)
            self.conv5 = nn.Conv2d(feat + 4 * grow, feat, 3, 1, 1)
            self.lrelu = nn.LeakyReLU(negative_slope=0.2, inplace=True)

        def forward(self, x):
            x1 = self.lrelu(self.conv1(x))
            x2 = self.lrelu(self.conv2(torch.cat((x, x1), 1)))
            x3 = self.lrelu(self.conv3(torch.cat((x, x1, x2), 1)))
            x4 = self.lrelu(self.conv4(torch.cat((x, x1, x2, x3), 1)))
            x5 = self.conv5(torch.cat((x, x1, x2, x3, x4), 1))
            return x5 * 0.2 + x

    class RRDB(nn.Module):
        def __init__(self, feat: int, grow: int) -> None:
            super().__init__()
            self.rdb1 = ResidualDenseBlock(feat, grow)
            self.rdb2 = ResidualDenseBlock(feat, grow)
            self.rdb3 = ResidualDenseBlock(feat, grow)

        def forward(self, x):
            return self.rdb3(self.rdb2(self.rdb1(x))) * 0.2 + x

    class RRDBNet(nn.Module):
        def __init__(self, feat: int = 64, blocks: int = 23, grow: int = 32) -> None:
            super().__init__()
            self.conv_first = nn.Conv2d(3 * 4, feat, 3, 1, 1)
            self.body = nn.Sequential(*[RRDB(feat, grow) for _ in range(blocks)])
            self.conv_body = nn.Conv2d(feat, feat, 3, 1, 1)
            self.conv_up1 = nn.Conv2d(feat, feat, 3, 1, 1)
            self.conv_up2 = nn.Conv2d(feat, feat, 3, 1, 1)
            self.conv_hr = nn.Conv2d(feat, feat, 3, 1, 1)
            self.conv_last = nn.Conv2d(feat, 3, 3, 1, 1)
            self.lrelu = nn.LeakyReLU(negative_slope=0.2, inplace=True)

        def forward(self, x):
            """RGB in [0, 1], [1, 3, H, W] with H and W even -> [1, 3, 2H, 2W]."""
            feat = self.conv_first(F.pixel_unshuffle(x, 2))
            feat = feat + self.conv_body(self.body(feat))
            feat = self.lrelu(self.conv_up1(F.interpolate(feat, scale_factor=2, mode="nearest")))
            feat = self.lrelu(self.conv_up2(F.interpolate(feat, scale_factor=2, mode="nearest")))
            return self.conv_last(self.lrelu(self.conv_hr(feat)))

    return RRDBNet()


def load_weights(model, path) -> None:
    """Load the pinned x2plus weights (the EMA copy, as Real-ESRGAN's own
    inference does), refusing a file whose hash is not the pinned one."""
    import hashlib

    import torch

    digest = hashlib.sha256(open(path, "rb").read()).hexdigest()
    if digest != WEIGHTS_SHA256:
        raise ValueError(f"{path} is not the pinned RealESRGAN_x2plus.pth (sha256 {digest})")
    # nosemgrep: trailofbits.python.pickles-in-pytorch.pickles-in-pytorch -- sha256-pinned weights; weights_only=True loads tensors only, never pickled code
    state = torch.load(path, map_location="cpu", weights_only=True)["params_ema"]
    model.load_state_dict(state, strict=True)
