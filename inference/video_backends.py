"""Loading clips, estimating flow, scoring frames: the parts that need weights.

Split from video_score.py so the metrics and the verdict stay importable on a
laptop with nothing but numpy. Everything here imports its dependency inside the
function that needs it, and says what to install when it is missing rather than
raising an ImportError from four frames down.

Two rules this module exists to enforce:

* **The flow backend is part of the measurement.** Absolute warp-residual values
  are not comparable across estimators, so every backend reports its own name
  into the report and `video_score.judge` refuses to compare two reports that
  disagree. Pick one per study and keep it.
* **Nothing is defaulted silently.** A missing dependency is an error with a pip
  line in it, not a quiet fallback to a worse metric that still prints a number.
"""
from __future__ import annotations

import hashlib
from pathlib import Path
from typing import Sequence

import numpy as np

#: Same model the image path scores with, so video and image CLIP numbers mean
#: the same thing. See pipelines/adherence.py.
CLIP_MODEL = "openai/clip-vit-large-patch14"

IMAGE_SUFFIXES = (".png", ".jpg", ".jpeg", ".webp", ".bmp")
VIDEO_SUFFIXES = (".mp4", ".webm", ".mov", ".gif", ".mkv")


def load_frames(path: str | Path, limit: int | None = None) -> np.ndarray:
    """A clip as [T, H, W, 3] uint8, from a video file or a directory of frames.

    A directory is sorted by name, so frames must be zero-padded. `0, 1, 10, 2`
    is the usual way to score a clip in the wrong order and get a flicker reading
    that is really a sorting bug, so a directory whose numbering is ragged raises.
    """
    p = Path(path)
    if p.is_dir():
        files = sorted(f for f in p.iterdir()
                       if f.suffix.lower() in IMAGE_SUFFIXES)
        if not files:
            raise FileNotFoundError(f"no frames in {p}: looked for {IMAGE_SUFFIXES}")
        widths = {len(f.stem) for f in files}
        if len(widths) > 1:
            raise ValueError(
                f"frame names in {p} are not a fixed width ({sorted(widths)}), so "
                f"sorting them by name would reorder the clip. Zero-pad them.")
        try:
            from PIL import Image
        except ImportError as exc:                      # pragma: no cover
            raise RuntimeError("reading a frame directory needs pillow: "
                               "pip install pillow") from exc
        if limit:
            files = files[:limit]
        return np.stack([np.asarray(Image.open(f).convert("RGB")) for f in files])

    if not p.exists():
        raise FileNotFoundError(p)
    if p.suffix.lower() not in VIDEO_SUFFIXES:
        raise ValueError(f"{p.suffix!r} is neither a frame directory nor one of "
                         f"{VIDEO_SUFFIXES}")
    try:
        import imageio.v3 as iio
    except ImportError as exc:                          # pragma: no cover
        raise RuntimeError("reading a video file needs imageio: "
                           "pip install 'imageio[ffmpeg]'") from exc
    frames = iio.imread(p, plugin="pyav" if p.suffix.lower() != ".gif" else None)
    arr = np.asarray(frames)
    if arr.ndim != 4:
        raise ValueError(f"{p} decoded to shape {arr.shape}, expected [T,H,W,C]")
    return arr[:limit] if limit else arr


class FarnebackFlow:
    """Dense optical flow from OpenCV. CPU, no weights, good enough to warp with.

    The right default for this harness: the measurement is a *difference* between
    a reference clip and a candidate, so what matters is that the estimator is
    consistent, not that it is state of the art. It also runs anywhere, which
    keeps the Phase 1 acceptance gate ("runs end to end with no GPU") honest.
    """

    name = "farneback"

    def __init__(self, **kwargs) -> None:
        try:
            import cv2
        except ImportError as exc:                      # pragma: no cover
            raise RuntimeError("Farneback flow needs opencv: "
                               "pip install opencv-python-headless") from exc
        self._cv2 = cv2
        self.params = dict(pyr_scale=0.5, levels=3, winsize=15, iterations=3,
                           poly_n=5, poly_sigma=1.2, flags=0)
        self.params.update(kwargs)

    def __call__(self, frames) -> list[np.ndarray]:
        cv2 = self._cv2
        arr = np.asarray(frames)
        grey = [cv2.cvtColor(f.astype(np.uint8), cv2.COLOR_RGB2GRAY) for f in arr]
        return [cv2.calcOpticalFlowFarneback(a, b, None, **self.params)
                for a, b in zip(grey[:-1], grey[1:])]


class RaftFlow:
    """RAFT from torchvision. Better flow, needs weights and wants a GPU.

    Use it when the warp residual is the headline number rather than a screen,
    and never mix its values with Farneback's in one comparison.
    """

    name = "raft"

    def __init__(self, device: str = "cpu", small: bool = False) -> None:
        try:
            import torch
            from torchvision.models.optical_flow import (Raft_Large_Weights,
                                                         Raft_Small_Weights,
                                                         raft_large, raft_small)
        except ImportError as exc:                      # pragma: no cover
            raise RuntimeError("RAFT needs torch and torchvision: "
                               "pip install torch torchvision") from exc
        self._torch = torch
        weights = Raft_Small_Weights.DEFAULT if small else Raft_Large_Weights.DEFAULT
        builder = raft_small if small else raft_large
        self.device = device
        self.transforms = weights.transforms()
        self.model = builder(weights=weights).to(device).eval()
        self.name = "raft-small" if small else "raft-large"

    def __call__(self, frames) -> list[np.ndarray]:
        torch = self._torch
        arr = np.asarray(frames).astype(np.float32) / 255.0
        tens = torch.from_numpy(arr).permute(0, 3, 1, 2)
        out = []
        with torch.no_grad():
            for i in range(len(tens) - 1):
                a, b = self.transforms(tens[i: i + 1], tens[i + 1: i + 2])
                flow = self.model(a.to(self.device), b.to(self.device))[-1]
                out.append(flow[0].permute(1, 2, 0).cpu().numpy())
        return out


FLOW_BACKENDS = {"farneback": FarnebackFlow, "raft": RaftFlow}


def resolve_flow(name: str = "farneback", **kwargs):
    """Build a flow backend by name. No 'auto': the choice is a measurement."""
    if name not in FLOW_BACKENDS:
        raise ValueError(f"unknown flow backend {name!r}: "
                         f"choose one of {sorted(FLOW_BACKENDS)}")
    return FLOW_BACKENDS[name](**kwargs)


class ClipFrames:
    """Per-frame CLIP scores against a prompt, and per-frame image embeddings.

    One model serves both of the harness's CLIP-dependent layers: adherence
    (text-image similarity, mean and worst frame) and drift (image-image cosine
    across the clip), which is why they are not two classes.
    """

    name = CLIP_MODEL

    def __init__(self, device: str = "cpu", model: str = CLIP_MODEL) -> None:
        try:
            import torch
            from transformers import CLIPModel, CLIPProcessor
        except ImportError as exc:                      # pragma: no cover
            raise RuntimeError("CLIP scoring needs transformers and torch: "
                               "pip install transformers torch") from exc
        self._torch = torch
        self.device = device
        self.model = CLIPModel.from_pretrained(model).to(device).eval()
        self.proc = CLIPProcessor.from_pretrained(model)

    def _batches(self, frames, size: int = 16):
        for i in range(0, len(frames), size):
            yield [f.astype(np.uint8) for f in frames[i: i + size]]

    def scores_and_embeddings(self, frames, prompt: str
                              ) -> tuple[list[float], list[np.ndarray]]:
        torch = self._torch
        arr = np.asarray(frames)
        scores: list[float] = []
        embeds: list[np.ndarray] = []
        with torch.no_grad():
            for batch in self._batches(arr):
                inputs = self.proc(text=[prompt] * len(batch), images=batch,
                                   return_tensors="pt", padding=True,
                                   truncation=True).to(self.device)
                out = self.model(**inputs)
                img = out.image_embeds
                txt = out.text_embeds
                cos = (img / img.norm(dim=-1, keepdim=True)
                       * txt / txt.norm(dim=-1, keepdim=True)).sum(-1)
                scores.extend((cos * 100).cpu().tolist())
                embeds.extend(img.cpu().numpy())
        return scores, embeds


def clip_digest(path: str | Path, limit: int | None = None) -> dict:
    """A content hash of a clip's decoded pixels, for asking "identical?".

    Hashes the decoded frame array rather than the files, so a clip keeps its
    digest across a re-encode, a changed PNG compression level or different file
    metadata. Two renders that produce the same pixels agree here even if their
    bytes on disk do not.

    This exists because the measured noise floor came back exactly zero on both
    video models, and a zero floor is only believable if "identical" has been
    checked rather than inferred from four metrics all reading 0.0000. Every
    quality claim downstream rests on it, so it gets its own answer.
    """
    frames = load_frames(path, limit=limit)
    digest = hashlib.sha256()
    digest.update(str(frames.shape).encode())
    digest.update(np.ascontiguousarray(frames).tobytes())
    return {"path": str(path), "frames": int(frames.shape[0]),
            "shape": list(frames.shape), "sha256": digest.hexdigest()}


def score_clip_file(path, prompt: str, reference=None, flow=None, clip=None,
                    limit: int | None = None) -> dict:
    """Load a clip and score it, with whatever backends were supplied.

    `flow` and `clip` are objects, not names, so a test can inject fakes and the
    end-to-end path is the same one a real run takes.
    """
    from video_score import score_clip

    frames = load_frames(path, limit=limit) if not isinstance(path, np.ndarray) else path
    ref = None
    if reference is not None:
        ref = (reference if isinstance(reference, np.ndarray)
               else load_frames(reference, limit=limit))
    backends: dict[str, str] = {}
    flows = None
    if flow is not None:
        flows = flow(frames)
        backends["flow"] = getattr(flow, "name", type(flow).__name__)
    scores = embeds = None
    if clip is not None:
        scores, embeds = clip.scores_and_embeddings(frames, prompt)
        backends["clip"] = getattr(clip, "name", type(clip).__name__)
    return score_clip(frames, flows=flows, frame_clip_scores=scores,
                      frame_embeddings=embeds, reference_frames=ref,
                      backends=backends)


def main(argv: Sequence[str] | None = None) -> int:
    """Score a candidate clip against one or more reference runs.

    The references are what makes the verdict mean anything: the spread between
    them is the noise floor, and a candidate that moves less than that has not
    been shown to differ. Three is the minimum, because a two-run spread estimate
    is wide enough that clean reruns fail.

        python inference/video_backends.py --prompt "..." \\
            --reference ref1/ ref2/ ref3/ --candidate fp8/
    """
    import argparse
    import json
    import sys

    sys.path.insert(0, str(Path(__file__).resolve().parent))
    from video_score import (DEFAULT_CONFIDENCE, MIN_REFERENCE_RUNS, judge,
                             reference_profile)

    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--prompt", required=True)
    ap.add_argument("--reference", nargs="+", required=True,
                    help="three or more reference runs, for the noise floor")
    ap.add_argument("--candidate", required=True)
    ap.add_argument("--flow", default="farneback", choices=sorted(FLOW_BACKENDS))
    ap.add_argument("--no-clip", action="store_true",
                    help="skip CLIP: no adherence or drift metrics")
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--limit", type=int, default=None, help="frames to score")
    ap.add_argument("--confidence", type=float, default=DEFAULT_CONFIDENCE,
                    choices=(0.95, 0.99),
                    help="how often a clean rerun may be called a change")
    args = ap.parse_args(argv)

    if len(args.reference) < MIN_REFERENCE_RUNS:
        ap.error(f"{MIN_REFERENCE_RUNS} or more --reference runs are needed to "
                 f"measure the noise floor; with fewer, the spread estimate is so "
                 f"wide that a clean rerun fails as often as a damaged one")

    flow = resolve_flow(args.flow, **({"device": args.device}
                                      if args.flow == "raft" else {}))
    clip = None if args.no_clip else ClipFrames(device=args.device)

    def score(path, against=None):
        return score_clip_file(path, args.prompt, reference=against, flow=flow,
                               clip=clip, limit=args.limit)

    # The first reference is the baseline every pixel delta is taken against.
    # Scoring it against itself would put a 0.0 into the reference distribution
    # for pixel_delta, which is not what two independent clean runs look like, so
    # it is scored without a reference and the others against it.
    refs = [score(args.reference[0])]
    refs += [score(p, against=args.reference[0]) for p in args.reference[1:]]
    expected, floor = reference_profile(refs, confidence=args.confidence)
    cand = score(args.candidate, against=args.reference[0])

    verdict = judge(expected, cand, floor)
    print(json.dumps({"reference_runs": len(refs), "expected": expected,
                      "tolerance": floor, "candidate": cand},
                     indent=2, default=str))
    print("\n" + verdict.summary())
    return 0 if verdict.passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
