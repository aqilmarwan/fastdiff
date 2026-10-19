#!/usr/bin/env python3
"""Where a video generation's time actually goes, measured without guessing.

Phase 2 of docs/video-engines-prompt.md needs one number above all others: the
**VAE decode share of total time**. On images it was a rounding error, which is
why there is no VAE engine in this repo at all. On video the decoder runs over
every frame of a 3D latent, and if it turns out to be a third of the wall clock
then quantising the transformer alone caps the achievable speed-up at 1.5x
however good the engine is. Decision 3 put the VAE decoder in scope on that
suspicion; this module is how the suspicion gets tested.

The measurement wraps the pipeline's own calls rather than reimplementing them.
Timing a hand-rolled decode would measure a decode the pipeline does not do:
FLUX.2's VAE needed a BatchNorm denorm and an unpatchify before `decode`, and
Wan's is a per-channel divide, so any reimplementation is a chance to time the
wrong arithmetic. Patching `vae.decode` in place cannot drift from what ran.

CUDA is asynchronous, so every boundary synchronises. Without that the
transformer appears instant and the first subsequent host-side read absorbs all
of its time.
"""
from __future__ import annotations

import time
from contextlib import contextmanager
from dataclasses import dataclass, field
from pathlib import Path
from typing import Sequence


@dataclass
class CallRecord:
    """How many times something was called, and how long it took in total."""

    name: str
    calls: int = 0
    seconds: float = 0.0

    @property
    def ms_per_call(self) -> float:
        return 1000.0 * self.seconds / self.calls if self.calls else float("nan")

    def as_dict(self) -> dict:
        return {"calls": self.calls, "seconds": round(self.seconds, 3),
                "ms_per_call": round(self.ms_per_call, 1)}


@dataclass
class RenderTiming:
    """The split, plus whatever did not fall into a named bucket."""

    total_seconds: float = 0.0
    records: dict[str, CallRecord] = field(default_factory=dict)
    peak_vram_gb: float | None = None

    @property
    def accounted_seconds(self) -> float:
        return sum(r.seconds for r in self.records.values())

    @property
    def other_seconds(self) -> float:
        """Scheduler steps, packing, host-side work: real, and usually small.

        Reported rather than hidden, because a large unaccounted share means the
        buckets are wrong and the conclusion drawn from them would be too.
        """
        return self.total_seconds - self.accounted_seconds

    def share(self, name: str) -> float:
        if not self.total_seconds:
            raise ValueError("no total time recorded")
        if name not in self.records:
            raise KeyError(f"nothing recorded for {name!r}: "
                           f"have {sorted(self.records)}")
        return self.records[name].seconds / self.total_seconds

    def as_dict(self) -> dict:
        out = {"total_seconds": round(self.total_seconds, 3),
               "other_seconds": round(self.other_seconds, 3),
               "other_share": (round(self.other_seconds / self.total_seconds, 4)
                               if self.total_seconds else None),
               "peak_vram_gb": self.peak_vram_gb}
        for name, record in sorted(self.records.items()):
            out[name] = record.as_dict()
            out[name]["share"] = (round(record.seconds / self.total_seconds, 4)
                                  if self.total_seconds else None)
        return out

    def summary(self) -> str:
        parts = [f"total {self.total_seconds:.1f}s"]
        for name, record in sorted(self.records.items(),
                                   key=lambda kv: -kv[1].seconds):
            share = (f"{100 * record.seconds / self.total_seconds:.1f}%"
                     if self.total_seconds else "?")
            parts.append(f"{name} {record.seconds:.1f}s ({share}, "
                         f"{record.calls} calls, {record.ms_per_call:.0f} ms each)")
        parts.append(f"unaccounted {self.other_seconds:.1f}s")
        if self.peak_vram_gb is not None:
            parts.append(f"peak VRAM {self.peak_vram_gb:.1f} GB")
        return "; ".join(parts)


def _sync() -> None:
    try:
        import torch

        if torch.cuda.is_available():
            torch.cuda.synchronize()
    except ImportError:                                 # pragma: no cover
        pass


@contextmanager
def timed_calls(targets: Sequence[tuple[str, object, str]],
                timing: RenderTiming | None = None):
    """Patch `(name, obj, attr)` triples to record call count and time.

    Restores every attribute on the way out, including when the body raises, so
    a failed render does not leave a pipeline instrumented. Nested or recursive
    calls are counted once at the outermost entry, since a transformer that
    calls itself would otherwise double-count its own time.
    """
    record = timing or RenderTiming()
    originals: list[tuple[object, str, object]] = []
    depth = {name: 0 for name, _, _ in targets}

    def wrap(name: str, fn):
        def wrapped(*args, **kwargs):
            if depth[name]:
                return fn(*args, **kwargs)
            depth[name] += 1
            _sync()
            start = time.perf_counter()
            try:
                return fn(*args, **kwargs)
            finally:
                _sync()
                entry = record.records.setdefault(name, CallRecord(name))
                entry.calls += 1
                entry.seconds += time.perf_counter() - start
                depth[name] -= 1
        return wrapped

    for name, obj, attr in targets:
        fn = getattr(obj, attr)
        originals.append((obj, attr, fn))
        setattr(obj, attr, wrap(name, fn))
    _sync()
    begun = time.perf_counter()
    try:
        yield record
    finally:
        _sync()
        record.total_seconds += time.perf_counter() - begun
        for obj, attr, fn in reversed(originals):
            setattr(obj, attr, fn)


def peak_vram_gb() -> float | None:
    """Peak allocated device memory since the last reset, in GB."""
    try:
        import torch

        if not torch.cuda.is_available():
            return None
        return torch.cuda.max_memory_allocated() / 1e9
    except ImportError:                                 # pragma: no cover
        return None


def reset_peak_vram() -> None:
    try:
        import torch

        if torch.cuda.is_available():
            torch.cuda.reset_peak_memory_stats()
    except ImportError:                                 # pragma: no cover
        pass


#: Frame files are zero-padded to this width. inference/video_backends.load_frames
#: refuses a directory whose names are not a fixed width, because sorting
#: "0, 1, 10, 2" by name reorders the clip and reports the result as flicker.
FRAME_DIGITS = 5


def save_frames(frames, where: str | Path, digits: int = FRAME_DIGITS) -> Path:
    """Write a clip as zero-padded PNGs, in the layout the harness reads."""
    import numpy as np
    from PIL import Image

    arr = np.asarray(frames)
    if arr.ndim != 4:
        raise ValueError(f"expected [T, H, W, C] frames, got {arr.shape}")
    if arr.dtype != np.uint8:
        hi = float(arr.max())
        arr = np.clip(arr * (255.0 if hi <= 1.0 else 1.0), 0, 255).astype(np.uint8)
    if len(arr) >= 10 ** digits:
        raise ValueError(f"{len(arr)} frames needs more than {digits} digits")
    out = Path(where)
    out.mkdir(parents=True, exist_ok=True)
    for i, frame in enumerate(arr):
        Image.fromarray(frame).save(out / f"{i:0{digits}d}.png")
    return out
