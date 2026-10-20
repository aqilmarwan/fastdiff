#!/usr/bin/env python3
"""The timing split has to be honest, because a conclusion rests on it.

Phase 2 of docs/video-engines-prompt.md decides whether the VAE decoder is worth
an engine by looking at its share of wall clock. If the buckets double-count, or
leak, or survive a failed render, that share is wrong and the decision made from
it is wrong too.

Run:  python pipelines/tests/test_render_timing.py
CPU only; torch is optional and only used for the sync, which is a no-op here.
"""
from __future__ import annotations

import sys
import tempfile
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from render_timing import (  # noqa: E402
    FRAME_DIGITS,
    RenderTiming,
    save_frames,
    timed_calls,
)


class Fake:
    """Stands in for a pipeline: a transformer, a VAE, and a recursive method."""

    def __init__(self) -> None:
        self.transformer_calls = 0

    def transformer(self, sleep: float = 0.01):
        self.transformer_calls += 1
        time.sleep(sleep)
        return "noise"

    def decode(self, sleep: float = 0.02):
        time.sleep(sleep)
        return "pixels"

    def recursive(self, depth: int = 2):
        time.sleep(0.005)
        if depth:
            return self.recursive(depth - 1)
        return depth

    def explodes(self):
        raise RuntimeError("the render failed")


def test_each_bucket_counts_its_own_calls_and_time():
    fake = Fake()
    with timed_calls([("transformer", fake, "transformer"),
                      ("vae_decode", fake, "decode")]) as timing:
        for _ in range(3):
            fake.transformer()
        fake.decode()

    assert timing.records["transformer"].calls == 3, \
        f"FAIL: {timing.records['transformer'].calls} transformer calls"
    assert timing.records["vae_decode"].calls == 1
    assert timing.records["transformer"].seconds >= 0.028
    assert timing.records["vae_decode"].seconds >= 0.018
    # The VAE share is the number Phase 2 turns into a decision.
    share = timing.share("vae_decode")
    assert 0.2 < share < 0.7, f"FAIL: implausible VAE share {share}"
    assert timing.other_seconds >= 0, "FAIL: buckets exceeded the total"
    print(f"[rt] OK split: {timing.summary()}")


def test_recursion_is_counted_once_not_once_per_level():
    """A model that calls itself would otherwise be credited with its own time
    several times over, and the shares would sum past 1."""
    fake = Fake()
    with timed_calls([("recursive", fake, "recursive")]) as timing:
        fake.recursive(depth=3)
    assert timing.records["recursive"].calls == 1, \
        f"FAIL: counted {timing.records['recursive'].calls} times"
    assert timing.accounted_seconds <= timing.total_seconds + 1e-6, \
        "FAIL: double-counted time exceeds the wall clock"
    print("[rt] OK recursive calls counted once")


def test_the_patch_is_removed_even_when_the_render_fails():
    """A failed render must not leave a pipeline instrumented for the next one."""
    fake = Fake()
    original = fake.transformer
    try:
        with timed_calls([("transformer", fake, "transformer"),
                          ("boom", fake, "explodes")]):
            fake.transformer()
            fake.explodes()
    except RuntimeError as exc:
        assert "render failed" in str(exc)
    else:
        raise AssertionError("FAIL: the exception must propagate")
    assert fake.transformer is original or fake.transformer.__name__ == "transformer", \
        "FAIL: the attribute was not restored"
    fake.transformer()
    assert fake.transformer_calls == 2
    print("[rt] OK patches are restored after a failure, and the error propagates")


def test_an_unaccounted_share_is_reported_rather_than_hidden():
    fake = Fake()
    with timed_calls([("transformer", fake, "transformer")]) as timing:
        fake.transformer()
        time.sleep(0.03)                     # scheduler, packing, host-side work
    assert timing.other_seconds >= 0.025, \
        f"FAIL: unaccounted time was {timing.other_seconds}"
    assert timing.as_dict()["other_share"] > 0.5
    assert "unaccounted" in timing.summary()
    print(f"[rt] OK unaccounted time surfaced: "
          f"{timing.as_dict()['other_share']:.2f} of the total")


def test_timing_refuses_to_divide_by_a_total_it_does_not_have():
    empty = RenderTiming()
    try:
        empty.share("vae_decode")
    except ValueError as exc:
        assert "no total time" in str(exc)
    else:
        raise AssertionError("FAIL: a share with no total must raise")
    empty.total_seconds = 1.0
    try:
        empty.share("vae_decode")
    except KeyError:
        pass
    else:
        raise AssertionError("FAIL: a share of something unrecorded must raise")
    print("[rt] OK no share is invented from missing data")


def test_frames_are_written_in_the_layout_the_harness_will_read():
    """The two halves have to agree about naming or the clip is scored in the
    wrong order and the reordering reads as flicker."""
    import numpy as np

    with tempfile.TemporaryDirectory() as tmp:
        frames = (np.linspace(0, 1, 12 * 4 * 4 * 3)
                  .reshape(12, 4, 4, 3).astype(np.float32))
        out = save_frames(frames, Path(tmp) / "clip")
        files = sorted(p.name for p in out.iterdir())
        assert len(files) == 12 and files[0] == f"{0:0{FRAME_DIGITS}d}.png"
        assert len({len(Path(f).stem) for f in files}) == 1, \
            "FAIL: names must be a fixed width"

        sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "inference"))
        from video_backends import load_frames

        loaded = load_frames(out)
        assert loaded.shape == (12, 4, 4, 3) and loaded.dtype == np.uint8
        # A float clip in 0-1 must come back scaled, not clipped to black.
        assert loaded.max() > 200, f"FAIL: brightest pixel is {loaded.max()}"
        print("[rt] OK frames round-trip into the scoring harness")


def test_too_many_frames_for_the_padding_raises():
    import numpy as np

    with tempfile.TemporaryDirectory() as tmp:
        # Nine frames fit one digit; ten do not, and silently writing "10.png"
        # beside "9.png" is how a clip gets scored in the wrong order.
        assert save_frames(np.zeros((9, 2, 2, 3), dtype=np.uint8),
                           Path(tmp) / "nine", digits=1)
        try:
            save_frames(np.zeros((10, 2, 2, 3), dtype=np.uint8),
                        Path(tmp) / "ten", digits=1)
        except ValueError as exc:
            assert "digits" in str(exc), str(exc)
        else:
            raise AssertionError("FAIL: 10 frames must not fit 1 digit")
    print("[rt] OK padding width is checked against the frame count")


if __name__ == "__main__":
    for name, fn in sorted(globals().items()):
        if name.startswith("test_"):
            fn()
    print("\n[rt] all render-timing tests passed")
