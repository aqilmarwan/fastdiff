#!/usr/bin/env python3
"""The Phase 1 acceptance gate: the harness runs end to end on pre-rendered clips
with no GPU, and the verdict it reaches is the right one.

Three reference-quality clips and one damaged clip are written to disk as frame
directories, exactly as a real run would produce them, and scored through the
same entry point a real comparison uses. The spread between the clean runs is the
noise floor; the damaged clip has to clear it and the clean candidate has to not.

Run:  python inference/tests/test_video_backends.py
The end-to-end cases need opencv and pillow and skip themselves without them.
"""
from __future__ import annotations

import sys
import tempfile
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import video_backends as vb  # noqa: E402

from video_backends import (  # noqa: E402
    FLOW_BACKENDS,
    load_frames,
    main,
    resolve_flow,
    score_clip_file,
)

T, H, W = 6, 48, 64
RNG = np.random.default_rng(4242)


def _have(module: str) -> bool:
    try:
        __import__(module)
        return True
    except ImportError:
        return False


def _still() -> np.ndarray:
    ys, xs = np.meshgrid(np.arange(H), np.arange(W), indexing="ij")
    base = 90 + 55 * np.sin(xs / 4.0) + 45 * np.cos(ys / 6.0)
    return np.clip(base, 0, 255)[..., None].repeat(3, axis=-1)


def _clip(noise: float = 1.0, flicker: float = 0.0) -> np.ndarray:
    """A still clip with per-frame noise, and optionally a brightness that walks.

    `noise` stands in for the non-determinism a real bf16 rerun has: attention
    kernels and tiled VAE decode do not reproduce bit for bit. `flicker` is the
    damage.
    """
    still = _still()
    frames = []
    for t in range(T):
        frame = still + RNG.normal(0, noise, size=still.shape)
        if flicker:
            frame = frame + flicker * (-1) ** t
        frames.append(np.clip(frame, 0, 255).astype(np.uint8))
    return np.stack(frames)


def _write(frames: np.ndarray, where: Path) -> Path:
    from PIL import Image

    where.mkdir(parents=True, exist_ok=True)
    for i, frame in enumerate(frames):
        Image.fromarray(frame).save(where / f"{i:04d}.png")
    return where


class _FakeFlow:
    """Zero flow, so the pure path can be exercised with no opencv."""

    name = "fake-zero"

    def __call__(self, frames):
        return [np.zeros((frames.shape[1], frames.shape[2], 2), dtype=np.float32)
                for _ in range(len(frames) - 1)]


class _FakeClip:
    name = "fake-clip"

    def scores_and_embeddings(self, frames, prompt):
        vec = np.ones(8, dtype=np.float32)
        return [30.0] * len(frames), [vec.copy() for _ in frames]


def test_frames_round_trip_through_a_directory():
    if not _have("PIL"):
        print("[vidb] SKIP pillow not installed")
        return
    with tempfile.TemporaryDirectory() as tmp:
        frames = _clip(noise=0.0)
        path = _write(frames, Path(tmp) / "clip")
        loaded = load_frames(path)
        assert loaded.shape == frames.shape, f"FAIL: {loaded.shape} vs {frames.shape}"
        assert np.array_equal(loaded, frames), "FAIL: frames changed on the way back"
        assert load_frames(path, limit=3).shape[0] == 3
    print("[vidb] OK a frame directory round-trips, and limit truncates")


def test_ragged_frame_names_raise_instead_of_reordering_the_clip():
    """`0, 1, 10, 2` is how a flicker reading turns out to be a sorting bug."""
    if not _have("PIL"):
        print("[vidb] SKIP pillow not installed")
        return
    from PIL import Image

    with tempfile.TemporaryDirectory() as tmp:
        bad = Path(tmp) / "ragged"
        bad.mkdir()
        for name in ("0", "1", "10", "2"):
            Image.fromarray(_still().astype(np.uint8)).save(bad / f"{name}.png")
        try:
            load_frames(bad)
        except ValueError as exc:
            assert "Zero-pad" in str(exc), str(exc)
        else:
            raise AssertionError("FAIL: ragged numbering must raise")
    print("[vidb] OK ragged frame numbering is refused, not silently reordered")


def test_missing_and_unsupported_inputs_raise():
    with tempfile.TemporaryDirectory() as tmp:
        try:
            load_frames(Path(tmp) / "nope")
        except FileNotFoundError:
            pass
        else:
            raise AssertionError("FAIL: a missing path must raise")
        empty = Path(tmp) / "empty"
        empty.mkdir()
        try:
            load_frames(empty)
        except FileNotFoundError as exc:
            assert "no frames" in str(exc)
        else:
            raise AssertionError("FAIL: an empty directory must raise")
        odd = Path(tmp) / "clip.avi"
        odd.write_bytes(b"not a video")
        try:
            load_frames(odd)
        except ValueError as exc:
            assert ".avi" in str(exc)
        else:
            raise AssertionError("FAIL: an unsupported suffix must raise")
    print("[vidb] OK missing, empty and unsupported inputs all raise")


def test_there_is_no_auto_flow_backend():
    """The estimator is part of the measurement, so it cannot be chosen for you."""
    for name in ("auto", "best", ""):
        try:
            resolve_flow(name)
        except ValueError as exc:
            assert "unknown flow backend" in str(exc)
        else:
            raise AssertionError(f"FAIL: resolve_flow({name!r}) must raise")
    assert set(FLOW_BACKENDS) == {"farneback", "raft"}
    print("[vidb] OK no 'auto' backend: the choice is explicit")


def test_scoring_runs_with_injected_backends_and_records_their_names():
    frames = _clip(noise=0.5)
    report = score_clip_file(frames, "a prompt", reference=frames,
                             flow=_FakeFlow(), clip=_FakeClip())
    assert report["backends"] == {"flow": "fake-zero", "clip": "fake-clip"}, \
        f"FAIL: {report['backends']}"
    for key in ("pixel_delta", "warp_residual", "flicker", "jerk", "clip_mean",
                "clip_min", "embedding_drift", "frame_to_frame_drift"):
        assert key in report, f"FAIL: {key} missing"
    assert report["pixel_delta"] == 0.0
    assert report["embedding_drift"] < 1e-6
    print("[vidb] OK injected backends produce a full report and are named in it")


def test_end_to_end_the_damaged_clip_fails_and_the_clean_one_passes():
    """The gate. Real files, real flow, no GPU, and the verdict has to be right."""
    if not (_have("cv2") and _have("PIL")):
        print("[vidb] SKIP opencv or pillow not installed")
        return
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        refs = [_write(_clip(noise=1.0), root / f"ref_{i}") for i in range(5)]
        clean = _write(_clip(noise=1.0), root / "clean")
        damaged = _write(_clip(noise=1.0, flicker=9.0), root / "damaged")

        argv = ["--prompt", "a still life", "--no-clip", "--flow", "farneback",
                "--reference", *[str(r) for r in refs]]
        clean_code = main(argv + ["--candidate", str(clean)])
        damaged_code = main(argv + ["--candidate", str(damaged)])

        assert clean_code == 0, \
            "FAIL: a clean rerun must pass; the noise floor is too tight"
        assert damaged_code == 1, \
            "FAIL: an injected 9-level flicker must fail; the floor is too loose"

        # And three references are not enough: pixel_delta would have two
        # samples, which is one short of a prediction interval.
        try:
            main(["--prompt", "p", "--no-clip", "--reference", str(refs[0]),
                  str(refs[1]), str(refs[2]), "--candidate", str(clean)])
        except SystemExit as exc:
            assert exc.code != 0
        else:
            raise AssertionError("FAIL: three references must be refused")
    print("[vidb] OK end to end on real files: clean passes, flicker fails, "
          "three references are refused")


if __name__ == "__main__":
    for name, fn in sorted(globals().items()):
        if name.startswith("test_"):
            fn()
    print("\n[vidb] all backend tests passed")


# ---------------------------------------------------------------------------
# Clip digests: is "identical" actually identical?


def _write_clip(tmp_path, pixels, name="run"):
    from PIL import Image
    d = tmp_path / name
    d.mkdir()
    for i, frame in enumerate(pixels):
        Image.fromarray(frame).save(d / f"{i:05d}.png")
    return d


def test_identical_pixels_give_identical_digests(tmp_path):
    rng = np.random.default_rng(7)
    frames = rng.integers(0, 255, (4, 12, 16, 3), dtype=np.uint8)
    a = vb.clip_digest(_write_clip(tmp_path, frames, "a"))
    b = vb.clip_digest(_write_clip(tmp_path, frames, "b"))
    assert a["sha256"] == b["sha256"]
    assert a["frames"] == 4 and a["shape"] == [4, 12, 16, 3]


def test_a_single_changed_pixel_changes_the_digest(tmp_path):
    rng = np.random.default_rng(7)
    frames = rng.integers(0, 254, (4, 12, 16, 3), dtype=np.uint8)
    nudged = frames.copy()
    nudged[2, 5, 5, 1] += 1
    a = vb.clip_digest(_write_clip(tmp_path, frames, "a"))
    b = vb.clip_digest(_write_clip(tmp_path, nudged, "b"))
    assert a["sha256"] != b["sha256"]


def test_reordered_frames_change_the_digest(tmp_path):
    """Shape alone would not catch it, so the frame order is hashed too."""
    rng = np.random.default_rng(7)
    frames = rng.integers(0, 255, (4, 12, 16, 3), dtype=np.uint8)
    a = vb.clip_digest(_write_clip(tmp_path, frames, "a"))
    b = vb.clip_digest(_write_clip(tmp_path, frames[::-1], "b"))
    assert a["sha256"] != b["sha256"]
