#!/usr/bin/env python3
"""The two TRTEngine failures that cost a render, without needing TensorRT.

Both were discovered the expensive way: a Wan quality-gate render died because
two experts cannot each own their activation scratch on one H200, and the error
that surfaced named neither memory nor the engine. These tests pin the fix.

Run:  python inference/tests/test_trt_runtime.py
"""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from trt_runtime import TRTEngine  # noqa: E402


def _bare_engine(device_memory_bytes: int, name: str = "wan-high.plan"):
    """A TRTEngine with only the attributes the tested paths read.

    `object.__new__` rather than the constructor because constructing one
    deserializes a real plan and needs TensorRT. The paths under test are pure
    Python either side of that.
    """
    engine = object.__new__(TRTEngine)
    engine.plan_path = Path(name)
    engine.device_memory_bytes = device_memory_bytes
    engine.contexts = []
    return engine


def test_missing_context_names_scratch_and_the_shared_remedy():
    """create_execution_context returns None on OOM rather than raising.

    Unchecked, that surfaced as `'NoneType' object has no attribute
    'set_input_shape'` from inside infer(), which names neither the memory nor
    the engine. 67.8 GiB of scratch per context is the actual cause and the
    message has to say so.
    """
    engine = _bare_engine(67_790_131_712)
    try:
        engine._require_context(None, 0)
    except RuntimeError as exc:
        message = str(exc)
        assert "wan-high.plan" in message, f"FAIL: name the engine, got: {exc}"
        assert "63.1 GiB" in message, \
            f"FAIL: name the scratch it asked for, got: {exc}"
        assert "load_engines_sharing_scratch" in message, \
            f"FAIL: name the remedy, got: {exc}"
        print("[trt]   OK a missing context names the scratch and the remedy")
    else:
        raise AssertionError("FAIL: a None context must raise, not be returned")


def test_a_real_context_passes_through():
    engine = _bare_engine(1 << 20)
    sentinel = object()
    assert engine._require_context(sentinel, 0) is sentinel
    print("[trt]   OK a real context is returned unchanged")


def test_shared_scratch_too_small_is_refused_before_binding():
    """A buffer sized from the smaller engine would corrupt the larger one.

    TensorRT is given a pointer and a length; too short a length is not an
    error it reports, so the check has to be here.
    """
    import torch

    engine = _bare_engine(1 << 24)
    small = torch.empty(1 << 20, dtype=torch.uint8)      # CPU is fine, unused
    try:
        engine.bind_scratch(small)
    except ValueError as exc:
        assert str(1 << 24) in str(exc), \
            f"FAIL: the message must state what the engine needs, got: {exc}"
        print("[trt]   OK an undersized shared buffer is refused")
    else:
        raise AssertionError("FAIL: an undersized buffer must be refused")


def test_context_property_explains_a_deferred_engine():
    """create_contexts=False is how the scratch gets sized; using such an
    engine before binding should say that, not AttributeError."""
    engine = _bare_engine(1 << 20)
    try:
        engine.context
    except RuntimeError as exc:
        assert "bind_scratch" in str(exc), f"FAIL: unhelpful error {exc}"
        print("[trt]   OK an unbound engine names bind_scratch")
    else:
        raise AssertionError("FAIL: an unbound engine must raise")


def test_close_releases_contexts_engine_and_owned_scratch():
    """Deterministic release, in an order that cannot leave a dangling pointer.

    A context outliving the buffer it points into is a use-after-free TensorRT
    does not warn about, so contexts go before the scratch.
    """
    engine = _bare_engine(1 << 20)
    engine._trt = None
    engine._profile_for = {"shape": "ctx"}
    engine.contexts = ["ctx"]
    engine.engine = "deserialized"
    engine._scratch = "buffer"
    engine.context_scratch_shared = False

    engine.close()

    assert engine.contexts == [], "FAIL: contexts must be dropped"
    assert engine._profile_for == {}, "FAIL: the shape cache holds contexts"
    assert engine.engine is None, "FAIL: the engine holds the weights"
    assert engine._scratch is None, "FAIL: an owned scratch must be released"
    print("[trt]   OK close releases contexts, engine and owned scratch")


def test_close_does_not_release_a_shared_scratch():
    """The buffer belongs to whoever allocated it.

    Releasing it from the first engine while the second still has contexts
    bound to it is the use-after-free this ordering exists to avoid.
    """
    engine = _bare_engine(1 << 20)
    engine._trt = None
    engine.contexts = ["ctx"]
    engine.engine = "deserialized"
    engine._scratch = "shared buffer"
    engine.context_scratch_shared = True

    engine.close()

    assert engine.contexts == []
    assert engine._scratch == "shared buffer", \
        "FAIL: a shared buffer must outlive the engine that borrowed it"
    print("[trt]   OK close leaves a shared scratch to its owner")


def test_free_engines_reports_what_was_released():
    """A free that is not measured is not a free.

    The first version of the render assumed dict.clear() plus gc.collect() was
    enough; 111.6 GiB of a 139.8 GiB card stayed in use and the failure
    surfaced inside the VAE with a message about 344 MB.
    """
    from trt_runtime import free_engines

    closed = []

    class _Fake:
        context_scratch_shared = True

        def __init__(self, name):
            self.name = name
            self._scratch = "shared"

        def close(self):
            closed.append(self.name)

    engines = {"high": _Fake("high"), "low": _Fake("low")}
    report = free_engines(engines, label="test")

    assert closed == ["high", "low"], f"FAIL: both must close, got {closed}"
    assert engines == {}, "FAIL: the mapping must be emptied"
    assert "freed_gib" in report and "free_gib" in report, \
        f"FAIL: the report must state what was released, got {report}"
    print("[trt]   OK free_engines closes every engine and reports the release")


if __name__ == "__main__":
    test_missing_context_names_scratch_and_the_shared_remedy()
    test_a_real_context_passes_through()
    test_shared_scratch_too_small_is_refused_before_binding()
    test_context_property_explains_a_deferred_engine()
    test_close_releases_contexts_engine_and_owned_scratch()
    test_close_does_not_release_a_shared_scratch()
    test_free_engines_reports_what_was_released()
    print("\nALL TRT RUNTIME TESTS PASSED")
