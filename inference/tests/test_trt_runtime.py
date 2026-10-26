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


if __name__ == "__main__":
    test_missing_context_names_scratch_and_the_shared_remedy()
    test_a_real_context_passes_through()
    test_shared_scratch_too_small_is_refused_before_binding()
    test_context_property_explains_a_deferred_engine()
    print("\nALL TRT RUNTIME TESTS PASSED")
