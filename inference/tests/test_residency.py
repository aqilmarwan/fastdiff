#!/usr/bin/env python3
"""Eviction must actually release the evicted bundle.

The LRU is what keeps a 64.5 GB engine from sharing a card with the 33 GB one
replacing it, and it was silently not doing that: `popitem` returns the bundle,
the old code bound it to `_`, and a live local kept its TensorRT engines - and
their device memory - alive through the whole free path. The symptom was a CUDA
OOM on a 141 GB H200 when switching between two variants that each fit easily.

Refcounting is not observable from the outside, so these tests watch a weakref.
"""
from __future__ import annotations

import gc
import sys
import weakref
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from pipelines import Serving, _ResidentBundles  # noqa: E402
from schemas import Variant  # noqa: E402


class _Bundle:
    """Stands in for engines holding device memory."""


class _Backend(_ResidentBundles):
    plane = "test"

    def __init__(self, *a, **kw):
        super().__init__(*a, **kw)
        self.freed_while_alive = []

    def _load_bundle(self, serving):
        return _Bundle()

    def _free(self):
        # Recorded at the moment of freeing: the question is whether the evicted
        # bundle is already unreachable by the time the free path runs, not
        # whether it is collected eventually.
        self.freed_while_alive.append(
            [r for r in self._watch if r() is not None])
        super()._free()


def _variant(vid):
    return Variant(id=vid, label=vid, precision="FP16", style="Base", base="t",
                   sizeGB=0.0, vramGB=0.0, stepsPerSec=0.0, quality=0,
                   defaultSteps=1, blurb="", licence="")


def test_evicted_bundle_is_released_before_the_next_one_loads():
    b = _Backend(Path("/tmp"), max_resident=1)
    b._watch = []

    bundle_a, _, _ = b._ensure_loaded(_variant("a"), Serving(engine="a"))
    ref = weakref.ref(bundle_a)
    b._watch.append(ref)
    del bundle_a

    b._ensure_loaded(_variant("b"), Serving(engine="b"))

    assert b.freed_while_alive == [[]], (
        "FAIL: the evicted bundle was still reachable when _free() ran, so its "
        "engines were still holding device memory while the replacement loaded")
    gc.collect()
    assert ref() is None, "FAIL: the evicted bundle outlived its eviction"
    assert b.is_resident("b") and not b.is_resident("a")
    print("[lru]   OK eviction releases the bundle before the replacement loads")


def test_lru_evicts_the_least_recently_used():
    b = _Backend(Path("/tmp"), max_resident=2)
    b._watch = []
    for vid in ("a", "b"):
        b._ensure_loaded(_variant(vid), Serving(engine=vid))
    # Touch 'a' so 'b' becomes the least recently used.
    b._ensure_loaded(_variant("a"), Serving(engine="a"))
    b._ensure_loaded(_variant("c"), Serving(engine="c"))
    assert b.is_resident("a") and b.is_resident("c")
    assert not b.is_resident("b"), "FAIL: evicted the wrong bundle"
    print("[lru]   OK evicts least-recently-used, not first-loaded")


def test_warm_hit_reports_no_cold_load():
    b = _Backend(Path("/tmp"), max_resident=1)
    b._watch = []
    b._ensure_loaded(_variant("a"), Serving(engine="a"))
    _, cold, ms = b._ensure_loaded(_variant("a"), Serving(engine="a"))
    assert cold is False and ms == 0.0, "FAIL: a resident bundle reported cold"
    print("[lru]   OK a resident bundle is warm and costs no load time")


if __name__ == "__main__":
    test_evicted_bundle_is_released_before_the_next_one_loads()
    test_lru_evicts_the_least_recently_used()
    test_warm_hit_reports_no_cold_load()
    print("\nALL RESIDENCY TESTS PASSED")
