"""Characterisation tests for the benchmark percentile helpers.

`pct` and `summarize` are what turn a run's raw samples into the p50/p95/p99
numbers the README and the figures quote, so a silent change here restates every
published result. They had no tests, and existed as two independent copies
(bench_compare.py and bench_prodia.py) that had to agree.

These pin the exact interpolation, including the NaN-on-empty contract that
plot_bench.py's `h == h` bar-label guard depends on.
"""

import math

import bench_compare


def test_pct_empty_is_nan():
    # plot_bench.py skips bars where `h != h`; that guard only works if a missing
    # series comes back NaN rather than 0.0, which would plot as a real zero.
    assert math.isnan(bench_compare.pct([], 0.5))


def test_pct_single_sample_is_that_sample():
    for p in (0.0, 0.5, 0.95, 1.0):
        assert bench_compare.pct([42.0], p) == 42.0


def test_pct_endpoints_are_min_and_max():
    values = [5.0, 1.0, 3.0, 2.0, 4.0]
    assert bench_compare.pct(values, 0.0) == 1.0
    assert bench_compare.pct(values, 1.0) == 5.0


def test_pct_sorts_its_input():
    ascending = [1.0, 2.0, 3.0, 4.0, 5.0]
    shuffled = [3.0, 5.0, 1.0, 4.0, 2.0]
    assert bench_compare.pct(shuffled, 0.5) == bench_compare.pct(ascending, 0.5)


def test_pct_interpolates_linearly_between_neighbours():
    # k = (n-1)*p = 4*0.95 = 3.8 -> 80% of the way from values[3] to values[4].
    values = [1.0, 2.0, 3.0, 4.0, 5.0]
    assert bench_compare.pct(values, 0.50) == 3.0
    assert math.isclose(bench_compare.pct(values, 0.95), 4.8)
    assert math.isclose(bench_compare.pct(values, 0.99), 4.96)


def test_pct_is_monotonic_in_p():
    values = [2.0, 9.0, 4.0, 7.0, 1.0, 8.0]
    seen = [bench_compare.pct(values, p) for p in (0.0, 0.25, 0.5, 0.75, 0.95, 1.0)]
    assert seen == sorted(seen)


def test_summarize_reports_the_documented_keys():
    out = bench_compare.summarize([1.0, 2.0, 3.0, 4.0, 5.0])
    assert set(out) == {"p50", "p95", "p99", "mean", "min", "max"}
    assert out["p50"] == 3.0
    assert out["mean"] == 3.0
    assert out["min"] == 1.0
    assert out["max"] == 5.0


def test_summarize_empty_is_all_nan():
    out = bench_compare.summarize([])
    assert set(out) == {"p50", "p95", "p99", "mean", "min", "max"}
    assert all(math.isnan(v) for v in out.values())


def test_prodia_reuses_bench_compare_summarize():
    """bench_prodia used to carry a byte-for-byte copy of these. It now imports
    bench_compare's, so the two report the same percentiles by construction
    rather than by two copies happening to stay in sync."""
    import bench_prodia

    assert bench_prodia.summarize is bench_compare.summarize


def test_aiperf_shares_the_rate_table_and_prompt():
    """bench_aiperf drives the same GPU as bench_compare and its output is read
    beside it, so the prompt and the $/hr table have to be one definition, not
    two that agree by copy-paste."""
    import bench_aiperf

    assert bench_aiperf.DEFAULT_RATES is bench_compare.DEFAULT_RATES
    assert bench_aiperf.PROMPT is bench_compare.PROMPT
    assert bench_compare._payload("fp16-base", 30, 1)["prompt"] == bench_compare.PROMPT


# --------------------------------------------------------------------------- #
# SSE frame reader
# --------------------------------------------------------------------------- #


def _frames(*events):
    """Encode events the way inference/main.py's `_sse()` writes them: one JSON
    object per `data:` line, frames separated by a blank line."""
    import json as _json

    blob = "".join(f"data: {_json.dumps(e)}\n\n" for e in events)
    return [(ln + "\n").encode() for ln in blob.split("\n")[:-1]]


def test_iter_sse_events_reads_the_servers_own_frames():
    events = [
        {"type": "status", "stage": "load", "message": "Cold-loading...", "cold": True},
        {"type": "progress", "step": 1, "totalSteps": 2},
        {"type": "done", "result": {"metrics": {"latencyMs": {"total": 1234}}}},
    ]
    assert list(bench_compare.iter_sse_events(_frames(*events))) == events


def test_iter_sse_events_skips_blank_separators_and_comments():
    lines = [b": keep-alive\n", b"\n", b"data: {\"type\": \"ping\"}\n", b"\n",
             b"event: message\n", b"data:\n"]
    assert list(bench_compare.iter_sse_events(lines)) == [{"type": "ping"}]


def test_iter_sse_events_is_lazy():
    """A benchmark reads progress frames as they arrive; buffering the whole
    stream first would hide the very latency it is measuring."""
    import json as _json

    consumed = []

    def source():
        for i in range(3):
            consumed.append(i)
            yield (f"data: {_json.dumps({'step': i})}\n").encode()

    stream = bench_compare.iter_sse_events(source())
    assert next(stream) == {"step": 0}
    assert consumed == [0]  # nothing read ahead


def test_iter_sse_events_tolerates_a_space_after_the_colon():
    # main.py writes "data: {...}"; the strip() is what makes both spellings work.
    assert list(bench_compare.iter_sse_events([b'data:{"a": 1}\n'])) == [{"a": 1}]
    assert list(bench_compare.iter_sse_events([b'data: {"a": 1}\n'])) == [{"a": 1}]
