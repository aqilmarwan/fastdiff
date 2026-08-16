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


def test_prodia_agrees_with_bench_compare():
    """bench_prodia reports the same percentiles for the same samples. It carried
    its own copy of these two functions; this pins the agreement that copy was
    silently relying on."""
    import bench_prodia

    cases = [
        [],
        [42.0],
        [1.0, 2.0, 3.0, 4.0, 5.0],
        [3.0, 5.0, 1.0, 4.0, 2.0],
        [0.5, 0.5, 0.5],
        [6.4, 7.1, 5.9, 9.3, 6.6, 7.4, 6.5, 8.8, 6.4, 7.2],
    ]
    for values in cases:
        for p in (0.0, 0.5, 0.95, 0.99, 1.0):
            a, b = bench_compare.pct(values, p), bench_prodia.pct(values, p)
            assert (math.isnan(a) and math.isnan(b)) or a == b, (values, p, a, b)

        got, want = bench_prodia.summarize(values), bench_compare.summarize(values)
        assert set(got) == set(want)
        for key in want:
            assert (math.isnan(got[key]) and math.isnan(want[key])) or got[key] == want[key], key
