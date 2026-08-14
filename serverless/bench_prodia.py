#!/usr/bin/env python3
"""Benchmark Prodia's v2 SDXL txt2img API - with production-grade resilience, so the
numbers reflect what a real client actually experiences, not raw infra flakiness.

Resilience implemented (the five levers for handling flaky API calls):
  1. Retry with exponential backoff + jitter.
  2. Error classification - retry only transient failures (429 / 5xx / timeouts /
     Prodia's "An error occurred during inference"); never retry a genuine 400
     validation error.
  3. Self-rate-limit - `--delay` between requests so we don't trip Prodia's limiter.
  4. Bounded `--timeout` per call - a hang becomes a retryable failure, not a block.
  5. Circuit-breaker `--fallback-url` - on final failure, fall back to the self-hosted
     endpoint (Modal/RunPod), the reliability backstop.

Reports three success rates: raw (first-try = infra reliability), effective (after
retries = client experience), and with-fallback (should approach 100%). Same task as
bench_compare.py: base SDXL, 30 steps, 1024x1024.

    python3 serverless/bench_prodia.py --key-file <path> --attempts 20 --delay 6 \
        --retries 3 --timeout 45 --steps 30 --price-per-image 0.001 \
        --fallback-url https://<pod-id>-8000.proxy.runpod.net --out serverless/prodia.json
"""

from __future__ import annotations

import argparse
import json
import os
import random
import statistics
import sys
import time
import urllib.error
import urllib.request

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))  # import sibling bench_compare

ENDPOINT = "https://inference.prodia.com/v2/job"
RETRYABLE_STATUS = {408, 409, 425, 429, 500, 502, 503, 504}


def _prodia_message(body: str) -> str:
    """Pull Prodia's failure reason out of the job-state history JSON."""
    try:
        hist = json.loads(body).get("state", {}).get("history", [])
        return hist[-1].get("message", "") if hist else body[:140]
    except Exception:  # noqa: BLE001
        return body[:140]


def _call(key: str, steps: int, seed: int, timeout: float) -> tuple[bool, bool, str, float]:
    """One Prodia call -> (ok, retryable, detail, wall_seconds).

    Classification (lever 2): 5xx/429/timeouts and Prodia's "error occurred during
    inference" are transient (retryable); a plain 400 validation error is not.
    """
    body = json.dumps({"type": "inference.sdxl.txt2img.v1", "config": {
        "prompt": "a lighthouse at dusk, dramatic sky",
        "steps": steps, "width": 1024, "height": 1024, "seed": seed}}).encode()
    req = urllib.request.Request(ENDPOINT, data=body, headers={
        "Authorization": f"Bearer {key}", "Content-Type": "application/json", "Accept": "image/jpeg"})
    t0 = time.time()
    try:
        with urllib.request.urlopen(req, timeout=timeout) as r:  # lever 4: bounded timeout
            data = r.read()
            ok = r.headers.get_content_type().startswith("image/") and len(data) > 2000
        return (ok, not ok, "ok" if ok else "non-image response", time.time() - t0)
    except urllib.error.HTTPError as e:
        msg = _prodia_message(e.read().decode("utf-8", "replace"))
        retryable = (e.code in RETRYABLE_STATUS) or ("error occurred during inference" in msg.lower())
        return (False, retryable, f"HTTP {e.code}: {msg}", time.time() - t0)
    except (urllib.error.URLError, TimeoutError) as e:  # timeout / network -> retryable
        return (False, True, f"timeout/network: {e}", time.time() - t0)


def generate(key: str, steps: int, seed: int, timeout: float, retries: int) -> dict:
    """Call Prodia, retrying transient failures with exp backoff + jitter (levers 1-2)."""
    total = 0.0
    for attempt in range(retries + 1):
        ok, retryable, detail, wall = _call(key, steps, seed, timeout)
        total += wall
        if ok:
            return {"ok": True, "tries": attempt + 1, "wall": wall, "total": total, "detail": detail}
        if not retryable or attempt == retries:
            return {"ok": False, "tries": attempt + 1, "wall": wall, "total": total, "detail": detail}
        backoff = min(2 ** attempt, 8) + random.uniform(0, 0.5)  # exponential + jitter
        time.sleep(backoff)
        total += backoff
    return {"ok": False, "tries": retries + 1, "wall": 0.0, "total": total, "detail": "exhausted"}


def pct(v: list[float], p: float) -> float:
    if not v:
        return float("nan")
    v = sorted(v)
    k = (len(v) - 1) * p
    lo, hi = int(k), min(int(k) + 1, len(v) - 1)
    return v[lo] + (v[hi] - v[lo]) * (k - lo)


def summarize(v: list[float]) -> dict:
    if not v:
        return {k: float("nan") for k in ("p50", "p95", "p99", "mean", "min", "max")}
    return {"p50": pct(v, .5), "p95": pct(v, .95), "p99": pct(v, .99),
            "mean": statistics.mean(v), "min": min(v), "max": max(v)}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--key-file", required=True)
    ap.add_argument("--attempts", type=int, default=20)
    ap.add_argument("--delay", type=float, default=6.0, help="seconds between requests (lever 3: self rate-limit)")
    ap.add_argument("--retries", type=int, default=3, help="lever 1: retry transient failures up to N times")
    ap.add_argument("--timeout", type=float, default=45.0, help="lever 4: per-call timeout seconds")
    ap.add_argument("--steps", type=int, default=30)
    ap.add_argument("--price-per-image", type=float, default=0.001)
    ap.add_argument("--fallback-url", help="lever 5: self-hosted SSE endpoint to fall back to on final failure")
    ap.add_argument("--fallback-variant", default="fp16-base")
    ap.add_argument("--out", default="serverless/prodia.json")
    args = ap.parse_args()

    key = open(args.key_file).read().strip()
    fallback = None
    if args.fallback_url:
        from bench_compare import one_generation_sse  # reuses the Cloudflare-safe UA + SSE parse
        fallback = one_generation_sse

    walls: list[float] = []
    first_ok = final_ok = fb_ok = 0
    tries_hist: list[int] = []
    print(f"[prodia] {args.attempts} attempts @ {args.steps} steps, 1024x1024 · "
          f"retries={args.retries} · timeout={args.timeout}s · delay={args.delay}s"
          f"{' · fallback on' if fallback else ''}")

    for i in range(args.attempts):
        o = generate(key, args.steps, i + 1, args.timeout, args.retries)
        tries_hist.append(o["tries"])
        note = ""
        if o["ok"]:
            final_ok += 1
            walls.append(o["wall"])
            if o["tries"] == 1:
                first_ok += 1
                tag = "ok"
            else:
                tag = f"ok(retry x{o['tries'] - 1})"
        elif fallback:
            try:
                fw, _ = fallback(args.fallback_url, args.fallback_variant, args.steps, i + 1)
                fb_ok += 1
                tag = "fail->fallback"
                note = f"  fallback ok {fw:.1f}s  [{o['detail'][:48]}]"
            except Exception as e:  # noqa: BLE001
                tag = "fail+fb-fail"
                note = f"  [{str(e)[:48]}]"
        else:
            tag = "fail"
            note = f"  [{o['detail'][:56]}]"
        print(f"  {i + 1:>2}/{args.attempts}: {tag:<16} {o['wall']:5.2f}s{note}")
        if args.delay and i < args.attempts - 1:
            time.sleep(args.delay)  # lever 3

    n = args.attempts
    raw, eff = first_ok / n, final_ok / n
    with_fb = (final_ok + fb_ok) / n if fallback else None
    s = summarize(walls)

    print(f"\n===== prodia :: SDXL @ {args.steps} steps ({n} attempts) =====")
    print(f"  raw success (first try)      : {first_ok}/{n} ({raw * 100:.0f}%)   <- infra reliability")
    print(f"  effective (<= {args.retries} retries)      : {final_ok}/{n} ({eff * 100:.0f}%)   <- client experience")
    if fallback:
        print(f"  with self-hosted fallback    : {final_ok + fb_ok}/{n} ({with_fb * 100:.0f}%)")
    print(f"  mean tries / attempt         : {statistics.mean(tries_hist):.2f}")
    print(f"  Prodia wall p50 / p95 (ok)   : {s['p50']:.2f}s / {s['p95']:.2f}s")

    payload = {
        "label": "prodia", "variant": "sdxl-base", "steps": args.steps, "n": final_ok,
        "gpu": "prodia-api", "rate_hr": None,
        "series": {"wall_s": walls}, "summary": {"wall_s": s},
        "success_rate": raw,                       # first-try = the reliability panel
        "effective_success_rate": eff,
        "fallback_success_rate": with_fb,
        "attempts": n, "retries": args.retries,
        "cost": {"per_1000_p50": args.price_per_image * 1000,
                 "per_gen_p50": args.price_per_image, "warm_per_day": None},
    }
    with open(args.out, "w") as fh:
        json.dump(payload, fh, indent=2)
    print(f"\n  wrote {args.out}")


if __name__ == "__main__":
    main()
