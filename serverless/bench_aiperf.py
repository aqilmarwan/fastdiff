#!/usr/bin/env python3
"""Benchmark a fastdiff endpoint with NVIDIA AIPerf (github.com/ai-dynamo/aiperf).

`bench_compare.py` is fastdiff's own client: concurrency 1, and it reads the
server-measured breakdown (cold load / denoise / VAE) out of the SSE stream. This
script is the other half of the picture -- an *independent, industry-standard*
load generator driving the same GPU through the OpenAI-compatible shim at
`POST /v1/images/generations`, so the latency distribution is one nobody can
accuse of being self-reported, and so concurrency > 1 is actually measurable.

    pip install -r serverless/requirements-bench.txt
    python3 serverless/bench_aiperf.py --url https://<app>.modal.run \
        --variant fp16-base --n 20 --steps 30 --gpu L40S --price-per-hour 1.95

What it does: writes the prompt file, invokes `aiperf profile` with the flags the
shim needs, then reads `profile_export_aiperf.json` and prints the percentile +
cost table in the same shape `bench_compare.py` prints. `--out` writes a JSON
`plot_bench.py` can consume (the denoise / VAE panels come out blank -- AIPerf is
a client, it cannot see inside the container; use `bench_compare.py` for those).

`--gpu-telemetry` adds power / utilization / VRAM / temperature to the run. AIPerf
collects those from a DCGM exporter, and its default is to probe localhost, which
finds nothing when the GPU is in someone else's cloud -- so the serving container
publishes the same format itself at `GET /gpu/metrics` (inference/gpu_metrics.py)
and the bare flag points AIPerf back at the endpoint it is already benchmarking:

    python3 serverless/bench_aiperf.py --url $URL --gpu-telemetry

Unrecognised flags are forwarded to `aiperf profile` verbatim, so anything this
wrapper does not model -- `--header 'Authorization: Bearer ...'`, `--api-key`,
`--benchmark-duration`, `--request-rate` -- still works:

    python3 serverless/bench_aiperf.py --url $URL --concurrency 4 \
        -- --header 'Authorization: Bearer sk-...'

> On the real (TensorRT) plane the execution context is single-threaded, so
> concurrency > 1 queues on the GPU rather than overlapping on it. That is a real
> and interesting number -- it is what a burst of users actually experiences --
> but read it as queueing behaviour, not as parallel throughput.

Known upstream flake (aiperf 0.12.0, observed on macOS): roughly half of runs
finish every HTTP request successfully and then stall inside AIPerf's own record
pipeline -- "0 of N records processed", followed by "Dataset configuration not
received after 300.0s". It reproduces against a trivial mock server too, so it is
not about this service. Hence `--timeout` and `--retries` below: a stalled attempt
is killed (whole process group -- AIPerf runs a fleet of child services) and
retried rather than left to sit.
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import signal
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))  # import sibling bench_compare

# The GPU rate table and the benchmark prompt come from bench_compare.py rather
# than being restated here. Both scripts drive the same GPU and their outputs are
# read side by side, so a prompt or a rate that agreed only by copy-paste would
# quietly make the two runs incomparable -- and `--price-per-hour` still overrides.
from bench_compare import DEFAULT_RATES, PROMPT  # noqa: E402 - needs the sys.path insert above

# Sentinel for a bare `--gpu-telemetry` (derive the URL from --url).
AUTO = "__auto__"

# GPU telemetry AIPerf reports, as (label, key in its per-GPU metrics block, unit).
TELEMETRY_ROWS = [
    ("GPU utilization", "nvidia_gpu_utilization", "%"),
    ("power draw", "nvidia_power_usage", "W"),
    ("memory used", "nvidia_memory_used", "GB"),
    ("temperature", "nvidia_temperature", "C"),
]


def _write_prompts(path: Path, prompt: str, count: int) -> Path:
    """AIPerf `single_turn` dataset: one JSON object per line, sequential."""
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(json.dumps({"text": prompt}) + "\n" for _ in range(count)))
    return path


def _build_command(args: argparse.Namespace, prompts: Path, passthrough: list[str]) -> list[str]:
    cmd = [
        "aiperf", "profile",
        # `model` is what the shim resolves to a variant id.
        "--model", args.variant,
        "--url", args.url.rstrip("/"),
        "--endpoint-type", "image_generation",       # POST /v1/images/generations
        # No LLM tokenizer is involved; `builtin` keeps AIPerf from reaching for
        # a Hugging Face one just to report input sequence length.
        "--tokenizer", "builtin",
        "--input-file", str(prompts),
        "--custom-dataset-type", "single_turn",
        # Forwarded verbatim into the request body -> read by ImageGenerationRequest.
        "--extra-inputs", f"size:{args.size}",
        "--extra-inputs", f"steps:{args.steps}",
        "--concurrency", str(args.concurrency),
        "--request-count", str(args.n),
        "--output-artifact-dir", str(args.artifact_dir),
        "--random-seed", "0",
    ]
    if args.warmup:
        cmd += ["--warmup-request-count", str(args.warmup)]
    if args.gpu_telemetry:
        cmd += ["--gpu-telemetry", args.gpu_telemetry]
    return cmd + passthrough


def _telemetry_url(url: str, flag: str | None) -> str | None:
    """Resolve --gpu-telemetry: absent, bare (derive), or an explicit URL.

    AIPerf's default is to probe localhost:9400/9401 for a DCGM exporter, which
    finds nothing when the GPU is in someone else's cloud. The serving container
    publishes the same format at /gpu/metrics, so the default derivation just
    points AIPerf back at the endpoint it is already benchmarking.
    """
    if flag is None:
        return None
    if flag == AUTO:
        return url.rstrip("/") + "/gpu/metrics"
    return flag


def _kill_group(pgid: int, sig: int) -> None:
    """Signal a whole process group, tolerating one that is already gone."""
    try:
        os.killpg(pgid, sig)
    except (ProcessLookupError, PermissionError):
        pass


def _wait(proc: subprocess.Popen, timeout: float) -> None:
    try:
        proc.wait(timeout=timeout)
    except subprocess.TimeoutExpired:
        pass


def _run(cmd: list[str], timeout: float) -> int | None:
    """Run `aiperf` to completion. Returns its exit code, or None if it stalled.

    AIPerf forks a fleet of child services (worker manager, dataset manager,
    record processor, ...), so a stall has to be killed by process group.
    `start_new_session` makes the child its own group leader, so its pid is the
    pgid -- which stays usable after the parent itself has been reaped.

    SIGTERM alone is not enough: the child services survive it, outlive the
    parent, and keep its stdout open, so the caller would block on a pipe that
    never closes. Always escalate to SIGKILL.
    """
    proc = subprocess.Popen(cmd, start_new_session=True)
    try:
        return proc.wait(timeout=timeout)
    except subprocess.TimeoutExpired:
        _kill_group(proc.pid, signal.SIGTERM)
        _wait(proc, 15)
        _kill_group(proc.pid, signal.SIGKILL)
        _wait(proc, 10)
        return None


def _clear_exports(artifact_dir: Path) -> None:
    """Drop any previous export so a retry cannot read a stale one.

    Targets the export files by name rather than removing the directory, which
    the caller may have pointed somewhere with other contents.
    """
    for stale in artifact_dir.rglob("profile_export_aiperf.json"):
        stale.unlink()


def _find_export(artifact_dir: Path) -> Path:
    """Locate the run's summary export.

    AIPerf writes the aggregate at the root of the artifact directory and also
    per-phase copies under `phases/<name>/`. Prefer the root -- it is the
    documented, backward-compatible aggregate -- and only fall back to the
    newest nested copy if a future layout drops it.
    """
    root = artifact_dir / "profile_export_aiperf.json"
    if root.is_file():
        return root
    exports = sorted(artifact_dir.rglob("profile_export_aiperf.json"), key=lambda p: p.stat().st_mtime)
    if not exports:
        raise FileNotFoundError(
            f"no profile_export_aiperf.json under {artifact_dir} -- did the aiperf run produce results?"
        )
    return exports[-1]


def _stat(export: dict, metric: str, field: str) -> float:
    """One field of one metric block, or NaN when AIPerf did not emit it.

    Derived/aggregate metrics carry only `avg`, record metrics carry the full
    percentile set -- see docs/reference/json-export-schema.md upstream.
    """
    value = (export.get(metric) or {}).get(field)
    return float(value) if isinstance(value, (int, float)) else float("nan")


def _gpus(export: dict) -> list[dict]:
    """Flatten AIPerf's telemetry_data into a list of per-GPU blocks.

    Shape is `telemetry_data.endpoints.<host>.gpus.<gpu_N>` -- see
    docs/reference/json-export-schema.md upstream. Empty when no DCGM endpoint
    was reachable, which is the normal case without --gpu-telemetry.
    """
    endpoints = ((export.get("telemetry_data") or {}).get("endpoints") or {})
    return [gpu for ep in endpoints.values() for gpu in (ep.get("gpus") or {}).values()]


def _print_telemetry(export: dict) -> list[dict]:
    """Print the GPU telemetry AIPerf scraped, if any. Returns the raw blocks."""
    gpus = _gpus(export)
    if not gpus:
        return []
    print("\n----- GPU telemetry (scraped from the serving container) -----")
    for gpu in gpus:
        name = gpu.get("gpu_name") or "GPU"
        print(f"  gpu {gpu.get('gpu_index', '?')} :: {name}")
        metrics = gpu.get("metrics") or {}
        for label, key, unit in TELEMETRY_ROWS:
            block = metrics.get(key)
            if not block:
                continue
            avg, peak = block.get("avg"), block.get("max")
            peak_txt = f"   (peak {peak:.1f} {unit})" if isinstance(peak, (int, float)) else ""
            if isinstance(avg, (int, float)):
                print(f"    {label:<18} avg {avg:>8.1f} {unit}{peak_txt}")
    return gpus


def _print_report(args: argparse.Namespace, export: dict, rate_hr: float) -> dict:
    latency_s = {f: _stat(export, "request_latency", f) / 1000.0
                 for f in ("p50", "p95", "p99", "avg", "min", "max")}
    throughput = _stat(export, "request_throughput", "avg")     # requests/sec
    count = _stat(export, "request_count", "avg")

    title = (f"{args.label} :: aiperf :: {args.variant} @ {args.steps} steps, "
             f"{args.size}, N={count:.0f}, conc={args.concurrency}")
    print(f"\n===== {title} =====")
    hdr = f"{'metric':<22}{'p50':>10}{'p95':>10}{'p99':>10}{'mean':>10}{'min':>10}{'max':>10}"
    print(hdr)
    print("-" * len(hdr))
    print(
        f"{'request latency (s)':<22}{latency_s['p50']:>10.2f}{latency_s['p95']:>10.2f}"
        f"{latency_s['p99']:>10.2f}{latency_s['avg']:>10.2f}{latency_s['min']:>10.2f}"
        f"{latency_s['max']:>10.2f}"
    )
    print(f"{'throughput (img/s)':<22}{throughput:>10.3f}")

    # Cost from throughput, not from p50: with concurrency > 1 the GPU serves
    # several requests per unit of billed time, and only throughput knows that.
    rate_s = rate_hr / 3600.0
    per_image = rate_s / throughput if throughput else float("nan")
    print(f"\n----- cost ({args.gpu} @ ${rate_hr:.2f}/hr) -----")
    print("  (billed by wall-clock, so cost/image = rate / throughput)")
    print(f"  $ / generation       : ${per_image:.4f}")
    print(f"  $ / 1000 generations : ${per_image * 1000:.2f}")
    print(f"  images / GPU-hour    : {throughput * 3600:.0f}")
    print(f"  keep-warm idle cost  : ${rate_hr:.2f}/hr = ${rate_hr * 24:.2f}/day per warm container")

    gpus = _print_telemetry(export)
    if not gpus and args.gpu_telemetry:
        print(f"\n  note: no GPU telemetry came back from {args.gpu_telemetry}")
        print("  (a 503 there means the endpoint is on the demo plane or has no NVML)")

    print("\n  note: AIPerf measures from the client, so these include network RTT to the")
    print("  endpoint. Run bench_compare.py for the server-measured denoise / VAE split.")

    return {
        "label": args.label,
        "tool": "aiperf",
        "variant": args.variant,
        "steps": args.steps,
        "size": args.size,
        "concurrency": args.concurrency,
        "n": int(count) if count == count else args.n,   # NaN-safe
        "gpu": args.gpu,
        "rate_hr": rate_hr,
        # Keys plot_bench.py reads. AIPerf is client-side: `total_ms` is the same
        # measurement as `wall_s`, and the denoise / vae split is unavailable.
        "summary": {
            "wall_s": latency_s,
            "total_ms": {k: v * 1000.0 for k, v in latency_s.items()},
            "throughput": {"mean": throughput},
        },
        "cost": {
            "per_gen_p50": per_image,
            "per_1000_p50": per_image * 1000,
            "images_per_hour_p50": throughput * 3600,
            "warm_per_day": rate_hr * 24,
        },
        "gpu_telemetry": gpus,
        "aiperf": export,
    }


def main() -> None:
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument("--url", required=True, help="base URL of the endpoint (no path)")
    ap.add_argument("--variant", default="fp16-base", help="variant id, sent as OpenAI `model`")
    ap.add_argument("--n", type=int, default=20, help="timed requests")
    ap.add_argument("--steps", type=int, default=30)
    ap.add_argument("--size", default="1024x1024")
    ap.add_argument("--concurrency", type=int, default=1, help="see the note in --help about the TRT plane")
    ap.add_argument("--warmup", type=int, default=2, help="discarded warm-up requests (0 to skip)")
    ap.add_argument("--prompt", default=PROMPT)
    ap.add_argument("--label", default="endpoint", help="name for the printout")
    ap.add_argument("--gpu", default="L40S", help="GPU name (for the default rate)")
    ap.add_argument("--price-per-hour", type=float, default=None, help="GPU $/hr (defaults by --gpu)")
    ap.add_argument("--artifact-dir", type=Path, default=HERE / "aiperf-artifacts",
                    help="where AIPerf writes its raw artifacts")
    ap.add_argument("--out", help="write the summary to this JSON (for plot_bench.py)")
    ap.add_argument("--gpu-telemetry", nargs="?", const=AUTO, default=None, metavar="URL",
                    help="scrape GPU telemetry during the run. Bare: derive "
                         "<url>/gpu/metrics from --url. Or pass an explicit DCGM "
                         "exporter URL. Omitted: no telemetry (AIPerf's localhost "
                         "default finds nothing against a remote GPU)")
    ap.add_argument("--timeout", type=float, default=900.0,
                    help="seconds before an attempt is treated as stalled and killed; "
                         "raise it for large runs (default: 900)")
    ap.add_argument("--retries", type=int, default=1,
                    help="retries after a stall or non-zero exit (default: 1)")
    ap.add_argument("--dry-run", action="store_true", help="print the aiperf command and exit")
    args, passthrough = ap.parse_known_args()
    # `-- --header ...` is the documented way to forward flags; argparse hands the
    # bare `--` back as an unknown arg, and aiperf would choke on it.
    passthrough = [arg for arg in passthrough if arg != "--"]
    args.gpu_telemetry = _telemetry_url(args.url, args.gpu_telemetry)

    if not args.dry_run and shutil.which("aiperf") is None:
        sys.exit("aiperf is not on PATH -- install it with:  pip install -r serverless/requirements-bench.txt")

    rate_hr = args.price_per_hour if args.price_per_hour is not None else DEFAULT_RATES.get(args.gpu, 1.95)
    prompts = _write_prompts(
        args.artifact_dir / "prompts.jsonl", args.prompt, args.n + max(args.warmup, 0)
    )
    cmd = _build_command(args, prompts, passthrough)

    print("$ " + " ".join(cmd), flush=True)   # flush: aiperf writes to the tty directly
    if args.dry_run:
        return

    attempts = args.retries + 1
    for attempt in range(1, attempts + 1):
        _clear_exports(args.artifact_dir)
        code = _run(cmd, args.timeout)
        if code == 0:
            break
        reason = (
            f"stalled (no exit after {args.timeout:.0f}s) -- see the known-flake note in --help"
            if code is None else f"exited {code}"
        )
        print(f"\n  attempt {attempt}/{attempts}: aiperf {reason}", flush=True)
        if attempt == attempts:
            sys.exit("aiperf did not produce a result")
        print("  retrying...", flush=True)

    export_path = _find_export(args.artifact_dir)
    export = json.loads(export_path.read_text())
    print(f"\n  read {export_path}")

    payload = _print_report(args, export, rate_hr)
    if args.out:
        Path(args.out).write_text(json.dumps(payload, indent=2))
        print(f"  wrote summary -> {args.out}")


if __name__ == "__main__":
    main()
