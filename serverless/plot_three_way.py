#!/usr/bin/env python3
"""Fair 3-way comparison: self-hosted fastdiff (Modal, RunPod) vs a managed API (Prodia).

Prodia is a black box - there is no server/denoise breakdown - so the only *honest*
shared axes are end-to-end wall latency, cost per image, and reliability (success
rate). This deliberately does NOT compare fastdiff's 2.7s GPU-denoise against
Prodia's end-to-end number; that would be apples-to-oranges. All three run the same
task: base SDXL, 30 steps, 1024x1024.

    python3 serverless/plot_three_way.py \
        --in serverless/modal.json serverless/runpod.json serverless/prodia.json \
        --out public/managed-vs-selfhosted.png
"""

from __future__ import annotations

import argparse
import json

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from plotstyle import (FAINT, INK, MUTED, apply_rcparams, label_bars, load_logo,
                       place_logo, style, xbrand)

# Fixed three-way palette. Unlike plot_bench.py there is no fallback cycle: this
# figure compares these three named platforms and nothing else.
BRAND = {"modal": "#16a34a", "runpod": "#7c3aed", "prodia": "#ea580c"}

# This figure's axes carry slightly larger tick labels and tighter bar padding
# than plot_bench.py's denser 2x2 grid.
TICK_SIZE = 10.5
XPAD = 0.1

apply_rcparams()


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--in", dest="inputs", nargs="+", required=True)
    ap.add_argument("--out", default="public/managed-vs-selfhosted.png")
    args = ap.parse_args()

    runs = [json.load(open(p)) for p in args.inputs]
    labels = [r["label"] for r in runs]
    colors = [BRAND.get(lb.lower(), "#0891b2") for lb in labels]
    n = len(runs)
    xs = list(range(n))
    steps = runs[0].get("steps", 30)

    fig = plt.figure(figsize=(15, 6.2))
    fig.patch.set_facecolor("white")
    fig.text(0.045, 0.94, "fastdiff", fontsize=24, fontweight="bold", color=INK, va="center")
    fig.text(0.152, 0.945, "self-hosted vs managed API", fontsize=10.5, color=MUTED, va="center")
    fig.text(0.045, 0.90, f"base SDXL  ·  {steps} steps  ·  1024x1024  ·  same task, same client  ·  end-to-end",
             fontsize=10.5, color=FAINT, va="center")
    # logo legend (self-hosted have logos; Prodia is text)
    lx = 0.60
    for i, r in enumerate(runs):
        img = load_logo(r["label"])
        # With a logo the wordmark sits beside it; without one (Prodia) the text
        # takes the logo's slot so the legend stays evenly spaced.
        place_logo(fig, img, lx, 0.935, target_in=0.26)
        fig.text(lx + (0.022 if img is not None else 0.0), 0.935,
                 r["label"].capitalize(), fontsize=12.5, fontweight="bold",
                 color=colors[i], va="center", ha="left")
        lx += 0.13

    gs = fig.add_gridspec(1, 3, left=0.045, right=0.985, top=0.80, bottom=0.16, wspace=0.22)

    # -- Panel 1: end-to-end wall latency (p50 / p95) -------------------------
    ax = fig.add_subplot(gs[0, 0])
    pcts = ["p50", "p95"]
    w = 0.72 / n
    for i, r in enumerate(runs):
        s = r["summary"]["wall_s"]
        vals = [s.get(p, float("nan")) for p in pcts]
        label_bars(ax, ax.bar([j + i * w - 0.36 + w / 2 for j in range(len(pcts))], vals, w * 0.88,
                              color=colors[i], edgecolor="white", linewidth=1.5, zorder=3), "{:.1f}")
    ax.set_xticks(range(len(pcts)))
    ax.set_xticklabels([p.upper() for p in pcts], fontsize=11, color=MUTED)
    style(ax, "End-to-end latency", "seconds / image", labelsize=TICK_SIZE)

    # -- Panel 2: cost per 1000 images ----------------------------------------
    ax = fig.add_subplot(gs[0, 1])
    cost = [r["cost"].get("per_1000_p50", float("nan")) for r in runs]
    label_bars(ax, ax.bar(xs, cost, 0.5, color=colors, edgecolor="white", linewidth=1.5, zorder=3), "${:.2f}")
    xbrand(ax, labels, colors, n, pad=XPAD)
    style(ax, "Cost per 1000 images", "USD / 1000 images", labelsize=TICK_SIZE)
    ax.margins(y=0.20)

    # -- Panel 3: reliability (success rate) ----------------------------------
    ax = fig.add_subplot(gs[0, 2])
    rate = [r.get("success_rate", 1.0) * 100 for r in runs]
    label_bars(ax, ax.bar(xs, rate, 0.5, color=colors, edgecolor="white", linewidth=1.5, zorder=3), "{:.0f}%")
    xbrand(ax, labels, colors, n, pad=XPAD)
    style(ax, "Reliability  ·  success rate", "% of requests succeeded", labelsize=TICK_SIZE)
    ax.set_ylim(0, 108)

    fig.text(0.045, 0.045,
             "Fair-comparison notes:  server-side denoise is a black box for Prodia, so only end-to-end latency is compared "
             "(fastdiff's own GPU denoise is ~2.7s).  Prodia cost is a $0.001/image estimate (SDXL unlisted).  "
             "Prodia latency is bimodal (~2.7s hit / ~13s queued); self-hosted is a warm dedicated L40S.",
             fontsize=8.5, color=FAINT, va="center")

    fig.savefig(args.out, dpi=150, facecolor="white", bbox_inches="tight", pad_inches=0.3)
    print(f"wrote {args.out}  ({', '.join(labels)})")


if __name__ == "__main__":
    main()
