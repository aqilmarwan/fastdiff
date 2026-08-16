"""Shared chart styling for the fastdiff benchmark figures.

`plot_bench.py` (Modal vs RunPod) and `plot_three_way.py` (self-hosted vs a
managed API) render different comparisons but are the same chart language: same
neutral ink/grid ramp, same logo chips, same directly-labelled bars, same
de-chromed axes. That styling lived twice, so the two figures could drift apart
on a one-line edit to either.

What is NOT here is each figure's brand palette. `plot_bench` cycles a fallback
list for labels it does not recognise; `plot_three_way` has a fixed three-way
map including Prodia and a single fallback. Those are genuinely different
policies, so each script keeps its own and passes resolved colors in.

Import-time side effect: none. Call `apply_rcparams()` explicitly.
"""

from __future__ import annotations

# Neutral ramp, shared by both figures.
INK = "#111827"
MUTED = "#6b7280"
FAINT = "#9ca3af"
GRID = "#edeff2"

# Logos (RunPod's is icon+wordmark; crop to the cube for a consistent chip).
LOGOS = {"modal": "public/modal-logo-icon.png", "runpod": "public/runpod-logo.png"}
LOGO_CROP = {"runpod": 1280}  # keep the first N px columns (the cube)


def apply_rcparams() -> None:
    """Set the shared font stack and DPI. Call once, after selecting a backend."""
    import matplotlib.pyplot as plt

    plt.rcParams.update({
        "font.family": "sans-serif",
        "font.sans-serif": ["Helvetica Neue", "Helvetica", "Arial", "DejaVu Sans"],
        "figure.dpi": 150,
    })


def load_logo(label: str):
    """Brand logo for a run label, cropped per LOGO_CROP. None when there isn't one
    (Prodia is text-only) or the file is missing, so a figure still renders."""
    import matplotlib.image as mpimg

    path = LOGOS.get(label.lower())
    if not path:
        return None
    try:
        img = mpimg.imread(path)
    except FileNotFoundError:
        return None
    crop = LOGO_CROP.get(label.lower())
    return img[:, :crop] if crop else img


def place_logo(fig, img, x, y, target_in):
    """Place an image centered at figure-fraction (x, y), target_in inches tall."""
    from matplotlib.offsetbox import AnnotationBbox, OffsetImage

    if img is None:
        return
    zoom = (target_in * fig.dpi) / img.shape[0]
    fig.add_artist(AnnotationBbox(
        OffsetImage(img, zoom=zoom), (x, y), xycoords="figure fraction",
        frameon=False, box_alignment=(0.5, 0.5),
    ))


def label_bars(ax, bars, fmt="{:.2f}"):
    """Write each bar's value above it. `h == h` skips NaN (a metric the run did
    not report), which would otherwise annotate the axis with 'nan'."""
    for b in bars:
        h = b.get_height()
        if h == h:
            ax.annotate(fmt.format(h), (b.get_x() + b.get_width() / 2, h),
                        xytext=(0, 4), textcoords="offset points", ha="center", va="bottom",
                        fontsize=10, color=INK, fontweight="bold")


def style(ax, title, ylabel, labelsize=10):
    """De-chrome an axis: left-aligned bold title, horizontal grid only, no box."""
    ax.set_title(title, fontsize=12, color=INK, fontweight="bold", pad=14, loc="left")
    ax.set_ylabel(ylabel, fontsize=9, color=MUTED)
    ax.tick_params(colors=MUTED, labelsize=labelsize, length=0)
    ax.set_axisbelow(True)
    ax.yaxis.grid(True, color=GRID, linewidth=1.2)
    ax.xaxis.grid(False)
    for s in ("top", "right", "left"):
        ax.spines[s].set_visible(False)
    ax.spines["bottom"].set_color(GRID)


def xbrand(ax, labels, colors, n, pad=0.2):
    """Brand-colored x tick labels, one per run, with `pad` of breathing room
    outside the first and last bar."""
    ax.set_xticks(range(n))
    ax.set_xticklabels([lb.capitalize() for lb in labels], fontsize=11.5, fontweight="bold")
    for tick, c in zip(ax.get_xticklabels(), colors):
        tick.set_color(c)
    ax.set_xlim(-0.5 - pad, n - 0.5 + pad)
