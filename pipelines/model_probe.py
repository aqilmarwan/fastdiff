#!/usr/bin/env python3
"""Read a checkpoint's shape, and predict whether FP8 will pay, without a GPU.

Phase 0 of docs/video-engines-prompt.md. Every expensive failure on both FLUX
bring-ups was a shape or a constant that nobody had read, and each one rendered a
plausible image rather than raising. So this module reads, and refuses to guess.

The part worth more than the config dump is `quantised_param_share`. The central
result in docs/fp8-when-it-pays.md is that FP8's payoff is set by what fraction of
the model's *weight* the high-precision keep-list excludes, and that the plan-size
ratio is the signal: 0.82 was a loss, 0.51 was a win. Both numbers needed an ONNX
export and a TensorRT build to find out.

They do not have to. The keep-list is applied by module name, and parameter counts
come off a meta-device model with no weights downloaded at all, so the share can be
computed in seconds and compared against the two architectures whose outcome is
already measured. That turns "build it and see" into a falsifiable prediction made
before the build, which is the only kind worth writing down.

Nothing here imports torch at module scope: the pure functions take rows of
(module name, parameter count, quantisable) so they can be tested on a laptop.
"""
from __future__ import annotations

import re
from typing import Iterable, Sequence

# "transformer_blocks.12.attn.to_q" -> "transformer_blocks.N.attn.to_q", so a
# 60-block model collapses to a readable handful of distinct shapes.
_INDEX = re.compile(r"\.\d+(?=\.|$)")

# ModelOpt's FP8_DEFAULT_CFG quantises linear and convolution *weights*. Norms,
# embeddings, biases and bare nn.Parameter modulation stay in high precision
# whatever the keep-list says, which is why they are counted separately below:
# a model whose modulation is an nn.Parameter rather than a Linear pays nothing to
# keep it safe, and that is exactly the difference between FLUX.1 and FLUX.2.
QUANTISABLE_SUFFIX = "weight"

# Measured outcomes, from docs/fp8-when-it-pays.md. Shares are computed by this
# module from the meta-device models; plan ratios and verdicts are measured on
# real builds. Pinned by pipelines/tests/test_model_probe.py so a later edit that
# changes the share calculation has to argue with the two known answers.
ANCHOR_FLUX1 = {
    "name": "FLUX.1-schnell",
    "plan_ratio": 0.82,          # 19.5 / 23.8 GB, measured
    "quantised_share": 0.814,    # computed by flux_anchors(), pinned here
    "verdict": "FP8 1.53x slower than bf16 on an H200",
}
ANCHOR_FLUX2 = {
    "name": "FLUX.2-dev",
    "plan_ratio": 0.51,          # 33.0 / 64.5 GB, measured
    "quantised_share": 0.975,
    "verdict": "FP8 1.35x faster than bf16 on an H200",
}

# How far a live-computed share may drift from the pinned one before something
# has changed that wants explaining: a diffusers version that renames a module,
# an edit to what counts as quantisable, a checkpoint revision.
ANCHOR_TOLERANCE = 0.02

# Above this share of parameters held out of FP8, the engine is mostly not
# quantised and its latency will say so. docs/fp8-when-it-pays.md identifies this
# as the missing guard: disable_fp8_on_fragile_layers raises when the keep-list
# matches too *little*, but the opposite end is silent and costs performance
# rather than quality, which is why it went unnoticed on FLUX.1 for a whole
# bring-up. The threshold sits between the two measured architectures.
KEEP_LIST_PARAM_WARN = 0.20


def collapse_module_names(names: Iterable[str]) -> list[str]:
    """Collapse numeric indices so a deep model's structure fits on a screen."""
    return sorted({_INDEX.sub(".N", n) for n in names if n})


def matches_keep_list(name: str, exact: Sequence[str] = (),
                      contains: Sequence[str] = ()) -> bool:
    """The same test disable_fp8_on_fragile_layers applies, by name alone.

    Exact versus contains matters and is not a style choice: `proj_out` as a
    substring also catches every block's own proj_out, which is ordinary hot-path
    compute and is the bulk of the model.
    """
    return name in tuple(exact) or any(k in name for k in contains)


def param_rows(model) -> list[tuple[str, str, int, bool]]:
    """(owning module, parameter name, count, is a quantisable weight) per parameter.

    Both names are needed and they are not interchangeable. The keep-list is
    applied to *module* names, because that is what disable_fp8_on_fragile_layers
    iterates. But a bare `nn.Parameter` has no module of its own, so its owner is
    whatever block holds it, and the only place its purpose is written down is the
    parameter's own name. Wan 2.2 carries its modulation exactly that way, as a
    `scale_shift_table` parameter on each block, and reading owners alone reports
    a 14B model as having no modulation at all.

    Works on a meta-device model: numel is shape metadata, not storage, so a 32B
    transformer costs nothing to count.
    """
    import torch.nn as nn

    quantisable_types = (nn.Linear, nn.Conv1d, nn.Conv2d, nn.Conv3d)
    modules = dict(model.named_modules())
    rows: list[tuple[str, str, int, bool]] = []
    for pname, param in model.named_parameters():
        owner, _, leaf = pname.rpartition(".")
        module = modules.get(owner)
        rows.append((owner, pname, param.numel(),
                     isinstance(module, quantisable_types)
                     and leaf == QUANTISABLE_SUFFIX))
    return rows


def _normalise_rows(rows: Iterable) -> Iterable[tuple[str, str, int, bool]]:
    """Accept (module, count, quantisable) or (module, param, count, quantisable).

    The short form is what a test writes when the distinction does not matter.
    """
    for row in rows:
        if len(row) == 4:
            yield row                                  # type: ignore[misc]
        elif len(row) == 3:
            module, count, quantisable = row
            yield module, module, count, quantisable
        else:
            raise ValueError(f"row needs 3 or 4 fields, got {len(row)}: {row!r}")


def collapse_indices(name: str) -> str:
    """`blocks.17.norm1.linear` -> `blocks.N.norm1.linear`.

    Public because the graph-side keep-list in video_engines groups by the same
    key, and two copies of this regex are two chances to group differently.
    """
    return _INDEX.sub(".N", name)


def quantised_param_share(rows: Iterable,
                          exact: Sequence[str] = (),
                          contains: Sequence[str] = ()) -> dict:
    """How much of the model actually ends up in FP8, by parameter count.

    Three buckets, because they have three different causes and only one of them
    is a choice:

      * `quantised`      - linear and conv weights the keep-list did not claim.
      * `kept_by_keeplist` - linear and conv weights held out on purpose. This is
        the number the plan-size ratio reflects, and the one to argue about.
      * `not_quantisable` - norms, embeddings, biases, bare parameters. Nothing to
        decide here; it is what the architecture is.
    """
    total = quantised = kept = unquantisable = 0
    kept_modules: dict[str, int] = {}
    for name, _param, count, is_weight in _normalise_rows(rows):
        total += count
        if not is_weight:
            unquantisable += count
        elif matches_keep_list(name, exact, contains):
            kept += count
            key = collapse_indices(name)
            kept_modules[key] = kept_modules.get(key, 0) + count
        else:
            quantised += count
    if total == 0:
        raise ValueError("no parameters: was the model materialised?")
    return {
        "total_params": total,
        "quantised_params": quantised,
        "kept_by_keeplist_params": kept,
        "not_quantisable_params": unquantisable,
        "quantised_share": quantised / total,
        "kept_by_keeplist_share": kept / total,
        "not_quantisable_share": unquantisable / total,
        "kept_modules": dict(sorted(kept_modules.items(),
                                    key=lambda kv: -kv[1])),
    }


def largest_parameters(rows: Iterable, limit: int = 14) -> dict:
    """Where the weight actually is, grouped by collapsed parameter name.

    A module-shape listing says what exists; this says what it costs. Both FLUX
    bring-ups would have been shorter with it: the entire FP8 result turned on
    `norm1.linear` being 57 matrices of d -> 6d, which is visible here in one
    line and invisible in a name list.
    """
    totals: dict[str, int] = {}
    for _module, name, count, _ in _normalise_rows(rows):
        key = _INDEX.sub(".N", name)
        totals[key] = totals.get(key, 0) + count
    ranked = sorted(totals.items(), key=lambda kv: -kv[1])[:limit]
    return {k: v for k, v in ranked}


def predicted_plan_ratio(quantised_share: float) -> float:
    """FP8 plan bytes over bf16 plan bytes, from the share alone.

    Two bytes per parameter becomes one for the quantised fraction, so the floor
    is `1 - share/2`. It is a floor and not an estimate: a real plan also carries
    scales, fused constants and whatever TensorRT decides to keep in high
    precision, all of which push the ratio up. Both measured ratios sit above
    their floor, so compare bands, not decimals.
    """
    if not 0.0 <= quantised_share <= 1.0:
        raise ValueError(f"share out of range: {quantised_share}")
    return 1.0 - quantised_share / 2.0


def keep_list_warning(report: dict,
                      threshold: float = KEEP_LIST_PARAM_WARN) -> str | None:
    """The guard docs/fp8-when-it-pays.md asks for, stated as a sentence or None."""
    share = report["kept_by_keeplist_share"]
    if share < threshold:
        return None
    worst = list(report["kept_modules"].items())[:3]
    detail = ", ".join(f"{n} ({c / 1e9:.2f}B)" for n, c in worst)
    return (f"keep-list holds {share:.1%} of all parameters out of FP8 "
            f"(threshold {threshold:.0%}); the engine will be mostly unquantised "
            f"and its latency will reflect that on any card. Largest: {detail}")


def fp8_outlook(quantised_share: float, anchors: Sequence[dict]) -> dict:
    """Predict the FP8 verdict by nearest measured architecture, not by formula.

    Deliberately not a fitted curve. Two measured points cannot support one, and a
    decimal would imply precision this method does not have. What it can honestly
    say is which of the two known outcomes the model's share resembles, since
    those outcomes were opposite and their shares are far apart.
    """
    if not anchors:
        raise ValueError("no anchors: compute the FLUX shares in the same run")
    ranked = sorted(anchors,
                    key=lambda a: abs(a["quantised_share"] - quantised_share))
    nearest = ranked[0]
    gap = abs(nearest["quantised_share"] - quantised_share)
    return {
        "quantised_share": quantised_share,
        "predicted_plan_ratio_floor": predicted_plan_ratio(quantised_share),
        "nearest_measured": nearest["name"],
        "share_gap_to_nearest": gap,
        "prediction": nearest["verdict"],
        "confidence": ("the share sits close to a measured architecture"
                       if gap < 0.15 else
                       "the share sits between the measured architectures; "
                       "treat the prediction as untested"),
    }


# --------------------------------------------------------------------------- #
# Everything below needs torch and diffusers, and runs on the meta device: no
# weights are downloaded, only config.json. Imports stay inside the functions so
# the pure logic above remains testable on a laptop.
# --------------------------------------------------------------------------- #

def read_config(repo: str, path: str) -> dict:
    """One config file from the hub. Raises with the path, never returns a guess."""
    import json

    from huggingface_hub import hf_hub_download

    return json.load(open(hf_hub_download(repo_id=repo, filename=path)))


def materialise_from_config(cfg: dict):
    """Build the module its own config names, on the meta device.

    The class comes from `_class_name` rather than from a table here, because a
    table is a place for this repo's idea of a model to drift from the
    checkpoint's. If diffusers does not have the class, that is the answer:
    the installed version cannot serve this checkpoint.
    """
    import diffusers
    import torch

    cls_name = cfg.get("_class_name")
    if not cls_name:
        raise ValueError(f"config has no _class_name: keys {sorted(cfg)[:8]}")
    cls = getattr(diffusers, cls_name, None)
    if cls is None:
        raise RuntimeError(
            f"diffusers {diffusers.__version__} has no {cls_name}; "
            f"this checkpoint needs a newer diffusers")
    clean = {k: v for k, v in cfg.items() if not k.startswith("_")}
    with torch.device("meta"):
        return cls.from_config(clean)


def probe_transformer(repo: str, subfolder: str = "transformer",
                      exact: Sequence[str] = (), contains: Sequence[str] = (),
                      label: str | None = None,
                      scenarios: dict[str, dict] | None = None) -> dict:
    """Parameter count, module shapes and FP8 share for one checkpoint component.

    `scenarios` prices more than one keep-list against the same model, because on
    an architecture whose modulation is a third of its weight the keep-list is
    not a detail to inherit, it is the decision. Holding it out is FLUX.1's
    regime and FP8 loses; quantising it is FLUX.2's and FP8 pays, if quality
    survives. Both numbers before either build.
    """
    cfg = read_config(repo, f"{subfolder}/config.json")
    model = materialise_from_config(cfg)
    rows = param_rows(model)
    report = quantised_param_share(rows, exact=exact, contains=contains)
    report.update({
        "label": label or f"{repo}/{subfolder}",
        "repo": repo,
        "subfolder": subfolder,
        "class": cfg.get("_class_name"),
        "params_b": round(report["total_params"] / 1e9, 2),
        "bf16_gb": round(report["total_params"] * 2 / 1e9, 1),
        "module_shapes": collapse_module_names(
            n for n, _ in model.named_modules()),
        "predicted_plan_ratio_floor": round(
            predicted_plan_ratio(report["quantised_share"]), 3),
        "keep_list_warning": keep_list_warning(report),
        "keep_patterns": {"exact": list(exact), "contains": list(contains)},
        "modulation": modulation_report(rows),
        "largest_parameters": largest_parameters(rows),
    })
    if scenarios:
        priced = {}
        for name, keep in scenarios.items():
            sub_report = quantised_param_share(
                rows, exact=keep.get("exact", ()),
                contains=keep.get("contains", ()))
            priced[name] = {
                "quantised_share": sub_report["quantised_share"],
                "kept_by_keeplist_share": sub_report["kept_by_keeplist_share"],
                "predicted_plan_ratio_floor": round(
                    predicted_plan_ratio(sub_report["quantised_share"]), 3),
                "warning": keep_list_warning(sub_report),
                "kept_modules": dict(list(sub_report["kept_modules"].items())[:6]),
            }
        report["scenarios"] = priced
    return report


def flux_anchors() -> list[dict]:
    """The two measured architectures, probed the same way as the new ones.

    Without this the share numbers below are unanchored: 0.6 means nothing on its
    own. With it, a new model's share can be read against two shares whose build
    outcome is already known and opposite.
    """
    from flux_engines import FLUX1_SCHNELL, FLUX2_DEV

    out = []
    for anchor, repo, spec in (
        (ANCHOR_FLUX1, "black-forest-labs/FLUX.1-schnell", FLUX1_SCHNELL),
        (ANCHOR_FLUX2, "black-forest-labs/FLUX.2-dev", FLUX2_DEV),
    ):
        report = probe_transformer(repo, exact=spec.keep_exact,
                                   contains=spec.keep_contains,
                                   label=anchor["name"])
        live = report["quantised_share"]
        drift = abs(live - anchor["quantised_share"])
        if drift > ANCHOR_TOLERANCE:
            raise RuntimeError(
                f"{anchor['name']}: quantised share is {live:.3f}, pinned at "
                f"{anchor['quantised_share']:.3f} (drift {drift:.3f}). The share "
                f"calculation, the keep-list or the checkpoint has changed; every "
                f"prediction made against this anchor is now unanchored. Work out "
                f"which, then move the pin deliberately.")
        out.append(dict(anchor, quantised_share=live,
                        kept_share=report["kept_by_keeplist_share"],
                        params_b=report["params_b"],
                        predicted_floor=report["predicted_plan_ratio_floor"]))
    return out


# Modules that carry timestep conditioning into a block. Named differently in
# every architecture seen so far -- FLUX.1 `norm1.linear`, FLUX.2
# `*_modulation.linear`, Qwen-Image `img_mod`/`txt_mod`, Wan `modulation` plus a
# `time_projection` -- so match on name tokens rather than a per-model table.
_MOD_TOKENS = frozenset({"mod", "modulation", "ada", "adaln", "adanorm",
                         "modulate"})
_MOD_SUBSTRINGS = ("norm1.linear", "norm1_context.linear", "time_projection",
                   "time_proj", "time_text_embed", "time_guidance_embed",
                   "scale_shift", "scale_shift_table")


def looks_like_modulation(name: str) -> bool:
    tokens = set(re.split(r"[._]", name))
    return bool(tokens & _MOD_TOKENS) or any(s in name for s in _MOD_SUBSTRINGS)


def modulation_report(rows: Iterable) -> dict:
    """Per-block or shared, decided by parameter mass rather than by eye.

    This is the single answer that sets the FP8 prediction. FLUX.1 pays for a
    d -> 6d matrix in all 57 blocks; FLUX.2 pays for three. The difference is
    visible in the module names, but "visible" has already proved insufficient:
    an earlier session scaled FLUX.2's keep-list count by block depth on the
    assumption that modulation was per-block, and the resulting `min_expected`
    fired wrongly against the real 32B model. So count it.

    A module is "per-block" when its name carries an index, since that is what
    multiplies its cost by the depth.
    """
    per_block = shared = total = 0
    per_block_names: dict[str, int] = {}
    shared_names: dict[str, int] = {}
    for _module, name, count, _ in _normalise_rows(rows):
        total += count
        if not looks_like_modulation(name):
            continue
        collapsed = _INDEX.sub(".N", name)
        if collapsed != name:
            per_block += count
            per_block_names[collapsed] = per_block_names.get(collapsed, 0) + count
        else:
            shared += count
            shared_names[collapsed] = shared_names.get(collapsed, 0) + count
    found = per_block + shared
    if total == 0:
        raise ValueError("no parameters: was the model materialised?")
    if found == 0:
        regime = "none-found"
    elif per_block > 4 * shared:
        regime = "per-block"
    elif shared > 4 * per_block:
        regime = "shared"
    else:
        regime = "mixed"
    return {
        "regime": regime,
        "modulation_share_of_total": found / total,
        "per_block_params": per_block,
        "shared_params": shared,
        "per_block_modules": dict(sorted(per_block_names.items(),
                                         key=lambda kv: -kv[1])),
        "shared_modules": dict(sorted(shared_names.items(),
                                      key=lambda kv: -kv[1])),
        "fp8_reading": {
            "per-block": "FLUX.1's regime: keeping modulation in high precision "
                         "costs a large share of the weights, so FP8 is likely "
                         "to lose. Measure the share before committing.",
            "shared": "FLUX.2's regime: keeping modulation in high precision is "
                      "nearly free, so FP8 is likely to pay.",
            "mixed": "both, so neither measured architecture is a guide. The "
                     "parameter share decides it.",
            "none-found": "no modulation modules matched: either the names are "
                          "unlike anything seen so far, or conditioning arrives "
                          "another way. Read the forward pass before predicting.",
        }[regime],
    }


# --------------------------------------------------------------------------
# Mixture-of-experts timestep split
#
# Wan 2.2 picks between two 14.29B experts on the timestep: `transformer` above
# the boundary, `transformer_2` below it. How much work each engine does decides
# whether both must be quantised, whether both must be resident, and whether a
# single-engine weight swap is worth its cost.
#
# docs/wan22-architecture.md predicted "about 5 steps of 40", 12% of the work,
# by reading the boundary straight off the timestep axis. That is the answer for
# an unshifted schedule, and no video model uses one. The flow shift pushes every
# sigma up, so far more steps land above the boundary: the measured split at 8
# steps was 3 high-noise steps, not 1.

def high_noise_sigma_threshold(boundary_ratio: float, shift: float) -> float:
    """The *unshifted* sigma above which the high-noise expert is selected.

    The scheduler shifts each sigma by `s*x / (1 + (s-1)*x)` before scaling it to
    a timestep, so the expert boundary `b` in shifted space corresponds to

        s*x / (1 + (s-1)*x) >= b   <=>   x >= b / (s - b*(s-1))

    The denominator is `s*(1-b) + b`, positive for every `b < 1` and `s >= 1`, so
    the threshold is always well defined. At `s = 1` it collapses to `b` itself,
    which is exactly the prediction the architecture doc got wrong.
    """
    if not 0.0 < boundary_ratio < 1.0:
        raise ValueError(f"boundary_ratio must be in (0, 1), got {boundary_ratio}")
    if shift < 1.0:
        raise ValueError(f"shift must be >= 1, got {shift}")
    return boundary_ratio / (shift - boundary_ratio * (shift - 1.0))


def high_noise_step_share(boundary_ratio: float, shift: float) -> float:
    """The fraction of the trajectory the high-noise expert owns.

    Unshifted sigmas are spread evenly over (0, 1], so the share above the
    threshold is one minus the threshold. This is the continuous limit; a short
    schedule lands on a coarse grid and can round either way, which is why
    `expert_step_split` counts the real grid rather than scaling this.
    """
    return 1.0 - high_noise_sigma_threshold(boundary_ratio, shift)


def flow_sigmas(steps: int, shift: float, num_train_timesteps: int = 1000):
    """The scheduler's own sigma schedule, reproduced from config alone.

    Mirrors UniPCMultistepScheduler with `use_flow_sigmas` and
    `use_dynamic_shifting: false`, which is what Wan 2.2's scheduler config
    selects. Reproducing it here means the expert split is checkable without a
    GPU, a checkpoint, or diffusers installed.

    Verified against the live scheduler at 40 steps and shift 3.0: the sigmas
    agree to 1.0e-6, which is float32 resolution.
    """
    import numpy as np

    if steps < 1:
        raise ValueError(f"steps must be >= 1, got {steps}")
    if shift < 1.0:
        raise ValueError(f"shift must be >= 1, got {shift}")
    raw = np.linspace(1.0, 1.0 / num_train_timesteps, steps + 1)[:-1]
    return shift * raw / (1.0 + (shift - 1.0) * raw)


def flow_timesteps(steps: int, shift: float, num_train_timesteps: int = 1000):
    """The integer timesteps the pipeline actually compares against the boundary.

    This is not cosmetic rounding. `WanPipeline.__call__` selects the expert with

        boundary_timestep = boundary_ratio * num_train_timesteps
        if boundary_timestep is None or t >= boundary_timestep:   # high noise

    where `t` comes from `scheduler.timesteps`, which are **integers**. At 40
    steps the ladder runs 999, 991, 982, ... 887, 875, 861, and that 875 is the
    boundary exactly, so it selects the high-noise expert. In continuous sigma
    space the same step is 874.635 and falls the other way.

    Comparing in sigma space cost one step out of 40 and was only caught by
    rendering at a second step count: 8 steps put no step near the boundary, so
    it agreed, and 40 steps disagreed by exactly the rounding.
    """
    import numpy as np

    # Truncation, not rounding. Checked against the live scheduler at 40 steps:
    # truncation reproduces all 40 timesteps (bar index 0, where sigma is 1.0 in
    # exact arithmetic and 0.99999899 in the scheduler's float32, giving 1000
    # against 999 - far above any boundary). Rounding disagrees at 9 of the
    # first 16, including the boundary step itself.
    return np.trunc(flow_sigmas(steps, shift, num_train_timesteps)
                    * num_train_timesteps)


def expert_step_split(steps: int, boundary_ratio: float, shift: float,
                      num_train_timesteps: int = 1000) -> dict:
    """How many steps each expert runs, and how many forward calls that is.

    Calls are double the steps under true CFG, which both video models use: the
    conditional and unconditional passes are separate batch-1 forwards, so an
    8-step render makes 16 transformer calls. That is the number a timing log
    shows, so it is the number this reports.
    """
    timesteps = flow_timesteps(steps, shift, num_train_timesteps)
    boundary = boundary_ratio * num_train_timesteps
    high = int((timesteps >= boundary).sum())
    return {
        "steps": steps,
        "shift": shift,
        "boundary_timestep": boundary,
        "boundary_ratio": boundary_ratio,
        "high_noise_steps": high,
        "low_noise_steps": steps - high,
        "high_noise_share": high / steps,
        "high_noise_calls_cfg": 2 * high,
        "low_noise_calls_cfg": 2 * (steps - high),
        "continuous_share": high_noise_step_share(boundary_ratio, shift),
        "unshifted_share": high_noise_step_share(boundary_ratio, 1.0),
    }


# --------------------------------------------------------------------------
# Where the time actually goes: FLOPs against measured latency
#
# Phase 2 measured Wan 2.2 delivering the same five seconds 3.69x faster than
# HunyuanVideo 1.5 while running a larger transformer. Sequence length does not
# explain it (1.48x) and parameter count points the other way. Before chasing
# architecture, price the arithmetic: if the FLOPs are comparable and the
# latency is not, the gap is efficiency, which is a different problem with
# different fixes.

H200_BF16_TFLOPS = 990.0  #: dense bf16 peak, NVIDIA's figure, no sparsity


def transformer_flops(tokens: int, dim: int, layers: int, ffn_dim: int,
                      streams: int = 1, extra_proj_per_layer: int = 0) -> dict:
    """Forward FLOPs for one transformer call, split into linear and attention.

    Counts a multiply-add as 2 FLOPs. Only the **video** stream is counted
    against `tokens`: a second text stream, and cross-attention's key and value
    projections, run over a few hundred conditioning tokens and round to nothing
    beside 75,600.

    `extra_proj_per_layer` is for cross-attention's query and output projections,
    which do run per video token. `streams` is for double-stream (MMDiT) blocks
    where the video half carries its own attention and feed-forward.

    Deliberately omits layer norms, modulation, RoPE and the patch embedder.
    Modulation is the largest of these and is genuinely free per token - it maps
    one conditioning vector per block, not one per token, which is why
    HunyuanVideo 1.5 can hold 32.85% of its parameters in modulation and still
    apply only 2.72B of 8.33B to each video token.
    """
    for name, value in (("tokens", tokens), ("dim", dim), ("layers", layers),
                        ("ffn_dim", ffn_dim)):
        if value < 1:
            raise ValueError(f"{name} must be >= 1, got {value}")
    attn_proj = 4 * dim * dim                      # q, k, v, out
    ffn = 2 * dim * ffn_dim                        # up and down
    per_layer = streams * (attn_proj + ffn) + extra_proj_per_layer * dim * dim
    linear = 2 * tokens * layers * per_layer
    # QK^T and (softmax)V, each 2 * seq^2 * dim of multiply-adds.
    attention = 2 * 2 * layers * tokens * tokens * dim
    return {"tokens": tokens, "linear": float(linear),
            "attention": float(attention), "total": float(linear + attention),
            "params_per_token": float(layers * per_layer),
            "attention_share": attention / (linear + attention)}


def achieved_tflops(flops: float, seconds: float,
                    peak_tflops: float = H200_BF16_TFLOPS) -> dict:
    """What fraction of the card a measured call actually used.

    The number that matters when two models with comparable arithmetic have
    very different latency: it separates "this model does more work" from "this
    model uses the hardware worse", and only the second is cheaply fixable.
    """
    if seconds <= 0:
        raise ValueError(f"seconds must be positive, got {seconds}")
    achieved = flops / seconds / 1e12
    return {"achieved_tflops": achieved, "peak_tflops": peak_tflops,
            "utilisation": achieved / peak_tflops}
