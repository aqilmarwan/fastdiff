"""Score rendered clips against each other, on CPU, where they already live.

Phase 2 of docs/video-engines-prompt.md produces the number Phase 1 could only
simulate: **the measured noise floor**. Repeated bf16 runs of the same prompt and
seed do not produce the same clip, because attention kernels and tiled VAE decode
are not bit-deterministic, and until that spread is bounded no FP8 quality claim
means anything. Both FLUX catalogs made theirs without one.

This runs in a CPU container against the clips volume rather than downloading
several hundred megabytes of PNGs, and it is the same entry point a Phase 4
comparison will use: reference runs in, candidate in, verdict out.

    modal run serverless/modal_video_score.py::measure_noise_floor --tag floor720
    modal run serverless/modal_video_score.py::compare --reference-tag floor720 \\
        --candidate-tag shift7
"""

from __future__ import annotations

import modal

app = modal.App("fastdiff-video-score")

clips = modal.Volume.from_name("fastdiff-video-clips", create_if_missing=True)

# CPU only, and deliberately small: the harness is numpy plus an optical flow
# estimator. Keeping it off the GPU image means a scoring pass costs cents and
# can be rerun as often as the question changes.
score_image = (
    modal.Image.debian_slim(python_version="3.12")
    .apt_install("libgl1", "libglib2.0-0")
    .pip_install("numpy", "pillow>=10.3", "opencv-python-headless")
    .env({"PYTHONPATH": "/root/inference"})
    .add_local_dir("inference", "/root/inference", copy=True)
)


def _runs_under(root: str) -> list[str]:
    """Every runN directory under a tag, in order."""
    from pathlib import Path

    base = Path(root)
    if not base.is_dir():
        raise FileNotFoundError(f"no clips at {root}")
    runs = sorted((p for p in base.iterdir() if p.is_dir()
                   and p.name.startswith("run")),
                  key=lambda p: int(p.name[3:]))
    if not runs:
        raise FileNotFoundError(f"no runN directories under {root}")
    return [str(p) for p in runs]


@app.function(image=score_image, volumes={"/clips": clips}, memory=32_000,
              timeout=3600)
def measure_noise_floor(tag: str = "floor720", model: str = "hunyuan",
                        flow: str = "farneback", prompt: str = "",
                        limit: int | None = None, run: int | None = None) -> dict:
    """The spread across repeated identical runs: the floor every later claim clears.

    Needs four runs, not two. A two-run spread estimate is so wide that clean
    reruns fail, and pixel delta is measured against the first run so n runs give
    only n-1 samples of it. See video_score.reference_profile.

    `tag` may be a comma-separated list, in which case one run from each tag is
    used instead of every run from one. That is the difference between a
    within-container floor and a **cross-container** floor, and for Wan 2.2 they
    are not the same number: four runs in one process are byte-identical, and
    the same config rendered from a separate `modal run` is not. The
    cross-container floor is the one an FP8 comparison has to clear, because an
    FP8 candidate is never built in the same process as its bf16 reference.

        modal run serverless/modal_video_score.py::measure_noise_floor \
            --model wan --tag floor720,floor720b,floor720c,floor720d --run 0
    """
    import json
    import sys

    sys.path.insert(0, "/root/inference")
    from video_backends import resolve_flow, score_clip_file
    from video_score import SCORING_PROMPTS, reference_profile

    tags = [t.strip() for t in tag.split(",") if t.strip()]
    root = f"/clips/{model}/{tags[0]}"
    if len(tags) > 1:
        if run is None:
            run = 0
        runs = [f"/clips/{model}/{t}/run{run}" for t in tags]
        print(f"[score] cross-container: run{run} of {len(tags)} tags",
              flush=True)
    else:
        runs = _runs_under(root)
    print(f"[score] {len(runs)} runs under {root}", flush=True)
    prompt = prompt or SCORING_PROMPTS[0]
    estimator = resolve_flow(flow)

    reports = [score_clip_file(runs[0], prompt, flow=estimator, limit=limit)]
    for path in runs[1:]:
        reports.append(score_clip_file(path, prompt, flow=estimator,
                                       reference=runs[0], limit=limit))
    for path, report in zip(runs, reports):
        print(f"[score] {path}: "
              f"{json.dumps({k: v for k, v in report.items() if k != 'backends'})}",
              flush=True)

    expected, tolerance = reference_profile(reports)
    out = {"tag": tag, "tags": tags, "model": model, "runs": len(runs),
           "cross_container": len(tags) > 1, "prompt": prompt,
           "flow": flow, "expected": expected, "tolerance": tolerance,
           "per_run": reports}
    # The relative width is what makes the floor interpretable: a tolerance of
    # 0.02 means nothing until you know whether the metric sits at 0.1 or at 10.
    out["relative_tolerance"] = {
        k: (tolerance[k] / abs(expected[k]) if expected.get(k) else None)
        for k in tolerance}
    name = "cross_container_floor" if len(tags) > 1 else "noise_floor"
    with open(f"{root}/{name}.json", "w") as fh:
        json.dump(out, fh, indent=2, default=str)
    clips.commit()
    print(f"\n[score] === NOISE FLOOR ({len(runs)} runs) ===", flush=True)
    for name in sorted(tolerance):
        rel = out["relative_tolerance"][name]
        print(f"[score]   {name:22s} {expected[name]:12.4f} "
              f"+/- {tolerance[name]:.4f}"
              + (f"  ({100 * rel:.2f}%)" if rel is not None else ""), flush=True)
    return out


@app.function(image=score_image, volumes={"/clips": clips}, memory=32_000,
              timeout=3600)
def measure_tolerance(reference_tag: str = "floor720",
                      benchmark_tag: str = "tile720", model: str = "hunyuan",
                      benchmark_run: int = 0, flow: str = "farneback",
                      prompt: str = "", limit: int | None = None) -> dict:
    """Set the gate's tolerance from a change that is known not to matter.

    `measure_noise_floor` came back exactly zero: four bf16 runs of Hunyuan 1.5
    are byte-identical. A zero tolerance would fail a candidate differing in one
    bit, so the floor has to come from a second measurement - the same prompt and
    seed rendered with VAE tiling on, a memory optimisation that changes the
    decoder's arithmetic and claims nothing about quality.

        modal run serverless/modal_video_score.py::measure_tolerance \
            --reference-tag floor720 --benchmark-tag tile720
    """
    import json
    import sys

    sys.path.insert(0, "/root/inference")
    from video_backends import resolve_flow, score_clip_file
    from video_score import SCORING_PROMPTS, reference_profile, widen_floor

    ref_root = f"/clips/{model}/{reference_tag}"
    runs = _runs_under(ref_root)
    prompt = prompt or SCORING_PROMPTS[0]
    estimator = resolve_flow(flow)

    reports = [score_clip_file(runs[0], prompt, flow=estimator, limit=limit)]
    reports += [score_clip_file(p, prompt, flow=estimator, reference=runs[0],
                                limit=limit) for p in runs[1:]]
    expected, measured = reference_profile(reports)

    bench_path = f"/clips/{model}/{benchmark_tag}/run{benchmark_run}"
    benchmark = score_clip_file(bench_path, prompt, flow=estimator,
                                reference=runs[0], limit=limit)
    widened, applied = widen_floor(measured, expected, benchmark,
                                   label=f"{benchmark_tag} against {reference_tag}")

    out = {"reference_tag": reference_tag, "benchmark_tag": benchmark_tag,
           "reference_runs": len(runs), "expected": expected,
           "measured_floor": measured, "benchmark": benchmark,
           "tolerance": widened, "widened_by": applied}
    with open(f"{ref_root}/tolerance.json", "w") as fh:
        json.dump(out, fh, indent=2, default=str)
    clips.commit()
    print(f"\n[score] === TOLERANCE from {benchmark_tag} ===", flush=True)
    for name in sorted(widened):
        base = expected.get(name)
        rel = (widened[name] / abs(base)) if base else None
        print(f"[score]   {name:22s} +/- {widened[name]:.4f}"
              + (f"  ({100 * rel:.2f}% of {base:.4f})" if rel else ""),
              flush=True)
    return out


@app.function(image=score_image, volumes={"/clips": clips}, memory=32_000,
              timeout=3600)
def compare(reference_tag: str = "floor720", candidate_tag: str = "shift7",
            model: str = "hunyuan", candidate_run: int = 0,
            flow: str = "farneback", prompt: str = "",
            limit: int | None = None) -> dict:
    """Judge a candidate clip against a reference tag's measured profile."""
    import json
    import sys

    sys.path.insert(0, "/root/inference")
    from video_backends import resolve_flow, score_clip_file
    from video_score import SCORING_PROMPTS, judge, reference_profile

    ref_root = f"/clips/{model}/{reference_tag}"
    runs = _runs_under(ref_root)
    prompt = prompt or SCORING_PROMPTS[0]
    estimator = resolve_flow(flow)

    reports = [score_clip_file(runs[0], prompt, flow=estimator, limit=limit)]
    reports += [score_clip_file(p, prompt, flow=estimator, reference=runs[0],
                                limit=limit) for p in runs[1:]]
    expected, tolerance = reference_profile(reports)

    candidate_path = f"/clips/{model}/{candidate_tag}/run{candidate_run}"
    candidate = score_clip_file(candidate_path, prompt, flow=estimator,
                                reference=runs[0], limit=limit)
    verdict = judge(expected, candidate, tolerance)

    out = {"reference_tag": reference_tag, "candidate_tag": candidate_tag,
           "reference_runs": len(runs), "expected": expected,
           "tolerance": tolerance, "candidate": candidate,
           "passed": verdict.passed, "summary": verdict.summary(),
           "worse": verdict.worse, "better": verdict.better,
           "inside_noise": verdict.inside_noise,
           "unfloored": verdict.unfloored}
    print(f"\n[score] === {candidate_tag} against {reference_tag} ===",
          flush=True)
    print(json.dumps(out, indent=2, default=str)[:4000], flush=True)
    print(f"\n[score] {verdict.summary()}", flush=True)
    return out


@app.function(image=score_image, volumes={"/clips": clips}, memory=32_000,
              timeout=3600)
def diff_clips(reference: str = "hunyuan/smoke/run0",
               candidate: str = "hunyuan/masktrim/run0",
               flow: str = "farneback", prompt: str = "",
               limit: int | None = None) -> dict:
    """Two clips, every metric, no tolerance and no verdict.

    `compare` needs four reference runs to build a floor, which is right when
    the question is "did this regress". It is in the way when the question is
    "how far apart are these two", as it is for an optimisation that changes
    the arithmetic and must be shown not to change the picture.
    """
    import json
    import sys

    sys.path.insert(0, "/root/inference")
    from video_backends import resolve_flow, score_clip_file
    from video_score import METRICS, SCORING_PROMPTS

    prompt = prompt or SCORING_PROMPTS[0]
    estimator = resolve_flow(flow)
    ref_path, cand_path = f"/clips/{reference}", f"/clips/{candidate}"
    ref = score_clip_file(ref_path, prompt, flow=estimator, limit=limit)
    cand = score_clip_file(cand_path, prompt, flow=estimator,
                           reference=ref_path, limit=limit)

    deltas = {}
    for name in METRICS:
        if name in ref and name in cand:
            base = ref[name]
            deltas[name] = {
                "reference": base, "candidate": cand[name],
                "delta": cand[name] - base,
                "relative": (cand[name] - base) / abs(base) if base else None}
    out = {"reference": reference, "candidate": candidate,
           "pixel_delta": cand.get("pixel_delta"), "metrics": deltas}
    print(f"\n[diff] {candidate} against {reference}", flush=True)
    print(f"[diff]   pixel_delta {cand.get('pixel_delta'):.4f} of 255 "
          f"({100 * cand.get('pixel_delta', 0) / 255:.3f}%)", flush=True)
    for name, row in sorted(deltas.items()):
        rel = row["relative"]
        print(f"[diff]   {name:22s} {row['reference']:10.4f} -> "
              f"{row['candidate']:10.4f}  {row['delta']:+.4f}"
              + (f"  ({100 * rel:+.2f}%)" if rel is not None else ""),
              flush=True)
    print(json.dumps(out, indent=2, default=str)[:2000], flush=True)
    return out


@app.function(image=score_image, volumes={"/clips": clips}, memory=32_000,
              timeout=3600)
def check_determinism(tags: str = "floor720,floor720b", model: str = "hunyuan",
                      limit: int | None = None) -> dict:
    """Do these renders produce the same pixels? Across runs and across containers.

    The noise floor came back exactly zero on both video models, which is the
    foundation every FP8 quality claim here stands on: if bf16 is reproducible,
    a difference in an FP8 candidate is the quantisation and nothing else.

    A set of runs inside one `render` call shares a process, so matching digests
    there only prove the model is deterministic given a warmed-up container -
    kernel autotuning picks an algorithm once and every later run inherits it.
    Passing two tags rendered by separate `modal run` invocations compares
    across containers, which is the claim that actually matters, because an FP8
    candidate will always be built and run in a different process from its bf16
    reference.

        modal run serverless/modal_video_score.py::check_determinism \
            --tags floor720,floor720b --model wan
    """
    import json
    import sys

    sys.path.insert(0, "/root/inference")
    from video_backends import clip_digest

    wanted = [t.strip() for t in tags.split(",") if t.strip()]
    digests: dict[str, list[dict]] = {}
    for tag in wanted:
        digests[tag] = [clip_digest(run, limit=limit)
                        for run in _runs_under(f"/clips/{model}/{tag}")]
        for row in digests[tag]:
            print(f"[det] {row['path']}: {row['frames']} frames "
                  f"{row['sha256'][:16]}", flush=True)

    flat = [row for rows in digests.values() for row in rows]
    distinct = sorted({row["sha256"] for row in flat})
    within = {tag: len({r["sha256"] for r in rows}) == 1
              for tag, rows in digests.items() if len(rows) > 1}
    across = len(distinct) == 1 and len(wanted) > 1

    out = {"model": model, "tags": wanted, "clips": len(flat),
           "distinct_digests": len(distinct),
           "deterministic_within_container": within,
           "deterministic_across_containers": across,
           "digests": digests}
    print(f"\n[det] {len(distinct)} distinct digest(s) across {len(flat)} clips",
          flush=True)
    for tag, ok in within.items():
        print(f"[det]   within {tag}: {'identical' if ok else 'DIFFERS'}",
              flush=True)
    if len(wanted) > 1:
        print(f"[det]   across containers: "
              f"{'identical' if across else 'DIFFERS'}", flush=True)
    print(json.dumps({k: v for k, v in out.items() if k != "digests"},
                     indent=2), flush=True)
    return out


@app.function(image=score_image, volumes={"/clips": clips}, memory=32_000,
              timeout=3600)
def paired_metrics(tag_a: str = "seeds-masked", tag_b: str = "seeds-trim",
                   model: str = "hunyuan", flow: str = "farneback",
                   prompt: str = "", limit: int | None = None) -> dict:
    """Two tags rendered over the same seeds, compared per seed.

    A single pair of clips cannot tell a systematic change from one draw of a
    chaotic process. Rendering the same N seeds both ways and pairing them can:
    if an optimisation makes clips stiller, every pair moves the same way, and
    if it merely moves them, the signs scatter.

    Reports the per-seed deltas, how many went each way, and a paired t
    statistic, because "all six moved down" and "they averaged down" are
    different claims and only the first is evidence.
    """
    import json
    import sys

    import numpy as np

    sys.path.insert(0, "/root/inference")
    from video_backends import resolve_flow, score_clip_file
    from video_score import METRICS, SCORING_PROMPTS

    prompt = prompt or SCORING_PROMPTS[0]
    estimator = resolve_flow(flow)
    runs_a = _runs_under(f"/clips/{model}/{tag_a}")
    runs_b = _runs_under(f"/clips/{model}/{tag_b}")
    if len(runs_a) != len(runs_b):
        raise ValueError(f"{tag_a} has {len(runs_a)} runs and {tag_b} has "
                         f"{len(runs_b)}; pairing needs the same seeds")

    scored_a = [score_clip_file(r, prompt, flow=estimator, limit=limit)
                for r in runs_a]
    scored_b = [score_clip_file(r, prompt, flow=estimator, limit=limit)
                for r in runs_b]

    out: dict = {"tag_a": tag_a, "tag_b": tag_b, "pairs": len(runs_a),
                 "metrics": {}}
    print(f"\n[paired] {len(runs_a)} seeds, {tag_b} against {tag_a}", flush=True)
    for name in METRICS:
        pairs = [(a[name], b[name]) for a, b in zip(scored_a, scored_b)
                 if name in a and name in b
                 and not (np.isnan(a[name]) or np.isnan(b[name]))]
        if len(pairs) < 2:
            continue
        deltas = np.array([b - a for a, b in pairs], dtype=float)
        down = int((deltas < 0).sum())
        spread = float(deltas.std(ddof=1))
        # Paired t: is the mean delta distinguishable from zero given how much
        # the deltas themselves scatter?
        t = (float(deltas.mean()) / (spread / np.sqrt(len(deltas)))
             if spread > 0 else None)
        row = {"n": len(deltas), "mean_delta": float(deltas.mean()),
               "std_delta": spread, "down": down, "up": len(deltas) - down,
               "t": t, "deltas": deltas.round(4).tolist(),
               "mean_relative": float(
                   deltas.mean() / np.mean([a for a, _ in pairs]))
               if np.mean([a for a, _ in pairs]) else None}
        out["metrics"][name] = row
        rel = row["mean_relative"]
        print(f"[paired]   {name:22s} mean {row['mean_delta']:+9.4f}"
              + (f" ({100 * rel:+6.2f}%)" if rel is not None else "")
              + f"  {down} down / {len(deltas) - down} up"
              + (f"  t={t:+.2f}" if t is not None else ""), flush=True)
    print(json.dumps(out, indent=2, default=str)[:3000], flush=True)
    return out


@app.function(image=score_image, volumes={"/clips": clips}, timeout=600)
def list_clips() -> dict:
    """What has been rendered, so a scoring pass does not guess at tags."""
    import json
    from pathlib import Path

    out: dict = {}
    base = Path("/clips")
    for model_dir in sorted(p for p in base.iterdir() if p.is_dir()):
        for tag_dir in sorted(p for p in model_dir.iterdir() if p.is_dir()):
            runs = sorted(p.name for p in tag_dir.iterdir()
                          if p.is_dir() and p.name.startswith("run"))
            frames = {r: len(list((tag_dir / r).glob("*.png"))) for r in runs}
            meta = tag_dir / "meta.json"
            info = json.load(open(meta)) if meta.exists() else {}
            out[f"{model_dir.name}/{tag_dir.name}"] = {
                "runs": frames,
                "steps": info.get("steps"), "shift": info.get("shift"),
                "size": f"{info.get('width')}x{info.get('height')}",
                "frames": info.get("frames"),
            }
            print(f"[clips] {model_dir.name}/{tag_dir.name}: {frames}, "
                  f"{info.get('width')}x{info.get('height')}, "
                  f"{info.get('steps')} steps, shift {info.get('shift')}",
                  flush=True)
    return out
