"""HunyuanVideo 1.5 engine builds on Modal. Phase 0: read, do not assume.

The counterweight to Wan 2.2 in docs/video-engines-prompt.md, chosen for a
property that sounds unambitious and is not: at roughly 8B it is the only
top-tier video model whose transformer, 3D VAE and text encoder plausibly share
one H200 *with TensorRT build workspace left over*. The FLUX.2 FP8 export OOMed
an H200 twice and had to be traced on CPU; a model a quarter that size keeps the
loop in hours.

It is also the architectural contrast. Wan 2.2 carries its modulation as a bare
per-block parameter plus one shared projection, which puts it in FLUX.2's regime
where FP8 pays. If Hunyuan's modulation is per-block Linear layers, as
Qwen-Image's `img_mod`/`txt_mod` are, it sits in FLUX.1's regime where FP8 lost.
One model from each regime is a test of the rule in
docs/fp8-when-it-pays.md; two from the same regime would only confirm it.

Licence: Tencent Community, commercial use under 100M MAU. Usable, but it is a
condition, and conditions belong in the repo rather than in someone's memory.

    modal run serverless/modal_hunyuan_build.py::hunyuan_config
    modal run serverless/modal_hunyuan_build.py::inspect_hunyuan_pipeline
"""

from __future__ import annotations

import modal

app = modal.App("fastdiff-hunyuan-build")

hf_cache = modal.Volume.from_name("fastdiff-hunyuan-hf-cache",
                                  create_if_missing=True)

probe_image = (
    modal.Image.debian_slim(python_version="3.12")
    .pip_install(
        "torch>=2.8",
        "diffusers>=0.41",
        "transformers>=4.57",
        "accelerate>=1.0",
        "huggingface_hub>=0.26",
        "safetensors>=0.4",
        "sentencepiece>=0.2",
        "protobuf>=4.25",
        "ftfy",
        extra_index_url="https://download.pytorch.org/whl/cpu",
    )
    .env({"HF_HOME": "/cache/hf", "PYTHONPATH": "/root/pipelines"})
    .add_local_dir("pipelines", "/root/pipelines", copy=True)
)

HF_SECRET = modal.Secret.from_name("huggingface-secret")

# Phase 4. Same NGC base as the FLUX builds - it already produces correct FP8 DiT
# engines, so the base is not the variable being changed - with the Python stack
# HunyuanVideo 1.5 needs.
export_image = (
    modal.Image.from_registry("nvcr.io/nvidia/tensorrt:24.12-py3")
    .pip_install(
        "torch>=2.8,<2.10",
        "torchvision",
        "diffusers>=0.41",
        "transformers>=4.57,<5.15",
        "accelerate>=1.0",
        "sentencepiece>=0.2",
        "protobuf>=4.25",
        "onnx>=1.17",
        "onnxscript>=0.1",
        "onnx-graphsurgeon>=0.5",
        "safetensors>=0.4",
        "huggingface_hub>=0.26",
        # [onnx], not [torch]: modelopt 0.47 dropped the torch extra, so asking
        # for it only prints a warning, while the onnx extra is real and pulls
        # onnxruntime - which modelopt.onnx.quantization needs and which is the
        # only remaining route to an FP8 video engine. The torch-side route is
        # measured and blocked: the legacy exporter carries Q/DQ correctly but
        # needs ~1,674 GB at the locked envelope against Modal's 344 GB ceiling,
        # and the dynamo exporter cannot trace a quantised model at all.
        "nvidia-modelopt[onnx]>=0.46",
        "pulp",
        "ftfy",
        extra_index_url="https://download.pytorch.org/whl/cu128",
    )
    .env({
        "HF_HOME": "/cache/hf",
        "PYTHONPATH": "/root/pipelines",
        "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True",
        "PYTORCH_ALLOC_CONF": "expandable_segments:True",
    })
    .env({"PYTHONPATH": "/root/pipelines:/root/inference"})
    .add_local_dir("pipelines", "/root/pipelines", copy=True)
    .add_local_dir("inference", "/root/inference", copy=True)
)

onnx_cache = modal.Volume.from_name("fastdiff-video-onnx", create_if_missing=True)
# Separate from fastdiff-engines, which holds the image bundles. A video plan is
# tens of GB on its own and the two have different lifetimes.
engine_cache = modal.Volume.from_name("fastdiff-video-engines",
                                      create_if_missing=True)

# Modal's hard ceiling on container memory, in MiB: a request above this is
# rejected at launch with "Function memory request out of bounds. Must be
# between 128 and 344064 MiB." Named rather than written inline because three
# functions here asked for more than the cap - including two FLUX.2 ones that
# predate this work and would fail at launch today - and the error arrives after
# the image build, so it costs a few minutes every time.
MAX_MEMORY_MIB = 344_000


# Two keep-lists, priced against the same model. The conservative one is what
# both FLUX bring-ups used: modulation and the entry and exit projections held in
# high precision. The aggressive one quantises modulation too, which is the
# experiment docs/fp8-when-it-pays.md leaves open and never ran.
KEEP_SCENARIOS = {
    "conservative": {
        "exact": ("x_embedder", "context_embedder", "proj_out",
                  "patch_embedding", "pos_embed"),
        "contains": ("norm1.linear", "norm1_context.linear", "norm_out.linear",
                     "time_text_embed", "time_guidance_embed", "img_mod",
                     "txt_mod", "modulation", "time_proj", "condition_embedder"),
    },
    "aggressive": {
        "exact": ("x_embedder", "context_embedder", "proj_out",
                  "patch_embedding", "pos_embed"),
        "contains": ("norm_out.linear",),
    },
}

# The official release, tencent/HunyuanVideo-1.5, is *not* a diffusers
# checkpoint: its config names classes from Tencent's own `hyvideo` package, and
# it holds eleven transformer checkpoints in one repo. It is still worth reading
# for the pipeline-level constants it records, which the conversions drop.
HUNYUAN_15_OFFICIAL = "tencent/HunyuanVideo-1.5"

# The diffusers conversions, found with find_hunyuan_repos rather than guessed.
# One repo per variant, each in the standard layout, so the subfolder is always
# `transformer`.
#
# That the distilled checkpoints are *official releases beside the base model*,
# not LoRAs to go hunting for, lands squarely on Phase 3 of the plan: the cheap
# win is a download. Note also what is missing: there is a 480p_t2v_distilled
# but no 720p_t2v_distilled, so at the target envelope the distilled comparison
# is only available for image-to-video.
HUNYUAN_COMMUNITY = "hunyuanvideo-community/HunyuanVideo-1.5-Diffusers"
T2V_VARIANTS = {
    "720p_t2v": f"{HUNYUAN_COMMUNITY}-720p_t2v",
    "480p_t2v": f"{HUNYUAN_COMMUNITY}-480p_t2v",
    "480p_t2v_distilled": f"{HUNYUAN_COMMUNITY}-480p_t2v_distilled",
}
OTHER_VARIANTS = {
    "720p_i2v": f"{HUNYUAN_COMMUNITY}-720p_i2v",
    "720p_i2v_distilled": f"{HUNYUAN_COMMUNITY}-720p_i2v_distilled",
    "480p_i2v": f"{HUNYUAN_COMMUNITY}-480p_i2v",
    "480p_i2v_distilled": f"{HUNYUAN_COMMUNITY}-480p_i2v_distilled",
    "480p_i2v_step_distilled": f"{HUNYUAN_COMMUNITY}-480p_i2v_step_distilled",
}

# The target envelope from decision 4: 720p, 5 seconds, single H200.
PRIMARY = "720p_t2v"


@app.function(image=probe_image, secrets=[HF_SECRET], timeout=900)
def find_hunyuan_repos(query: str = "HunyuanVideo-1.5") -> dict:
    """Which published repo is actually in the diffusers layout.

    tencent/HunyuanVideo-1.5 is the official release and it is *not* a diffusers
    checkpoint: its config names classes from Tencent's own `hyvideo` package
    (`HunyuanVideo_1_5_Pipeline`, `AutoencoderKLConv3D`, a `TextEncoder` wrapper,
    a vision encoder and a byT5 glyph encoder). diffusers 0.41 ships
    HunyuanVideo15Pipeline, so a converted checkpoint exists somewhere; ask the
    hub which, rather than guessing repo names one 404 at a time.
    """
    from huggingface_hub import HfApi

    api = HfApi()
    out: dict = {}
    for q in (query, "HunyuanVideo15", "hunyuanvideo-community"):
        try:
            models = api.list_models(search=q, limit=40)
            names = sorted(m.id for m in models)
        except Exception as exc:                        # noqa: BLE001 - reported
            out[q] = {"_error": f"{type(exc).__name__}: {exc}"[:200]}
            continue
        out[q] = names
        print(f"\n[find] search {q!r}: {len(names)} hits", flush=True)
        for n in names:
            print(f"[find]   {n}", flush=True)

    # Of the candidates, which hold a diffusers model_index.json naming a
    # pipeline diffusers actually has.
    seen = {n for v in out.values() if isinstance(v, list) for n in v}
    out["diffusers_layout"] = {}
    for repo in sorted(seen):
        if "1.5" not in repo and "15" not in repo:
            continue
        try:
            files = api.list_repo_files(repo)
        except Exception:                               # noqa: BLE001
            continue
        if "model_index.json" not in files:
            continue
        folders = sorted({f.split("/")[0] for f in files if "/" in f})
        out["diffusers_layout"][repo] = folders
        print(f"\n[find] DIFFUSERS LAYOUT {repo}", flush=True)
        print(f"[find]   folders: {folders}", flush=True)
    if not out["diffusers_layout"]:
        print("\n[find] no diffusers-layout HunyuanVideo 1.5 checkpoint found",
              flush=True)
    return out


@app.function(image=probe_image, secrets=[HF_SECRET],
              volumes={"/cache/hf": hf_cache}, memory=32_000, timeout=2400)
def hunyuan_config(repo: str = "", all_variants: bool = False,
                   with_anchors: bool = True) -> dict:
    """HunyuanVideo 1.5's real shape and FP8 outlook, no weights downloaded."""
    import json
    import sys

    sys.path.insert(0, "/root/pipelines")
    from model_probe import (flux_anchors, fp8_outlook, probe_transformer,
                             read_config)

    repo = repo or T2V_VARIANTS[PRIMARY]
    out: dict = {"repo": repo, "official_repo": HUNYUAN_15_OFFICIAL}

    # The official release first, for the pipeline-level constants the diffusers
    # conversion does not carry: flow shift, the default guidance scale, whether
    # guidance is embedded, and the glyph encoder.
    for key, src, path in (
        ("official_config", HUNYUAN_15_OFFICIAL, "config.json"),
        ("model_index", repo, "model_index.json"),
        ("scheduler", repo, "scheduler/scheduler_config.json"),
        ("guider", repo, "guider/guider_config.json"),
        ("vae", repo, "vae/config.json"),
        ("transformer", repo, "transformer/config.json"),
        ("text_encoder", repo, "text_encoder/config.json"),
        ("text_encoder_2", repo, "text_encoder_2/config.json"),
    ):
        try:
            out[key] = read_config(src, path)
        except Exception as exc:                        # noqa: BLE001 - reported
            out[key] = {"_error": f"{type(exc).__name__}: {exc}"[:200]}
        print(f"\n[hy] === {key} ===\n"
              f"{json.dumps(out[key], indent=2)[:2600]}", flush=True)

    vcfg = out.get("vae", {})
    ocfg = out.get("official_config", {})
    tcfg = out.get("text_encoder", {})
    xcfg = out.get("transformer", {})
    findings: dict = {
        "patch_size": xcfg.get("patch_size"),
        "num_layers": xcfg.get("num_layers"),
        "num_single_layers": xcfg.get("num_single_layers"),
        "in_channels": xcfg.get("in_channels"),
        "attention_head_dim": xcfg.get("attention_head_dim"),
        "num_attention_heads": xcfg.get("num_attention_heads"),
        "text_embed_dim": xcfg.get("text_embed_dim"),
        "text_embed_dim_2": xcfg.get("text_embed_dim_2"),
        "guidance_embeds": xcfg.get("guidance_embeds"),
        "rope_axes_dim": xcfg.get("rope_axes_dim"),
        "official_flow_shift": ocfg.get("flow_shift"),
        "official_guidance_scale": ocfg.get("guidance_scale"),
        "official_embedded_guidance": ocfg.get("embedded_guidance_scale"),
        "official_glyph_byt5": ocfg.get("glyph_byT5_v2"),
        "official_byt5_max_length": ocfg.get("byt5_max_length"),
        "text_encoder_class": (tcfg.get("architectures") or [None])[0],
        "text_encoder_2_class": (out.get("text_encoder_2", {})
                                 .get("architectures") or [None])[0],
        "vae_class": vcfg.get("_class_name"),
        "vae_latent_channels": vcfg.get("z_dim") or vcfg.get("latent_channels"),
        "vae_temporal_downsample": vcfg.get("temperal_downsample")
                                   or vcfg.get("temporal_downsample"),
        "vae_spatial_compression": vcfg.get("spatial_compression_ratio"),
        "vae_temporal_compression": vcfg.get("temporal_compression_ratio"),
        "vae_scaling_factor": vcfg.get("scaling_factor"),
        "vae_latents_mean_is_list": isinstance(vcfg.get("latents_mean"), list),
        "vae_latents_std_is_list": isinstance(vcfg.get("latents_std"), list),
        "scheduler_class": out.get("scheduler", {}).get("_class_name"),
        "scheduler_shift": out.get("scheduler", {}).get("shift"),
        "scheduler_dynamic_shifting": out.get("scheduler", {})
                                        .get("use_dynamic_shifting"),
    }

    # A first guess at the keep-list, built from the three architectures already
    # in the repo. Whether it is right is secondary: the modulation regime is
    # computed from parameter mass and does not depend on it.
    candidate_keep = {
        "exact": ("x_embedder", "context_embedder", "proj_out",
                  "patch_embedding", "pos_embed"),
        "contains": ("img_mod", "txt_mod", "norm_out.linear", "time_text_embed",
                     "time_guidance_embed", "modulation", "scale_shift_table",
                     "time_proj"),
    }
    findings["candidate_keep_list"] = candidate_keep

    variants = dict(T2V_VARIANTS)
    if all_variants:
        variants.update(OTHER_VARIANTS)
    probed: dict = {}
    for variant, vrepo in variants.items():
        try:
            report = probe_transformer(vrepo, subfolder="transformer",
                                       exact=candidate_keep["exact"],
                                       contains=candidate_keep["contains"],
                                       scenarios=KEEP_SCENARIOS,
                                       label=f"hunyuan1.5/{variant}")
        except Exception as exc:                        # noqa: BLE001 - reported
            probed[variant] = {"_error": f"{type(exc).__name__}: {exc}"[:300]}
            print(f"\n[hy] could not probe {variant}: {exc}", flush=True)
            continue
        probed[variant] = {k: v for k, v in report.items()
                           if k != "module_shapes"}
        print(f"\n[hy] === {variant} ===", flush=True)
        print(f"[hy]   class            {report['class']}", flush=True)
        print(f"[hy]   params           {report['params_b']}B "
              f"({report['bf16_gb']} GB bf16)", flush=True)
        print(f"[hy]   quantised share  {report['quantised_share']:.1%}",
              flush=True)
        print(f"[hy]   keep-list share  {report['kept_by_keeplist_share']:.1%}",
              flush=True)
        print(f"[hy]   plan ratio floor {report['predicted_plan_ratio_floor']}",
              flush=True)
        print(f"[hy]   modulation       {report['modulation']['regime']}, "
              f"{report['modulation']['modulation_share_of_total']:.2%} of weight",
              flush=True)
        if report["keep_list_warning"]:
            print(f"[hy]   WARNING  {report['keep_list_warning']}", flush=True)
        print(f"[hy]   kept modules     "
              f"{json.dumps(report['kept_modules'], indent=4)[:900]}", flush=True)
        for sname, sc in report.get("scenarios", {}).items():
            print(f"[hy]   keep-list '{sname}': quantised "
                  f"{sc['quantised_share']:.1%}, held out "
                  f"{sc['kept_by_keeplist_share']:.1%}, plan floor "
                  f"{sc['predicted_plan_ratio_floor']}"
                  + (f"  WARNING: {sc['warning'][:70]}" if sc["warning"] else ""),
                  flush=True)
        print(f"[hy]   largest params   "
              f"{json.dumps(report['largest_parameters'], indent=4)[:1300]}",
              flush=True)
        if variant == PRIMARY:
            findings["module_shapes"] = report["module_shapes"]
            findings["modulation"] = report["modulation"]
            print(f"[hy]   {len(report['module_shapes'])} distinct module shapes:",
                  flush=True)
            for shape in report["module_shapes"]:
                print(f"[hy]     {shape}", flush=True)
            print(f"\n[hy] === modulation ===\n"
                  f"{json.dumps(report['modulation'], indent=2)[:2000]}",
                  flush=True)
    out["variants"] = probed

    base = probed.get(PRIMARY, {})
    if with_anchors and base.get("quantised_share"):
        try:
            anchors = flux_anchors()
            out["anchors"] = anchors
            findings["fp8_outlook"] = fp8_outlook(base["quantised_share"], anchors)
            print("\n[hy] === anchors (measured architectures) ===", flush=True)
            for a in anchors:
                print(f"[hy]   {a['name']:16s} {a['params_b']}B  "
                      f"quantised {a['quantised_share']:.1%}  "
                      f"keep-list {a['kept_share']:.1%}  "
                      f"floor {a['predicted_floor']}  "
                      f"measured plan ratio {a['plan_ratio']}  -> {a['verdict']}",
                      flush=True)
            print(f"\n[hy] === FP8 outlook ===\n"
                  f"{json.dumps(findings['fp8_outlook'], indent=2)}", flush=True)
        except Exception as exc:                        # noqa: BLE001 - reported
            out["anchors"] = {"_error": f"{type(exc).__name__}: {exc}"[:300]}
            print(f"\n[hy] anchors unavailable: {exc}", flush=True)

    out["findings"] = findings
    print(f"\n[hy] === FINDINGS ===\n"
          f"{json.dumps({k: v for k, v in findings.items() if k != 'module_shapes'}, indent=2, default=str)}",
          flush=True)
    return out


@app.function(image=probe_image, timeout=1800)
def inspect_hunyuan_pipeline() -> None:
    """What no config records: inputs, conditioning, CFG and latent handling.

    The text encoder question is the one that bit FLUX.2 hardest. Its conditioning
    needed a chat template and three specific hidden layers, neither guessable,
    and transformers 5.x silently dropped `padding` and `max_length` through
    `apply_chat_template`, which produced a wrong conditioning length and a CUDA
    fault rather than an error. Read it, do not infer it.
    """
    import inspect
    import re

    import diffusers

    pipe_cls = getattr(diffusers, "HunyuanVideo15Pipeline")
    tf_name = next((n for n in dir(diffusers)
                    if n == "HunyuanVideo15Transformer3DModel"), None)
    print("=" * 72, flush=True)
    print(f"0. classes: {pipe_cls.__name__}, transformer {tf_name}", flush=True)
    print(f"   expected components: "
          f"{getattr(pipe_cls, '_optional_components', None)}", flush=True)
    print(f"   offload order: "
          f"{getattr(pipe_cls, 'model_cpu_offload_seq', None)}", flush=True)

    print("\n" + "=" * 72, flush=True)
    print("1. transformer.forward", flush=True)
    print("=" * 72, flush=True)
    tf_cls = getattr(diffusers, tf_name)
    for name, p in inspect.signature(tf_cls.forward).parameters.items():
        if name != "self":
            print(f"  {name:34s} default={p.default!r}", flush=True)

    print("\n" + "=" * 72, flush=True)
    print("2. prompt encoding", flush=True)
    print("=" * 72, flush=True)
    for name, member in inspect.getmembers(pipe_cls, inspect.isfunction):
        if "prompt" in name or "embed" in name or "template" in name:
            print(f"\n--- {name} ---\n{inspect.getsource(member)}", flush=True)

    print("\n" + "=" * 72, flush=True)
    print("3. CFG, latents, frames, guidance", flush=True)
    print("=" * 72, flush=True)
    src = inspect.getsource(pipe_cls)
    wanted = re.compile(r"guidance|negative|latent|num_frames|fps|sigma|shift"
                        r"|mean|std|scal|attention_mask|mask\b|template|sparse"
                        r"|cache_context")
    for i, line in enumerate(src.splitlines()):
        if wanted.search(line):
            print(f"  {i:5d}| {line}", flush=True)

    print("\n" + "=" * 72, flush=True)
    print("4. helpers in full", flush=True)
    print("=" * 72, flush=True)
    for name in ("prepare_latents", "__call__"):
        member = getattr(pipe_cls, name, None)
        print(f"\n--- {name} ---", flush=True)
        print(inspect.getsource(member) if member else "  NOT PRESENT",
              flush=True)

# Phase 2 renders on a GPU, so this image carries the runtime rather than just
# the config readers: torch on cu128, and the pillow and opencv the scoring
# harness needs so a clip can be rendered and judged in one container.
render_image = (
    modal.Image.from_registry("nvidia/cuda:12.8.1-devel-ubuntu22.04",
                              add_python="3.12")
    .apt_install("libgl1", "libglib2.0-0")
    .pip_install(
        "torch>=2.8",
        "torchvision",
        "diffusers>=0.41",
        "transformers>=4.57",
        "accelerate>=1.0",
        "huggingface_hub>=0.26",
        "safetensors>=0.4",
        "sentencepiece>=0.2",
        "protobuf>=4.25",
        "ftfy",
        "pillow>=10.3",
        "opencv-python-headless",
        "numpy",
        extra_index_url="https://download.pytorch.org/whl/cu128",
    )
    .env({"HF_HOME": "/cache/hf",
          "PYTHONPATH": "/root/pipelines:/root/inference",
          "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True"})
    .add_local_dir("pipelines", "/root/pipelines", copy=True)
    .add_local_dir("inference", "/root/inference", copy=True)
)

clips = modal.Volume.from_name("fastdiff-video-clips", create_if_missing=True)


@app.function(image=render_image, secrets=[HF_SECRET], gpu="H200",
              volumes={"/cache/hf": hf_cache, "/clips": clips},
              memory=96_000, timeout=7200)
def render_hunyuan(tag: str = "smoke", variant: str = PRIMARY,
                   prompt_index: int = 0, steps: int = 8, height: int = 480,
                   width: int = 832, frames: int = 25, seed: int = 20261019,
                   shift: float | None = None, guidance: float | None = None,
                   runs: int = 1, gif: bool = True,
                   tile_vae: bool = False,
                   drop_trivial_mask: bool = False,
                   trim_padded_text: bool = False,
                   seed_stride: int = 0,
                   cache_threshold: float = 0.0,
                   max_consecutive_skips: int = 2) -> dict:
    """A bf16 reference render, timed, with the frames kept for scoring.

    The headline number this produces is **the VAE decode share of total time**.
    On images it was a rounding error, which is why this repo has no VAE engine.
    On video the decoder runs over every frame of a 3D latent, and if it is a
    third of the wall clock then quantising the transformer alone caps the
    achievable speed-up however good the engine is. Decision 3 put the VAE
    decoder in scope on that suspicion; this is where the suspicion is tested.

    `runs` renders the same prompt and seed more than once. That is not
    redundancy: attention kernels and tiled VAE decode are not bit-deterministic,
    and the spread between identical runs is the noise floor every later FP8
    quality claim has to clear. Four is the harness minimum.
    """
    import json
    import sys

    import torch

    sys.path.insert(0, "/root/pipelines")
    sys.path.insert(0, "/root/inference")
    from render_timing import peak_vram_gb, reset_peak_vram, save_frames, timed_calls
    from video_score import SCORING_PROMPTS

    import diffusers

    repo = T2V_VARIANTS.get(variant) or OTHER_VARIANTS[variant]
    prompt = SCORING_PROMPTS[prompt_index]
    print(f"[hyr] {repo}\n[hyr] prompt {prompt_index}: {prompt}", flush=True)
    print(f"[hyr] {width}x{height}, {frames} frames, {steps} steps, "
          f"seed {seed}, runs {runs}", flush=True)

    pipe_cls = getattr(diffusers, "HunyuanVideo15Pipeline")
    load_start = __import__("time").perf_counter()
    pipe = pipe_cls.from_pretrained(repo, torch_dtype=torch.bfloat16)
    pipe.to("cuda")
    load_seconds = __import__("time").perf_counter() - load_start
    print(f"[hyr] loaded in {load_seconds:.0f}s", flush=True)

    # The two sources disagree about the flow shift: the diffusers conversion's
    # scheduler says 9.0, tencent/HunyuanVideo-1.5's own config says 7.0. One is
    # what the model was tuned with. Rendering both is the only way to find out,
    # so the value is a parameter and is recorded with the clip.
    effective_shift = pipe.scheduler.config.get("shift")
    if shift is not None:
        pipe.scheduler = pipe.scheduler.__class__.from_config(
            pipe.scheduler.config, shift=shift)
        effective_shift = shift
    if guidance is not None and hasattr(pipe, "guider"):
        pipe.guider.guidance_scale = guidance
    guidance_used = getattr(getattr(pipe, "guider", None), "guidance_scale", None)
    # Tiling is off by default on purpose. Whether 720p by 121 frames decodes in
    # one piece is a Phase 2 question, and a decode that only fits when tiled is
    # a different measurement with seams in it, so it is recorded rather than
    # switched on quietly.
    if tile_vae and hasattr(pipe.vae, "enable_tiling"):
        pipe.vae.enable_tiling()

    mask_stats = (_drop_trivial_attention_mask(trim=trim_padded_text)
                  if (drop_trivial_mask or trim_padded_text) else None)
    cache_state = (_enable_first_block_cache(pipe.transformer, cache_threshold,
                                             max_consecutive_skips)
                   if cache_threshold > 0 else None)
    print(f"[hyr] shift {effective_shift}, guidance {guidance_used}, "
          f"vae tiling {tile_vae}, drop trivial mask {drop_trivial_mask}",
          flush=True)

    out: dict = {"repo": repo, "variant": variant, "prompt": prompt,
                 "prompt_index": prompt_index, "height": height, "width": width,
                 "frames": frames, "steps": steps, "seed": seed,
                 "shift": effective_shift, "guidance": guidance_used,
                 "load_seconds": round(load_seconds, 1),
                 "vae_tiling": tile_vae,
                 "drop_trivial_mask": drop_trivial_mask,
                 "trim_padded_text": trim_padded_text,
                 "seed_stride": seed_stride,
                 "cache_threshold": cache_threshold, "runs": []}
    if mask_stats is not None:
        out["mask_stats"] = mask_stats
    if cache_state is not None:
        out["cache_stats"] = {k: v for k, v in cache_state.items()
                              if k not in ("branches", "deltas")}
        out["cache_stats"]["example_deltas"] = cache_state["deltas"][:12]

    for run in range(runs):
        where = f"/clips/hunyuan/{tag}/run{run}"
        # seed_stride 0 keeps every run identical, which is what a noise floor
        # needs. A non-zero stride walks the seed instead, which is what a
        # paired comparison needs: the same N seeds rendered two ways, so a
        # difference between the two is not N different samples.
        run_seed = seed + run * seed_stride
        reset_peak_vram()
        timing_targets = [("transformer", pipe.transformer, "forward"),
                          ("vae_decode", pipe.vae, "decode"),
                          ("text_encode", pipe, "encode_prompt")]
        with timed_calls(timing_targets) as timing:
            result = pipe(
                prompt=prompt,
                height=height,
                width=width,
                num_frames=frames,
                num_inference_steps=steps,
                generator=torch.Generator("cuda").manual_seed(run_seed),
                output_type="np",
            )
        timing.peak_vram_gb = peak_vram_gb()
        video = result.frames[0]
        save_frames(video, where)
        if gif:
            _write_gif(video, f"/clips/hunyuan/{tag}/run{run}.gif")
        clips.commit()
        entry = dict(timing.as_dict(), path=where, seed=run_seed,
                     shape=list(getattr(video, "shape", ())))
        if cache_state is not None:
            entry["cache_calls"] = cache_state["calls"]
            entry["cache_skips"] = cache_state["skips"]
            entry["cache_skip_rate"] = (
                cache_state["skips"] / cache_state["calls"]
                if cache_state["calls"] else 0.0)
            print(f"[cache] run {run}: {cache_state['skips']} skips of "
                  f"{cache_state['calls']} calls "
                  f"({entry['cache_skip_rate']:.1%}); deltas seen "
                  f"{cache_state['deltas'][:6]}", flush=True)
            cache_state["calls"] = 0
            cache_state["skips"] = 0
            cache_state["deltas"] = []
            cache_state["branches"] = {}
        out["runs"].append(entry)
        print(f"\n[hyr] run {run}: {timing.summary()}", flush=True)
        print(f"[hyr] frames at {where}", flush=True)

    meta_path = f"/clips/hunyuan/{tag}/meta.json"
    with open(meta_path, "w") as fh:
        json.dump(out, fh, indent=2)
    clips.commit()
    print(f"\n[hyr] === SUMMARY ===\n{json.dumps(out, indent=2)}", flush=True)
    return out


def _write_gif(video, path: str, max_width: int = 640, fps: int = 16) -> None:
    """A viewable preview beside the frames, so a render can be looked at."""
    import numpy as np
    from PIL import Image

    arr = np.asarray(video)
    if arr.dtype != np.uint8:
        hi = float(arr.max())
        arr = np.clip(arr * (255.0 if hi <= 1.0 else 1.0), 0, 255).astype(np.uint8)
    images = [Image.fromarray(f) for f in arr]
    if images[0].width > max_width:
        scale = max_width / images[0].width
        size = (max_width, int(images[0].height * scale))
        images = [im.resize(size, Image.LANCZOS) for im in images]
    images[0].save(path, save_all=True, append_images=images[1:],
                   duration=int(1000 / fps), loop=0, optimize=True)


# The 121-frame reference render finished all 50 denoising steps and then died in
# the VAE, trying to allocate 53 GiB inside a single `F.normalize`. An hour of
# H200 time bought nothing. The lesson is that the decoder's memory is a property
# of the latent shape alone, so it can be measured without denoising anything:
# feed the decoder the shape the pipeline would have handed it and watch it.
@app.function(image=render_image, secrets=[HF_SECRET], gpu="H200",
              volumes={"/cache/hf": hf_cache}, timeout=1800)
def probe_vae_decode(variant: str = PRIMARY, height: int = 720,
                     width: int = 1280,
                     frame_counts: str = "49,121",
                     tilings: str = "False,True") -> dict:
    """Decode-only memory and latency, per frame count, with tiling on and off.

    This exists because a decoder OOM is the most expensive possible failure in
    this pipeline: it lands after every step of denoising is already paid for.
    Running it standalone costs two minutes and tells you the frame count the
    envelope can actually reach, which is the question Decision 4 ("720p, 5s")
    turns out to depend on.
    """
    import json
    import time

    import diffusers
    import torch

    repo = T2V_VARIANTS.get(variant) or OTHER_VARIANTS[variant]
    vae_cls = getattr(diffusers, "AutoencoderKLHunyuanVideo15")
    vae = vae_cls.from_pretrained(repo, subfolder="vae",
                                  torch_dtype=torch.bfloat16).to("cuda")
    vae.eval()

    spatial = int(getattr(vae, "spatial_compression_ratio", 16))
    temporal = int(getattr(vae, "temporal_compression_ratio", 4))
    channels = int(vae.config.latent_channels)
    scaling = float(getattr(vae.config, "scaling_factor", 1.0) or 1.0)
    print(f"[vae] {repo}\n[vae] spatial {spatial}x, temporal {temporal}x, "
          f"{channels} channels, scaling {scaling}", flush=True)

    results = []
    for frames in [int(f) for f in frame_counts.split(",") if f.strip()]:
        latent_frames = (frames - 1) // temporal + 1
        shape = (1, channels, latent_frames, height // spatial, width // spatial)
        for tiling in [t.strip().lower() == "true" for t in tilings.split(",")]:
            if tiling:
                vae.enable_tiling()
            else:
                vae.disable_tiling()
            torch.cuda.empty_cache()
            torch.cuda.reset_peak_memory_stats()
            row = {"frames": frames, "latent_shape": list(shape),
                   "tiling": tiling}
            # A real latent is roughly unit-normal after the pipeline's own
            # scaling, so randn is the honest stand-in for shape-driven cost.
            latent = torch.randn(shape, device="cuda", dtype=torch.bfloat16)
            try:
                start = time.perf_counter()
                with torch.no_grad():
                    out = vae.decode(latent / scaling, return_dict=False)[0]
                torch.cuda.synchronize()
                row["seconds"] = round(time.perf_counter() - start, 3)
                row["output_shape"] = list(out.shape)
                row["peak_vram_gb"] = round(
                    torch.cuda.max_memory_allocated() / 1e9, 2)
                row["ok"] = True
                del out
            except torch.OutOfMemoryError as exc:
                row["ok"] = False
                row["error"] = str(exc).split("\n")[0]
                row["peak_vram_gb"] = round(
                    torch.cuda.max_memory_allocated() / 1e9, 2)
            del latent
            torch.cuda.empty_cache()
            status = "ok" if row["ok"] else "OOM"
            print(f"[vae] {frames:4d} frames, tiling {str(tiling):5s}: {status}"
                  f"  {row.get('seconds', '-')}s"
                  f"  peak {row['peak_vram_gb']} GB", flush=True)
            results.append(row)

    out = {"repo": repo, "height": height, "width": width,
           "spatial_compression": spatial, "temporal_compression": temporal,
           "latent_channels": channels, "results": results}
    print("\n[vae] === SUMMARY ===", flush=True)
    print(json.dumps(out, indent=2), flush=True)
    return out


# Phase 2 measured the two transformers doing the same arithmetic within 6% at
# the locked envelope, with HunyuanVideo 1.5 taking three times as long: 169
# TFLOP/s against Wan's 536, 17% of an H200 against 54%. The leading hypothesis
# is that Hunyuan's video self-attention runs masked, because it joins text to
# video in double-stream blocks and carries two `encoder_attention_mask`s, and a
# masked call commonly drops out of the flash path onto a kernel that
# materialises scores. At 111,600 tokens that would look exactly like this.
#
# It is answerable from the source, with no GPU and no checkpoint.
@app.function(image=probe_image, timeout=900)
def compare_attention() -> dict:
    """Where each model's attention gets its mask, read off the implementation.

    Prints every attention dispatch in both transformers with the argument each
    passes as its mask, so "is it masked" stops being a guess. A dispatch that
    passes `None` can take the flash path; one that passes a tensor generally
    cannot.
    """
    import inspect
    import re

    import diffusers

    # Derive the module from the class rather than guessing its path. Guessing
    # a diffusers module name has now failed twice in this project - first the
    # transformer class, now this - and the class names are the stable handle.
    modules = {}
    for label, cls_name in (("hunyuan", "HunyuanVideo15Transformer3DModel"),
                            ("wan", "WanTransformer3DModel")):
        cls = getattr(diffusers, cls_name, None)
        if cls is None:
            raise RuntimeError(
                f"{cls_name} is not in diffusers {diffusers.__version__}; "
                f"candidates: "
                f"{[n for n in dir(diffusers) if 'Transformer3D' in n]}")
        modules[label] = inspect.getmodule(cls)
        print(f"[attn] {label}: {cls_name} from {modules[label].__name__}",
              flush=True)

    out: dict = {}
    pattern = re.compile(
        r"(dispatch_attention_fn|scaled_dot_product_attention)\s*\((.{0,400})",
        re.S)
    for label, module in modules.items():
        src = inspect.getsource(module)
        calls = []
        for match in pattern.finditer(src):
            text = " ".join(match.group(2).split())[:260]
            calls.append({"fn": match.group(1), "args": text,
                          "mask_is_none": bool(re.search(
                              r"attn_mask\s*=\s*None|attention_mask\s*=\s*None",
                              text))})
        out[label] = {
            "classes": re.findall(r"^class (\w+)", src, re.M),
            "calls": calls,
            "mentions_attention_mask": src.count("attention_mask"),
        }
        print(f"\n########## {label}", flush=True)
        print(f"classes: {out[label]['classes']}", flush=True)
        for call in calls:
            print(f"  -> {call['fn']}({call['args']}", flush=True)
            print(f"     mask explicitly None: {call['mask_is_none']}",
                  flush=True)
        # Both pass a variable called `attention_mask`, so the source of the
        # call site settles nothing. What settles it is where that variable
        # comes from: a mask built from text lengths, or a parameter that
        # defaults to None and is never filled on the video path.
        print("  --- every line that assigns or defaults attention_mask",
              flush=True)
        lines = src.splitlines()
        for i, line in enumerate(lines):
            stripped = line.strip()
            if re.search(r"attention_mask\s*(=|:)", stripped) and \
                    "attn_mask=" not in stripped:
                print(f"      {stripped[:150]}", flush=True)
        # The construction in context, because whether the mask is all-True
        # over the video tokens decides whether it can simply be dropped.
        for i, line in enumerate(lines):
            if "self_attn_mask_1" in line and "=" in line:
                print(f"  --- context at line {i}", flush=True)
                for j in range(max(0, i - 10), min(len(lines), i + 8)):
                    print(f"      {lines[j].rstrip()[:160]}", flush=True)
                break
    return out


# compare_attention showed where the 17% utilisation comes from. Hunyuan's
# attention processor builds its mask like this:
#
#     attention_mask = F.pad(attention_mask, (seq_len - attention_mask.shape[1], 0), value=True)
#     self_attn_mask_1 = attention_mask.view(b, 1, 1, seq_len).repeat(1, 1, seq_len, 1)
#     self_attn_mask_2 = self_attn_mask_1.transpose(2, 3)
#     attention_mask = (self_attn_mask_1 & self_attn_mask_2).bool()
#
# a dense [1, 1, seq_len, seq_len] boolean - 12.5 GB at 111,600 tokens - built
# once per attention call and 54 times per forward. Wan passes None and takes
# the flash path. This prices the difference directly, with no checkpoint: the
# same q, k, v, with and without the mask.
@app.function(image=render_image, gpu="H200", timeout=2400)
def benchmark_attention_mask(seq_lens: str = "8192,16384,32768,65536",
                             heads: int = 16, head_dim: int = 128,
                             warmup: int = 2, iters: int = 5) -> dict:
    """What the dense attention mask costs, masked against unmasked.

    Hunyuan's mask is all-True over the video tokens by construction - `F.pad`
    fills them with `value=True` - and only constrains padded text positions. So
    it is close to a no-op semantically while being the most expensive tensor in
    the forward. If the unmasked call is several times faster here, the 3x
    latency gap against Wan 2.2 has a cause and a fix.
    """
    import json
    import time

    import torch
    import torch.nn.functional as F

    results = []
    for seq in [int(s) for s in seq_lens.split(",") if s.strip()]:
        row: dict = {"seq": seq, "heads": heads, "head_dim": head_dim,
                     "mask_gb": round(seq * seq / 1e9, 2)}
        shape = (1, heads, seq, head_dim)
        q = torch.randn(shape, device="cuda", dtype=torch.bfloat16)
        k = torch.randn(shape, device="cuda", dtype=torch.bfloat16)
        v = torch.randn(shape, device="cuda", dtype=torch.bfloat16)

        # Explicit arguments rather than a closure: the loop deletes q, k and v
        # at the end of each iteration to free 400 MB before the next sequence
        # length, and a closure over a deleted name is a trap.
        def timed(query, key, value, mask):
            for _ in range(warmup):
                F.scaled_dot_product_attention(query, key, value, attn_mask=mask)
            torch.cuda.synchronize()
            start = time.perf_counter()
            for _ in range(iters):
                F.scaled_dot_product_attention(query, key, value, attn_mask=mask)
            torch.cuda.synchronize()
            return (time.perf_counter() - start) / iters

        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()
        try:
            row["unmasked_ms"] = round(timed(q, k, v, None) * 1000, 2)
            row["unmasked_peak_gb"] = round(
                torch.cuda.max_memory_allocated() / 1e9, 2)
        except torch.OutOfMemoryError as exc:
            row["unmasked_error"] = str(exc).split("\n")[0]

        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()
        try:
            # Built exactly as the model builds it, all-True, so the comparison
            # is the cost of the mask and not the cost of masking something out.
            base = torch.ones(1, seq, device="cuda", dtype=torch.bool)
            m1 = base.view(1, 1, 1, seq).repeat(1, 1, seq, 1)
            mask = (m1 & m1.transpose(2, 3)).bool()
            row["masked_ms"] = round(timed(q, k, v, mask) * 1000, 2)
            row["masked_peak_gb"] = round(
                torch.cuda.max_memory_allocated() / 1e9, 2)
            del mask, m1, base
        except torch.OutOfMemoryError as exc:
            row["masked_error"] = str(exc).split("\n")[0]

        if "masked_ms" in row and "unmasked_ms" in row:
            row["slowdown"] = round(row["masked_ms"] / row["unmasked_ms"], 2)
        del q, k, v
        torch.cuda.empty_cache()
        print(f"[attn] seq {seq:7d}  mask {row['mask_gb']:6.2f} GB  "
              f"unmasked {row.get('unmasked_ms', '-')} ms  "
              f"masked {row.get('masked_ms', row.get('masked_error', '-'))} ms  "
              f"slowdown {row.get('slowdown', '-')}", flush=True)
        results.append(row)

    print("\n[attn] === SUMMARY ===", flush=True)
    print(json.dumps(results, indent=2), flush=True)
    return {"results": results}


def _drop_trivial_attention_mask(trim: bool = False) -> dict:
    """Pass `None` instead of an all-True mask, and count how often that happens.

    `benchmark_attention_mask` measured the dense mask costing **1.94x** on
    attention at the envelope shape, 183 ms against 355. The mask is all-True
    over the video tokens by construction - the processor's own `F.pad` fills
    them with `value=True` - so wherever the text is not padded it is all-True
    everywhere and means nothing.

    This patches the dispatcher rather than the processor, because the mask is
    built inside the processor and passing `None` in would crash its `F.pad`.
    The mask is therefore still constructed and still costs its 12.45 GB; only
    the attention call is spared. That makes this a *lower* bound on the win,
    and a clean one: the only thing that changed is whether a tensor of all
    `True` was handed to the kernel, so the output must be identical. If it is
    not, the mask was not trivial and this must not be used.

    Returns the counters, so a render can say how many calls were actually
    spared instead of assuming all of them were.
    """
    import inspect

    import torch

    import diffusers

    # Find the dispatcher through the processor's own module globals rather
    # than guessing an import path - guessing one has failed twice here.
    processor = getattr(diffusers.models.transformers.transformer_hunyuan_video15
                        if hasattr(diffusers.models.transformers,
                                   "transformer_hunyuan_video15") else None,
                        "HunyuanVideo15AttnProcessor2_0", None)
    if processor is None:
        cls = getattr(diffusers, "HunyuanVideo15Transformer3DModel")
        module = inspect.getmodule(cls)
        processor = getattr(module, "HunyuanVideo15AttnProcessor2_0")
    module = inspect.getmodule(processor)
    original = module.dispatch_attention_fn
    stats = {"calls": 0, "mask_dropped": 0, "mask_kept": 0, "mask_none": 0,
             "mask_trimmed": 0}

    def patched(query, key, value, attn_mask=None, **kwargs):
        stats["calls"] += 1
        if attn_mask is None:
            stats["mask_none"] += 1
        elif attn_mask.dtype == torch.bool and bool(attn_mask.all()):
            stats["mask_dropped"] += 1
            attn_mask = None
        elif trim:
            # The mask factorises as `base & base.T`, and `base[0]` is True
            # because it is a video token, so row 0 is `base` itself. Every
            # False in it is a padded text position that contributes nothing
            # to any kept output. Dropping those keys and values makes the
            # mask unnecessary, which puts the call back on the flash path.
            base = attn_mask[0, 0, 0]
            keep = base.nonzero(as_tuple=True)[0]
            stats["mask_trimmed"] += 1
            stats.setdefault("trimmed_from", int(base.numel()))
            stats.setdefault("trimmed_to", int(keep.numel()))
            out = original(query.index_select(1, keep),
                           key.index_select(1, keep),
                           value.index_select(1, keep), attn_mask=None,
                           **kwargs)
            # Masked query positions are padding and are discarded downstream;
            # zeros there cannot reach a kept output, because the mask excluded
            # them from every kept query's attention in the first place.
            full = out.new_zeros(out.shape[0], base.numel(), *out.shape[2:])
            full.index_copy_(1, keep, out)
            return full
        else:
            stats["mask_kept"] += 1
            if "masked_positions" not in stats:
                # The mask is `base & base.T`, and `base` is True over every
                # video token because the processor's F.pad fills them that
                # way, so row 0 is `base` itself. Counting its False entries
                # says how many positions the 12.45 GB tensor exists to hide -
                # and therefore whether trimming the padding would remove the
                # need for it entirely.
                row = attn_mask[0, 0, 0]
                stats["mask_shape"] = list(attn_mask.shape)
                stats["mask_width"] = int(row.numel())
                stats["masked_positions"] = int((~row).sum().item())
                stats["mask_gb"] = round(attn_mask.numel() / 1e9, 2)
                print(f"[hyr] mask {stats['mask_shape']} = "
                      f"{stats['mask_gb']} GB, hiding "
                      f"{stats['masked_positions']} of {stats['mask_width']} "
                      f"positions", flush=True)
        return original(query, key, value, attn_mask=attn_mask, **kwargs)

    module.dispatch_attention_fn = patched
    print(f"[hyr] patched {module.__name__}.dispatch_attention_fn", flush=True)
    return stats


@app.function(image=render_image, gpu="H200", timeout=1200)
def verify_trim_equivalence(seq: int = 12905, pad: int = 1966,
                            heads: int = 16, head_dim: int = 128) -> dict:
    """Is trimming the padded keys the same answer, or merely a faster one?

    Masked attention over padded keys and unmasked attention over the kept keys
    should be identical for every kept query: the mask is `base & base.T`, so a
    kept query's row is `base`, exactly the set trimming keeps. If that holds
    numerically to bf16 resolution then any difference a trimmed render shows is
    the diffusion trajectory amplifying rounding, not the optimisation changing
    the answer. If it does not hold, the trim is wrong.

    Defaults are the shapes measured at 480p with 25 frames: 12,905 tokens of
    which 1,966 are padded text.
    """
    import json

    import torch
    import torch.nn.functional as F

    torch.manual_seed(0)
    shape = (1, heads, seq, head_dim)
    q = torch.randn(shape, device="cuda", dtype=torch.bfloat16)
    k = torch.randn(shape, device="cuda", dtype=torch.bfloat16)
    v = torch.randn(shape, device="cuda", dtype=torch.bfloat16)

    base = torch.ones(seq, device="cuda", dtype=torch.bool)
    base[seq - pad:] = False                     # padding sits at the tail
    mask = (base.view(1, 1, 1, seq) & base.view(1, 1, seq, 1)).bool()
    keep = base.nonzero(as_tuple=True)[0]

    with torch.no_grad():
        masked = F.scaled_dot_product_attention(q, k, v, attn_mask=mask)
        trimmed = F.scaled_dot_product_attention(
            q.index_select(2, keep), k.index_select(2, keep),
            v.index_select(2, keep), attn_mask=None)
        # Compare only the kept queries. The masked positions are padding and
        # are discarded downstream, so their value is not part of the claim.
        ref = masked.index_select(2, keep).float()
        got = trimmed.float()
        diff = (ref - got).abs()
        scale = ref.abs().mean().clamp_min(1e-6)

    out = {"seq": seq, "pad": pad, "kept": int(keep.numel()),
           "max_abs_diff": float(diff.max()),
           "mean_abs_diff": float(diff.mean()),
           "mean_magnitude": float(scale),
           "relative_mean": float(diff.mean() / scale),
           # bf16 carries about 3 decimal digits, so ~1e-2 relative is the
           # floor for any two different reduction orders at this length.
           "bf16_epsilon": 2 ** -8}
    print(json.dumps(out, indent=2), flush=True)
    print(f"\n[trim] kept {out['kept']} of {seq}; max abs diff "
          f"{out['max_abs_diff']:.5f}, relative mean "
          f"{out['relative_mean']:.2e} against bf16 eps {out['bf16_epsilon']:.2e}",
          flush=True)
    return out


# Phase 3, section 7.1: what a distilled checkpoint actually asks for. A
# distilled model is not just "the same model at fewer steps" - it usually ships
# a different scheduler shift, a different guidance scale, and sometimes
# guidance baked in so CFG must be switched off. Guessing any of those produces
# a plausible video and a meaningless comparison, which is the failure mode
# docs/hunyuan15-architecture.md already hit once on flow shift.
@app.function(image=probe_image, secrets=[HF_SECRET], timeout=900)
def distilled_config(base: str = "480p_t2v",
                     distilled: str = "480p_t2v_distilled") -> dict:
    """Every pipeline-level constant that differs between base and distilled."""
    import json

    from huggingface_hub import hf_hub_download

    interesting = ("shift", "flow_shift", "guidance", "guidance_scale",
                   "num_inference_steps", "steps", "timestep", "sigma",
                   "boundary", "cfg", "distill", "scheduler")

    out: dict = {}
    for label, variant in (("base", base), ("distilled", distilled)):
        repo = T2V_VARIANTS.get(variant) or OTHER_VARIANTS[variant]
        entry: dict = {"repo": repo}
        for name, path in (("model_index", "model_index.json"),
                           ("scheduler", "scheduler/scheduler_config.json"),
                           ("transformer", "transformer/config.json")):
            try:
                with open(hf_hub_download(repo, path)) as fh:
                    entry[name] = json.load(fh)
            except Exception as exc:                     # noqa: BLE001
                entry[name] = {"error": str(exc)[:160]}
        out[label] = entry
        print(f"\n########## {label}: {repo}", flush=True)
        for name in ("model_index", "scheduler", "transformer"):
            cfg = entry.get(name, {})
            hits = {k: v for k, v in cfg.items()
                    if any(tok in k.lower() for tok in interesting)}
            if hits:
                print(f"  {name}: {json.dumps(hits, default=str)[:400]}",
                      flush=True)

    # The configs turned out to be byte-identical, so the distillation is
    # entirely in the weights and the step count has to come from the card.
    for label, variant in (("base", base), ("distilled", distilled)):
        repo = T2V_VARIANTS.get(variant) or OTHER_VARIANTS[variant]
        try:
            with open(hf_hub_download(repo, "README.md")) as fh:
                card = fh.read()
        except Exception as exc:                         # noqa: BLE001
            print(f"\n[card] {repo}: {str(exc)[:120]}", flush=True)
            continue
        out[label]["card_lines"] = []
        print(f"\n########## {label} card: lines that name a step count "
              f"or a guidance scale", flush=True)
        for line in card.splitlines():
            low = line.lower()
            if any(tok in low for tok in
                   ("num_inference_steps", "guidance_scale", "infer_steps",
                    "step", "cfg", "shift", "distill")) and len(line) < 220:
                out[label]["card_lines"].append(line.strip())
                print(f"  {line.strip()[:200]}", flush=True)

    # The differences are what matter, so compute them rather than leave a
    # reader to diff two blobs by eye.
    print("\n########## what differs", flush=True)
    for name in ("model_index", "scheduler", "transformer"):
        a = out["base"].get(name, {})
        b = out["distilled"].get(name, {})
        if not isinstance(a, dict) or not isinstance(b, dict):
            continue
        for key in sorted(set(a) | set(b)):
            if a.get(key) != b.get(key):
                print(f"  {name}.{key}: {a.get(key)!r} -> {b.get(key)!r}",
                      flush=True)
    return out


@app.function(image=probe_image, secrets=[HF_SECRET], timeout=900)
def official_distilled_constants(repo: str = HUNYUAN_15_OFFICIAL) -> dict:
    """What the Tencent release says about the distilled checkpoints.

    The diffusers conversions carry byte-identical configs for base and
    distilled and a card that says 50 steps for both, which is a copy-paste.
    The step count and guidance a distilled model wants are not free parameters
    - a CFG-distilled model run with guidance on costs double and looks wrong -
    so they come from the original release or they get measured, not guessed.
    """
    import json

    from huggingface_hub import list_repo_files, hf_hub_download

    files = list_repo_files(repo)
    print(f"[official] {len(files)} files", flush=True)
    wanted = [f for f in files
              if f.endswith((".md", ".json", ".yaml", ".yml", ".sh", ".py"))
              and "distill" in f.lower()]
    print(f"[official] distilled-named files: {wanted[:20]}", flush=True)

    out: dict = {"repo": repo, "distilled_files": wanted}
    tokens = ("infer_steps", "num_inference_steps", "guidance", "cfg",
              "flow_shift", "shift", "distill", "steps")
    for path in ["README.md", *wanted[:8]]:
        try:
            local = hf_hub_download(repo, path)
            with open(local, errors="replace") as fh:
                text = fh.read()
        except Exception as exc:                         # noqa: BLE001
            print(f"[official] {path}: {str(exc)[:120]}", flush=True)
            continue
        hits = [ln.strip() for ln in text.splitlines()
                if any(t in ln.lower() for t in tokens) and len(ln) < 240]
        # The optimal-configuration table is the authoritative source for
        # shift, CFG scale and step count per variant, and its rows do not all
        # contain one of the tokens above. Print it whole.
        lines = text.splitlines()
        for i, line in enumerate(lines):
            if "CFG Scale" in line and "Flow Shift" in line:
                print(f"\n########## {path}: the optimal-configuration table",
                      flush=True)
                for row in lines[i - 1:i + 22]:
                    if row.strip():
                        print(f"  {row.strip()[:150]}", flush=True)
                break
        if hits:
            print(f"\n########## {path}", flush=True)
            for line in hits[:28]:
                print(f"  {line[:200]}", flush=True)
            out[path] = hits[:28]
    print(f"\n[official] summary keys: {list(out)}", flush=True)
    print(json.dumps({k: v for k, v in out.items()
                      if k != "distilled_files"}, indent=2)[:1500], flush=True)
    return out


class _SkipRemainingBlocks(Exception):
    """Raised inside block 0's forward hook to abandon the other 53."""


def _enable_first_block_cache(transformer, threshold: float,
                              max_consecutive_skips: int = 2) -> dict:
    """Skip the transformer when its first block says little has changed.

    Section 7.2 of the brief asks for caching with a threshold sweep, on the
    grounds that skipping a transformer call entirely is categorically a bigger
    lever than making each call cheaper. This is first-block caching: run block
    0, compare its output against the previous step's, and if the relative
    change is below `threshold`, reuse the previous step's full output instead
    of running the remaining 53 blocks.

    The signal is computed rather than fitted. TeaCache uses the modulated
    input difference rescaled by a polynomial fitted per model, which is more
    accurate and is one more thing to get wrong for a model nobody has fitted
    one for. Block 0 costs 1/54 of the forward, so measuring the real signal is
    nearly free.

    **Two caches, not one.** Both video models run true CFG as two separate
    batch-1 forwards per step, so consecutive calls see different inputs -
    conditional then unconditional. One cache would compare a conditional
    output against an unconditional one, find a large difference every time,
    and never skip. The caches are keyed on call parity, and `cfg_calls` in
    the returned state records whether that assumption held.
    """
    blocks = transformer.transformer_blocks
    state: dict = {"threshold": threshold, "calls": 0, "skips": 0,
                   "max_consecutive_skips": max_consecutive_skips,
                   "deltas": [], "branches": {}}

    def hook(module, args, output):
        # The wrapper picks the branch and stores the key, because it
        # increments the call counter before calling the model - deriving the
        # key here from the counter would read the *next* call's parity and
        # pair every forward with the wrong cache.
        key = state["current_key"]
        branch = state["branches"].setdefault(
            key, {"prev_first": None, "prev_out": None, "consecutive": 0})
        current = output[0] if isinstance(output, tuple) else output
        branch["pending_first"] = current.detach()
        previous = branch["prev_first"]
        if previous is None or branch["prev_out"] is None:
            return output
        scale = previous.abs().mean().clamp_min(1e-6)
        relative = float(((current - previous).abs().mean() / scale).item())
        state["deltas"].append(round(relative, 5))
        # A cached prediction goes stale: the scheduler keeps advancing the
        # latent while the velocity it is fed stops tracking it. The signal
        # cannot see that, because it compares consecutive first blocks and
        # those stay close precisely while the cache drifts. Capping the run
        # of skips forces the model back in before the two diverge.
        if (relative < threshold
                and branch["consecutive"] < max_consecutive_skips):
            raise _SkipRemainingBlocks
        return output

    handle = blocks[0].register_forward_hook(hook)
    original = transformer.forward

    def wrapped(*args, **kwargs):
        key = state["calls"] % 2
        state["current_key"] = key
        state["calls"] += 1
        branch = state["branches"].setdefault(
            key, {"prev_first": None, "prev_out": None, "consecutive": 0})
        try:
            out = original(*args, **kwargs)
        except _SkipRemainingBlocks:
            state["skips"] += 1
            branch["consecutive"] += 1
            branch["prev_first"] = branch["pending_first"]
            return branch["prev_out"]
        branch["consecutive"] = 0
        branch["prev_first"] = branch["pending_first"]
        branch["prev_out"] = out
        return out

    transformer.forward = wrapped
    # The handle is kept alive by the closure; it is deliberately not stored in
    # `state`, which is returned and serialised to JSON.
    state["hook_installed"] = handle is not None
    print(f"[cache] first-block cache on, threshold {threshold}", flush=True)
    return state


@app.function(image=probe_image, secrets=[HF_SECRET],
              volumes={"/cache/hf": hf_cache}, memory=32_000, timeout=1800)
def verify_export_spec(variant: str = PRIMARY, height: int = 720,
                       width: int = 1280, frames: int = 121) -> dict:
    """Check the Phase 4 VideoSpec against the real checkpoint. CPU, no weights.

    The gate before any export. Two of the more expensive mistakes on this
    project were diffusers internals that were guessed rather than read, and both
    produced a plausible result rather than an error, so every field of the spec
    that the live model can confirm is confirmed here - on a meta-device model,
    which costs nothing and downloads no weights.

    It also prices both keep-lists against the live module list and compares the
    result with the Phase 0 prediction made on the same model. Those should agree
    exactly, because it is the same code; if they do not, that is a finding and
    the export waits.
    """
    import json
    import sys

    sys.path.insert(0, "/root/pipelines")
    from model_probe import materialise_from_config, read_config
    from video_engines import (HUNYUAN_15_720P, attention_cost_ratio,
                               check_spec_against_model, latent_shape,
                               spec_vs_config)

    repo = T2V_VARIANTS[variant]
    spec = HUNYUAN_15_720P
    cfg = read_config(repo, "transformer/config.json")
    model = materialise_from_config(cfg)

    report = check_spec_against_model(spec, model, keep_scenarios=None)
    report["repo"] = repo
    report["shape"] = latent_shape(spec, height, width, frames)
    report["frames_axis_span"] = round(
        attention_cost_ratio(spec, height, width, frames, 1), 1)

    report["declared_vs_config"] = spec_vs_config(spec, cfg)
    report["config_keys"] = sorted(cfg)

    print(f"\n[spec] === {spec.name} vs {repo} ===\n"
          f"{json.dumps(report, indent=2, default=str)[:7000]}", flush=True)

    bad = []
    if report["unknown_inputs"]:
        bad.append(f"forward does not accept {report['unknown_inputs']}")
    if report["missing_required_inputs"]:
        bad.append(f"forward requires {report['missing_required_inputs']}")
    if report["unmatched_keep_patterns"]:
        bad.append(f"keep-list patterns matching nothing: "
                   f"{report['unmatched_keep_patterns']}")
    for name, cmp in report["declared_vs_config"].items():
        if not cmp["agrees"]:
            bad.append(f"{name}: spec {cmp['spec']} vs config {cmp['config']}")
    report["blocking"] = bad
    print("\n[spec] " + ("BLOCKING: " + "; ".join(bad) if bad
                         else "spec agrees with the checkpoint on every "
                              "checkable field"), flush=True)
    return report


@app.function(image=export_image, secrets=[HF_SECRET],
              volumes={"/cache/hf": hf_cache, "/onnx": onnx_cache},
              memory=180_000, cpu=8.0, timeout=10800)
def export_hunyuan_reference(variant: str = PRIMARY, height: int = 720,
                             width: int = 1280, frames: int = 121,
                             force: bool = False,
                             precision: str = "bf16",
                             optimize: bool = False) -> dict:
    """The high-precision ONNX for the Hunyuan transformer. CPU, deliberately.

    The brief notes that the dynamo exporter traces over FakeTensors, so this
    export costs roughly the weights and nothing else. That makes a GPU
    unnecessary. 8.33B is 16.7 GB at either precision.

    `precision` is bf16 or fp16, and it is not a preference. bf16 is what every
    Phase 2 and Phase 3 number was measured in and stays the default. fp16
    exists because the FP8 route moved onto the graph and
    `modelopt.onnx.quantization` is numpy-based: numpy has no bfloat16, so a
    bf16 graph fails with "Could not convert: BFLOAT16 to a corresponding NumPy
    type" and ModelOpt's own `high_precision_dtype` defaults to fp16 for
    everything it leaves alone. So an FP8 engine on this route has an fp16
    reference whether anyone chose one or not, and comparing it against a bf16
    measurement would be a cross-dtype comparison dressed up as a quantisation
    result.

    Named for what it produces rather than for one of its dtypes: the previous
    name said bf16 and would have had to lie.
    """
    import json
    import pathlib
    import sys

    import torch

    sys.path.insert(0, "/root/pipelines")
    import diffusers

    from video_engines import (HUNYUAN_15_720P, export_video_transformer,
                               latent_shape, video_profiles)

    spec = HUNYUAN_15_720P
    repo = T2V_VARIANTS[variant]
    shape = latent_shape(spec, height, width, frames)
    dtypes = {"bf16": torch.bfloat16, "fp16": torch.float16}
    if precision not in dtypes:
        raise ValueError(f"precision must be one of {sorted(dtypes)}, "
                         f"got {precision!r}")
    out = (pathlib.Path("/onnx")
           / f"{spec.name}-{width}x{height}-{frames}f-{precision}")

    if (out / "transformer.onnx").exists() and not force:
        print(f"[exp] already exported, reusing {out}", flush=True)
        onnx_cache.commit()
        return {"onnx_dir": str(out), "reused": True}

    # The class comes from the checkpoint's own config, never from a name written
    # here. Guessing a diffusers path has cost this project an hour twice.
    from model_probe import read_config

    cfg = read_config(repo, "transformer/config.json")
    cls = getattr(diffusers, cfg["_class_name"])
    print(f"[exp] {cfg['_class_name']} from {repo}", flush=True)

    tf = cls.from_pretrained(repo, subfolder="transformer",
                             dtype=dtypes[precision]).eval()
    n = sum(p.numel() for p in tf.parameters())
    print(f"[exp] loaded {n / 1e9:.2f}B params, {n * 2 / 1e9:.1f} GB "
          f"{precision}", flush=True)

    result = export_video_transformer(tf, out, spec, height, width, frames,
                                      precision=precision, optimize=optimize)
    result["profiles"] = {k: [list(s) for s in v]
                          for k, v in video_profiles(spec, shape).items()}
    result["params"] = n
    (out / "profiles.json").write_text(json.dumps(result["profiles"], indent=2))
    onnx_cache.commit()

    size = sum(f.stat().st_size for f in out.iterdir() if f.is_file())
    result["bytes_on_disk"] = size
    print(f"\n[exp] wrote {out}: {size / 1e9:.1f} GB\n"
          f"{json.dumps({k: v for k, v in result.items() if k != 'profiles'}, indent=2)}",
          flush=True)
    return result


@app.function(image=export_image, secrets=[HF_SECRET], gpu="H200",
              volumes={"/cache/hf": hf_cache, "/onnx": onnx_cache},
              memory=120_000, timeout=14400)
def capture_hunyuan_calibration(variant: str = PRIMARY, prompts: int = 2,
                                steps: int = 20, keep: int = 8,
                                height: int = 720, width: int = 1280,
                                frames: int = 121, seed: int = 20261019,
                                trim: bool = True) -> dict:
    """Capture what the transformer really sees, once, for every FP8 build.

    Captured rather than synthesised for the three reasons in
    `video_engines.capture_transformer_inputs`, the sharpest of which is that
    half of all forwards are the unconditional pass and condition on a
    distribution a conditional-only calibration set does not contain. The brief
    records that as raised on Qwen-Image and never tested.

    Captured once and reused, which is what makes section 8.4's two Hunyuan
    builds affordable: the GPU cost is paid here, and each FP8 export then
    replays the same tensors. It also makes the two builds *comparable* - they
    see identical calibration data, so the only difference between them is the
    keep-list, which is the experiment.

    `steps` is deliberately below the serving 50. amax is a maximum over a
    tensor and what it needs is coverage of the sigma range, not the exact
    ladder; a 20-step run covers the same range at 40% of the cost. Recorded as
    an assumption rather than a fact.
    """
    import json
    import pathlib
    import sys
    import time

    import torch

    sys.path.insert(0, "/root/pipelines")
    sys.path.insert(0, "/root/inference")
    import diffusers

    from video_engines import (HUNYUAN_15_720P, capture_transformer_inputs,
                               thin_calibration)
    from video_score import CALIBRATION_PROMPTS, assert_disjoint

    assert_disjoint()                      # never calibrate on the scoring set
    spec = HUNYUAN_15_720P
    repo = T2V_VARIANTS[variant]
    out = pathlib.Path("/onnx") / f"{spec.name}-calibration"
    out.mkdir(parents=True, exist_ok=True)

    pipe = diffusers.DiffusionPipeline.from_pretrained(
        repo, dtype=torch.bfloat16).to("cuda")
    if hasattr(pipe.vae, "enable_tiling"):
        pipe.vae.enable_tiling()
    if trim:
        _drop_trivial_attention_mask(trim=True)
        print("[cal] text trim on: calibrating the graph the engine will be",
              flush=True)

    store: list = []
    handle = capture_transformer_inputs(pipe.transformer, store)
    started = time.time()
    for i in range(prompts):
        prompt = CALIBRATION_PROMPTS[i % len(CALIBRATION_PROMPTS)]
        print(f"[cal] prompt {i}: {prompt[:60]}", flush=True)
        # output_type="latent" because this capture wants transformer inputs
        # and the VAE decode is pure waste here - and not merely expensive
        # waste: without tiling the 121-frame decode asked for 179.46 GiB on a
        # 139.79 GiB card and took the whole capture down after every forward
        # had already been recorded. Tiling is enabled as well, so that a
        # pipeline which ignores output_type still decodes within the card
        # rather than OOMing; Phase 2 measured tiling taking the 121-frame
        # decode from 145.7 GB to 44.6 GB.
        pipe(prompt=prompt, height=height, width=width, num_frames=frames,
             num_inference_steps=steps, output_type="latent",
             generator=torch.Generator("cuda").manual_seed(seed + i))
    calls = handle.stop()
    elapsed = time.time() - started

    # Thinned after the fact, spread over the trajectory rather than taking the
    # first few - the first calls are all high-noise.
    samples = thin_calibration(store, keep=keep * prompts)
    path = out / "samples.pt"
    # nosemgrep: trailofbits.python.pickles-in-pytorch.pickles-in-pytorch -- our own captured tensors, written and read only by this repo inside one Modal volume, and every load passes weights_only=True
    torch.save(samples, path)
    timesteps = [float(s["timestep"].flatten()[0]) for s in samples]
    meta = {
        "repo": repo, "spec": spec.name, "prompts": prompts, "steps": steps,
        "captured_calls": calls, "kept": len(samples),
        "timesteps": timesteps, "trim": trim, "seconds": round(elapsed, 1),
        "fields": sorted(samples[0]), "seed": seed,
        "height": height, "width": width, "frames": frames,
        "note": "captured at %d steps, which covers the sigma range the serving "
                "50-step ladder covers without reproducing it" % steps,
    }
    (out / "meta.json").write_text(json.dumps(meta, indent=2) + "\n")
    onnx_cache.commit()
    print(f"\n[cal] {calls} forwards in {elapsed / 60:.1f} min, kept "
          f"{len(samples)}\n{json.dumps(meta, indent=2)}", flush=True)
    return meta


@app.function(image=probe_image, timeout=900)
def inspect_image_embeds() -> dict:
    """What `image_embeds` is, and what the T2V pipeline passes for it.

    The third bf16 export died inside `self.norm_in(image_embeds)` - an argument
    with a default of None that the forward nonetheless consumes unconditionally.
    `forward_requires` did not catch it, because a default of None says nothing
    about whether the body tolerates None. So the body is read here rather than
    reasoned about, which is the third time on this project that reading beat
    inferring.

    The module is derived from the class, never from a guessed path: that guess
    has been wrong twice.
    """
    import inspect
    import re

    import diffusers

    cls = diffusers.HunyuanVideo15Transformer3DModel
    module = inspect.getmodule(cls)
    src = inspect.getsource(cls.forward)
    out: dict = {"module": module.__name__}

    # The attention processor, which is where the dense mask is actually born.
    msrc = inspect.getsource(module).splitlines()
    out["processor"] = [f"{i}: {line}" for i, line in enumerate(msrc, 1)
                        if 40 <= i <= 80 or 135 <= i <= 150]
    out["processor_classes"] = [n for n, obj in vars(module).items()
                                if inspect.isclass(obj)
                                and ("Attn" in n or "Processor" in n)]
    out["module_globals"] = [n for n in vars(module)
                             if "dispatch" in n or "attention" in n.lower()]

    lines = [(i, line) for i, line in enumerate(src.splitlines(), 1)
             if "image_embeds" in line or "norm_in" in line]
    out["forward_lines"] = [f"{i}: {line.strip()}" for i, line in lines]

    # Where norm_in and the image path are built, in __init__.
    init = inspect.getsource(cls.__init__)
    out["init_lines"] = [line.strip() for line in init.splitlines()
                         if "norm_in" in line or "image_embed" in line]

    # And what the pipeline actually hands over.
    pipe_cls = getattr(diffusers, "HunyuanVideo15Pipeline", None)
    if pipe_cls is not None:
        psrc = inspect.getsource(pipe_cls.__call__)
        plines = psrc.splitlines()
        hits = [i for i, line in enumerate(plines)
                if re.search(r"image_embeds|self\.transformer\(", line)]
        out["pipeline_call"] = [
            f"{i}: {plines[i].strip()}"
            for h in hits for i in range(max(0, h - 1), min(len(plines), h + 6))
        ]
        tsrc = inspect.getsource(cls.forward).splitlines()
        out["forward_body"] = [f"{i}: {line}" for i, line
                               in enumerate(tsrc, 1) if i <= 78]
        out["vision_constants"] = [
            line.strip() for line in inspect.getsource(pipe_cls).splitlines()
            if "vision_num_semantic_tokens" in line or "vision_states_dim" in line]
        prep = [n for n, _ in inspect.getmembers(pipe_cls, inspect.isfunction)
                if "image" in n or "embed" in n]
        out["pipeline_helpers"] = prep
        for name in prep:
            out[f"helper_{name}"] = inspect.getsource(
                getattr(pipe_cls, name))[:1800]

    for key, value in out.items():
        print(f"\n[img] === {key} ===", flush=True)
        print(value if isinstance(value, str) else "\n".join(map(str, value)),
              flush=True)
    return out


# An H200, and for one reason only: ModelOpt's ONNX machinery initialises
# TensorRT during preprocessing, so a CPU container aborts with a SIGABRT no
# try/except can catch, and the calibration forwards themselves have to run
# somewhere. 8.3B at fp16 is 16.6 GB of weights plus activations at 111,600
# tokens, which Phase 2 measured the whole trimmed pipeline doing in 64.0 GB.
@app.function(image=export_image, secrets=[HF_SECRET], gpu="H200",
              volumes={"/cache/hf": hf_cache, "/onnx": onnx_cache},
              memory=MAX_MEMORY_MIB, cpu=16.0, timeout=28800)
def export_hunyuan_fp8(variant: str = PRIMARY, keep_list: str = "conservative",
                       height: int = 720, width: int = 1280, frames: int = 121,
                       force: bool = False, precision: str = "fp16",
                       calibration_eps: str = "trt",
                       calibration_method: str = "max",
                       samples: int = 8,
                       disable_mha_qdq: bool = True) -> dict:
    """FP8 for one keep-list, by quantising the graph. Not the model.

    Section 8.4 calls for two builds of this model differing in exactly one
    thing: whether the per-block modulators are quantised. They are 32.85% of
    the weight, which makes this the only checkpoint in the repo where the open
    question in docs/fp8-when-it-pays.md has a consequential answer either way.
    Both replay the same captured calibration, so the keep-list is the only
    variable.

    **The route changed and the deliverable did not.** The brief's method was
    ModelOpt on the torch model followed by the legacy ONNX exporter, and both
    halves are measured and blocked: the legacy exporter needs ~1,674 GB at this
    envelope against Modal's 344 GB ceiling, and dynamo cannot trace a quantised
    model at all. So FP8 is applied to the exported graph instead, which is
    proportional to weights rather than to activations. Proven end to end on a
    two-layer model first; see prove_onnx_fp8_route.

    Three steps of the old route are simply gone, and with them the failure they
    guarded. ModelOpt's ONNX path emits FP8 E4M3 zero-points directly, so there
    is no forcing quantizers to 8 bits, no 127/448 amax rescale into INT8 Q/DQ
    and no zero-point rewrite afterwards - the step that, if missed, built a
    perfectly good INT8 engine with nothing saying so.

    What replaces them is a translation problem. The keep-list was module names
    and is now node-name regexes, so it is resolved against the graph and
    **priced twice**: once on the graph and once on a meta-device model by the
    code Phase 0 used. Those two numbers are the same keep-list seen through two
    representations and they have to agree, because if they do not then the
    keep-list did not survive the move and the build is quantising modulation
    while reporting that it is not.
    """
    import json
    import pathlib
    import sys
    import time

    import torch

    sys.path.insert(0, "/root/pipelines")
    from model_probe import (materialise_from_config, param_rows,
                             quantised_param_share, read_config)
    from video_engines import (HUNYUAN_15_720P, graph_keep_list,
                               inspect_fp8_graph, onnx_calibration_arrays,
                               video_profiles, latent_shape)

    spec = HUNYUAN_15_720P
    if keep_list not in spec.keep_lists:
        raise ValueError(f"keep_list must be one of {sorted(spec.keep_lists)}")
    keep = spec.keep_lists[keep_list]
    repo = T2V_VARIANTS[variant]
    shape = latent_shape(spec, height, width, frames)
    root = pathlib.Path("/onnx")
    src_dir = root / f"{spec.name}-{width}x{height}-{frames}f-{precision}"
    out = root / f"{spec.name}-{width}x{height}-{frames}f-fp8-{keep_list}"

    if (out / "transformer.onnx").exists() and not force:
        print(f"[fp8] already built, reusing {out}", flush=True)
        onnx_cache.commit()
        return {"onnx_dir": str(out), "reused": True, "keep_list": keep_list}
    if not (src_dir / "transformer.onnx").exists():
        raise RuntimeError(
            f"no {precision} graph at {src_dir}. Run\n"
            f"  modal run serverless/modal_hunyuan_build.py::"
            f"export_hunyuan_reference --precision {precision}\n"
            f"first. bf16 will not do: ModelOpt's ONNX path is numpy-based and "
            f"numpy has no bfloat16.")

    calib_dir = root / f"{spec.name}-calibration"
    if not (calib_dir / "samples.pt").exists():
        raise RuntimeError(
            f"no calibration at {calib_dir}; run capture_hunyuan_calibration "
            f"first. Calibrating on synthetic latents would miss the "
            f"unconditional pass, which is half of all forwards.")
    # nosemgrep: trailofbits.python.pickles-in-pytorch.pickles-in-pytorch -- our own captured tensors; weights_only=True loads tensors only, never pickled code
    captured = torch.load(calib_dir / "samples.pt", map_location="cpu",
                          weights_only=True)
    calib_meta = json.loads((calib_dir / "meta.json").read_text())
    arrays, array_meta = onnx_calibration_arrays(
        captured, spec, dtype="float16" if precision == "fp16" else "float32",
        limit=samples)
    print(f"[fp8] calibration: {array_meta['samples_used']} of "
          f"{array_meta['samples_captured']} captured forwards from "
          f"{calib_meta['prompts']} prompts, shapes "
          f"{array_meta['shapes']}", flush=True)
    if array_meta["discarded_other_shapes"]:
        print(f"[fp8] note: {array_meta['discarded_other_shapes']} forwards "
              f"discarded for a different text length - a single ndarray "
              f"cannot hold rows of different widths", flush=True)

    # The keep-list, on the graph.
    graph_report = graph_keep_list(src_dir / "transformer.onnx", keep)
    print(f"[fp8] keep-list '{keep_list}' claims "
          f"{graph_report['node_count']} nodes and "
          f"{graph_report['kept_weight_share']:.2%} of the weight, plan-size "
          f"floor {graph_report['predicted_plan_ratio_floor']:.3f}", flush=True)
    # Blocking, not a warning. verify_export_spec has already checked every
    # pattern against the quantisable modules of the real model, so by the time
    # a build runs, a pattern that matches on the model and not on the graph is
    # a *translation* failure - which is the whole risk of having moved FP8 onto
    # the graph. It is also the failure with no symptom: the layer gets
    # quantised, the plan builds, the clip renders, and the only trace is a
    # quality result nobody can attribute.
    #
    # This is what the exporter's optimiser used to cause. It renamed the main
    # data path, so `proj_out` resolved on the model and vanished on the graph.
    # optimize=False fixed that; this makes sure nothing else reintroduces it.
    if graph_report["unmatched_patterns"]:
        raise RuntimeError(
            f"keep-list patterns resolve on the model but not on the graph: "
            f"{graph_report['unmatched_patterns']}. Only "
            f"{graph_report['named_weight_share']:.1%} of this graph's weight "
            f"carries a parameter name, so the keep-list cannot reach the rest. "
            f"Re-export with optimize=False, or run verify_export_spec if the "
            f"patterns are wrong on the model too.")

    # And the same keep-list on a meta-device model, by Phase 0's own code. Two
    # representations of one decision; if they disagree the translation is wrong.
    cfg = read_config(repo, "transformer/config.json")
    meta_model = materialise_from_config(cfg)
    torch_report = quantised_param_share(
        param_rows(meta_model), exact=keep.get("exact", ()),
        contains=keep.get("contains", ()))
    # Not the same denominator: the torch share is over *all* parameters and the
    # graph share is over quantisable weights only, because a 1-D initializer is
    # not a thing FP8 shrinks. So the comparable pair is kept-over-quantisable.
    torch_quantisable = (torch_report["quantised_params"]
                         + torch_report["kept_by_keeplist_params"])
    torch_kept_share = (torch_report["kept_by_keeplist_params"]
                        / torch_quantisable)
    drift = abs(torch_kept_share - graph_report["kept_weight_share"])
    print(f"[fp8] same keep-list, two representations: graph "
          f"{graph_report['kept_weight_share']:.4%} vs meta model "
          f"{torch_kept_share:.4%}, drift {drift:.2e}", flush=True)
    if drift > 0.01:
        raise RuntimeError(
            f"the keep-list did not survive the move to the graph: it holds "
            f"{torch_kept_share:.2%} of quantisable weight on the model and "
            f"{graph_report['kept_weight_share']:.2%} on the graph. "
            f"Denominators were {torch_quantisable:,} params on the model and "
            f"{graph_report['total_weight_params']:,} on the graph, across "
            f"{graph_report['weight_initializers']} weight initializers. Building "
            f"would quantise modulation while reporting that it does not.")

    out.mkdir(parents=True, exist_ok=True)

    # The same 8-GiB-shaped mistake, one layer down. ModelOpt builds its own
    # onnxruntime session and never exposes the TensorRT provider's workspace,
    # and TensorRT silently drops any tactic whose scratch exceeds it - leaving
    # the unfused attention tactic, which wants 457 GB at this envelope. The
    # reference plan hit exactly that and built the moment the workspace went
    # from 8 GiB to 64; this is the only lever on the session ModelOpt owns.
    import os

    os.environ.setdefault("ORT_TENSORRT_MAX_WORKSPACE_SIZE",
                          str(64 << 30))
    print(f"[fp8] ORT TensorRT workspace "
          f"{int(os.environ['ORT_TENSORRT_MAX_WORKSPACE_SIZE']) / 2**30:.0f} GiB",
          flush=True)

    from modelopt.onnx.quantization import quantize as onnx_quantize

    eps = [e.strip() for e in calibration_eps.split(",") if e.strip()]
    started = time.time()
    print(f"[fp8] quantising {src_dir.name} -> {out.name}, calibration "
          f"'{calibration_method}' on {eps}", flush=True)
    onnx_quantize(
        str(src_dir / "transformer.onnx"),
        quantize_mode="fp8",
        calibration_data=arrays,
        calibration_method=calibration_method,
        calibration_eps=eps,
        nodes_to_exclude=graph_report["nodes_to_exclude"],
        # True, and not as a preference. ModelOpt decides whether attention
        # MatMuls get Q/DQ by *running the graph* to read two integers off an
        # attention input - seq_len and head_size - and onnxruntime does not
        # fuse attention. At the locked envelope that asked for 457 GB for one
        # MatMul (75,600^2 x 40 heads x 2 bytes, the entire score matrix) and
        # the build died before calibration began. With this set the same
        # function short-circuits on a name match and never executes anything.
        #
        # The cost is the thing section 8 is about: Phase 2 priced attention at
        # 72% of Wan's FLOPs and 90% of Hunyuan's, so an engine built this way
        # has FP8 acting on the projections alone. That is a real measurement
        # of a real engine and a floor on what FP8 can be worth here, not an
        # answer to whether attention *could* be quantised - which needs that
        # shape lookup to stop being a forward pass.
        disable_mha_qdq=disable_mha_qdq,
        # Required, not optional: the graph is 16.59 GB and a protobuf cannot
        # exceed 2 GB, so without this the write fails at the very end.
        use_external_data_format=True,
        high_precision_dtype="fp16",
        output_path=str(out / "transformer.onnx"),
    )
    elapsed = time.time() - started

    checked = inspect_fp8_graph(out / "transformer.onnx",
                               expected_inputs=spec.transformer_inputs,
                               excluded=graph_report["nodes_to_exclude"])
    size = sum(f.stat().st_size for f in out.iterdir() if f.is_file())
    src_size = sum(f.stat().st_size for f in src_dir.iterdir() if f.is_file())
    profiles = {k: [list(s) for s in v]
                for k, v in video_profiles(spec, shape).items()}
    (out / "profiles.json").write_text(json.dumps(profiles, indent=2))

    result = {
        "onnx_dir": str(out), "source": str(src_dir), "keep_list": keep_list,
        "precision": "fp8", "reference_precision": precision,
        "seconds": round(elapsed, 1), "shape": shape,
        "bytes_on_disk": size, "reference_bytes": src_size,
        "onnx_size_ratio": round(size / src_size, 3),
        "graph_keep_list": {k: v for k, v in graph_report.items()
                            if k != "nodes_to_exclude"},
        "meta_model_kept_share": torch_kept_share,
        "keep_list_drift": drift,
        "calibration": {**calib_meta, **array_meta},
        "verification": checked,
    }
    # Beside the artifact, not only in a log. The plan-size gate needs the
    # quantised share to compute its floor, and a number that exists only in
    # stdout is a number the next step has to be told rather than read.
    (out / "build.json").write_text(
        json.dumps(result, indent=2, default=str) + "\n")
    onnx_cache.commit()
    print(f"\n[fp8] {json.dumps(result, indent=2, default=str)}", flush=True)
    # The ONNX gets *bigger* on this route - weights stay fp16 and Q/DQ is added
    # on top - so this ratio is not the plan-size ratio and must never be read
    # as one. Compression happens at TensorRT build time, which is where section
    # 8.5's gate has to measure.
    print(f"\n[fp8] {size / 1e9:.1f} GB against {src_size / 1e9:.1f} GB of "
          f"{precision} reference ({result['onnx_size_ratio']}x - the ONNX "
          f"grows on this route; the plan-size ratio is a property of the built "
          f"plan)", flush=True)
    if not checked["is_fp8"]:
        raise RuntimeError(
            f"quantised, but the zero-points are {checked['zero_point_dtypes']} "
            f"rather than FP8 - TensorRT would build INT8 from this and nothing "
            f"would say so")
    if not checked["keep_list_honoured"]:
        raise RuntimeError(
            f"the keep-list was not honoured: "
            f"{len(checked['keep_list_violations'])} kept nodes have a "
            f"DequantizeLinear on their input, and "
            f"{checked['kept_nodes_found']} of "
            f"{checked['kept_nodes_expected']} patterns matched a node at all")
    print(f"[fp8] FP8 E4M3, {checked['quantize_linear']} QuantizeLinear, "
          f"keep-list honoured on all {checked['kept_nodes_found']} nodes",
          flush=True)
    # The number section 8's conclusion turns on. Attention is 90% of this
    # model's FLOPs, and ModelOpt only quantises attention MatMuls when the
    # graph matches its fp8 fMHA v2 pattern - which a bespoke graph that
    # assembles its own conditioning and carries no mask might not.
    share = checked["attention_quantised_share"]
    print(f"[fp8] attention: {checked['attention_matmul_quantised']} of "
          f"{checked['attention_matmul']} activation MatMuls quantised"
          + ("" if share is None else
             f" ({share:.1%}) - FP8 "
             + ("reaches attention, so the 90% of FLOPs Phase 2 measured is in "
                "scope" if share > 0.5 else
                "does NOT reach attention, so it acts on the projections only "
                "and the honest ceiling is a tenth of the arithmetic")),
          flush=True)
    return result


@app.function(image=export_image, secrets=[HF_SECRET], gpu="H200",
              volumes={"/cache/hf": hf_cache}, memory=120_000, timeout=3600)
def verify_hunyuan_graph(variant: str = PRIMARY, height: int = 720,
                         width: int = 1280, frames: str = "5,21,49") -> dict:
    """The equivalence gate for the bespoke T2V graph. On a GPU, where it is cheap.

    This was a CPU step inside the bf16 export for one revision, and it cost
    more than the export it was guarding: two 8.33B forwards over a 9,185-token
    joint sequence is roughly 1.5e14 FLOPs each, which is a minute on an H200 and
    most of an hour on eight CPU cores. A gate nobody can afford to run is not a
    gate, so it moved to where it costs a minute.

    Run at several frame counts, because the thing being checked is that the
    equivalence does not depend on the latent length - if it did, the claim
    "dropping the masked tail is a truncation" would be false in a way a single
    shape could hide.
    """
    import json
    import sys

    import torch

    sys.path.insert(0, "/root/pipelines")
    import diffusers

    from model_probe import read_config
    from video_engines import (HUNYUAN_15_720P, verify_component_equivalence,
                               verify_graph_equivalence)

    spec = HUNYUAN_15_720P
    repo = T2V_VARIANTS[variant]
    cfg = read_config(repo, "transformer/config.json")
    cls = getattr(diffusers, cfg["_class_name"])
    tf = cls.from_pretrained(repo, subfolder="transformer",
                             dtype=torch.bfloat16).to("cuda").eval()
    print(f"[eqv] loaded {sum(p.numel() for p in tf.parameters()) / 1e9:.2f}B "
          f"params on cuda", flush=True)

    # The gate, per component, on the card that serves. The full-forward
    # numbers below are reported as context and are deliberately not the gate:
    # 54 blocks amplify a sub-epsilon per-operation difference into something
    # twice epsilon, which docs/video-amplification.md predicts and Phase 2
    # measured at pipeline scale as a 7.14% different clip from a change exact
    # to 8.87e-06 per attention call.
    components = verify_component_equivalence(tf, spec)
    for name, value in sorted(components["components"].items(),
                              key=lambda kv: -kv[1]):
        print(f"[eqv] component {name:14s} {value:.3e} "
              f"{'OK' if value < components['dtype_eps'] else 'OVER EPSILON'}",
              flush=True)
    print(f"[eqv] worst component {components['worst_component']} at "
          f"{components['worst_relative']:.3e} against {components['dtype']} "
          f"epsilon {components['dtype_eps']:.3e} -> "
          f"{'PASS' if components['all_below_eps'] else 'FAIL'}", flush=True)

    counts = [int(f) for f in frames.split(",") if f.strip()]
    results = []
    for count in counts:
        report = verify_graph_equivalence(tf, spec, height, width, count)
        report["frames"] = count
        report["glyph_stream"] = "full"
        results.append(report)
        # And again with the glyph stream empty, which is the case that ships.
        # inspect_text_masks read the pipeline's own encoders: Qwen2.5-VL came
        # back with 17 to 20 valid positions of 1000, and ByT5 with **zero** of
        # 256, on all three prompts - none of which asked for legible text to be
        # rendered. The default above gives the glyph stream as many real tokens
        # as the prompt stream, which no prompt produces, so the equivalence
        # claim has never been tested on the shape serving will actually send.
        empty = verify_graph_equivalence(tf, spec, height, width, count,
                                         text_len=20, text_2_len=0)
        empty["frames"] = count
        empty["glyph_stream"] = "empty"
        results.append(empty)
        # The same keys the line below uses: `control` and `ratio_to_control`.
        # Spelling them `floor` and `ratio` here cost a whole H200 run, which
        # died on the print *after* both forwards had been computed.
        #
        # And no ratio when the control is zero. The first version printed
        # "ratio 13573346659.54, tolerance 2.0" next to a result that is fine,
        # which is the same defect as the six FAIL labels the line below exists
        # to avoid: a number divided by an exact zero is not a measurement, and
        # printing it as one invites someone to act on it.
        control = empty["control"]["relative"]
        print(f"[eqv] {count:3d} frames, 20 valid mllm and an EMPTY glyph "
              f"stream - the shape that ships: one forward differs "
              f"{empty['graph']['relative']:.3e}"
              + (f", against an exact-change control of {control:.3e} "
                 f"(ratio {empty['ratio_to_control']:.2f}, tolerance "
                 f"{empty['tolerance']})" if control > 0 else
                 "; the exact-change control is exactly 0, so masked positions "
                 "are neutral to the bit and there is no floor to normalise "
                 "against - compare it to the component gate above"),
              flush=True)
        # No PASS/FAIL here: a full forward is not the gate, and labelling it
        # one printed six FAILs beside a passing build, which is worse than
        # printing nothing.
        print(f"[eqv] {count:3d} frames, {report['shape']}: one forward differs "
              f"by {report['graph']['relative']:.3e}; the exact-change control "
              f"is {report['control']['relative']:.3e}, so masked positions are "
              f"neutral to the bit and this is amplification", flush=True)
        torch.cuda.empty_cache()

    worst = max(results, key=lambda r: r["graph"]["relative"])
    out = {"spec": spec.name, "repo": repo, "frames": counts,
           "components": components,
           "forward_results": results,
           "worst_forward_relative": worst["graph"]["relative"],
           # The control is exactly zero at every frame count: padding the
           # stream to 1000 or 500 positions gives bit-identical output, which
           # is what proves masked positions are exactly neutral and therefore
           # that removing them is a different operation rather than a no-op.
           "forward_control": [r["control"]["relative"] for r in results],
           "amplification": (worst["graph"]["relative"]
                             / max(components["worst_relative"], 1e-12)),
           "gate": "component", "passed": components["all_below_eps"]}
    print(f"\n[eqv] {json.dumps(out, indent=2)}", flush=True)
    print(f"[eqv] one forward differs by {out['worst_forward_relative']:.3e}, "
          f"{out['amplification']:.0f}x the worst component. That is "
          f"amplification through 54 blocks, not disagreement.", flush=True)
    if not components["all_below_eps"]:
        raise RuntimeError(
            f"the T2V graph's {components['worst_component']} differs from "
            f"diffusers by {components['worst_relative']:.3e}, above "
            f"{components['dtype']} epsilon {components['dtype_eps']:.3e}. That "
            f"is a different computation, not a truncation of the masked tail, "
            f"and exporting it would give the engine a wrong bf16 reference.")
    return out


@app.function(image=export_image, secrets=[HF_SECRET], gpu="H200",
              volumes={"/cache/hf": hf_cache}, memory=120_000, cpu=8.0,
              timeout=3600)
def isolate_graph_difference(variant: str = PRIMARY, text_len: int = 32,
                             latent_tokens: str = "128,7200") -> dict:
    """Which part of the T2V graph is not a truncation. One component at a time.

    The controlled gate came back with a control of **exactly zero**: padding the
    Qwen2.5-VL stream to 1000 positions or to 500 gives bit-identical output, so
    there is no accumulation noise floor here and the graph's 1.5e-02 is a real
    semantic difference. Good news, in the sense that it is findable.

    Three candidates, tested separately rather than reasoned about:

      1. `context_embedder`, the token refiner, which *takes* the mask. If it
         pools over the sequence by total length rather than by valid count,
         a trimmed stream with an all-ones mask is not the same input.
      2. `context_embedder_2`, which takes no mask at all.
      3. the attention itself, where removing masked rows from the sequence
         should be exact and may not be.

    Runs on CPU: these are the small modules, and the one expensive component is
    deliberately not in the test.
    """
    import json
    import sys

    import torch

    sys.path.insert(0, "/root/pipelines")
    import diffusers

    from model_probe import read_config
    from video_engines import HUNYUAN_15_720P as spec

    repo = T2V_VARIANTS[variant]
    cfg = read_config(repo, "transformer/config.json")
    cls = getattr(diffusers, cfg["_class_name"])
    tf = cls.from_pretrained(repo, subfolder="transformer",
                             dtype=torch.bfloat16).to("cuda").eval()

    kw = {"dtype": torch.bfloat16, "device": "cuda"}
    torch.manual_seed(0)
    text = torch.randn(1, text_len, spec.text_dim, **kw)
    text_2 = torch.randn(1, text_len, spec.text_2_dim, **kw)
    timestep = torch.tensor([500.0], **kw)
    shipped_pad = spec.text_len_padded - spec.image_tokens - spec.text_2_len

    def prefix_mask(width: int) -> torch.Tensor:
        mask = torch.zeros(1, width, dtype=torch.bool, device="cuda")
        mask[:, :text_len] = True
        return mask

    out: dict = {"text_len": text_len, "shipped_pad": shipped_pad}

    def relative(a, b) -> float:
        scale = a.float().abs().mean().clamp_min(1e-12)
        return float((a.float() - b.float()).abs().mean() / scale)

    with torch.no_grad():
        # 1. The token refiner, padded-with-mask against trimmed-with-ones.
        padded = torch.zeros(1, shipped_pad, spec.text_dim, **kw)
        padded[:, :text_len] = text
        ref = tf.context_embedder(padded, timestep, prefix_mask(shipped_pad))
        trimmed = tf.context_embedder(
            text, timestep,
            torch.ones(1, text_len, dtype=torch.bool, device="cuda"))
        out["refiner_relative"] = relative(ref[:, :text_len], trimmed)
        out["refiner_shapes"] = [list(ref.shape), list(trimmed.shape)]
        # Is the refiner's output for the *padded* tail even zero? If it is not,
        # those positions carry content that the reorder then zeroes.
        out["refiner_tail_abs_mean"] = float(
            ref[:, text_len:].float().abs().mean())

        # 2. The ByT5 embedder, which takes no mask.
        padded_2 = torch.zeros(1, spec.text_2_len, spec.text_2_dim, **kw)
        padded_2[:, :text_len] = text_2
        ref_2 = tf.context_embedder_2(padded_2)
        trimmed_2 = tf.context_embedder_2(text_2)
        out["byt5_relative"] = relative(ref_2[:, :text_len], trimmed_2)
        out["byt5_tail_abs_mean"] = float(
            ref_2[:, text_len:].float().abs().mean())

        # 3. One block, which is the level at which the claim is actually made.
        #
        # Phase 2 measured the trim at 8.87e-06 relative *per attention call*,
        # 450x below bf16 epsilon, and docs/video-amplification.md records what
        # happens to a difference that small over a whole trajectory: it becomes
        # a visibly different clip. 54 blocks is already 54 doublings of that
        # road, so comparing full-forward outputs measures amplification rather
        # than equivalence. The structural claim - that dropping masked positions
        # is a truncation - lives at one block, and that is where it is tested.
        from video_engines import (install_maskless_attention,
                                   restore_attention, snapshot_attention)

        block = tf.transformer_blocks[0]
        temb = tf.time_embed(timestep, timestep_r=None)
        rope = None

        joint_valid = torch.cat([ref_2[:, :text_len], ref[:, :text_len]], dim=1)
        joint_padded = torch.cat([
            ref_2[:, :text_len], ref[:, :text_len],
            torch.zeros(1, spec.image_tokens, joint_valid.shape[-1], **kw),
            torch.zeros_like(ref_2[:, text_len:]),
            torch.zeros_like(ref[:, text_len:]),
        ], dim=1)
        padded_mask = torch.zeros(1, joint_padded.shape[1], dtype=torch.bool,
                                  device="cuda")
        padded_mask[:, :2 * text_len] = True

        # Swept over latent length, because the hypothesis is about the
        # *attention backend*: dispatch_attention_fn picks a different kernel for
        # a masked and an unmasked call, and the two accumulate differently. At
        # 128 tokens both land on the same path and agree to the bit; if the
        # difference appears only at a realistic length, that is the answer, and
        # it is the same 8.87e-06 per call Phase 2 measured for the trim.
        width = tf.config.num_attention_heads * tf.config.attention_head_dim
        out["block_sweep"] = {}
        for tokens in (int(t) for t in latent_tokens.split(",") if t.strip()):
            latent = torch.randn(1, tokens, width, **kw)
            original = snapshot_attention(tf)
            try:
                with_mask = block(latent, joint_padded, temb, padded_mask, rope)
                install_maskless_attention(tf)
                maskless = block(latent, joint_valid, temb, None, rope)
            finally:
                restore_attention(tf, original)
            out["block_sweep"][str(tokens)] = {
                "latent_relative": relative(with_mask[0], maskless[0]),
                "text_relative": relative(with_mask[1][:, :2 * text_len],
                                          maskless[1]),
            }
            print(f"[iso] one block at {tokens:,} latent tokens: latent "
                  f"{out['block_sweep'][str(tokens)]['latent_relative']:.3e}, "
                  f"text {out['block_sweep'][str(tokens)]['text_relative']:.3e}",
                  flush=True)

    print(f"\n[iso] {json.dumps(out, indent=2)}", flush=True)
    for key in ("refiner_relative", "byt5_relative"):
        verdict = "EXACT" if out[key] < 1e-6 else "DIFFERS"
        print(f"[iso] {key}: {out[key]:.3e} -> {verdict}", flush=True)
    return out


@app.function(image=export_image, volumes={"/onnx": onnx_cache},
              memory=64_000, cpu=4.0, timeout=3600)
def inspect_onnx(onnx_dir: str = "", top: int = 12) -> dict:
    """Read the exported graph back and check it is what was intended.

    An export that finishes is not an export that is right. Two specific things
    are checked here because both have cost this project real time elsewhere:

      * **No mask.** The whole point of the bespoke graph is that diffusers'
        `mask.view(b,1,1,S).repeat(1,1,S,1)` is absent, not folded. A constant
        the size of the joint sequence squared would be a 12.45 GB initializer
        baked into the engine, so the largest initializers are listed and
        anything that could be one is named.
      * **The declared shapes.** The graph's own input shapes are compared
        against dims.json, which was written before the trace. If they disagree,
        the file serving reads back describes a different engine - and nothing
        else would notice.
    """
    import json
    import pathlib
    import sys

    import onnx

    sys.path.insert(0, "/root/pipelines")
    from video_engines import attention_matmuls

    root = pathlib.Path("/onnx")
    if not onnx_dir:
        candidates = sorted(p for p in root.iterdir() if p.is_dir())
        if not candidates:
            raise RuntimeError(f"nothing under {root}")
        onnx_dir = str(candidates[-1])
    directory = pathlib.Path(onnx_dir)
    path = directory / "transformer.onnx"
    dims = json.loads((directory / "dims.json").read_text())

    # Shapes and node types only: the weights stay on disk.
    model = onnx.load(str(path), load_external_data=False)
    graph = model.graph

    def shape_of(value) -> list:
        return [d.dim_param or d.dim_value
                for d in value.type.tensor_type.shape.dim]

    inputs = {v.name: shape_of(v) for v in graph.input}
    outputs = {v.name: shape_of(v) for v in graph.output}

    ops: dict[str, int] = {}
    for node in graph.node:
        ops[node.op_type] = ops.get(node.op_type, 0) + 1

    # Attention, counted rather than named. A projection MatMul consumes a
    # weight; an attention MatMul multiplies two activations, and that is the
    # only distinction needed to find them - no architecture knowledge, no node
    # naming convention. The number decides most of the FP8 case on video:
    # Phase 2 priced attention at 90% of Hunyuan's FLOPs and 72% of Wan's, and
    # ModelOpt excludes attention MatMuls from FP8 unless the graph matches the
    # fp8 fMHA v2 pattern, which is a property of this file and not of the
    # config. Whether they actually got Q/DQ is then read off the built FP8
    # graph by video_engines.inspect_fp8_graph, on the same count.
    activation_matmuls = attention_matmuls(graph)

    # Initializers by element count, which is what a baked mask would show up as.
    sizes = []
    for init in graph.initializer:
        count = 1
        for d in init.dims:
            count *= d
        sizes.append((count, init.name, list(init.dims)))
    sizes.sort(reverse=True)

    joint = dims.get("tokens", 0) + dims.get("joint_text_keep", 0)
    # A baked mask is joint *squared*, not joint. The first version of this
    # check used `>= joint` and flagged 779 ordinary weight matrices - a
    # 12288x2048 modulation weight is 25M elements against a joint sequence of
    # 112,112 - which is a check that cries wolf and would be switched off
    # within a week. The real target is 1.26e10 elements.
    mask_size = joint * joint
    suspects = [(c, n, d) for c, n, d in sizes if c >= mask_size // 4]
    # And a boolean initializer of any real size is a mask by another name.
    bool_type = onnx.TensorProto.BOOL
    bools = [{"name": i.name, "dims": list(i.dims)} for i in graph.initializer
             if i.data_type == bool_type
             and (lambda d: [1] and all(d) and d)(list(i.dims))]

    # Every op type, not the top few. The FP8 build failed with TensorRT
    # UNSUPPORTED_NODE on SplitToSequence and SequenceAt - which is how the
    # dynamo exporter lowers torch.chunk, and which the exporter's optimiser is
    # what normally folds into a plain Split. A truncated op census could not
    # have shown that, and TensorRT's own refusal is the only other way to find
    # out, which costs a container.
    unsupported = {op: n for op, n in ops.items()
                   if op in ("SplitToSequence", "SequenceAt", "SequenceConstruct",
                             "SequenceInsert", "SequenceEmpty", "SequenceLength",
                             "SequenceErase", "SplitToSequence", "ConcatFromSequence",
                             "Loop", "Scan", "If", "Optional", "OptionalGetElement")}
    report = {
        "dir": str(directory),
        "activation_matmul": len(activation_matmuls),
        "all_ops": dict(sorted(ops.items(), key=lambda kv: -kv[1])),
        "tensorrt_unsupported_ops": unsupported,
        "onnx_bytes": path.stat().st_size,
        "total_bytes": sum(f.stat().st_size for f in directory.iterdir()
                           if f.is_file()),
        "ir_version": model.ir_version,
        "opset": [{"domain": o.domain, "version": o.version}
                  for o in model.opset_import],
        "inputs": inputs,
        "outputs": outputs,
        "node_count": len(graph.node),
        "distinct_ops": len(ops),
        "top_ops": dict(sorted(ops.items(), key=lambda kv: -kv[1])[:top]),
        "largest_initializers": [{"name": n, "dims": d, "elements": c}
                                 for c, n, d in sizes[:top]],
        "joint_sequence": joint,
        "mask_would_be_elements": mask_size,
        # Anything within a factor of four of joint-squared is a mask or a
        # mistake; nothing legitimate in this model is that large.
        "mask_sized_initializers": [
            {"name": n, "dims": d, "elements": c} for c, n, d in suspects],
        "bool_initializers": bools,
        "declared_inputs": dims.get("inputs"),
        "declared_latent": dims.get("latent"),
    }

    graph_latent = inputs.get("hidden_states")
    report["latent_agrees_with_dims"] = (
        graph_latent is not None
        and [x for x in graph_latent if isinstance(x, int)]
        == [x for x in (dims.get("latent") or []) if isinstance(x, int)])
    report["inputs_agree_with_dims"] = (
        sorted(inputs) == sorted(dims.get("inputs") or []))

    print(f"\n[onnx] {json.dumps(report, indent=2)}", flush=True)
    problems = []
    if not report["inputs_agree_with_dims"]:
        problems.append(f"graph inputs {sorted(inputs)} vs dims.json "
                        f"{sorted(dims.get('inputs') or [])}")
    if not report["latent_agrees_with_dims"]:
        problems.append(f"graph latent {graph_latent} vs dims.json "
                        f"{dims.get('latent')}")
    if suspects:
        problems.append(f"{len(suspects)} initializers within a factor of four "
                        f"of joint-squared ({mask_size:,} elements) - a baked "
                        f"mask looks exactly like this: {suspects[:3]}")
    if bools:
        problems.append(f"boolean initializers present, which is what a mask "
                        f"is: {bools[:3]}")
    report["problems"] = problems
    print("\n[onnx] " + ("PROBLEMS: " + "; ".join(problems) if problems
                         else "the graph matches dims.json and carries no "
                              "initializer big enough to be a mask"),
          flush=True)
    return report


@app.function(image=export_image, volumes={"/onnx": onnx_cache},
              memory=32_000, timeout=1800)
def inspect_keep_list(onnx_dir: str, spec_name: str = "",
                      keep_list: str = "conservative") -> dict:
    """Resolve a keep-list against an exported graph, before paying to build.

    Generic over both models because the volume is shared and the question is
    the same: can this keep-list actually reach the layers it names.

    It exists because the answer turned out to be model-dependent. Hunyuan's
    graph keeps every parameter name - its largest initializer is
    `m.transformer_blocks.9.norm1.linear.weight` - while Wan's largest weights
    come back as `val_9711` and `val_9709`, because the dynamo exporter's
    optimiser renames the tensors it rewrites. A keep-list anchored on parameter
    names is worth exactly the share of weight whose names survived, and that
    share is a property of the file rather than of the architecture, so it is
    read here rather than predicted.
    """
    import json
    import pathlib
    import sys

    import onnx

    sys.path.insert(0, "/root/pipelines")
    from video_engines import (GEMM_OPS, HUNYUAN_15_720P, WAN22_A14B,
                               graph_keep_list, weight_name_origins)

    directory = pathlib.Path(onnx_dir)
    path = directory / "transformer.onnx"
    specs = {s.name: s for s in (HUNYUAN_15_720P, WAN22_A14B)}
    if not spec_name:
        spec_name = next((n for n in specs if directory.name.startswith(n)), "")
    if spec_name not in specs:
        raise ValueError(f"spec must be one of {sorted(specs)}, got "
                         f"{spec_name!r} (from directory {directory.name})")
    spec = specs[spec_name]
    keep = spec.keep_lists[keep_list]

    graph = onnx.load(str(path), load_external_data=False).graph
    origins = weight_name_origins(path)

    # And the node names, since they are the other possible anchor: if the
    # weights lost their names but the nodes kept module paths, a keep-list
    # could be expressed over nodes instead. (They did not: the names come back
    # as `node_linear_3` and `node_MatMul_187`, with no module path at all.)
    gemm_nodes = [n.name for n in graph.node if n.op_type in GEMM_OPS]
    named_nodes = [n for n in gemm_nodes if "/" in n or "." in n]

    report = graph_keep_list(path, keep)
    out = {
        "dir": str(directory), "spec": spec_name, "keep_list": keep_list,
        "weight_by_name_origin": origins["by_origin"],
        "protectable_modules": origins["protectable_modules"],
        "gemm_nodes": len(gemm_nodes),
        "gemm_nodes_with_a_path_in_the_name": len(named_nodes),
        "gemm_node_samples": gemm_nodes[:6],
        "resolved": {k: v for k, v in report.items()
                     if k != "nodes_to_exclude"},
    }
    print(f"\n[keep] {json.dumps(out, indent=2)}", flush=True)
    share = report["named_weight_share"]
    print(f"\n[keep] {100 * share:.1f}% of quantisable weight carries a "
          f"parameter name; the keep-list reaches "
          f"{report['kept_weight_share']:.2%} of it across "
          f"{report['node_count']} nodes"
          + (f"; patterns matching nothing: {report['unmatched_patterns']}"
             if report["unmatched_patterns"] else ""), flush=True)
    return out


@app.function(image=export_image, gpu="H200",
              volumes={"/onnx": onnx_cache, "/engines": engine_cache},
              memory=MAX_MEMORY_MIB, cpu=16.0, timeout=28800)
def build_hunyuan_plan(precision: str = "fp16",
                       keep_list: str = "conservative",
                       height: int = 720, width: int = 1280,
                       frames: int = 121, reference: str = "fp16",
                       force: bool = False,
                       workspace_gib: int = 64,
                       pin_text: bool = False) -> dict:
    """Build one TensorRT plan, and price it against its reference. Section 8.5.

    `precision` selects which exported graph to build: `bf16` or `fp16` for a
    reference graph, `fp8` for a quantised one, in which case `keep_list` picks
    the build.

    The plan-size ratio is measured here and nowhere else. On the ONNX route the
    quantised *graph* is 1.095x **larger** than its reference, because the
    weights stay fp16 and Q/DQ is added on top - compression happens inside the
    TensorRT build. So a ratio taken from file sizes on the volume would not
    merely be imprecise, it would have the sign wrong.

    The reference is fp16 by default rather than bf16, because that is what the
    comparison is actually between: ModelOpt's ONNX path leaves everything it
    does not quantise in fp16, so an FP8 engine on this route has an fp16
    reference whether anyone chose one or not. `reference="bf16"` is available
    for continuity with the Phase 2 and Phase 3 measurements, which are bf16 -
    but a bf16-to-FP8 ratio mixes two changes and only one of them is
    quantisation.
    """
    import json
    import pathlib
    import sys

    sys.path.insert(0, "/root/pipelines")
    from video_engines import (HUNYUAN_15_720P, build_video_plan, latent_shape,
                               plan_size_ratio, video_profiles)

    spec = HUNYUAN_15_720P
    stem = f"{spec.name}-{width}x{height}-{frames}f"
    root, out = pathlib.Path("/onnx"), pathlib.Path("/engines")

    def directory(prec: str) -> pathlib.Path:
        return root / (f"{stem}-fp8-{keep_list}" if prec == "fp8"
                       else f"{stem}-{prec}")

    onnx_dir = directory(precision)
    if not (onnx_dir / "transformer.onnx").exists():
        raise RuntimeError(f"no graph at {onnx_dir}")
    plan = out / f"{onnx_dir.name}.plan"
    if plan.exists() and not force:
        print(f"[plan] already built, reusing {plan}", flush=True)
        result = {"plan": str(plan), "bytes": plan.stat().st_size,
                  "reused": True}
    else:
        # Computed from the spec, not read from the profiles.json beside the
        # graph. That file is written at export time and a stale one is the
        # exact failure this build already hit once: Wan traces its text axis
        # static and an older profiles.json offered a 1..512 range, which
        # TensorRT rejects outright -
        #
        #   Input tensor encoder_hidden_states has static dimensions that don't
        #   match kMIN dimensions in profile index 0.
        #
        # One source of truth, and the file beside the plan is rewritten from
        # it so the artifact records what it was actually built with.
        shape = latent_shape(spec, height, width, frames)
        # `pin_text` pins the text axes to a single length instead of offering
        # a range. Under test because both FP8 builds fail on the same node
        # while the fp16 reference builds:
        #
        #   Failed to find fallback kernel. tactics.size() 24
        #   ForeignNode[val_175 + ONNXTRT_ShapeShuffle_96...node_view_616 ...]
        #
        # identically for a keep-list holding 118 modules and one holding 10,
        # which rules out the number of precision boundaries. What Hunyuan has
        # and Wan does not is a *dynamic* text axis - Wan's umT5 is a static
        # 512 and its FP8 plans build - so the question is whether Q/DQ inside
        # a shape-shuffling subgraph with a dynamic dimension is the thing
        # Myelin has no kernel for.
        profiles = video_profiles(spec, shape, static_text=pin_text or None)
        # Exposed, because 64 GiB is a measured default and not a law.
        # TensorRT drops any tactic whose scratch exceeds it and then reports
        # "Could not find any implementation", naming neither workspace nor the
        # kernel it wanted - so when a build fails that way, this is the first
        # thing to move.
        result = build_video_plan(onnx_dir, plan, precision, profiles=profiles,
                                  workspace_gib=workspace_gib)
        (onnx_dir / "profiles.json").write_text(
            json.dumps({k: [list(s) for s in v]
                        for k, v in profiles.items()}, indent=2) + "\n")
        onnx_cache.commit()
        engine_cache.commit()
    result["onnx_dir"] = str(onnx_dir)
    print(f"[plan] {plan.name}: {result['bytes'] / 1e9:.2f} GB", flush=True)

    # The gate, when there is something to compare against.
    if precision == "fp8":
        reference_plan = out / f"{stem}-{reference}.plan"
        record = onnx_dir / "build.json"
        if not reference_plan.exists():
            result["gate"] = (
                f"no reference plan at {reference_plan.name}; build it with "
                f"--precision {reference} before the ratio means anything")
        elif not record.exists():
            result["gate"] = (f"no build.json in {onnx_dir.name}, so the "
                              f"quantised share is unknown and the floor "
                              f"cannot be computed")
        else:
            share = json.loads(record.read_text())["graph_keep_list"][
                "quantised_weight_share"]
            gate = plan_size_ratio(result["bytes"],
                                   reference_plan.stat().st_size, share)
            gate["reference_precision"] = reference
            gate["keep_list"] = keep_list
            result["gate"] = gate
            print(f"\n[plan] ratio {gate['plan_size_ratio']:.4f} against a "
                  f"floor of {gate['predicted_floor']:.4f} "
                  f"(+{gate['above_floor']:.4f})\n[plan] {gate['verdict']}",
                  flush=True)
    print(f"\n[plan] {json.dumps(result, indent=2, default=str)}", flush=True)
    return result


@app.function(image=export_image, volumes={"/onnx": onnx_cache},
              memory=64_000, timeout=1800)
def inspect_calibration(spec_name: str = "hunyuanvideo15-720p-t2v") -> dict:
    """What shapes the pipeline really passed the transformer. Generic, on CPU.

    Written because a build log said something a spec did not. The Hunyuan
    calibration arrays came out as

        encoder_hidden_states   [8, 1000, 3584]

    while the spec declares `text_len=256` and `text_len_max=512`, and those two
    numbers are what video_profiles hands TensorRT as the opt and max of that
    axis. A profile whose maximum sits below a length the pipeline really
    produces does not fail at build time: `set_input_shape` fails on the first
    real call, the output shape stays -1, and the generation dies allocating a
    negative tensor. That failure is recorded in flux_engines.vae_profiles'
    docstring and it is the reason profiles are written down rather than
    inferred - so the declared range has to be checked against a capture of the
    real thing rather than against the reasoning that produced it.

    Reports every distinct shape per input, with how many forwards had it.
    """
    import json
    import pathlib

    import torch

    directory = pathlib.Path("/onnx") / f"{spec_name}-calibration"
    out: dict = {"dir": str(directory)}
    found = sorted(directory.glob("samples*.pt"))
    if not found:
        raise RuntimeError(f"no samples*.pt under {directory}")
    if (directory / "meta.json").exists():
        meta = json.loads((directory / "meta.json").read_text())
        out["capture"] = {k: v for k, v in meta.items()
                          if k not in ("experts",)}

    for path in found:
        # nosemgrep: trailofbits.python.pickles-in-pytorch.pickles-in-pytorch -- our own captured tensors; weights_only=True loads tensors only, never pickled code
        rows = torch.load(path, map_location="cpu", weights_only=True)
        shapes: dict = {}
        for row in rows:
            for name, value in row.items():
                key = str(tuple(value.shape))
                bucket = shapes.setdefault(name, {})
                bucket[key] = bucket.get(key, 0) + 1
        timesteps = sorted(float(r["timestep"].flatten()[0]) for r in rows
                           if "timestep" in r)
        # How many text positions actually carry a token. The engine's contract
        # is `cat([byt5, mllm])` with no mask and every supplied position valid,
        # so serving will feed it the trimmed stream - while diffusers' pipeline
        # pads, and this capture recorded what diffusers passed. If the padding
        # is exactly zero the valid length is recoverable from the tensors; if
        # it is not, the capture has to record the masks instead, because
        # calibrating at a length the engine never sees collects ranges for a
        # computation it never performs.
        occupancy: dict = {}
        for name in ("encoder_hidden_states", "encoder_hidden_states_2"):
            if name not in rows[0]:
                continue
            counts = []
            for row in rows:
                stream = row[name].float().abs().sum(dim=-1)[0]
                nonzero = (stream > 0).nonzero().flatten()
                last = int(nonzero[-1]) + 1 if nonzero.numel() else 0
                counts.append({"positions": int(stream.shape[0]),
                               "nonzero_positions": int((stream > 0).sum()),
                               "last_nonzero": last})
            occupancy[name] = {
                "distinct": sorted({(c["positions"], c["nonzero_positions"],
                                     c["last_nonzero"]) for c in counts}),
                "contiguous_prefix": all(
                    c["nonzero_positions"] == c["last_nonzero"] for c in counts),
            }
        entry = {"samples": len(rows), "shapes": shapes, "occupancy": occupancy,
                 "dtypes": {n: str(v.dtype) for n, v in rows[0].items()},
                 "timesteps": [round(t, 1) for t in timesteps]}
        out[path.name] = entry
        print(f"\n[calx] {path.name}: {len(rows)} forwards", flush=True)
        for name, bucket in sorted(shapes.items()):
            for shape, count in sorted(bucket.items(), key=lambda kv: -kv[1]):
                print(f"[calx]   {name:26s} {shape:28s} x{count}", flush=True)
        for name, row in occupancy.items():
            print(f"[calx]   {name}: (positions, nonzero, last_nonzero) "
                  f"{row['distinct']}, contiguous prefix "
                  f"{row['contiguous_prefix']}", flush=True)
    print(f"\n[calx] {json.dumps(out, indent=2)}", flush=True)
    return out


@app.function(image=export_image, secrets=[HF_SECRET], gpu="L4",
              volumes={"/cache/hf": hf_cache}, memory=64_000, timeout=3600)
def inspect_text_masks(variant: str = PRIMARY, prompts: int = 3) -> dict:
    """How many text positions are actually valid. Text encoders only, on an L4.

    This is the number four separate decisions turn on, and none of them can be
    settled without it:

      * **The trim width.** `trim_joint_text` keeps a fixed
        `text_len + text_2_len` = 512 positions of the validity-ordered
        concatenation and drops the mask. That is exact if and only if every
        kept position is valid. Phase 2 reported "about 19 real tokens in a
        stream padded to 1,985", and 19 is a prompt's token count, which is not
        necessarily the mask's valid count - a chat template contributes
        positions too.
      * **The engine's profile.** video_profiles offers `encoder_hidden_states`
        a range of 1..256..512 while the pipeline passes 1000. One of those is
        the engine's contract and the other is what diffusers pads to, and a
        profile whose max sits under a length serving really sends fails on the
        first call with the output shape left at -1.
      * **The calibration.** The captured arrays are 1000 positions wide with
        all 1000 non-zero, so the padding is not zero and the valid prefix
        cannot be recovered from the tensors. Calibrating at a width the engine
        never sees collects ranges for a computation it never performs.
      * **The unresolved 7.14%.** docs/video-amplification.md records the
        trimmed clip as 7.14% different and measurably stiller, attributed to
        chaotic amplification of a per-call difference measured at 8.87e-06. If
        the trim keeps zeroed-but-unmasked positions, that per-call difference
        is not sub-epsilon and the attribution is wrong.

    Text encoders only, so it costs an L4 and seconds rather than an H200 and
    half an hour. The masks are read off whatever the pipeline's own
    `encode_prompt` returns, by signature, because guessing its return shape is
    how this project has lost hours before.
    """
    import inspect
    import json

    import torch
    from diffusers import HunyuanVideo15Pipeline

    import sys

    sys.path.insert(0, "/root/pipelines")
    sys.path.insert(0, "/root/inference")
    from video_score import CALIBRATION_PROMPTS

    repo = T2V_VARIANTS[variant]
    # The transformer is left behind - 8.33B would not fit an L4 and this probe
    # has no use for it. The VAE is not: the pipeline's __init__ reads
    # `self.vae.config.latent_channels` behind a `hasattr(self, "vae")` guard,
    # which a None vae passes and then fails on. It is a few hundred MB, so it
    # rides along rather than being worked around.
    pipe = HunyuanVideo15Pipeline.from_pretrained(
        repo, transformer=None, dtype=torch.bfloat16).to("cuda")

    sig = inspect.signature(pipe.encode_prompt)
    out: dict = {"repo": repo,
                 "encode_prompt_signature": str(sig)[:600],
                 "prompts": []}
    print(f"[mask] encode_prompt{sig}", flush=True)

    for i in range(min(prompts, len(CALIBRATION_PROMPTS))):
        prompt = CALIBRATION_PROMPTS[i]
        kwargs: dict = {"prompt": prompt}
        if "device" in sig.parameters:
            kwargs["device"] = torch.device("cuda")
        if "num_videos_per_prompt" in sig.parameters:
            kwargs["num_videos_per_prompt"] = 1
        with torch.no_grad():
            returned = pipe.encode_prompt(**kwargs)
        if not isinstance(returned, (tuple, list)):
            returned = (returned,)

        row: dict = {"prompt": prompt[:70], "returned": []}
        for position, value in enumerate(returned):
            if not torch.is_tensor(value):
                row["returned"].append({"index": position,
                                        "type": type(value).__name__})
                continue
            entry = {"index": position, "shape": list(value.shape),
                     "dtype": str(value.dtype)}
            # A mask is the thing whose values are all 0 or 1. Identified by
            # content rather than by its position in the tuple, so a diffusers
            # reordering cannot make this read the wrong tensor.
            flat = value.flatten().float()
            if flat.numel() and bool(((flat == 0) | (flat == 1)).all()):
                entry["looks_like_a_mask"] = True
                entry["valid_positions"] = int(flat.sum())
                entry["total_positions"] = int(flat.numel())
            row["returned"].append(entry)
        out["prompts"].append(row)
        print(f"\n[mask] prompt {i}: {prompt[:62]}", flush=True)
        for entry in row["returned"]:
            if entry.get("looks_like_a_mask"):
                print(f"[mask]   mask  {entry['shape']}  "
                      f"{entry['valid_positions']} valid of "
                      f"{entry['total_positions']}", flush=True)
            elif "shape" in entry:
                print(f"[mask]   tensor {entry['shape']} {entry['dtype']}",
                      flush=True)
    print(f"\n[mask] {json.dumps(out, indent=2)}", flush=True)
    return out


@app.function(image=export_image, volumes={"/onnx": onnx_cache},
              memory=64_000, timeout=3600)
def repair_graph_sequences(onnx_dir: str = "") -> dict:
    """Fold SplitToSequence out of graphs already on the volume. Generic, CPU.

    The exports now do this themselves. This is for the six graphs written
    before they did, and it is cheap for the reason that makes the whole
    approach viable: the weights live in the external data file and this touches
    only the 14 MB protobuf beside them, so repairing a 28.7 GB graph costs the
    same as repairing a 16.6 GB one.

    With no argument it repairs every directory holding a transformer.onnx,
    because leaving one behind would mean a build failing on an op the other
    five no longer have.
    """
    import json
    import pathlib
    import sys

    sys.path.insert(0, "/root/pipelines")
    from video_engines import canonicalise_for_tensorrt

    root = pathlib.Path("/onnx")
    targets = ([pathlib.Path(onnx_dir)] if onnx_dir
               else sorted(d for d in root.iterdir()
                           if (d / "transformer.onnx").exists()))
    if not targets:
        raise RuntimeError(f"no graph under {root}")

    out: dict = {"repaired": {}}
    for directory in targets:
        report = canonicalise_for_tensorrt(directory / "transformer.onnx")
        out["repaired"][directory.name] = {
            k: v for k, v in report.items() if k != "onnx"}
        print(f"[fix] {directory.name}: {report['sequences_folded']} sequence "
              f"groups, {report['constants_inlined']} constants inlined, "
              f"{report['constants_left']} left, named weight share "
              f"{100 * report['named_weight_share_before']:.1f}% -> "
              f"{100 * report['named_weight_share_after']:.1f}%"
              + ("" if report["names_preserved"] else "  NAMES LOST"),
              flush=True)
        folding = report["constant_folding"]
        print(f"[fix]   folding: {folding.get('detail') or folding}", flush=True)
    onnx_cache.commit()
    bad = {name: row for name, row in out["repaired"].items()
           if row["sequence_ops_left"] or row["skipped"]
           or not row["names_preserved"]}
    out["blocking"] = bad
    print(f"\n[fix] {json.dumps(out, indent=2)}", flush=True)
    print("\n[fix] " + ("every graph is canonical and every weight still "
                        "carries its name" if not bad else
                        f"still a problem: {sorted(bad)}"), flush=True)
    return out


# Any of these, in order, because the parse needs a CUDA context and nothing
# else - not the card's memory, not its throughput, not for long. Pinning L4
# because it is cheapest cost 25 minutes queued behind "waiting to be scheduled
# on a GPU_L4 worker. We are actively working on acquiring more capacity", which
# is a worse trade than a few cents: a check that exists to be run before every
# build has to be *runnable* before every build.
@app.function(image=export_image, gpu=["L4", "A10G", "L40S", "A100", "H200"],
              volumes={"/onnx": onnx_cache},
              memory=MAX_MEMORY_MIB, cpu=8.0, timeout=5400)
def check_trt_parse(onnx_dir: str = "") -> dict:
    """Will TensorRT accept this graph. Parse only, no build, no engine.

    This exists because finding out the expensive way was costing one container
    per discovery, and each discovery was a single assertion deep inside a
    30-minute FP8 build:

        SequenceAt (checkSequenceAt): UNSUPPORTED_NODE
        ReduceMean (reduceTensor): Axis input must be an initializer!

    Both are consequences of exporting with `optimize=False`, which is itself
    necessary so that the keep-list can name the layers it protects. The
    canonicalisations that answer them - folding torch.chunk's sequence pair
    into a Split, and making constants initializers - are cheap and local. What
    was expensive was *learning which one was needed next*, and that is what
    this turns into a few minutes on the cheapest card Modal rents.

    Parse only. A build would also answer the question, and it would answer it
    after an hour of tactic selection on something already known to be
    unparseable.
    """
    import json
    import pathlib
    import sys
    import time

    import tensorrt as trt

    sys.path.insert(0, "/root/pipelines")

    root = pathlib.Path("/onnx")
    targets = ([pathlib.Path(onnx_dir)] if onnx_dir
               else sorted(d for d in root.iterdir()
                           if (d / "transformer.onnx").exists()))
    if not targets:
        raise RuntimeError(f"no graph under {root}")

    out: dict = {"tensorrt": trt.__version__, "parsed": {}}
    for directory in targets:
        logger = trt.Logger(trt.Logger.ERROR)
        builder = trt.Builder(logger)
        flags = 0
        if hasattr(trt.NetworkDefinitionCreationFlag, "EXPLICIT_BATCH"):
            flags = 1 << int(trt.NetworkDefinitionCreationFlag.EXPLICIT_BATCH)
        network = builder.create_network(flags)
        parser = trt.OnnxParser(network, logger)
        started = time.time()
        # parse_from_file, not parse(read_bytes()): the weights are external
        # data beside the graph and only the file-based call resolves them.
        ok = parser.parse_from_file(str(directory / "transformer.onnx"))
        elapsed = time.time() - started
        errors = [str(parser.get_error(i)) for i in range(parser.num_errors)]
        row = {
            "parsed": bool(ok), "seconds": round(elapsed, 1),
            "layers": network.num_layers if ok else 0,
            "inputs": [network.get_input(i).name
                       for i in range(network.num_inputs)] if ok else [],
            "outputs": [network.get_output(i).name
                        for i in range(network.num_outputs)] if ok else [],
            # Deduplicated by operator, because one unsupported op type shows up
            # once per occurrence and 650 identical lines hide the second cause.
            "errors": errors[:8],
            "error_count": len(errors),
            "operators": sorted({e.split("operator: ")[1].split(" ")[0]
                                 for e in errors if "operator: " in e}),
        }
        out["parsed"][directory.name] = row
        print(f"[trt] {directory.name}: "
              + (f"PARSED, {row['layers']} layers in {row['seconds']}s, "
                 f"inputs {row['inputs']}" if ok
                 else f"REFUSED after {row['seconds']}s, {len(errors)} errors, "
                      f"operators {row['operators'] or 'n/a'}"), flush=True)
        if not ok:
            for line in row["errors"][:4]:
                print(f"[trt]     {line[:200]}", flush=True)
        del parser, network, builder

    refused = sorted(n for n, r in out["parsed"].items() if not r["parsed"])
    out["refused"] = refused
    print(f"\n[trt] {json.dumps(out, indent=2)}", flush=True)
    print("\n[trt] " + ("every graph parses" if not refused
                        else f"TensorRT refuses: {refused}"), flush=True)
    return out


@app.function(image=export_image, volumes={"/onnx": onnx_cache},
              memory=32_000, timeout=1800)
def explain_node(onnx_dir: str, node_name: str = "", op_type: str = "",
                 depth: int = 3) -> dict:
    """What feeds a node, back `depth` hops. CPU, protobuf only.

    For reading a TensorRT refusal rather than guessing at it. TensorRT names
    the node and the requirement - "node_mean ... Axis input must be an
    initializer!" - and says nothing about what *is* feeding that input, which
    is the only thing that decides the fix. Inlining Constant nodes was the
    obvious answer and did not clear it, so the producer is something else and
    one more guess would cost another container.
    """
    import json
    import pathlib

    import onnx

    directory = pathlib.Path(onnx_dir)
    graph = onnx.load(str(directory / "transformer.onnx"),
                      load_external_data=False).graph
    producers = {out: node for node in graph.node for out in node.output}
    initializers = {init.name: list(init.dims) for init in graph.initializer}
    inputs = {value.name for value in graph.input}

    def _attributes(node) -> dict:
        """Attribute names *and* values. The names alone were not enough: a
        TensorRT refusal can hinge on whether an attribute that exists is
        actually doing anything - `reduction="none"` on a ScatterND is a no-op
        TensorRT still refuses, and `reduction="add"` is semantics it cannot
        express. Those need opposite responses."""
        out: dict = {}
        for attr in node.attribute:
            try:
                value = onnx.helper.get_attribute_value(attr)
            except Exception:                           # noqa: BLE001 - optional
                out[attr.name] = "<unreadable>"
                continue
            if isinstance(value, bytes):
                value = value.decode("utf-8", "replace")
            if isinstance(value, onnx.TensorProto):
                value = f"tensor{list(value.dims)}"
            out[attr.name] = str(value)[:80]
        return out

    targets = [n for n in graph.node
               if (node_name and n.name == node_name)
               or (op_type and n.op_type == op_type and not node_name)]
    if not targets:
        raise RuntimeError(
            f"no node named {node_name!r} or of type {op_type!r}; the graph has "
            f"{len(graph.node)} nodes")

    def describe(name: str, level: int) -> dict:
        if name in initializers:
            return {"name": name, "kind": "initializer",
                    "dims": initializers[name]}
        if name in inputs:
            return {"name": name, "kind": "graph input"}
        node = producers.get(name)
        if node is None:
            return {"name": name, "kind": "unproduced"}
        entry = {"name": name, "kind": f"{node.op_type} node",
                 "node": node.name,
                 "attributes": _attributes(node)}
        if level < depth:
            entry["from"] = [describe(i, level + 1) for i in node.input]
        return entry

    out: dict = {"dir": str(directory), "nodes": []}
    for node in targets[:4]:
        row = {"name": node.name, "op_type": node.op_type,
               "attributes": _attributes(node),
               "inputs": [describe(i, 0) for i in node.input]}
        out["nodes"].append(row)
        print(f"\n[node] {node.name} ({node.op_type}), attributes "
              f"{row['attributes']}", flush=True)
        for position, entry in enumerate(row["inputs"]):
            print(f"[node]   input {position}: {json.dumps(entry)[:400]}",
                  flush=True)
    print(f"\n[node] {json.dumps(out, indent=2)[:4000]}", flush=True)
    return out


@app.function(image=probe_image, secrets=[HF_SECRET],
              volumes={"/cache/hf": hf_cache}, memory=32_000, timeout=1800)
def check_shape_anchoring(variant: str = PRIMARY) -> dict:
    """Could a keep-list be anchored on weight *shape* instead of name? CPU.

    This is the escape route from a trade that just inverted. `optimize=False`
    was necessary so the keep-list could name `proj_out`, and TensorRT has now
    refused to build the resulting graph at the envelope - "Could not find any
    implementation", with 917 GB the cheapest tactic it could find for the
    attention node. A nameable graph that cannot become an engine is worth
    nothing, so the optimiser has to go back on and the keep-list needs an
    anchor that survives it.

    Shape is the candidate, and whether it works is a property of the
    architecture rather than a matter of taste: it is exact if and only if the
    shapes of the weights a keep-list protects never occur among the weights it
    does not. Hunyuan's modulation is 54 identical 12288x2048 matrices, which is
    promising, and the question is whether anything *else* in the model is also
    12288x2048.

    Answered on a meta-device model - no weights, no GPU - for both models and
    every keep-list, before anything is built on the assumption.
    """
    import json
    import sys

    sys.path.insert(0, "/root/pipelines")
    import torch.nn as nn

    from model_probe import materialise_from_config, matches_keep_list, read_config
    from video_engines import HUNYUAN_15_720P, WAN22_A14B

    out: dict = {}
    for spec, repo, subfolder in (
            (HUNYUAN_15_720P, T2V_VARIANTS[variant], "transformer"),
            (WAN22_A14B, "Wan-AI/Wan2.2-T2V-A14B-Diffusers", "transformer")):
        model = materialise_from_config(read_config(repo, f"{subfolder}/config.json"))
        quantisable = [
            (name, tuple(module.weight.shape))
            for name, module in model.named_modules()
            if isinstance(module, (nn.Linear, nn.Conv1d, nn.Conv2d, nn.Conv3d))
            and getattr(module, "weight", None) is not None]

        entry: dict = {"repo": repo, "quantisable_modules": len(quantisable),
                       "keep_lists": {}}
        for label, keep in (spec.keep_lists or {}).items():
            exact = tuple(keep.get("exact", ()))
            contains = tuple(keep.get("contains", ()))
            kept = [(n, s) for n, s in quantisable
                    if matches_keep_list(n, exact, contains)]
            hot = [(n, s) for n, s in quantisable
                   if not matches_keep_list(n, exact, contains)]
            kept_shapes = {s for _, s in kept}
            hot_shapes = {s for _, s in hot}
            collisions = sorted(kept_shapes & hot_shapes)
            # Which hot modules a shape-anchored keep-list would wrongly
            # protect. That is the cost of the collision, and it is the number
            # that decides whether shape is usable.
            caught = [n for n, s in hot if s in kept_shapes]
            entry["keep_lists"][label] = {
                "kept_modules": len(kept),
                "kept_distinct_shapes": len(kept_shapes),
                "colliding_shapes": [list(s) for s in collisions],
                "hot_modules_wrongly_caught": len(caught),
                "examples": caught[:6],
                "exact": not collisions,
            }
            print(f"[shape] {spec.name} / {label}: {len(kept)} kept modules in "
                  f"{len(kept_shapes)} distinct shapes, "
                  + ("no collisions - shape anchoring is exact"
                     if not collisions else
                     f"{len(collisions)} shapes collide and would wrongly "
                     f"protect {len(caught)} hot modules, e.g. {caught[:3]}"),
                  flush=True)
        out[spec.name] = entry

    print(f"\n[shape] {json.dumps(out, indent=2)}", flush=True)
    return out


@app.function(image=export_image, secrets=[HF_SECRET], gpu="H200",
              volumes={"/cache/hf": hf_cache, "/onnx": onnx_cache},
              memory=MAX_MEMORY_MIB, cpu=16.0, timeout=14400)
def capture_hunyuan_amax(variant: str = PRIMARY,
                         precision: str = "fp16", samples: int = 8,
                         force: bool = False) -> dict:
    """Per-module amax for Hunyuan, in PyTorch. The FP8 scales.

    Replaces the calibration half of a route that cannot run here. ModelOpt's
    ONNX path needs three forward passes through onnxruntime, which does not
    fuse attention and therefore asked for 457 GB for a single MatMul at this
    envelope. These are the same forwards in PyTorch, where attention fuses and
    Phase 2 ran the entire pipeline in 77.9 GB.

    The captured calibration is replayed rather than re-generated: it is
    already on the volume, taken from a real trajectory with the unconditional
    pass included, which is half of all forwards and the reason it was captured
    rather than synthesised. Nothing about the scales needs the pipeline rerun.

    `precision` selects which dtype the amax is measured in, and it should match
    the graph the scales will be written into - fp16 by default, because that is
    what the reference plan and the FP8 graph both are.
    """
    import json
    import pathlib
    import sys

    import torch

    sys.path.insert(0, "/root/pipelines")
    import diffusers

    from model_probe import read_config
    from video_engines import HUNYUAN_15_720P, capture_quant_amax

    spec = HUNYUAN_15_720P
    repo = T2V_VARIANTS[variant]
    dtypes = {"bf16": torch.bfloat16, "fp16": torch.float16}
    if precision not in dtypes:
        raise ValueError(f"precision must be one of {sorted(dtypes)}")
    subfolder = "transformer"

    root = pathlib.Path("/onnx")
    calib_dir = root / f"{spec.name}-calibration"
    out = root / f"{spec.name}-amax-{precision}.json"
    if out.exists() and not force:
        print(f"[amax] already captured, reusing {out}", flush=True)
        return {**json.loads(out.read_text()), "reused": True}

    path = calib_dir / "samples.pt"
    if not path.exists():
        raise RuntimeError(
            f"no calibration at {path}; run capture_hunyuan_calibration "
            f"first. Calibrating on synthetic latents would miss the "
            f"unconditional pass, which is half of all forwards.")
    # nosemgrep: trailofbits.python.pickles-in-pytorch.pickles-in-pytorch -- our own captured tensors, written and read only by this repo inside one Modal volume, and every load passes weights_only=True
    captured = torch.load(path, map_location="cpu", weights_only=True)

    cfg = read_config(repo, f"{subfolder}/config.json")
    cls = getattr(diffusers, cfg["_class_name"])
    tf = cls.from_pretrained(repo, subfolder=subfolder,
                             dtype=dtypes[precision]).to("cuda").eval()
    print(f"[amax] {cfg['_class_name']} in {precision}, "
          f"{sum(p.numel() for p in tf.parameters()) / 1e9:.2f}B params",
          flush=True)

    report = capture_quant_amax(tf, captured, spec, device="cuda",
                               limit=samples)
    report.update({"repo": repo, "variant": variant,
                   "precision": precision, "calibration": str(path)})
    out.write_text(json.dumps(report, indent=2) + "\n")
    onnx_cache.commit()

    rows = report["amax"]
    worst = sorted(rows.items(), key=lambda kv: -kv[1]["input"])[:5]
    print(f"[amax] {report['modules']} modules over {report['forwards']} "
          f"forwards; widest input ranges:", flush=True)
    for name, row in worst:
        print(f"[amax]   {row['input']:12.2f}  weight {row['weight']:8.3f}  "
              f"{name}", flush=True)
    print(f"\n[amax] wrote {out}", flush=True)
    if report["never_called"] or report["zero_input_amax"]:
        print(f"[amax] no usable range for "
              f"{len(report['never_called']) + len(report['zero_input_amax'])} "
              f"modules; they will be left in high precision", flush=True)
    return report


@app.function(image=export_image, volumes={"/onnx": onnx_cache},
              memory=MAX_MEMORY_MIB, cpu=8.0, timeout=7200)
def write_hunyuan_fp8(keep_list: str = "conservative",
                      variant: str = PRIMARY,
                      height: int = 720, width: int = 1280, frames: int = 121,
                      precision: str = "fp16", force: bool = False,
                      demote_fp32: bool = True) -> dict:
    """Write one Hunyuan FP8 graph from PyTorch-captured scales. CPU.

    Section 8.4's experiment lives here. Hunyuan is the only checkpoint in this
    repo where the keep-list question has a consequential answer either way:
    its modulation is per-block and 33% of the weight, so the conservative
    build holds back 33.4% for a plan-size floor of 0.667, and the aggressive
    one holds 0.59% for a floor of 0.503. Two builds, the same calibration, one
    variable - which is what makes the comparison mean anything.

    The second half of the route that replaces the blocked one. The reference
    graph is copied, Q/DQ inserted around every quantisable GEMM the keep-list
    does not hold, and the result read back - all on CPU, because inserting
    nodes into a protobuf costs nothing and the weights are never touched.

    No onnxruntime anywhere in it, which is the point: ModelOpt's path needed
    three executions of this graph and onnxruntime cannot execute it at this
    envelope.

    The keep-list is priced twice, as it is on every other path here - once on
    the graph and once on a meta-device model - and the build refuses if they
    disagree, because a keep-list that did not survive the move would quantise
    modulation while reporting that it did not.
    """
    import json
    import pathlib
    import shutil
    import sys

    sys.path.insert(0, "/root/pipelines")
    from model_probe import (materialise_from_config, param_rows,
                             quantised_param_share, read_config)
    from video_engines import (HUNYUAN_15_720P, demote_fp32_in_graph,
                               graph_keep_list,
                               insert_fp8_qdq, inspect_fp8_graph,
                               latent_shape, video_profiles)

    spec = HUNYUAN_15_720P
    if keep_list not in spec.keep_lists:
        raise ValueError(f"keep_list must be one of {sorted(spec.keep_lists)}")
    keep = spec.keep_lists[keep_list]
    subfolder = "transformer"
    shape = latent_shape(spec, height, width, frames)
    root = pathlib.Path("/onnx")
    stem = f"{spec.name}-{width}x{height}-{frames}f"
    src_dir = root / f"{stem}-{precision}"
    out = root / f"{stem}-fp8-{keep_list}"
    amax_path = root / f"{spec.name}-amax-{precision}.json"

    if (out / "transformer.onnx").exists() and not force:
        print(f"[fp8] already written, reusing {out}", flush=True)
        onnx_cache.commit()
        return {"onnx_dir": str(out), "reused": True,
                "keep_list": keep_list}
    if not (src_dir / "transformer.onnx").exists():
        raise RuntimeError(f"no {precision} graph at {src_dir}")
    if not amax_path.exists():
        raise RuntimeError(
            f"no scales at {amax_path}; run capture_hunyuan_amax first. "
            f"Writing Q/DQ without them would be writing scales of nothing.")
    amax = json.loads(amax_path.read_text())

    graph_report = graph_keep_list(src_dir / "transformer.onnx", keep)
    cfg = read_config(T2V_VARIANTS[variant], f"{subfolder}/config.json")
    torch_report = quantised_param_share(
        param_rows(materialise_from_config(cfg)),
        exact=keep.get("exact", ()), contains=keep.get("contains", ()))
    torch_quantisable = (torch_report["quantised_params"]
                         + torch_report["kept_by_keeplist_params"])
    torch_kept_share = (torch_report["kept_by_keeplist_params"]
                        / torch_quantisable)
    drift = abs(torch_kept_share - graph_report["kept_weight_share"])
    print(f"[fp8] keep-list '{keep_list}': graph "
          f"{graph_report['kept_weight_share']:.4%} vs meta model "
          f"{torch_kept_share:.4%}, drift {drift:.2e}; plan-size floor "
          f"{graph_report['predicted_plan_ratio_floor']:.3f}", flush=True)
    if drift > 0.01:
        raise RuntimeError(
            f"the keep-list did not survive the move to the graph: "
            f"{torch_kept_share:.2%} on the model, "
            f"{graph_report['kept_weight_share']:.2%} on the graph")
    if graph_report["unmatched_patterns"]:
        raise RuntimeError(
            f"keep-list patterns resolve on the model but not on the graph: "
            f"{graph_report['unmatched_patterns']}")

    # Copy, then rewrite the copy's protobuf. The external data is hard-linked
    # where the filesystem allows it, because 28.7 GB of weights are identical
    # between the reference and the quantised graph - only the node list differs.
    # Cleared first, because this directory may hold another tool's debris.
    # The earlier ModelOpt attempts wrote their intermediates here -
    # transformer_named, transformer_named_extended, transformer_reconciled -
    # at 106.7 GiB each, four times the 26.7 GiB of fp16 weights because
    # ModelOpt's preprocessing converts to fp32. 293 GiB of a volume, and a
    # `bytes_on_disk` of 343 GB for a graph that is 26.7, which is the kind of
    # number that gets reported as a finding.
    out.mkdir(parents=True, exist_ok=True)
    stale = [f for f in out.iterdir()
             if f.is_file() and not f.name.startswith("transformer.onnx")]
    for f in stale:
        f.unlink()
    for f in out.iterdir():
        if f.is_file() and f.name.startswith("transformer_"):
            f.unlink()
    if stale:
        print(f"[fp8] cleared {len(stale)} stale file(s) from {out.name}",
              flush=True)

    for item in sorted(src_dir.iterdir()):
        if not item.is_file():
            continue
        target = out / item.name
        if target.exists():
            target.unlink()
        try:
            target.hardlink_to(item)
        except OSError:
            shutil.copy2(item, target)
    print(f"[fp8] staged {src_dir.name} -> {out.name}", flush=True)

    # The floor is how many GEMMs *should* be quantised - every weighted one
    # the keep-list does not hold - not the number it holds. Wan has 407 weight
    # initializers and a keep-list over 7 nodes, so anything far below 400
    # means the insertion silently skipped most of the model.
    expected = max(1, graph_report["weight_initializers"]
                   - graph_report["node_count"])
    # Before the Q/DQ. An FP8 build is strongly typed, so it gets exactly the
    # precisions the graph declares, and these graphs declare fp32 wherever the
    # model writes .float(). Measured on the first FP8 plans: the fp16 plan is
    # 92% Half and 4.6% Float, the FP8 plan 39% Half and 46% Float - 1.008x on
    # Wan, 0.939x on Hunyuan. The weakly-typed fp16 reference already demotes
    # those regions, so declaring fp16 here brings the FP8 build to parity with
    # the engine it is measured against rather than below it.
    demoted = (demote_fp32_in_graph(out / "transformer.onnx")
               if demote_fp32 else {"casts_retyped": 0})
    if demote_fp32:
        print(f"[fp8] demoted fp32 -> fp16: "
              f"{demoted['casts_retyped']} Cast nodes, "
              f"{demoted['inline_initializers_demoted']} inline initializers, "
              f"{demoted['declarations_retyped']} declarations"
              + (f"; {demoted['external_fp32_count']} external fp32 left alone"
                 if demoted.get("external_fp32_count") else ""), flush=True)

    written = insert_fp8_qdq(out / "transformer.onnx", amax, keep,
                             min_expected=expected)
    print(f"[fp8] expected at least {expected} quantised GEMMs "
          f"({graph_report['weight_initializers']} weight initializers less "
          f"{graph_report['node_count']} held by the keep-list)", flush=True)
    checked = inspect_fp8_graph(out / "transformer.onnx",
                               expected_inputs=spec.transformer_inputs,
                               excluded=graph_report["nodes_to_exclude"])
    profiles = {k: [list(s) for s in v]
                for k, v in video_profiles(spec, shape).items()}
    (out / "profiles.json").write_text(json.dumps(profiles, indent=2) + "\n")

    size = sum(f.stat().st_size for f in out.iterdir() if f.is_file())
    result = {
        "onnx_dir": str(out), "source": str(src_dir),
        "keep_list": keep_list, "precision": "fp8",
        "reference_precision": precision, "shape": shape,
        "bytes_on_disk": size,
        "inserted": {k: v for k, v in written.items() if k != "onnx"},
        "fp32_demotion": {k: v for k, v in demoted.items() if k != "onnx"},
        "graph_keep_list": {k: v for k, v in graph_report.items()
                            if k != "nodes_to_exclude"},
        "meta_model_kept_share": torch_kept_share,
        "keep_list_drift": drift,
        "scales_from": str(amax_path),
        "verification": checked,
    }
    (out / "build.json").write_text(json.dumps(result, indent=2) + "\n")
    onnx_cache.commit()
    print(f"\n[fp8] {json.dumps(result, indent=2, default=str)}", flush=True)

    if not checked["is_fp8"]:
        raise RuntimeError(
            f"zero-points are {checked['zero_point_dtypes']} rather than FP8")
    if not checked["keep_list_honoured"]:
        raise RuntimeError(
            f"the keep-list was not honoured: "
            f"{len(checked['keep_list_violations'])} kept nodes have a "
            f"DequantizeLinear on their input")
    print(f"[fp8] {written['quantised_gemms']} GEMMs quantised on both "
          f"operands, {written['kept_by_keeplist']} held by the keep-list, "
          f"{written['skipped_count']} skipped; "
          f"{checked['quantize_linear']} QuantizeLinear, zero-points "
          f"{checked['zero_point_dtypes']}", flush=True)
    return result


@app.function(image=probe_image, timeout=900)
def inspect_transformer_call_site(which: str = "both") -> dict:
    """Which keyword arguments each pipeline actually hands its transformer.

    CPU only, no weights, no checkpoint - this reads the installed diffusers
    source. It exists because `EngineTransformer` refuses any argument it does
    not recognise, and that refusal is only correct if the recognised set is the
    real one. The alternative was a hand-written list of what the pipelines
    "probably" pass, which is the exact species of guess that has cost this
    project an expensive failure in every phase so far: a wrong entry here means
    either a spurious refusal at render time, or worse, an argument silently
    accepted into `_IGNORED_KWARGS` that the reference forward honours and the
    engine cannot see.

    Returns the keyword names per pipeline so the shim's sets can be checked
    against them by a test rather than by reading this output once.
    """
    import ast
    import importlib
    import inspect

    wanted = {
        "hunyuan": ("diffusers", "HunyuanVideo15Pipeline"),
        "wan": ("diffusers", "WanPipeline"),
    }
    if which != "both":
        wanted = {k: v for k, v in wanted.items() if k == which}

    report: dict = {}
    for label, (module_name, class_name) in wanted.items():
        try:
            module = importlib.import_module(module_name)
            cls = getattr(module, class_name)
        except (ImportError, AttributeError) as exc:
            report[label] = {"error": f"{class_name} unavailable: {exc}"}
            print(f"[call] {label}: {class_name} unavailable: {exc}", flush=True)
            continue

        source = inspect.getsource(cls.__call__)
        tree = ast.parse(inspect.cleandoc(source))

        # Every call whose callee mentions the transformer, by attribute name.
        # Matching on the name rather than on a resolved object because this is
        # static analysis of someone else's source, and the denoising loop may
        # bind it to a local (`transformer = self.transformer`) first.
        calls: list[dict] = []
        for node in ast.walk(tree):
            if not isinstance(node, ast.Call):
                continue
            target = node.func
            name = ""
            if isinstance(target, ast.Attribute):
                name = target.attr
            elif isinstance(target, ast.Name):
                name = target.id
            if "transformer" not in name:
                continue
            # `**conditions` is an ast.keyword with arg=None. Excluding it
            # would report an incomplete keyword list as if it were complete,
            # which is worse than reporting nothing: the shim's refusal set
            # would be built from a subset and reject real arguments at render
            # time. Flagged explicitly so a caller knows static analysis could
            # not finish the job here.
            starred = [k for k in node.keywords if k.arg is None]
            calls.append({
                "callee": name,
                "keywords": sorted(k.arg for k in node.keywords if k.arg),
                "star_kwargs": [ast.unparse(k.value) for k in starred],
                "positional": len(node.args),
                "positional_src": [ast.unparse(a) for a in node.args],
                "line": node.lineno,
            })

        keywords = sorted({k for c in calls for k in c["keywords"]})
        unpacked = sorted({u for c in calls for u in c["star_kwargs"]})
        # Where the name heuristic finds nothing, or finds a call that unpacks a
        # dict, the keyword list is not an answer. Hand back the source so it can
        # be read rather than inferred - the whole point of this function is to
        # stop inferring.
        needs_source = not calls or bool(unpacked)
        report[label] = {
            "pipeline": class_name,
            "calls": calls,
            "keywords": keywords,
            "unpacked_dicts": unpacked,
            "complete": not needs_source,
            "any_positional": any(c["positional"] for c in calls),
        }
        if needs_source:
            report[label]["source"] = source
        print(f"[call] {label} ({class_name}): {len(calls)} transformer call(s)",
              flush=True)
        for c in calls:
            print(f"[call]   line {c['line']}: {c['callee']}("
                  f"{c['positional']} positional, "
                  f"{', '.join(c['keywords'])})", flush=True)
        for c in calls:
            if c["positional_src"]:
                print(f"[call]   NOTE line {c['line']} passes "
                      f"{c['positional_src']} positionally; EngineTransformer "
                      f"refuses positional calls on purpose, so the gate must "
                      f"rebind them to keywords", flush=True)
        if unpacked:
            print(f"[call]   INCOMPLETE: keywords arrive via {unpacked}; "
                  f"the keyword list above is a subset. Source returned.",
                  flush=True)
        if not calls:
            print("[call]   INCOMPLETE: no call matched the name heuristic - "
                  "the transformer is bound to a local this scan does not "
                  "recognise. Source returned.", flush=True)

    import json
    print("[call] " + json.dumps(report, indent=2), flush=True)
    return report


@app.function(image=probe_image, timeout=900)
def inspect_pipeline_device_handling() -> dict:
    """How `DiffusionPipeline.to` and `_execution_device` treat a non-Module.

    CPU only, no weights. `EngineTransformer` is not an `nn.Module`, and the
    gate has to put it where the pipeline expects a transformer. Two things
    decide whether that works, and both are diffusers internals rather than
    anything this repo controls:

      * `.to(device)` iterates the registered components. If it calls `.to` on
        whatever it finds, the shim needs one; if it filters on
        `isinstance(..., nn.Module)`, it must not grow one, because a `.to` that
        silently does nothing is a worse failure than an AttributeError.
      * `_execution_device` is how the pipeline decides where to build latents
        and timesteps. If it reads the device off the transformer's parameters,
        a shim with no parameters breaks it.

    Returns the source of both so the answer is read rather than assumed - the
    same reason `inspect_transformer_call_site` exists.
    """
    import inspect
    import json

    report: dict = {}
    try:
        from diffusers import DiffusionPipeline
    except ImportError as exc:
        return {"error": f"diffusers unavailable: {exc}"}

    for name in ("to", "_execution_device", "components", "maybe_free_model_hooks"):
        attr = getattr(DiffusionPipeline, name, None)
        if attr is None:
            report[name] = {"error": "absent"}
            continue
        target = attr.fget if isinstance(attr, property) else attr
        try:
            report[name] = {"source": inspect.getsource(target)}
        except (OSError, TypeError) as exc:
            report[name] = {"error": str(exc)}

    for name, entry in report.items():
        print(f"[dev] ===== {name} =====", flush=True)
        print(entry.get("source") or entry.get("error"), flush=True)
    print("[dev] " + json.dumps({k: list(v) for k, v in report.items()}),
          flush=True)
    return report


@app.function(image=probe_image, timeout=900)
def inspect_wan_vae_decode() -> dict:
    """Whether Wan's VAE tiling engages at the locked envelope, and on what.

    CPU only, no weights. `enable_tiling()` sets a flag; whether the tiled path
    is taken is a threshold comparison against the *latent* size, so a tiling
    call can be applied and have no effect. The gate render reported
    `tiling applied True` and then consumed the whole card, which is only
    explicable if the threshold is not met.

    Reads the signatures and the decode source rather than inferring them, for
    the same reason as inspect_transformer_call_site.
    """
    import inspect
    import json

    try:
        from diffusers import AutoencoderKLWan
    except ImportError as exc:
        return {"error": f"AutoencoderKLWan unavailable: {exc}"}

    report: dict = {}
    for name in ("enable_tiling", "decode", "_decode", "tiled_decode",
                 "enable_slicing"):
        attr = getattr(AutoencoderKLWan, name, None)
        if attr is None:
            report[name] = {"error": "absent"}
            continue
        try:
            report[name] = {
                "signature": str(inspect.signature(attr)),
                "source": inspect.getsource(attr),
            }
        except (OSError, TypeError) as exc:
            report[name] = {"error": str(exc)}

    for name in sorted(report):
        entry = report[name]
        print(f"[vae] ===== {name} =====", flush=True)
        print(entry.get("signature", entry.get("error", "")), flush=True)
    # The thresholds decide everything, so print the decode bodies in full.
    for name in ("enable_tiling", "decode", "_decode"):
        src = report.get(name, {}).get("source")
        if src:
            print(f"[vae] ----- {name} source -----", flush=True)
            print(src, flush=True)
    print("[vae] " + json.dumps({k: list(v) for k, v in report.items()}),
          flush=True)
    return report
