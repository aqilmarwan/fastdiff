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
