"""Wan 2.2 T2V-A14B engine builds on Modal. Phase 0: read, do not assume.

A fifth architecture, and the first that is two transformers. Wan 2.2's text-to-
video model is a mixture of experts: a high-noise and a low-noise 14B expert
swapped at a sigma boundary, roughly 27B in total. Everything this repo's engine
code assumes about a variant owning one plan stops being true here, and residency
is a harder problem than latency -- the LRU eviction bug in inference/pipelines.py
was found with one 64 GB bundle, and this is two.

Chosen over the alternatives for its licence: Apache-2.0, with no revenue ceiling
and no MAU ceiling. LTX-2.x Community and the Tencent Community licence are both
usable but conditional, and a conditional licence on a paid product is a deferred
problem rather than an absent one.

See docs/video-engines-prompt.md for the full plan and docs/wan22-architecture.md
for what these functions found.

    modal run serverless/modal_wan_build.py::check_video_deps
    modal run serverless/modal_wan_build.py::resolve_wan_repo
    modal run serverless/modal_wan_build.py::wan_config
    modal run serverless/modal_wan_build.py::inspect_wan_pipeline
"""

from __future__ import annotations

import modal

app = modal.App("fastdiff-wan-build")

hf_cache = modal.Volume.from_name("fastdiff-wan-hf-cache", create_if_missing=True)

# Phase 0 touches no GPU and downloads no weights, so this image carries the
# config readers only: diffusers for the model classes, torch for the meta
# device. diffusers is unpinned at the top because Wan 2.2's MoE and
# HunyuanVideo 1.5 are both recent enough that a pin is more likely to be the
# problem than the fix; check_video_deps reports what actually landed.
probe_image = (
    modal.Image.debian_slim(python_version="3.12")
    .pip_install(
        "torch>=2.8",
        "diffusers>=0.36",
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

# Phase 4. Shared definition with the Hunyuan app in content but not in object:
# the two apps have their own HF caches, and an image is cheap next to a 28.6 GB
# download landing in the wrong volume.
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
        # diffusers imports peft lazily inside load_lora_adapter, so a missing
        # peft surfaces only once a LoRA is loaded. The Lightning fuse runs in
        # both the export and the calibration stage, which use this image.
        "peft>=0.14",
        "ftfy",
        extra_index_url="https://download.pytorch.org/whl/cu128",
    )
    .env({
        "HF_HOME": "/cache/hf",
        # inference/ as well as pipelines/: capture_wan_calibration reads the
        # calibration prompt set from inference/video_score.py, which is where
        # it has to live - that module keeps the calibration and scoring prompts
        # disjoint and asserts it, so a second copy of the prompts next to the
        # build code would be a second chance for them to overlap. The Hunyuan
        # export image already mounted it; this one did not, and the capture
        # died on the import after the container was up.
        "PYTHONPATH": "/root/pipelines:/root/inference",
        "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True",
        "PYTORCH_ALLOC_CONF": "expandable_segments:True",
    })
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

# Apache-2.0. The -Diffusers suffix matters: the original release is in Wan's own
# checkpoint format, and only the diffusers conversion has the component layout
# every function here reads.
WAN_CANDIDATES = (
    "Wan-AI/Wan2.2-T2V-A14B-Diffusers",
    "Wan-AI/Wan2.2-T2V-A14B",
    "Wan-AI/Wan2.2-TI2V-5B-Diffusers",
)

HUNYUAN_CANDIDATES = (
    "tencent/HunyuanVideo-1.5",
    "tencent/HunyuanVideo-1.5-Diffusers",
    "hunyuanvideo-community/HunyuanVideo-1.5",
    "hunyuanvideo-community/HunyuanVideo",
    "tencent/HunyuanVideo",
)

VIDEO_CLASSES = (
    "WanPipeline", "WanTransformer3DModel", "AutoencoderKLWan",
    "HunyuanVideoPipeline", "HunyuanVideoTransformer3DModel",
    "AutoencoderKLHunyuanVideo", "HunyuanVideo15Pipeline",
    "HunyuanVideoTransformer3DModel15", "QwenImageTransformer2DModel",
)


@app.function(image=probe_image, timeout=900)
def check_video_deps() -> dict:
    """Which versions landed, and which model classes they actually contain.

    Worth its own function because the failure it catches is not an error: a
    missing class means the installed diffusers cannot serve the checkpoint, and
    finding that out from a traceback three steps into an export is how both FLUX
    bring-ups lost an afternoon.
    """
    import diffusers
    import torch
    import transformers

    out = {"diffusers": diffusers.__version__,
           "transformers": transformers.__version__,
           "torch": torch.__version__,
           "classes": {}}
    for name in VIDEO_CLASSES:
        out["classes"][name] = hasattr(diffusers, name)
    print(f"[deps] diffusers {out['diffusers']}  transformers "
          f"{out['transformers']}  torch {out['torch']}", flush=True)
    for name, present in out["classes"].items():
        print(f"[deps]   {'OK   ' if present else 'MISSING'} {name}", flush=True)
    missing = [n for n, ok in out["classes"].items() if not ok]
    if missing:
        print(f"\n[deps] {len(missing)} missing: {missing}", flush=True)

    # A guessed class name that is absent is not evidence the model is absent,
    # only that the guess was wrong, so scan for what the library really calls
    # these two families rather than guessing again.
    for family in ("Wan", "Hunyuan"):
        found = sorted(n for n in dir(diffusers) if family in n)
        out[f"{family.lower()}_classes"] = found
        print(f"\n[deps] diffusers classes containing {family!r} "
              f"({len(found)}):", flush=True)
        for n in found:
            print(f"[deps]   {n}", flush=True)
    return out


@app.function(image=probe_image, secrets=[HF_SECRET],
              volumes={"/cache/hf": hf_cache}, timeout=900)
def resolve_wan_repo() -> dict:
    """Which candidate repos exist, and what component folders they hold.

    The repo id and the subfolder layout are the two things every later function
    takes on faith, and both are guesses until something checks them. For Wan the
    layout also answers a structural question for free: a `transformer_2/` folder
    is the second expert, and its absence would mean the MoE is packed some other
    way.
    """
    from huggingface_hub import HfApi

    api = HfApi()
    out: dict = {}
    for repo in WAN_CANDIDATES + HUNYUAN_CANDIDATES:
        try:
            files = api.list_repo_files(repo)
        except Exception as exc:                        # noqa: BLE001 - reported
            out[repo] = {"exists": False,
                         "error": f"{type(exc).__name__}: {exc}"[:160]}
            print(f"[repo] -- {repo}: {out[repo]['error']}", flush=True)
            continue
        folders = sorted({f.split("/")[0] for f in files if "/" in f})
        configs = sorted(f for f in files if f.endswith(".json"))
        out[repo] = {"exists": True, "folders": folders,
                     "configs": configs[:24], "n_files": len(files)}
        print(f"\n[repo] OK {repo}  ({len(files)} files)", flush=True)
        print(f"[repo]    folders: {folders}", flush=True)
        print(f"[repo]    configs: {configs[:24]}", flush=True)
    return out


@app.function(image=probe_image, secrets=[HF_SECRET],
              volumes={"/cache/hf": hf_cache}, memory=32_000, timeout=2400)
def wan_config(repo: str = WAN_CANDIDATES[0], with_anchors: bool = True) -> dict:
    """Wan 2.2's real shape, and an FP8 prediction, with no weights downloaded.

    The prediction is the point. docs/fp8-when-it-pays.md establishes that FP8's
    payoff is set by the share of *weight* the high-precision keep-list excludes,
    and that the plan-size ratio is the signal. Both of those numbers previously
    required an ONNX export and a TensorRT build. They do not: the keep-list is
    applied by module name and parameter counts come off the meta device, so the
    share is computable now and comparable against two architectures whose build
    outcome is already measured and opposite.
    """
    import json
    import sys

    sys.path.insert(0, "/root/pipelines")
    from model_probe import (flux_anchors, fp8_outlook, probe_transformer,
                             read_config)

    out: dict = {"repo": repo}

    # 1. Every config the checkpoint has. A missing one is recorded, not raised:
    #    which files exist is itself a finding about the layout.
    for key, path in (("model_index", "model_index.json"),
                      ("scheduler", "scheduler/scheduler_config.json"),
                      ("vae", "vae/config.json"),
                      ("transformer", "transformer/config.json"),
                      ("transformer_2", "transformer_2/config.json"),
                      ("text_encoder", "text_encoder/config.json")):
        try:
            out[key] = read_config(repo, path)
        except Exception as exc:                        # noqa: BLE001 - reported
            out[key] = {"_error": f"{type(exc).__name__}: {exc}"[:200]}
        print(f"\n[wan] === {key} ===\n"
              f"{json.dumps(out[key], indent=2)[:2400]}", flush=True)

    tcfg, vcfg = out.get("transformer", {}), out.get("vae", {})
    findings: dict = {
        # The MoE switch. Which key holds it and whether it is a sigma threshold
        # or a step index decides how serving picks an expert, and whether that
        # choice depends on the step count the way FLUX.2's mu did.
        "boundary_keys": {k: v for k, v in
                          {**out.get("model_index", {}), **tcfg}.items()
                          if "boundary" in k.lower() or "expert" in k.lower()},
        "has_second_expert": "_error" not in out.get("transformer_2", {}),
        "experts_identical_config": (
            {k: v for k, v in tcfg.items() if not k.startswith("_")}
            == {k: v for k, v in out.get("transformer_2", {}).items()
                if not k.startswith("_")}),
        "num_layers": tcfg.get("num_layers"),
        "patch_size": tcfg.get("patch_size"),
        "in_channels": tcfg.get("in_channels"),
        "out_channels": tcfg.get("out_channels"),
        "text_dim": tcfg.get("text_dim") or tcfg.get("joint_attention_dim"),
        "attention_head_dim": tcfg.get("attention_head_dim"),
        "num_attention_heads": tcfg.get("num_attention_heads"),
        "rope_max_seq_len": tcfg.get("rope_max_seq_len"),
        "image_dim": tcfg.get("image_dim"),
        "added_kv_proj_dim": tcfg.get("added_kv_proj_dim"),
        # The VAE decides the latent shape, so it decides the engine's profile.
        "vae_class": vcfg.get("_class_name"),
        "vae_latent_channels": vcfg.get("z_dim") or vcfg.get("latent_channels"),
        "vae_temporal_downsample": vcfg.get("temperal_downsample")
                                   or vcfg.get("temporal_downsample"),
        "vae_scale_factor_spatial": vcfg.get("scale_factor_spatial"),
        "vae_scale_factor_temporal": vcfg.get("scale_factor_temporal"),
        # A fourth normalisation convention is entirely possible: FLUX.1 used two
        # scalars, FLUX.2 BatchNorm buffers, Qwen-Image per-channel lists.
        "vae_latents_mean_is_list": isinstance(vcfg.get("latents_mean"), list),
        "vae_latents_std_is_list": isinstance(vcfg.get("latents_std"), list),
        "vae_scaling_factor": vcfg.get("scaling_factor"),
        "scheduler_class": out.get("scheduler", {}).get("_class_name"),
        "scheduler_shift": out.get("scheduler", {}).get("shift"),
        "scheduler_dynamic_shifting": out.get("scheduler", {})
                                        .get("use_dynamic_shifting"),
    }

    # 2. Materialise each expert on the meta device and compute the FP8 share.
    #    Wan has no keep-list in this repo yet, so the share is reported for the
    #    candidate keep-list that the module names imply, and for no keep-list at
    #    all -- the gap between those two is exactly what FP8 costs in coverage.
    # `condition_embedder` has to be a substring, not an exact name: its weights
    # live in child modules (time_embedder.linear_1, text_embedder.linear_2), so
    # an exact match on the parent caught nothing and reported the model as 100%
    # quantised. The same trap as FLUX's proj_out, in the other direction.
    candidate_keep = {
        "exact": ("patch_embedding", "proj_out"),
        "contains": ("condition_embedder", "norm_out", "time_proj",
                     "scale_shift_table"),
    }
    findings["candidate_keep_list"] = candidate_keep
    experts: dict = {}
    for sub in ("transformer", "transformer_2"):
        if "_error" in out.get(sub, {}):
            continue
        try:
            report = probe_transformer(repo, subfolder=sub,
                                       exact=candidate_keep["exact"],
                                       contains=candidate_keep["contains"],
                                       scenarios=KEEP_SCENARIOS,
                                       label=f"wan2.2/{sub}")
        except Exception as exc:                        # noqa: BLE001 - reported
            experts[sub] = {"_error": f"{type(exc).__name__}: {exc}"[:300]}
            print(f"\n[wan] could not materialise {sub}: {exc}", flush=True)
            continue
        experts[sub] = {k: v for k, v in report.items()
                        if k != "module_shapes"}
        print(f"\n[wan] === {sub} ===", flush=True)
        print(f"[wan]   class            {report['class']}", flush=True)
        print(f"[wan]   params           {report['params_b']}B "
              f"({report['bf16_gb']} GB bf16)", flush=True)
        print(f"[wan]   quantised share  {report['quantised_share']:.1%}",
              flush=True)
        print(f"[wan]   keep-list share  "
              f"{report['kept_by_keeplist_share']:.1%}", flush=True)
        print(f"[wan]   plan ratio floor {report['predicted_plan_ratio_floor']}",
              flush=True)
        if report["keep_list_warning"]:
            print(f"[wan]   WARNING  {report['keep_list_warning']}", flush=True)
        print(f"[wan]   modulation       {report['modulation']['regime']}, "
              f"{report['modulation']['modulation_share_of_total']:.2%} of weight",
              flush=True)
        print(f"[wan]   kept modules     "
              f"{json.dumps(report['kept_modules'], indent=4)[:900]}", flush=True)
        for sname, sc in report.get("scenarios", {}).items():
            print(f"[wan]   keep-list '{sname}': quantised "
                  f"{sc['quantised_share']:.1%}, held out "
                  f"{sc['kept_by_keeplist_share']:.1%}, plan floor "
                  f"{sc['predicted_plan_ratio_floor']}"
                  + (f"  WARNING: {sc['warning'][:70]}" if sc["warning"] else ""),
                  flush=True)
        print(f"[wan]   largest params   "
              f"{json.dumps(report['largest_parameters'], indent=4)[:1200]}",
              flush=True)
        if sub == "transformer":
            print(f"[wan]   {len(report['module_shapes'])} distinct module "
                  f"shapes:", flush=True)
            for shape in report["module_shapes"]:
                print(f"[wan]     {shape}", flush=True)
            findings["module_shapes"] = report["module_shapes"]
            # 3. The modulation regime, counted rather than eyeballed. This is
            #    the answer that sets the prediction, and probe_transformer
            #    computes it from the rows it already has.
            findings["modulation"] = report["modulation"]
            print(f"\n[wan] === modulation ===\n"
                  f"{json.dumps(findings['modulation'], indent=2)[:1800]}",
                  flush=True)
    out["experts"] = experts

    # 4. Anchor the share against the two measured architectures. Without this a
    #    share is a number with no scale: 0.6 means nothing on its own.
    if with_anchors and experts.get("transformer", {}).get("quantised_share"):
        try:
            anchors = flux_anchors()
            out["anchors"] = anchors
            findings["fp8_outlook"] = fp8_outlook(
                experts["transformer"]["quantised_share"], anchors)
            print("\n[wan] === anchors (measured architectures) ===", flush=True)
            for a in anchors:
                print(f"[wan]   {a['name']:16s} {a['params_b']}B  "
                      f"quantised {a['quantised_share']:.1%}  "
                      f"keep-list {a['kept_share']:.1%}  "
                      f"floor {a['predicted_floor']}  "
                      f"measured plan ratio {a['plan_ratio']}  -> "
                      f"{a['verdict']}", flush=True)
            print(f"\n[wan] === FP8 outlook ===\n"
                  f"{json.dumps(findings['fp8_outlook'], indent=2)}", flush=True)
        except Exception as exc:                        # noqa: BLE001 - reported
            out["anchors"] = {"_error": f"{type(exc).__name__}: {exc}"[:300]}
            print(f"\n[wan] anchors unavailable: {exc}", flush=True)

    out["findings"] = findings
    print(f"\n[wan] === FINDINGS ===\n"
          f"{json.dumps({k: v for k, v in findings.items() if k != 'module_shapes'}, indent=2, default=str)}",
          flush=True)
    return out


@app.function(image=probe_image, timeout=1800)
def inspect_wan_pipeline() -> None:
    """Read the reference implementation for what no config records.

    Four answers decide whether a Wan engine renders the right video, and none of
    them is in a config file:

      1. The transformer's forward signature. Every ONNX input comes from it, and
         a wrong set does not fail at export -- it produces an engine with the
         wrong bindings.
      2. Where the expert switch happens, and whether it is sigma-based or
         step-based. That decides whether serving can pick an expert up front or
         has to swap mid-denoise, which is the difference between two resident
         engines and a mid-generation load from the volume.
      3. Whether CFG is two forwards or one batched pass. It changes the profile,
         and it changes what FP8 calibration has to cover: the unconditional pass
         sees a distribution a conditional calibration set does not contain.
      4. How latents are packed, normalised and unpacked, including the frame
         count convention. Getting this wrong is a wrongly-exposed video with
         nothing in the logs.
    """
    import inspect
    import re

    from diffusers import WanPipeline, WanTransformer3DModel

    print("=" * 72, flush=True)
    print("1. WanTransformer3DModel.forward", flush=True)
    print("=" * 72, flush=True)
    for name, p in inspect.signature(WanTransformer3DModel.forward).parameters.items():
        if name != "self":
            print(f"  {name:32s} default={p.default!r}", flush=True)

    print("\n" + "=" * 72, flush=True)
    print("2. prompt encoding", flush=True)
    print("=" * 72, flush=True)
    for name, member in inspect.getmembers(WanPipeline, inspect.isfunction):
        if "prompt" in name or "embed" in name:
            print(f"\n--- {name} ---\n{inspect.getsource(member)}", flush=True)

    print("\n" + "=" * 72, flush=True)
    print("3. the expert switch, CFG, latents and frames", flush=True)
    print("=" * 72, flush=True)
    src = inspect.getsource(WanPipeline)
    wanted = re.compile(r"boundary|transformer_2|expert|guidance|negative"
                        r"|latent|num_frames|fps|sigma|shift|mean|std|scal"
                        r"|attention_mask|mask\b")
    for i, line in enumerate(src.splitlines()):
        if wanted.search(line):
            print(f"  {i:5d}| {line}", flush=True)

    print("\n" + "=" * 72, flush=True)
    print("4. helpers in full", flush=True)
    print("=" * 72, flush=True)
    for name in ("prepare_latents", "__call__"):
        member = getattr(WanPipeline, name, None)
        print(f"\n--- {name} ---", flush=True)
        print(inspect.getsource(member) if member else "  NOT PRESENT",
              flush=True)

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
        # diffusers' load_lora_adapter imports peft lazily, so a missing peft
        # surfaces only once a LoRA is actually loaded. Needed for the Lightning
        # 4-step fuse.
        "peft>=0.14",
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

# TensorRT *and* the frame writers. The quality gate renders a clip through a
# plan, so it needs the engine runtime from export_image and the PNG/GIF writers
# from render_image, and neither has both. Derived from export_image rather than
# assembled afresh so the TensorRT, torch and diffusers versions that produced
# the plans are exactly the ones that run them - a plan is bound to its build
# environment far more tightly than to its Python caller.
engine_render_image = (
    export_image
    .apt_install("libgl1", "libglib2.0-0")
    .pip_install("pillow>=10.3", "opencv-python-headless", "numpy")
)


@app.function(image=render_image, secrets=[HF_SECRET], gpu="H200",
              volumes={"/cache/hf": hf_cache, "/clips": clips},
              memory=128_000, timeout=7200)
def render_wan(tag: str = "smoke", repo: str = WAN_CANDIDATES[0],
               prompt_index: int = 0, steps: int = 8, height: int = 480,
               width: int = 832, frames: int = 25, seed: int = 20261019,
               guidance: float | None = None, guidance_2: float | None = None,
               runs: int = 1, gif: bool = True, tile_vae: bool = False,
               fp32_vae: bool = True, precision: str = "bf16",
               run_offset: int = 0) -> dict:
    """A reference render of both experts, timed separately.

    The separate timing is the point. Phase 0 read `boundary_ratio` 0.875 off the
    config and predicted that the high-noise expert covers only the first eighth
    of the trajectory, so one 28.6 GB engine would do about 12% of the work and
    the other 88%. Timing `transformer` and `transformer_2` as two buckets
    measures that directly, and it decides the residency strategy: if the split
    really is 12/88, an engine that cannot hold both experts can load the
    high-noise one first, finish with it, and swap exactly once.

    `fp32_vae` follows diffusers' guidance for Wan, whose VAE is documented as
    wanting float32. It is a parameter rather than a constant because it changes
    both the decode time and the memory, and a reference render should record
    which it used rather than bury it.

    `precision` exists because the quality gate needs a reference at the
    *engine's* dtype. Phase 2 measured bf16; the plans are fp16, and comparing
    an fp16 engine against a bf16 reference makes dtype a second variable
    alongside quantisation. This is the re-baseline recorded as owed in
    docs/video-phase4-exports.md, and it is a parameter rather than a fork so
    the two renders cannot drift apart in any other respect.
    """
    import json
    import sys
    import time

    import torch

    sys.path.insert(0, "/root/pipelines")
    sys.path.insert(0, "/root/inference")
    from render_timing import peak_vram_gb, reset_peak_vram, save_frames, timed_calls
    from video_score import SCORING_PROMPTS

    from diffusers import AutoencoderKLWan, WanPipeline

    prompt = SCORING_PROMPTS[prompt_index]
    print(f"[wanr] {repo}\n[wanr] prompt {prompt_index}: {prompt}", flush=True)
    print(f"[wanr] {width}x{height}, {frames} frames, {steps} steps, "
          f"seed {seed}, runs {runs}", flush=True)

    dtypes = {"bf16": torch.bfloat16, "fp16": torch.float16,
              "fp32": torch.float32}
    if precision not in dtypes:
        raise ValueError(f"precision must be one of {sorted(dtypes)}, "
                         f"got {precision!r}")
    print(f"[wanr] precision {precision}", flush=True)

    load_start = time.perf_counter()
    kwargs = {"torch_dtype": dtypes[precision]}
    if fp32_vae:
        kwargs["vae"] = AutoencoderKLWan.from_pretrained(
            repo, subfolder="vae", torch_dtype=torch.float32)
    pipe = WanPipeline.from_pretrained(repo, **kwargs)
    pipe.to("cuda")
    load_seconds = time.perf_counter() - load_start
    print(f"[wanr] loaded in {load_seconds:.0f}s", flush=True)

    if tile_vae and hasattr(pipe.vae, "enable_tiling"):
        pipe.vae.enable_tiling()

    boundary = pipe.config.get("boundary_ratio")
    print(f"[wanr] boundary_ratio {boundary}, vae fp32 {fp32_vae}, "
          f"tiling {tile_vae}", flush=True)

    out: dict = {"repo": repo, "prompt": prompt, "prompt_index": prompt_index,
                 "height": height, "width": width, "frames": frames,
                 "steps": steps, "seed": seed, "boundary_ratio": boundary,
                 "precision": precision,
                 "fp32_vae": fp32_vae, "vae_tiling": tile_vae,
                 "load_seconds": round(load_seconds, 1), "runs": []}

    call_kwargs = {}
    if guidance is not None:
        call_kwargs["guidance_scale"] = guidance
    if guidance_2 is not None:
        call_kwargs["guidance_scale_2"] = guidance_2

    for index in range(runs):
        # `run_offset` so separate containers can write distinct run indices
        # under one tag. That is what makes a *cross-container* floor possible:
        # runs inside one process are byte-identical for Wan, so a floor built
        # from them is near zero and fails every honest candidate, while an FP8
        # candidate is never built in the same process as its reference. See
        # modal_video_score.measure_noise_floor.
        run = run_offset + index
        where = f"/clips/wan/{tag}/run{run}"
        reset_peak_vram()
        targets = [("transformer_high_noise", pipe.transformer, "forward"),
                   ("transformer_low_noise", pipe.transformer_2, "forward"),
                   ("vae_decode", pipe.vae, "decode"),
                   ("text_encode", pipe, "encode_prompt")]
        with timed_calls(targets) as timing:
            result = pipe(prompt=prompt, height=height, width=width,
                          num_frames=frames, num_inference_steps=steps,
                          generator=torch.Generator("cuda").manual_seed(seed),
                          output_type="np", **call_kwargs)
        timing.peak_vram_gb = peak_vram_gb()
        video = result.frames[0]
        save_frames(video, where)
        if gif:
            _write_gif(video, f"/clips/wan/{tag}/run{run}.gif")
        clips.commit()

        high = timing.records.get("transformer_high_noise")
        low = timing.records.get("transformer_low_noise")
        if high and low and (high.seconds + low.seconds):
            share = high.seconds / (high.seconds + low.seconds)
            print(f"[wanr] expert split: high-noise {high.calls} calls "
                  f"({100 * share:.1f}% of transformer time), low-noise "
                  f"{low.calls} calls", flush=True)
        out["runs"].append(dict(timing.as_dict(), path=where,
                                shape=list(getattr(video, "shape", ()))))
        print(f"\n[wanr] run {run}: {timing.summary()}", flush=True)

    with open(f"/clips/wan/{tag}/meta.json", "w") as fh:
        json.dump(out, fh, indent=2)
    clips.commit()
    print(f"\n[wanr] === SUMMARY ===\n{json.dumps(out, indent=2)}", flush=True)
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


@app.function(image=probe_image, secrets=[HF_SECRET],
              volumes={"/cache/hf": hf_cache}, memory=32_000, timeout=1800)
def verify_export_spec(repo: str = WAN_CANDIDATES[0], height: int = 720,
                       width: int = 1280, frames: int = 81) -> dict:
    """Check the Phase 4 VideoSpec against both experts. CPU, no weights.

    The Wan half of the gate, and it checks one thing the Hunyuan half cannot:
    that the two experts are *the same graph*. Section 8.2's plan is to export
    once and build twice with different weights, which is only sound if the two
    configs and both module lists agree exactly. That is asserted here rather
    than assumed from "the configs look identical".
    """
    import json
    import sys

    sys.path.insert(0, "/root/pipelines")
    from model_probe import materialise_from_config, read_config
    from video_engines import (WAN22_A14B, attention_cost_ratio,
                               check_spec_against_model, latent_shape,
                               spec_vs_config)

    spec = WAN22_A14B
    per_expert: dict = {}
    configs: dict = {}
    module_lists: dict = {}
    for expert, sub in zip(spec.experts, ("transformer", "transformer_2")):
        cfg = read_config(repo, f"{sub}/config.json")
        model = materialise_from_config(cfg)
        configs[expert] = {k: v for k, v in cfg.items() if not k.startswith("_")}
        module_lists[expert] = [n for n, _ in model.named_modules()]
        per_expert[expert] = check_spec_against_model(
            spec, model, keep_scenarios=None)
        per_expert[expert]["subfolder"] = sub

    high, low = spec.experts
    report = {
        "spec": spec.name,
        "repo": repo,
        "per_expert": per_expert,
        # One graph, two plans - the claim section 8.2 rests on.
        "configs_identical": configs[high] == configs[low],
        "module_lists_identical": module_lists[high] == module_lists[low],
        "shape": latent_shape(spec, height, width, frames),
        "frames_axis_span": round(
            attention_cost_ratio(spec, height, width, frames, 1), 1),
    }

    cfg = configs[high]
    report["declared_vs_config"] = spec_vs_config(spec, cfg)
    report["config_keys"] = sorted(cfg)

    print(f"\n[spec] === {spec.name} vs {repo} ===\n"
          f"{json.dumps(report, indent=2, default=str)[:9000]}", flush=True)

    bad = []
    if not report["configs_identical"]:
        differing = sorted(k for k in set(configs[high]) | set(configs[low])
                           if configs[high].get(k) != configs[low].get(k))
        bad.append(f"the two expert configs differ on {differing}, so one graph "
                   f"cannot serve both plans")
    if not report["module_lists_identical"]:
        bad.append("the two experts have different module lists")
    for expert, rep in per_expert.items():
        if rep["unknown_inputs"]:
            bad.append(f"{expert}: forward does not accept {rep['unknown_inputs']}")
        if rep["missing_required_inputs"]:
            bad.append(f"{expert}: forward requires {rep['missing_required_inputs']}")
        if rep["unmatched_keep_patterns"]:
            bad.append(f"{expert}: keep-list patterns matching nothing: "
                       f"{rep['unmatched_keep_patterns']}")
    for name, cmp in report["declared_vs_config"].items():
        if not cmp["agrees"]:
            bad.append(f"{name}: spec {cmp['spec']} vs config {cmp['config']}")
    report["blocking"] = bad
    print("\n[spec] " + ("BLOCKING: " + "; ".join(bad) if bad
                         else "spec agrees with both experts on every checkable "
                              "field, and the two graphs are identical"), flush=True)
    return report


@app.function(image=export_image, secrets=[HF_SECRET],
              volumes={"/cache/hf": hf_cache, "/onnx": onnx_cache},
              memory=200_000, cpu=8.0, timeout=14400)
def export_wan_reference(repo: str = WAN_CANDIDATES[0],
                         expert: str = "high_noise",
                         height: int = 720, width: int = 1280,
                         frames: int = 81, force: bool = False,
                         legacy: bool = False,
                         precision: str = "bf16",
                         optimize: bool = False,
                         lightning: str = "", lora_scale: float = 1.0,
                         tag: str = "") -> dict:
    """The high-precision ONNX for one Wan expert. CPU, one expert per call.

    `precision` is bf16 or fp16, and it is not a preference - see
    export_hunyuan_reference for why the ONNX FP8 route forces fp16 on the
    reference graph. bf16 is what Phase 2 measured and stays the default.

    Section 8.2's conclusion was "one graph, two plans", and verify_export_spec
    confirmed the premise: the two expert configs are byte-equal and their module
    lists identical. Two ONNX files rather than one plus a TensorRT refit, which
    is a deliberate choice of robustness over disk: refitting is a second
    mechanism to get wrong on a path where being wrong renders a plausible clip,
    and the cost of not using it is 28.6 GB of volume per expert, not latency.
    Revisit with a measurement if the volume becomes the constraint.

    One expert per call so a failure costs one export rather than two, and so the
    two can run concurrently.
    """
    import json
    import pathlib
    import sys

    import torch

    sys.path.insert(0, "/root/pipelines")
    import diffusers

    from model_probe import read_config
    from video_engines import (WAN22_A14B, export_video_transformer,
                               latent_shape, video_profiles)

    spec = WAN22_A14B
    if expert not in spec.experts:
        raise ValueError(f"expert must be one of {spec.experts}, got {expert!r}")
    dtypes = {"bf16": torch.bfloat16, "fp16": torch.float16}
    if precision not in dtypes:
        raise ValueError(f"precision must be one of {sorted(dtypes)}, "
                         f"got {precision!r}")
    subfolder = "transformer" if expert == "high_noise" else "transformer_2"
    shape = latent_shape(spec, height, width, frames)
    # `tag` keeps variants side by side rather than overwriting. Needed because
    # the optimiser is now a variable under test: optimize=False gives a graph
    # whose weights keep their names, and TensorRT refuses to build it at the
    # envelope ("Could not find any implementation", cheapest tactic 917 GB).
    # Comparing the two requires having both.
    out = (pathlib.Path("/onnx")
           / f"{spec.name}-{width}x{height}-{frames}f-{precision}-{expert}"
             f"{('-' + tag) if tag else ''}")

    if (out / "transformer.onnx").exists() and not force:
        print(f"[exp] already exported, reusing {out}", flush=True)
        onnx_cache.commit()
        return {"onnx_dir": str(out), "reused": True, "expert": expert}

    cfg = read_config(repo, f"{subfolder}/config.json")
    cls = getattr(diffusers, cfg["_class_name"])
    print(f"[exp] {cfg['_class_name']} {expert} ({subfolder}) from {repo}",
          flush=True)

    tf = cls.from_pretrained(repo, subfolder=subfolder,
                             dtype=dtypes[precision]).eval()

    # Lightning fused before anything is traced. The LoRA rewrites the weights
    # the graph will carry, so fusing after export would quantise the base model
    # and ship an engine that is not the model that passed the gate.
    fused = None
    if lightning:
        from video_engines import fuse_lightning_expert

        role = "high_noise" if expert == "high_noise" else "low_noise"
        fused = fuse_lightning_expert(tf, role, lightning, scale=lora_scale)
        print(f"[exp] fused {lightning} {role}: {fused['keys']} LoRA keys, "
              f"{fused['moved']}/{fused['sampled']} sampled weights moved",
              flush=True)

    n = sum(p.numel() for p in tf.parameters())
    # Measured, not asserted. "28.6 GB bf16" was this function's own arithmetic
    # and said nothing about what was actually loaded, while the export failed
    # with "Input type (float) and bias type (c10::BFloat16)" at the very first
    # Conv3d - which only makes sense if the dtypes are not uniform. diffusers
    # keeps some modules in fp32 on purpose (_keep_in_fp32_modules), and a
    # dummy built from `next(parameters()).dtype` cannot know that.
    by_dtype: dict[str, int] = {}
    for param in tf.parameters():
        key = str(param.dtype)
        by_dtype[key] = by_dtype.get(key, 0) + param.numel()
    conv = tf.patch_embedding
    print(f"[exp] loaded {n / 1e9:.2f}B params; parameter dtypes "
          f"{ {k: round(v / 1e9, 2) for k, v in by_dtype.items()} } B\n"
          f"[exp] first() {next(tf.parameters()).dtype}, patch_embedding "
          f"weight {conv.weight.dtype} bias "
          f"{None if conv.bias is None else conv.bias.dtype}, "
          f"keep_in_fp32 {getattr(type(tf), '_keep_in_fp32_modules', None)}",
          flush=True)

    # dynamo by default now, not the legacy exporter. The cost probe put the
    # legacy exporter at 342 GB for 19% of this envelope against a 344 GB
    # ceiling, so it cannot produce this file at all - and since FP8 moved to the
    # ONNX route, this file is the *input* to the FP8 build rather than just a
    # reference. `legacy=True` is kept for comparison at small shapes.
    result = export_video_transformer(tf, out, spec, height, width, frames,
                                      precision=precision,
                                      dynamo=False if legacy else True,
                                      optimize=optimize)
    result["expert"] = expert
    result["subfolder"] = subfolder
    # Recorded in the graph's own result so a later reader can tell a fused
    # export from a base one without inferring it from the directory name.
    result["lightning"] = lightning or None
    result["lightning_fuse"] = fused
    result["params"] = n
    profiles = {k: [list(s) for s in v]
                for k, v in video_profiles(spec, shape).items()}
    (out / "profiles.json").write_text(json.dumps(profiles, indent=2))
    onnx_cache.commit()

    size = sum(f.stat().st_size for f in out.iterdir() if f.is_file())
    result["bytes_on_disk"] = size
    print(f"\n[exp] wrote {out}: {size / 1e9:.1f} GB\n"
          f"{json.dumps(result, indent=2)}", flush=True)
    return result


@app.function(image=probe_image, timeout=900)
def inspect_wan_timestep() -> dict:
    """What dtype Wan's condition embedder wants, read rather than guessed.

    Wan's bf16 export fails with "Input type (float) and bias type
    (c10::BFloat16)" at **both** a bf16 and a float32 timestep, which rules out
    the obvious explanation and means the float32 appears inside the embedder.
    Two guesses have already been spent here; the body is cheaper to read.

    The class comes from the model's own module, never from a name written here.
    """
    import inspect

    import diffusers

    cls = diffusers.WanTransformer3DModel
    module = inspect.getmodule(cls)
    out: dict = {"module": module.__name__}

    fsrc = inspect.getsource(cls.forward).splitlines()
    out["forward_timestep_lines"] = [
        f"{i}: {line}" for i, line in enumerate(fsrc, 1) if 40 <= i <= 70]

    embedder = type(cls.__init__.__annotations__.get("x", object))  # unused
    for name, obj in vars(module).items():
        if inspect.isclass(obj) and "TimeText" in name:
            out["embedder_class"] = name
            out["embedder_forward"] = inspect.getsource(obj.forward)[:2500]
            out["embedder_init"] = [
                line.strip() for line in inspect.getsource(obj.__init__).splitlines()
                if "time_embedder" in line or "timesteps_proj" in line
                or "time_proj" in line]
    del embedder

    for key, value in out.items():
        print(f"\n[ts] === {key} ===", flush=True)
        print(value if isinstance(value, str) else "\n".join(map(str, value)),
              flush=True)
    return out


@app.function(image=export_image, secrets=[HF_SECRET], gpu="H200",
              volumes={"/cache/hf": hf_cache, "/onnx": onnx_cache},
              memory=140_000, timeout=14400)
def capture_wan_calibration(repo: str = WAN_CANDIDATES[0], prompts: int = 2,
                            steps: int = 20, keep: int = 8,
                            height: int = 720, width: int = 1280,
                            frames: int = 81, seed: int = 20261019) -> dict:
    """Capture both experts' inputs in one run, and split them by timestep.

    Section 8.3's hard requirement for this model: each expert only ever sees
    its own half of the trajectory, so one calibration loop over the whole
    schedule covers neither correctly. Capturing from the running pipeline makes
    the split fall out of the data - every sample carries the timestep it was
    taken at - rather than depending on a boundary computed here.

    And the boundary is read from the pipeline rather than from
    `boundary_ratio * num_train_timesteps`, because Phase 2 established that
    `WanPipeline` compares the **integer** timestep: the closed form in sigma
    space predicted 12 of 40 high-noise steps and the pipeline ran 13, with step
    12's sigma of 0.875156 truncating to exactly the boundary. Getting that
    wrong here would calibrate one expert on a step the other runs.

    Both experts are captured in one pass, which is the only way to get them
    from the same trajectory - and therefore the only way the two FP8 plans are
    comparable.
    """
    import json
    import pathlib
    import sys
    import time

    import torch

    sys.path.insert(0, "/root/pipelines")
    sys.path.insert(0, "/root/inference")
    from diffusers import AutoencoderKLWan, WanPipeline

    from video_engines import (WAN22_A14B, capture_transformer_inputs,
                               split_by_expert, thin_calibration)
    from video_score import CALIBRATION_PROMPTS, assert_disjoint

    assert_disjoint()
    spec = WAN22_A14B
    out = pathlib.Path("/onnx") / f"{spec.name}-calibration"
    out.mkdir(parents=True, exist_ok=True)

    vae = AutoencoderKLWan.from_pretrained(repo, subfolder="vae",
                                           torch_dtype=torch.float32)
    pipe = WanPipeline.from_pretrained(repo, vae=vae,
                                       torch_dtype=torch.bfloat16).to("cuda")
    if hasattr(pipe.vae, "enable_tiling"):
        pipe.vae.enable_tiling()

    boundary_ratio = pipe.config.get("boundary_ratio")
    num_train = pipe.scheduler.config.num_train_timesteps
    boundary = boundary_ratio * num_train
    print(f"[cal] boundary_ratio {boundary_ratio} -> integer timestep "
          f"boundary {boundary}", flush=True)

    # Two hooks, because the pipeline holds two transformers and only runs one
    # per step. Each store therefore contains exactly that expert's steps, and
    # split_by_expert is then a check on the capture rather than the mechanism.
    stores: dict[str, list] = {"high_noise": [], "low_noise": []}
    handles = [
        capture_transformer_inputs(pipe.transformer, stores["high_noise"]),
        capture_transformer_inputs(pipe.transformer_2, stores["low_noise"]),
    ]

    started = time.time()
    for i in range(prompts):
        prompt = CALIBRATION_PROMPTS[i % len(CALIBRATION_PROMPTS)]
        print(f"[cal] prompt {i}: {prompt[:60]}", flush=True)
        # output_type="latent": this capture wants transformer inputs, and the
        # VAE decode is waste that took the Hunyuan capture down with a 179 GiB
        # allocation after every forward had already been recorded. Tiling is
        # on as well, in case a pipeline ignores output_type.
        pipe(prompt=prompt, height=height, width=width, num_frames=frames,
             num_inference_steps=steps, output_type="latent",
             generator=torch.Generator("cuda").manual_seed(seed + i))
    calls = [h.stop() for h in handles]
    elapsed = time.time() - started

    meta: dict = {
        "repo": repo, "spec": spec.name, "prompts": prompts, "steps": steps,
        "boundary_ratio": boundary_ratio, "boundary_timestep": boundary,
        "seconds": round(elapsed, 1), "seed": seed, "calls_per_expert": calls,
        "height": height, "width": width, "frames": frames, "experts": {},
    }
    for expert, store in stores.items():
        samples = thin_calibration(store, keep=keep * prompts)
        # nosemgrep: trailofbits.python.pickles-in-pytorch.pickles-in-pytorch -- our own captured tensors, written and read only by this repo inside one Modal volume, and every load passes weights_only=True
        torch.save(samples, out / f"samples-{expert}.pt")
        timesteps = [float(s["timestep"].flatten()[0]) for s in samples]
        # The check: every sample this expert ran must fall on its own side of
        # the integer boundary. If one does not, the capture is wrong and so is
        # everything calibrated from it.
        split = split_by_expert(samples, boundary)
        wrong = len(split["low_noise" if expert == "high_noise" else "high_noise"])
        meta["experts"][expert] = {
            "captured": len(store), "kept": len(samples),
            "timesteps": timesteps,
            "timestep_range": [min(timesteps), max(timesteps)] if timesteps else [],
            "on_wrong_side_of_boundary": wrong,
            "fields": sorted(samples[0]) if samples else [],
        }
        print(f"[cal] {expert}: {len(store)} forwards, kept {len(samples)}, "
              f"timesteps {min(timesteps):.0f}-{max(timesteps):.0f}, "
              f"{wrong} on the wrong side of {boundary}", flush=True)

    (out / "meta.json").write_text(json.dumps(meta, indent=2) + "\n")
    onnx_cache.commit()
    print(f"\n[cal] {json.dumps(meta, indent=2)}", flush=True)

    misplaced = {e: d["on_wrong_side_of_boundary"]
                 for e, d in meta["experts"].items()
                 if d["on_wrong_side_of_boundary"]}
    if misplaced:
        raise RuntimeError(
            f"captured samples fall on the wrong side of the integer boundary "
            f"{boundary}: {misplaced}. Either the boundary read here is wrong or "
            f"the pipeline routes differently than Phase 2 measured, and "
            f"calibrating per expert on this data would train each one on steps "
            f"the other runs.")
    return meta


# An H200, and for the reason export_hunyuan_fp8 records: ModelOpt's ONNX
# machinery initialises TensorRT during preprocessing, and the calibration
# forwards have to run somewhere. 14.29B at fp16 is 28.6 GB per expert.
@app.function(image=export_image, secrets=[HF_SECRET], gpu="H200",
              volumes={"/cache/hf": hf_cache, "/onnx": onnx_cache},
              memory=MAX_MEMORY_MIB, cpu=16.0, timeout=28800)
def export_wan_fp8(repo: str = WAN_CANDIDATES[0], expert: str = "high_noise",
                   keep_list: str = "conservative", height: int = 720,
                   width: int = 1280, frames: int = 81,
                   force: bool = False, precision: str = "fp16",
                   calibration_eps: str = "trt",
                   calibration_method: str = "max",
                   samples: int = 8,
                   disable_mha_qdq: bool = True) -> dict:
    """FP8 for one Wan expert, calibrated on that expert's own steps.

    One keep-list, not two. Wan's per-block modulation is a bare
    `scale_shift_table` parameter that nothing can quantise whatever a keep-list
    says, so keeping it safe is free by construction and there is no aggressive
    variant to try - its only quantisable modulation module is the shared
    `time_proj`, and holding that back costs 1.63% of the weight. Dropping it
    too would hold back 0.0%.

    Phase 0 predicted a plan-size ratio of 0.50 to 0.58 here against a floor of
    0.508, and that FP8 pays. A ratio above 0.75 would falsify the share-based
    method outright rather than just this prediction, which is why section 8.5
    says to stop and report on it instead of benchmarking it.

    By the ONNX route, like Hunyuan: the brief's torch route is measured and
    blocked at this envelope and the graph route is proven. See
    export_hunyuan_fp8 for what that changed and what it deleted.

    One expert per call, so a failure costs one build and the two can run
    concurrently. Section 8.2 settled that these are two plans and not a refit:
    the configs are byte-equal and the module lists identical, and both experts
    were already co-resident at bf16 in Phase 2's measured 77.9 GB peak, so the
    mid-generation engine swap the brief worried about does not exist.
    """
    import json
    import pathlib
    import sys
    import time

    import torch

    sys.path.insert(0, "/root/pipelines")
    from model_probe import (materialise_from_config, param_rows,
                             quantised_param_share, read_config)
    from video_engines import (WAN22_A14B, graph_keep_list, inspect_fp8_graph,
                               latent_shape, onnx_calibration_arrays,
                               video_profiles)

    spec = WAN22_A14B
    if expert not in spec.experts:
        raise ValueError(f"expert must be one of {spec.experts}, got {expert!r}")
    if keep_list not in spec.keep_lists:
        raise ValueError(f"keep_list must be one of {sorted(spec.keep_lists)}")
    keep = spec.keep_lists[keep_list]
    subfolder = "transformer" if expert == "high_noise" else "transformer_2"
    shape = latent_shape(spec, height, width, frames)
    root = pathlib.Path("/onnx")
    src_dir = (root
               / f"{spec.name}-{width}x{height}-{frames}f-{precision}-{expert}")
    out = (root
           / f"{spec.name}-{width}x{height}-{frames}f-fp8-{keep_list}-{expert}")

    if (out / "transformer.onnx").exists() and not force:
        print(f"[fp8] already built, reusing {out}", flush=True)
        onnx_cache.commit()
        return {"onnx_dir": str(out), "reused": True, "expert": expert}
    if not (src_dir / "transformer.onnx").exists():
        raise RuntimeError(
            f"no {precision} graph at {src_dir}. Run\n"
            f"  modal run serverless/modal_wan_build.py::export_wan_reference "
            f"--expert {expert} --precision {precision}\n"
            f"first. bf16 will not do: ModelOpt's ONNX path is numpy-based and "
            f"numpy has no bfloat16.")

    calib_dir = root / f"{spec.name}-calibration"
    calib_path = calib_dir / f"samples-{expert}.pt"
    if not calib_path.exists():
        raise RuntimeError(
            f"no calibration for {expert} at {calib_path}; run "
            f"capture_wan_calibration first. The two experts see disjoint sigma "
            f"ranges, so calibrating one on the other's steps collects amax for "
            f"forwards it never runs.")
    # nosemgrep: trailofbits.python.pickles-in-pytorch.pickles-in-pytorch -- our own captured tensors; weights_only=True loads tensors only, never pickled code
    captured = torch.load(calib_path, map_location="cpu", weights_only=True)
    calib_meta = json.loads((calib_dir / "meta.json").read_text())
    arrays, array_meta = onnx_calibration_arrays(
        captured, spec, dtype="float16" if precision == "fp16" else "float32",
        limit=samples)
    timesteps = calib_meta["experts"][expert]["timestep_range"]
    print(f"[fp8] {expert}: {array_meta['samples_used']} of "
          f"{array_meta['samples_captured']} captured forwards, timesteps "
          f"{timesteps}, shapes {array_meta['shapes']}", flush=True)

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

    # The same keep-list priced on a meta-device model, by Phase 0's own code.
    # Two representations of one decision, which have to agree.
    cfg = read_config(repo, f"{subfolder}/config.json")
    torch_report = quantised_param_share(
        param_rows(materialise_from_config(cfg)),
        exact=keep.get("exact", ()), contains=keep.get("contains", ()))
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
            f"{graph_report['weight_initializers']} weight initializers.")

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

    # "trt", not "cuda:0", and this is forced rather than chosen. ModelOpt runs
    # the graph three times before it writes anything - twice to decide which
    # nodes to exclude, once to calibrate - and onnxruntime's CUDA provider
    # does not fuse attention. At the locked envelope each of those runs asks
    # for 457 GB for a single MatMul: 75,600^2 positions x 40 heads x 2 bytes,
    # the whole score matrix materialised. The TensorRT provider fuses it,
    # which is why ModelOpt's own default eps list ends with 'trt'.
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
        "onnx_dir": str(out), "source": str(src_dir), "expert": expert,
        "subfolder": subfolder, "keep_list": keep_list, "precision": "fp8",
        "reference_precision": precision, "seconds": round(elapsed, 1),
        "shape": shape, "bytes_on_disk": size, "reference_bytes": src_size,
        "onnx_size_ratio": round(size / src_size, 3),
        "graph_keep_list": {k: v for k, v in graph_report.items()
                            if k != "nodes_to_exclude"},
        "meta_model_kept_share": torch_kept_share,
        "keep_list_drift": drift,
        "calibration": {**array_meta,
                        "expert": calib_meta["experts"][expert],
                        "boundary_timestep": calib_meta["boundary_timestep"]},
        "verification": checked,
    }
    # Beside the artifact, not only in a log. The plan-size gate needs the
    # quantised share to compute its floor, and a number that exists only in
    # stdout is a number the next step has to be told rather than read.
    (out / "build.json").write_text(
        json.dumps(result, indent=2, default=str) + "\n")
    onnx_cache.commit()
    print(f"\n[fp8] {json.dumps(result, indent=2, default=str)}", flush=True)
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
    share = checked["attention_quantised_share"]
    print(f"[fp8] attention: {checked['attention_matmul_quantised']} of "
          f"{checked['attention_matmul']} activation MatMuls quantised"
          + ("" if share is None else
             f" ({share:.1%}) - FP8 "
             + ("reaches attention, so the 72% of FLOPs Phase 2 measured for "
                "this model is in scope" if share > 0.5 else
                "does NOT reach attention, so it acts on the projections only")),
          flush=True)
    return result


@app.function(image=export_image, secrets=[HF_SECRET],
              volumes={"/cache/hf": hf_cache, "/onnx": onnx_cache},
              memory=MAX_MEMORY_MIB, cpu=16.0, timeout=14400)
def probe_legacy_export_cost(repo: str = WAN_CANDIDATES[0],
                             frame_counts: str = "1,5,13",
                             height: int = 720, width: int = 1280) -> dict:
    """What the legacy exporter costs as a function of token count. On CPU.

    The question this answers is the one that stalled Wan's bf16 export for an
    hour with no output: the legacy exporter runs a *real* forward and retains
    every activation, so its cost scales with the sequence while dynamo's does
    not. The brief already knew this - FLUX.2's FP8 export needed ~74 GB on top
    of 64.4 GB of weights and had to be traced on CPU - but FLUX.2's sequence is
    a fraction of 75,600 tokens, so the number does not transfer.

    It matters beyond Wan's bf16, which could use dynamo if it had to: **FP8
    must use the legacy exporter on both models**, because dynamo raises
    ConversionError on ModelOpt's Q/DQ. So if this curve says the full envelope
    is out of reach, that is a Phase 4 blocker and not a Wan inconvenience.

    Measured at small frame counts and extrapolated, rather than discovered by
    waiting on the real one. 1, 5 and 13 frames are 1, 2 and 4 latent frames,
    which is 3,600 / 7,200 / 14,400 tokens against the envelope's 75,600 - so a
    quadratic term shows up as curvature and a linear one as a straight line.
    """
    import gc
    import json
    import pathlib
    import resource
    import sys
    import time

    import torch

    sys.path.insert(0, "/root/pipelines")
    import diffusers

    from model_probe import read_config
    from video_engines import (WAN22_A14B, export_video_transformer,
                               latent_shape, model_dtype)

    spec = WAN22_A14B
    cfg = read_config(repo, "transformer/config.json")
    cls = getattr(diffusers, cfg["_class_name"])
    tf = cls.from_pretrained(repo, subfolder="transformer",
                             dtype=torch.bfloat16).eval()
    weights_gb = sum(p.numel() * p.element_size()
                     for p in tf.parameters()) / 1e9
    print(f"[cost] {cfg['_class_name']} loaded, {weights_gb:.1f} GB of weights, "
          f"compute dtype {model_dtype(tf)}", flush=True)

    def peak_gb() -> float:
        # ru_maxrss is kilobytes on Linux and never decreases, so each row
        # reports the high-water mark for the whole process up to that point.
        return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1e6

    rows = []
    for count in (int(f) for f in frame_counts.split(",") if f.strip()):
        shape = latent_shape(spec, height, width, count)
        scratch = pathlib.Path("/tmp") / f"legacy-{count}f"
        before, started = peak_gb(), time.time()
        try:
            export_video_transformer(tf, scratch, spec, height, width, count,
                                     precision="bf16", dynamo=False)
            onnx_bytes = sum(f.stat().st_size for f in scratch.iterdir()
                             if f.is_file())
            error = None
        except Exception as exc:                         # noqa: BLE001 - reported
            onnx_bytes, error = 0, f"{type(exc).__name__}: {exc}"[:300]
        elapsed = time.time() - started
        after = peak_gb()
        rows.append({
            "frames": count, "tokens": shape["tokens"],
            "seconds": round(elapsed, 1),
            "peak_rss_gb": round(after, 1),
            "rss_rise_gb": round(after - before, 1),
            "onnx_bytes": onnx_bytes, "error": error,
        })
        print(f"[cost] {count:3d}f = {shape['tokens']:>6,} tokens: "
              f"{elapsed:7.1f}s, peak RSS {after:6.1f} GB "
              f"(+{after - before:.1f}), onnx {onnx_bytes / 1e9:.1f} GB"
              + (f" ERROR {error}" if error else ""), flush=True)
        for f in scratch.glob("*"):
            f.unlink()
        gc.collect()

    envelope = latent_shape(spec, height, width, 81)["tokens"]
    good = [r for r in rows if not r["error"] and r["tokens"]]
    out = {"repo": repo, "spec": spec.name, "weights_gb": round(weights_gb, 1),
           "rows": rows, "envelope_tokens": envelope}
    if len(good) >= 2:
        first, last = good[0], good[-1]
        ratio = last["tokens"] / first["tokens"]
        out["seconds_scaling"] = round(
            (last["seconds"] / max(first["seconds"], 1e-9)) / ratio, 2)
        # Linear in tokens extrapolates to this; a value well above 1 in
        # seconds_scaling means the real cost is superlinear and this is a floor.
        out["projected_envelope_seconds"] = round(
            last["seconds"] * envelope / last["tokens"], 1)
        out["projected_envelope_rss_gb"] = round(
            weights_gb + (last["peak_rss_gb"] - weights_gb)
            * envelope / last["tokens"], 1)
    print(f"\n[cost] {json.dumps(out, indent=2)}", flush=True)
    return out


# A GPU now, any of them, for the reason the `device` parameter documents: the
# quantiser takes a different code path on CUDA and that path may be the one
# that traces.
@app.function(image=export_image, timeout=5400, memory=64_000, cpu=8.0,
              gpu=["L4", "A10G", "L40S", "A100", "H200"])
def retest_dynamo_qdq(layers: int = 2, frames: int = 1, height: int = 128,
                      width: int = 128, device: str = "cuda") -> dict:
    """Does the dynamo exporter still mangle ModelOpt's Q/DQ? Retest on torch 2.9.

    This is the test the brief asks for by name - "the FP8 path needs to be able
    to pin the legacy exporter **until that is retested**" - and the cost probe
    just turned it from housekeeping into the critical path.

    The legacy exporter cannot reach the locked envelope. Measured, on the
    largest container Modal offers:

        3,600 tokens  ->  153.2 GB peak,  193 s
        7,200 tokens  ->  216.1 GB peak,  284 s
       14,400 tokens  ->  342.1 GB peak,  728 s   <- Modal's ceiling is 344 GB

    which is 19% of the envelope's 75,600 tokens, and projects to **1,674 GB**.
    Time is fine and roughly linear; memory is 5x over. So if FP8 must use the
    legacy exporter, FP8 video engines at 720p/5s cannot be built this way at
    all - and whether it must is exactly this question.

    Deliberately tiny: two layers at 128x128, which is seconds rather than
    hours. The question is whether Q/DQ *survives the exporter*, and that is a
    property of the exporter rather than of the model's size - so paying for
    size here would buy nothing.

    `device` matters and the first runs of this test got it wrong by omission.
    They traced on CPU, and ModelOpt's quantiser dispatches on device:

        if amax.numel() == 1:
            outputs = cuda_ext.fake_tensor_quant(inputs, amax, ...)
        else:
            ...

    with `_tensor_quant` - the Python fallback - reached only when the CUDA
    extension is unavailable. That fallback contains

        min_amax = amax.min()
        if min_amax < 0:
            raise ValueError("Negative values in amax")

    which is a Python branch on a tensor value, and the frames confirmed it is
    exactly where tracing dies: `GuardOnDataDependentSymNode: Eq(u0, 1)`. It is
    pure validation - it raises or it continues, and changes no number - so on
    CUDA, where the extension handles the quantisation, there may be no such
    branch to trace at all.

    Worth the GPU. If dynamo traces a quantised model, the **torch** route
    reopens, and that route calibrates in PyTorch where attention fuses - the
    ONNX route's 457 GB-per-MatMul problem exists only because calibration
    moved into onnxruntime. The legacy exporter's 1,674 GB is likewise a
    problem only because dynamo was unavailable; dynamo traces over FakeTensors
    and costs roughly the weights.
    """
    import json
    import pathlib
    import sys

    import onnx
    import torch

    sys.path.insert(0, "/root/pipelines")
    import diffusers
    import modelopt.torch.quantization as mtq

    from flux_engines import patch_norms_for_export, prepare_fp8_export
    from video_engines import WAN22_A14B, latent_shape, video_dummies

    spec = WAN22_A14B
    # A real WanTransformer3DModel, just shallow and narrow: the same classes and
    # the same ModelOpt interaction, at a size that fits in seconds.
    model = diffusers.WanTransformer3DModel(
        patch_size=(1, 2, 2), num_attention_heads=4, attention_head_dim=32,
        in_channels=spec.latent_channels, out_channels=spec.latent_channels,
        text_dim=spec.text_dim, freq_dim=128, ffn_dim=256, num_layers=layers,
        qk_norm="rms_norm_across_heads", cross_attn_norm=True,
    ).to(torch.bfloat16).to(device).eval()
    narrow = type(spec)(**{**spec.__dict__, "name": "wan-tiny",
                           "text_len": 16, "text_len_max": 16})
    shape = latent_shape(narrow, height, width, frames)
    dummies = video_dummies(narrow, shape, device=device,
                            dtype=torch.bfloat16)
    args = tuple(dummies[n] for n in narrow.transformer_inputs)
    print(f"[qdq] tiny WanTransformer3DModel, {layers} layers, "
          f"{shape['tokens']} tokens, {sum(p.numel() for p in model.parameters()) / 1e6:.1f}M params",
          flush=True)

    def forward_loop(m):
        with torch.no_grad():
            for _ in range(2):
                m(**dummies, return_dict=False)

    mtq.quantize(model, mtq.FP8_DEFAULT_CFG, forward_loop)
    rescaled = prepare_fp8_export(model)
    # Must happen before either export: F.rms_norm has no ONNX lowering, and
    # without this the legacy arm dies with "Exporting the operator
    # 'aten::rms_norm' to ONNX opset version 20 is not supported" - which is not
    # the question being asked, and the first version of this test reported a
    # verdict on Q/DQ that it had never actually reached.
    norms = patch_norms_for_export(model)
    print(f"[qdq] quantised, rescaled {rescaled} quantizers, decomposed "
          f"{norms} RMSNorms", flush=True)

    class _Wrap(torch.nn.Module):
        def __init__(self, m):
            super().__init__()
            self.m = m

        def forward(self, *a):
            out = self.m(**dict(zip(narrow.transformer_inputs, a)),
                         return_dict=False)
            return out[0] if isinstance(out, (tuple, list)) else out

    results: dict = {"rescaled": rescaled, "norms_patched": norms,
                     "tokens": shape["tokens"], "device": device,
                     "cuda_available": torch.cuda.is_available(),
                     "torch": torch.__version__, "onnx": onnx.__version__,
                     "modelopt": getattr(
                         __import__("modelopt"), "__version__", "unknown")}
    for label, dynamo in (("legacy", False), ("dynamo", True)):
        path = pathlib.Path("/tmp") / f"qdq-{label}.onnx"
        try:
            torch.onnx.export(_Wrap(model), args, str(path),
                              input_names=list(narrow.transformer_inputs),
                              output_names=["noise_pred"], opset_version=20,
                              dynamo=dynamo, do_constant_folding=False)
            graph = onnx.load(str(path), load_external_data=False).graph
            ops: dict = {}
            for node in graph.node:
                ops[node.op_type] = ops.get(node.op_type, 0) + 1
            results[label] = {
                "exported": True,
                "quantize_linear": ops.get("QuantizeLinear", 0),
                "dequantize_linear": ops.get("DequantizeLinear", 0),
                "nodes": len(graph.node),
                "bytes": path.stat().st_size,
            }
        except Exception as exc:                        # noqa: BLE001 - reported
            # The full chain, not the first 400 characters: torch's ONNX
            # errors put the actual cause at the *end*, after several
            # paragraphs of advice, so a truncated message reliably hides it.
            cause = exc
            while getattr(cause, "__cause__", None) is not None:
                cause = cause.__cause__
            # And the frames, because "dynamo cannot trace a quantised model"
            # is a conclusion, not a cause. The same shape of conclusion about
            # Wan's bf16 export turned out to be one line of diffusers, and
            # reading it was what fixed it. An unbacked symbol comes from a
            # specific expression in specific code; this prints which.
            import traceback

            frames = traceback.extract_tb(cause.__traceback__)
            interesting = [
                f"{f.filename.split('/')[-1]}:{f.lineno} in {f.name}: "
                f"{(f.line or '').strip()}"
                for f in frames
                if "modelopt" in f.filename or "diffusers" in f.filename
                or "/root/" in f.filename]
            results[label] = {
                "exported": False,
                "error": f"{type(exc).__name__}: {exc}"[:200],
                "root_cause": f"{type(cause).__name__}: {cause}"[:600],
                "our_frames": interesting[-8:],
                "all_frames_tail": [
                    f"{f.filename.split('/')[-1]}:{f.lineno} in {f.name}: "
                    f"{(f.line or '').strip()}" for f in frames[-6:]]}
        row = results[label]
        if not row["exported"]:
            for frame in row.get("our_frames") or row.get("all_frames_tail", []):
                print(f"[qdq]   {label} frame: {frame[:170]}", flush=True)
        print(f"[qdq] {label:6s}: " + (
            f"{row['quantize_linear']} QuantizeLinear, "
            f"{row['dequantize_linear']} DequantizeLinear, "
            f"{row['nodes']} nodes" if row["exported"]
            else f"FAILED {row['root_cause']}"), flush=True)

    legacy, dyn = results.get("legacy", {}), results.get("dynamo", {})
    results["dynamo_preserves_qdq"] = bool(
        dyn.get("exported") and dyn.get("quantize_linear", 0) > 0
        and dyn.get("quantize_linear", 0) >= legacy.get("quantize_linear", 0))
    print(f"\n[qdq] {json.dumps(results, indent=2)}", flush=True)
    # Stated carefully, because the first run of this test answered a question
    # it had not reached. "dynamo loses Q/DQ" and "dynamo cannot trace this
    # model" are different findings with different fixes, and only the first one
    # pins FP8 to the legacy exporter.
    if results["dynamo_preserves_qdq"]:
        verdict = ("dynamo preserves ModelOpt's Q/DQ on this stack, so the FP8 "
                   "path is not tied to the legacy exporter and the envelope is "
                   "reachable")
    elif dyn.get("exported") and dyn.get("quantize_linear", 0) == 0:
        verdict = ("dynamo exported but carried NO Q/DQ - the 2024 finding still "
                   "holds, FP8 stays pinned to the legacy exporter, and the cost "
                   "probe says that cannot reach the envelope")
    elif not dyn.get("exported"):
        verdict = (f"dynamo did not export at all, which is not the same finding: "
                   f"{dyn.get('root_cause')}")
    else:
        verdict = f"inconclusive: legacy={legacy}, dynamo={dyn}"
    results["verdict"] = verdict
    print(f"\n[qdq] {verdict}", flush=True)
    return results


@app.function(image=export_image, timeout=1800, memory=32_000)
def check_onnx_ptq_route() -> dict:
    """Is there an ONNX-side FP8 route, now that the torch-side one is blocked?

    Both halves of the torch-side route are measured and both fail at the locked
    envelope:

      * the **legacy** exporter carries ModelOpt's Q/DQ correctly (50
        QuantizeLinear on a tiny model) but retains activations, and the cost
        probe puts the envelope at ~1,674 GB against Modal's 344 GB ceiling
      * the **dynamo** exporter is cheap but cannot trace a ModelOpt-quantised
        model at all: `GuardOnDataDependentSymNode: Eq(u0, 1)`

    So the question becomes whether FP8 can be applied to the **graph** instead
    of to the torch model. That would change the memory profile completely,
    because quantising an ONNX file is proportional to its weights and not to
    its activations - and Hunyuan's bf16 ONNX already exists, at 16.59 GB.

    This only reports what the installed stack offers. Choosing the route is a
    decision for the brief's owner, not for this function.
    """
    import inspect
    import json

    # One plain import each, rather than importlib over a list of names. The
    # names were always a literal tuple, so nothing dynamic was ever intended,
    # and importing them literally is the fix for `non-literal-import` rather
    # than an assertion that the dynamic form happened to be safe. Each is
    # optional - reporting what is installed is this function's whole job - so
    # each gets its own try.
    found: dict = {}
    try:
        import modelopt.onnx.quantization as modelopt_quantization

        found["modelopt.onnx.quantization"] = modelopt_quantization
    except Exception as exc:                            # noqa: BLE001 - reported
        found["modelopt.onnx.quantization"] = f"{type(exc).__name__}: {exc}"[:200]
    try:
        import modelopt.onnx as modelopt_onnx

        found["modelopt.onnx"] = modelopt_onnx
    except Exception as exc:                            # noqa: BLE001 - reported
        found["modelopt.onnx"] = f"{type(exc).__name__}: {exc}"[:200]
    try:
        import onnxruntime.quantization as ort_quantization

        found["onnxruntime.quantization"] = ort_quantization
    except Exception as exc:                            # noqa: BLE001 - reported
        found["onnxruntime.quantization"] = f"{type(exc).__name__}: {exc}"[:200]

    out: dict = {}
    for name, module in found.items():
        if isinstance(module, str):
            out[name] = {"available": False, "error": module}
            continue
        entry = {"available": True,
                 "version": getattr(module, "__version__", "n/a"),
                 "callables": sorted(
                     n for n, o in vars(module).items()
                     if callable(o) and not n.startswith("_"))[:25]}
        fn = getattr(module, "quantize", None)
        if fn is not None:
            try:
                # Not truncated at 600: the first run cut the signature off
                # mid-parameter, exactly at `nodes_to_exclude` - the one the
                # keep-list has to travel through on this route.
                entry["quantize_signature"] = str(inspect.signature(fn))[:3000]
            except (TypeError, ValueError):
                pass
        out[name] = entry

    # Does the ONNX path support FP8, or only INT8? `quantize_mode` is a free
    # string defaulting to "int8", so the answer is in the body rather than the
    # signature - and this is the question the whole route turns on.
    try:
        from modelopt.onnx.quantization import quantize as onnx_quantize

        sig = inspect.signature(onnx_quantize)
        out["quantize_mode_param"] = str(
            sig.parameters.get("quantize_mode", "absent"))
        body = inspect.getsource(onnx_quantize)
        out["mentions_fp8"] = "fp8" in body.lower()
        out["mode_handling"] = [
            line.strip() for line in body.splitlines()
            if "quantize_mode" in line and "=" not in line.split("quantize_mode")[0]
        ][:12]
        doc = (onnx_quantize.__doc__ or "")
        for topic in ("quantize_mode", "nodes_to_exclude", "calibration_data",
                      "high_precision_dtype", "output_path"):
            i = doc.find(topic)
            out[f"doc_{topic}"] = (doc[i:i + 420].strip() if i >= 0
                                   else "not documented")
        # Section 8.5 left this open by name: the FP8 path has a head-size
        # condition on whether MHA gets Q/DQ at all, and both models sit at 128.
        # "both should be inside it" was the note; this reads it instead.
        lines = body.splitlines()
        anchors = [i for i, line in enumerate(lines) if "head_size" in line]
        out["mha_dispatch"] = ["\n".join(lines[max(0, i - 6):i + 10])
                               for i in anchors[:2]]

        # Does disable_mha_qdq let the MHA analysis skip *running* the graph?
        # That is now the question the route turns on. The analysis called
        # get_extended_model_outputs, which executes the graph in onnxruntime,
        # and ORT does not fuse attention - so at the locked envelope it asked
        # for 457 GB for one MatMul (75,600^2 x 40 heads x 2 bytes, the whole
        # score matrix) and the build died before calibration started.
        from modelopt.onnx.quantization.graph_utils import (
            find_nodes_from_mha_to_exclude)

        mha_source = inspect.getsource(find_nodes_from_mha_to_exclude)
        # Numbered, and only the executable lines, because the question is one
        # of *order*: does the disable_mha_qdq branch return before or after the
        # call that runs the graph.
        body = [line for line in mha_source.splitlines()
                if line.strip() and not line.strip().startswith("#")]
        start = next((i for i, line in enumerate(body)
                      if line.strip().endswith('"""') and i > 2), 0)
        out["mha_source_body"] = [
            f"{i}: {line}" for i, line in enumerate(body[start + 1:], start + 1)]
        out["mha_mentions_disable"] = [
            line.strip() for line in mha_source.splitlines()
            if "disable_mha_qdq" in line or "return" in line][:12]

        # And whichever module implements the mode dispatch.
        import modelopt.onnx.quantization as q

        out["quantization_submodules"] = sorted(
            n for n in dir(q) if not n.startswith("_"))[:30]
    except Exception as exc:                            # noqa: BLE001 - reported
        out["mentions_fp8"] = f"{type(exc).__name__}: {exc}"[:200]

    # Which execution providers exist, because the FP8 builds ask for
    # calibration on "cuda:0" and `nvidia-modelopt[onnx]` pulls plain
    # `onnxruntime`, which is CPU-only. A build that silently calibrates on CPU
    # would still produce an engine; it would just take the better part of a day
    # doing 8 forwards at 111,600 tokens on a host, with an idle H200 attached.
    try:
        import onnxruntime as ort

        out["onnxruntime"] = {
            "version": ort.__version__,
            "providers": list(ort.get_available_providers()),
            "has_cuda": "CUDAExecutionProvider" in ort.get_available_providers(),
            "has_tensorrt": "TensorrtExecutionProvider"
            in ort.get_available_providers(),
        }
    except Exception as exc:                            # noqa: BLE001 - reported
        out["onnxruntime"] = f"{type(exc).__name__}: {exc}"[:200]

    print(f"\n[ptq] {json.dumps(out, indent=2)}", flush=True)
    return out


# A GPU, and a cheap one. ModelOpt's ONNX preprocessing initialises TensorRT
# before calibration ever runs, so a CPU container aborts the whole process with
# "CUDA initialization failure with error: 35" - a SIGABRT rather than an
# exception, which no try/except can catch. calibration_eps=['cpu'] does not
# avoid it. An L4 is ample for a two-layer proof and a fraction of an H200.
@app.function(image=export_image, gpu="L4", timeout=5400, memory=64_000,
              cpu=8.0)
def prove_onnx_fp8_route(layers: int = 2, frames: int = 1, height: int = 128,
                         width: int = 128, dtype: str = "float16",
                         calibration_eps: str = "cpu") -> dict:
    """Quantise an ONNX graph to FP8 and check the result. Tiny, on CPU.

    The torch-side FP8 route is measured and blocked - the legacy exporter needs
    ~1,674 GB at the locked envelope against a 344 GB ceiling, and dynamo cannot
    trace a ModelOpt-quantised model - so the remaining route is to quantise the
    *graph*. Before spending GPU time capturing calibration for a 16.59 GB ONNX,
    prove the route on a model small enough to be free.

    What has to be true for the route to work, and each is checked rather than
    assumed:

      1. `modelopt.onnx.quantization.quantize` accepts `quantize_mode='fp8'` and
         runs to completion on a DiT-shaped graph.
      2. The output carries Q/DQ nodes, and they are FP8 rather than INT8 - the
         distinction that `convert_fp8_zero_points` exists to fix on the torch
         route, where missing it builds a perfectly good INT8 engine and nothing
         says so.
      3. The graph still has its inputs and output, so it is still the model.

    **What this proof could not show, and did not.** It runs two layers at
    128x128 on the CPU provider, and both of those were deliberate - the point
    was to cost nothing. The consequence is that it validated the route's
    *mechanism* and said nothing about its *feasibility at the envelope*, which
    turned out to be the harder question:

      * ModelOpt runs the graph three times before writing anything, twice to
        choose exclusions and once to calibrate. At 64 tokens that is free. At
        75,600 tokens, onnxruntime's CUDA provider does not fuse attention and
        asks for **457 GB** for a single MatMul - 75,600^2 x 40 heads x 2 bytes,
        the whole score matrix. The real build died on it twice.
      * `calibration_eps="cpu"` here is what kept this cheap, and it is also
        what hid that. The envelope build needs `trt`, the one provider that
        fuses attention, which is why ModelOpt's own default list ends with it.

    A proof sized to be free cannot discover a cost. That is not a reason to
    skip it - it caught the zero-point question for pennies - but its scope
    belongs next to its conclusion.
    """
    import json
    import pathlib
    import sys

    import numpy as np
    import onnx
    import torch

    sys.path.insert(0, "/root/pipelines")
    import diffusers

    from flux_engines import patch_norms_for_export
    from video_engines import WAN22_A14B, latent_shape, video_dummies

    spec = WAN22_A14B
    # fp16 by default, not bf16. The first attempt exported bf16 and ModelOpt's
    # ONNX preprocessor warned "Could not convert: BFLOAT16 to a corresponding
    # NumPy type. The original ONNX type will be preserved" - which is a polite
    # way of saying its numpy-based machinery cannot see those tensors. TensorRT
    # consumes fp16 graphs perfectly well, so the question this parameter exists
    # to answer is whether the ONNX route forces the engine's reference dtype to
    # change from bf16 to fp16, and that is a real consequence rather than a
    # detail: every Phase 2 and Phase 3 number was measured in bf16.
    torch_dtype = getattr(torch, dtype)
    model = diffusers.WanTransformer3DModel(
        patch_size=(1, 2, 2), num_attention_heads=4, attention_head_dim=32,
        in_channels=spec.latent_channels, out_channels=spec.latent_channels,
        text_dim=spec.text_dim, freq_dim=128, ffn_dim=256, num_layers=layers,
        qk_norm="rms_norm_across_heads", cross_attn_norm=True,
    ).to(torch_dtype).eval()
    narrow = type(spec)(**{**spec.__dict__, "name": "wan-tiny",
                           "text_len": 16, "text_len_max": 16})
    shape = latent_shape(narrow, height, width, frames)
    dummies = video_dummies(narrow, shape, device="cpu", dtype=torch_dtype)
    names = list(narrow.transformer_inputs)
    patch_norms_for_export(model)

    class _Wrap(torch.nn.Module):
        def __init__(self, m):
            super().__init__()
            self.m = m

        def forward(self, *a):
            out = self.m(**dict(zip(names, a)), return_dict=False)
            return out[0] if isinstance(out, (tuple, list)) else out

    # bf16 first, by the route that works at scale for Hunyuan.
    bf16_path = pathlib.Path("/tmp/tiny-bf16.onnx")
    torch.onnx.export(_Wrap(model), tuple(dummies[n] for n in names),
                      str(bf16_path), input_names=names,
                      output_names=["noise_pred"], opset_version=20,
                      dynamo=False, do_constant_folding=False)
    graph = onnx.load(str(bf16_path), load_external_data=False).graph
    before = {n.op_type for n in graph.node}
    print(f"[route] bf16 onnx: {len(graph.node)} nodes, "
          f"{bf16_path.stat().st_size / 1e6:.1f} MB, "
          f"{'no' if 'QuantizeLinear' not in before else 'some'} Q/DQ", flush=True)

    # Keyed by input name, and in the *graph's* dtype. float32 arrays against an
    # fp16 graph get "Unexpected input data type. Actual: (tensor(float)),
    # expected: (tensor(float16))" from onnxruntime - which is a clear error, but
    # only after a GPU container has started. numpy has no bfloat16, which is a
    # second reason the ONNX route pushes the reference dtype to fp16.
    calib = {n: np.concatenate([dummies[n].numpy() for _ in range(2)], axis=0)
             for n in names}
    fp8_path = pathlib.Path("/tmp/tiny-fp8.onnx")

    out: dict = {"dtype": dtype, "calibration_eps": calibration_eps,
                 "bf16_nodes": len(graph.node),
                 "bf16_bytes": bf16_path.stat().st_size,
                 "calibration_shapes": {k: list(v.shape) for k, v in calib.items()}}
    try:
        from modelopt.onnx.quantization import quantize as onnx_quantize

        # calibration_eps defaults to ['cpu', 'cuda:0', 'trt'], and on a CPU
        # container the TensorRT provider aborts the process outright with
        # "CUDA initialization failure with error: 35" - a SIGABRT, not an
        # exception, so nothing here could have caught it.
        onnx_quantize(str(bf16_path), quantize_mode="fp8",
                      calibration_data=calib, output_path=str(fp8_path),
                      calibration_eps=[e.strip() for e
                                       in calibration_eps.split(",") if e.strip()])
        out["quantised"] = True
    except Exception as exc:                            # noqa: BLE001 - reported
        cause = exc
        while getattr(cause, "__cause__", None) is not None:
            cause = cause.__cause__
        out.update({"quantised": False,
                    "error": f"{type(exc).__name__}: {exc}"[:300],
                    "root_cause": f"{type(cause).__name__}: {cause}"[:600]})
        print(f"\n[route] FAILED: {out['root_cause']}", flush=True)
        print(f"\n[route] {json.dumps(out, indent=2)}", flush=True)
        return out

    model_fp8 = onnx.load(str(fp8_path), load_external_data=False)
    g = model_fp8.graph
    ops: dict = {}
    for node in g.node:
        ops[node.op_type] = ops.get(node.op_type, 0) + 1

    # The distinction that matters: FP8 E4M3 zero-points, not INT8. On the torch
    # route this is what convert_fp8_zero_points had to fix by hand, and missing
    # it builds a valid INT8 engine with nothing reporting it.
    zp_types: dict = {}
    inits = {i.name: i for i in g.initializer}
    for node in g.node:
        if node.op_type in ("QuantizeLinear", "DequantizeLinear") \
                and len(node.input) > 2:
            init = inits.get(node.input[2])
            if init is not None:
                key = onnx.TensorProto.DataType.Name(init.data_type)
                zp_types[key] = zp_types.get(key, 0) + 1

    out.update({
        "fp8_nodes": len(g.node),
        "fp8_bytes": fp8_path.stat().st_size,
        "quantize_linear": ops.get("QuantizeLinear", 0),
        "dequantize_linear": ops.get("DequantizeLinear", 0),
        "zero_point_dtypes": zp_types,
        "inputs": [v.name for v in g.input],
        "outputs": [v.name for v in g.output],
        "inputs_preserved": [v.name for v in g.input] == names,
        "is_fp8": any("FLOAT8" in k for k in zp_types),
    })
    print(f"[route] fp8 onnx: {len(g.node)} nodes, "
          f"{out['quantize_linear']} QuantizeLinear, zero-point dtypes "
          f"{zp_types}", flush=True)
    print(f"\n[route] {json.dumps(out, indent=2)}", flush=True)
    print("\n[route] " + (
        "the ONNX route produces FP8 Q/DQ directly, so no 127/448 rescale and "
        "no zero-point rewrite are needed - the two steps the torch route "
        "existed to work around"
        if out["is_fp8"] else
        f"quantised, but the zero-points are {zp_types} rather than FP8 - "
        f"TensorRT would build INT8 from this and nothing would say so"),
        flush=True)
    return out


@app.function(image=export_image, timeout=3600, memory=32_000, cpu=8.0)
def diagnose_wan_dynamo(layers: int = 2, frames: int = 1, height: int = 128,
                        width: int = 128) -> dict:
    """Which node breaks Wan's dynamo export, and does the patch fix it. On CPU.

    Wan's bf16 ONNX is now on the critical path rather than beside it: FP8 moved
    to the ONNX route, so this file is the *input* to the FP8 build, and the
    legacy exporter cannot produce it - 342 GB measured at 19% of the envelope
    against a 344 GB ceiling. That leaves dynamo, which fails with

        AssertionError: Expected same OpOverload packet,
                        got prim.device != aten.add

    Three arms, because the interesting part is which of them fails:

      uniform        a tiny Wan that is bf16 throughout
      mixed          the same model with diffusers' own _keep_in_fp32_modules
                     applied, which is what from_pretrained actually produces
      mixed_patched   the same, with patch_type_promotion_overload_discovery

    If `uniform` passes and `mixed` fails, the trigger is the fp32 keeps and the
    type-promotion pass, which is the claim the patch is built on. Two layers at
    128x128 on CPU, because the question is a property of the exporter and not
    of the model's size - the same reasoning that made retest_dynamo_qdq cheap.

    The failing node is reported by name. "An assertion in torch" and "this add
    in this model" are different findings, and only the second one can be fixed.
    """
    import json
    import pathlib
    import sys
    import traceback

    import torch

    sys.path.insert(0, "/root/pipelines")
    import diffusers
    from torch.onnx._internal.fx.passes import type_promotion as tp

    import video_engines as ve
    from video_engines import WAN22_A14B, export_video_transformer, latent_shape

    spec = WAN22_A14B
    narrow = type(spec)(**{**spec.__dict__, "name": "wan-tiny",
                           "text_len": 16, "text_len_max": 16})
    shape = latent_shape(narrow, height, width, frames)
    cls = diffusers.WanTransformer3DModel
    # Read off the class, never written here: this list is the whole hypothesis,
    # and a copy of it in this file would be a constant that can go stale
    # silently. The Hunyuan spec gate already paid for that lesson once.
    keeps = tuple(getattr(cls, "_keep_in_fp32_modules", None) or ())
    pristine = tp.find_compatible_op_overload
    pristine_run = tp._TypePromotionInterpreter.run_node
    # Held because the loop below rebinds this name to keep the patch out of the
    # unpatched arms, and the first run of this test rebound it *before* the arm
    # that wanted it - which reported "the patch did not fix it" about a patch
    # that had never been installed. The same shape of mistake as the Q/DQ
    # retest reporting a verdict it never reached.
    real_patch = ve.patch_type_promotion_overload_discovery
    print(f"[diag] torch {torch.__version__}, diffusers {diffusers.__version__}, "
          f"{shape['tokens']} tokens, _keep_in_fp32_modules {keeps}", flush=True)

    def build(mixed: bool) -> tuple:
        model = cls(
            patch_size=(1, 2, 2), num_attention_heads=4, attention_head_dim=32,
            in_channels=narrow.latent_channels, out_channels=narrow.latent_channels,
            text_dim=narrow.text_dim, freq_dim=128, ffn_dim=256, num_layers=layers,
            qk_norm="rms_norm_across_heads", cross_attn_norm=True,
        ).to(torch.bfloat16).eval()
        hit: list[str] = []
        if mixed:
            # Both loops, because the keep-list names a module (norm1) and a
            # bare Parameter (scale_shift_table) and .to() on the model reaches
            # only the first through named_modules.
            for name, module in model.named_modules():
                if any(k in name.split(".") for k in keeps):
                    module.to(torch.float32)
                    hit.append(name)
            for name, param in model.named_parameters():
                if (any(k in name.split(".") for k in keeps)
                        and param.dtype is not torch.float32):
                    param.data = param.data.float()
                    hit.append(name)
        by_dtype: dict[str, int] = {}
        for param in model.parameters():
            by_dtype[str(param.dtype)] = by_dtype.get(str(param.dtype), 0) + param.numel()
        return model, hit, by_dtype

    def describe(value) -> str:
        if isinstance(value, torch.Tensor):
            return f"{type(value).__name__} {value.dtype} {tuple(value.shape)}"
        return f"{type(value).__name__}={value!r}"[:60]

    results: dict = {"torch": torch.__version__,
                     "diffusers": diffusers.__version__,
                     "keep_in_fp32_modules": list(keeps),
                     "tokens": shape["tokens"], "layers": layers}

    for arm, mixed, patched in (("uniform", False, False),
                                ("mixed", True, False),
                                ("mixed_patched", True, True)):
        tp.find_compatible_op_overload = pristine
        tp._TypePromotionInterpreter.run_node = pristine_run
        ve.patch_type_promotion_overload_discovery = real_patch
        applied = real_patch() if patched else False
        # The export would otherwise install the patch itself, which is the
        # whole point of it - but then no arm could run without it.
        ve.patch_type_promotion_overload_discovery = lambda a=applied: a

        current, state = tp.find_compatible_op_overload, {}

        def recorder(op, args, kwargs, _current=current, _state=state):
            try:
                return _current(op, args, kwargs)
            except AssertionError as exc:
                if "failure" not in _state:
                    mode = tp._OpTraceDispatchMode()
                    try:
                        with mode:
                            op(*args, **kwargs)
                        traced = [str(o) for o in mode.traced_ops]
                    except Exception as inner:           # noqa: BLE001 - reported
                        traced = [f"re-dispatch raised {type(inner).__name__}: {inner}"]
                    _state["failure"] = {
                        "node": _state.get("node"),
                        "resolving": str(op),
                        "args": [describe(a) for a in args],
                        "kwargs": {k: describe(v) for k, v in kwargs.items()},
                        "traced_ops": traced,
                        "assertion": str(exc)[:200]}
                raise

        def run_node(self, node, _state=state, _run=pristine_run):
            _state["node"] = (f"{node.op} {node.target} "
                              f"args={tuple(str(a) for a in node.args)}")[:300]
            return _run(self, node)

        tp.find_compatible_op_overload = recorder
        tp._TypePromotionInterpreter.run_node = run_node

        model, hit, by_dtype = build(mixed)
        out = pathlib.Path("/tmp") / f"diag-{arm}"
        row: dict = {"patched": applied, "fp32_modules": len(hit),
                     "param_dtypes": {k: round(v / 1e6, 1) for k, v in by_dtype.items()}}
        try:
            export_video_transformer(model, out, narrow, height, width, frames,
                                     precision="bf16", dynamo=True)
            row["exported"] = True
            row["bytes"] = sum(f.stat().st_size for f in out.iterdir()
                               if f.is_file())
        except Exception as exc:                         # noqa: BLE001 - reported
            cause = exc
            while getattr(cause, "__cause__", None) is not None:
                cause = cause.__cause__
            row["exported"] = False
            row["root_cause"] = f"{type(cause).__name__}: {cause}"[:400]
            row["failure"] = state.get("failure")
            row["last_node"] = state.get("node")
            row["traceback_tail"] = traceback.format_exc()[-1200:]
        results[arm] = row
        print(f"[diag] {arm:14s} fp32 modules {len(hit):3d}  "
              + ("exported" if row["exported"]
                 else f"FAILED {row['root_cause'][:140]}"), flush=True)
        if row.get("failure"):
            print(f"[diag]   node        {row['failure']['node']}\n"
                  f"[diag]   resolving   {row['failure']['resolving']}\n"
                  f"[diag]   args        {row['failure']['args']}\n"
                  f"[diag]   traced ops  {row['failure']['traced_ops']}", flush=True)
        for f in out.glob("*"):
            f.unlink()

    tp.find_compatible_op_overload = pristine
    tp._TypePromotionInterpreter.run_node = pristine_run
    ve.patch_type_promotion_overload_discovery = real_patch
    # Two questions, answered in the order that matters. Whether the patch works
    # decides whether Wan has an export at all; what triggered the bug only
    # decides how the doc describes it.
    uniform = results["uniform"].get("exported")
    reproduced = not results["mixed"].get("exported")
    fixed = results["mixed_patched"].get("exported")
    if not reproduced:
        verdict = ("did not reproduce at this size - the tiny model exports "
                   "mixed, so the envelope export fails for another reason and "
                   "the patch is untested")
    elif not fixed:
        verdict = ("reproduced, and the patch did NOT fix it: "
                   + str(results["mixed_patched"].get("root_cause")))
    else:
        trigger = ("the fp32 keeps" if uniform else
                   "mixed dtypes the model creates itself, not the fp32 keeps - "
                   "uniform bf16 fails the same way")
        verdict = (f"the patch fixes it; the trigger is {trigger}")
    results["verdict"] = verdict
    print(f"\n[diag] {json.dumps(results, indent=2)}\n\n[diag] {verdict}",
          flush=True)
    return results


@app.function(image=export_image, timeout=3600, memory=32_000, cpu=8.0)
def probe_name_survival(layers: int = 2, frames: int = 1, height: int = 128,
                        width: int = 128) -> dict:
    """Does the exporter's optimiser cost us the keep-list? Tiny, on CPU.

    The keep-list anchors on parameter names, and on the real exports most of
    them are gone. Measured on the two 720p graphs:

        Hunyuan   118 named initializers, 2.76B params   33.4% of weight
        Wan         4 named initializers, 0.19B params    1.3% of weight

    and the pattern is not random. The names that survived are exactly the
    modulation and conditioning MLPs; everything on the main data path came back
    as `val_9711`. That is survivable for the modulation, which is what the
    keep-list mostly wants - and not survivable for `proj_out`, which is the
    output layer and precisely the kind of layer a keep-list exists to protect.

    The suspect is `torch.onnx.export`'s own `optimize`, which renames every
    tensor it rewrites and whose default changed between torch releases. If
    turning it off keeps the names, the fix is a re-export; if it does not, the
    keep-list needs a different anchor and that is a larger decision.

    Two layers at 128x128 on CPU, because name survival is a property of the
    exporter rather than of the model's size.
    """
    import json
    import pathlib
    import sys

    import torch

    sys.path.insert(0, "/root/pipelines")
    import diffusers

    from video_engines import (WAN22_A14B, export_video_transformer,
                               latent_shape, weight_name_origins)

    spec = WAN22_A14B
    narrow = type(spec)(**{**spec.__dict__, "name": "wan-tiny",
                           "text_len": 16, "text_len_max": 16})
    shape = latent_shape(narrow, height, width, frames)
    cls = diffusers.WanTransformer3DModel
    keeps = tuple(getattr(cls, "_keep_in_fp32_modules", None) or ())

    def build():
        model = cls(
            patch_size=(1, 2, 2), num_attention_heads=4, attention_head_dim=32,
            in_channels=narrow.latent_channels,
            out_channels=narrow.latent_channels,
            text_dim=narrow.text_dim, freq_dim=128, ffn_dim=256,
            num_layers=layers, qk_norm="rms_norm_across_heads",
            cross_attn_norm=True,
        ).to(torch.bfloat16).eval()
        # Mirrors from_pretrained, which is what the real export traces - and
        # what makes the type-promotion patch necessary at all.
        for name, module in model.named_modules():
            if any(k in name.split(".") for k in keeps):
                module.to(torch.float32)
        for name, param in model.named_parameters():
            if (any(k in name.split(".") for k in keeps)
                    and param.dtype is not torch.float32):
                param.data = param.data.float()
        return model

    results: dict = {"torch": torch.__version__, "layers": layers,
                     "tokens": shape["tokens"]}
    for label, optimize in (("default", None), ("optimize_off", False),
                            ("optimize_on", True)):
        out = pathlib.Path("/tmp") / f"names-{label}"
        row: dict = {"optimize": optimize}
        try:
            export_video_transformer(build(), out, narrow, height, width,
                                     frames, precision="bf16", dynamo=True,
                                     optimize=optimize)
            origins = weight_name_origins(out / "transformer.onnx")
            row.update({
                "exported": True,
                "weight_initializers": origins["weight_initializers"],
                "named_weight_share": round(origins["named_weight_share"], 4),
                "named_weight_params": origins["named_weight_params"],
                "total_weight_params": origins["total_weight_params"],
                "protectable_modules": list(origins["protectable_modules"]),
                "by_origin": {k: {"initializers": v["initializers"],
                                  "params": v["params"]}
                              for k, v in origins["by_origin"].items()},
            })
        except Exception as exc:                        # noqa: BLE001 - reported
            cause = exc
            while getattr(cause, "__cause__", None) is not None:
                cause = cause.__cause__
            row.update({"exported": False,
                        "root_cause": f"{type(cause).__name__}: {cause}"[:400]})
        results[label] = row
        print(f"[names] {label:13s} optimize={optimize!s:5s} "
              + (f"{row['named_weight_share']:.1%} of weight named "
                 f"({row['weight_initializers']} weight initializers)"
                 if row["exported"] else f"FAILED {row['root_cause'][:120]}"),
              flush=True)
        if row.get("exported"):
            print(f"[names]   protectable: {row['protectable_modules']}",
                  flush=True)
        for f in out.glob("*"):
            f.unlink()

    off = results["optimize_off"]
    on = results["optimize_on"]
    if off.get("exported") and on.get("exported"):
        gain = off["named_weight_share"] - on["named_weight_share"]
        results["optimize_costs_names"] = round(gain, 4)
        if off["named_weight_share"] > 0.99:
            verdict = ("the optimiser is the cause: with it off every weight "
                       "keeps its parameter name, so the fix is a re-export "
                       "with optimize=False")
        elif gain > 0.05:
            verdict = (f"the optimiser costs {gain:.1%} of nameable weight, but "
                       f"turning it off still leaves "
                       f"{1 - off['named_weight_share']:.1%} renamed - the "
                       f"keep-list needs a different anchor as well")
        else:
            verdict = ("the optimiser is NOT the cause: names are lost either "
                       "way, so the keep-list needs a different anchor")
    else:
        verdict = (f"inconclusive: optimize_off={off.get('root_cause')}, "
                   f"optimize_on={on.get('root_cause')}")
    results["verdict"] = verdict
    print(f"\n[names] {json.dumps(results, indent=2)}\n\n[names] {verdict}",
          flush=True)
    return results


@app.function(image=export_image, gpu="H200",
              volumes={"/onnx": onnx_cache, "/engines": engine_cache},
              memory=MAX_MEMORY_MIB, cpu=16.0, timeout=28800)
def build_wan_plan(precision: str = "fp16",
                   expert: str = "high_noise",
                   keep_list: str = "conservative",
                   height: int = 720, width: int = 1280,
                   frames: int = 81, reference: str = "fp16",
                   force: bool = False, tag: str = "",
                   workspace_gib: int = 64) -> dict:
    """Build one TensorRT plan, and price it against its reference. Section 8.5.

    One expert per call, as everywhere else on this model.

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
    from video_engines import (WAN22_A14B, build_video_plan, latent_shape,
                               plan_size_ratio, video_profiles)

    spec = WAN22_A14B
    if expert not in spec.experts:
        raise ValueError(f"expert must be one of {spec.experts}")
    stem = f"{spec.name}-{width}x{height}-{frames}f"
    root, out = pathlib.Path("/onnx"), pathlib.Path("/engines")

    def directory(prec: str) -> pathlib.Path:
        suffix = f"-{tag}" if tag else ""
        return root / (f"{stem}-fp8-{keep_list}-{expert}{suffix}"
                       if prec == "fp8" else f"{stem}-{prec}-{expert}{suffix}")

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
        profiles = video_profiles(spec, shape)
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
        reference_plan = out / f"{stem}-{reference}-{expert}.plan"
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
            gate["expert"] = expert
            result["gate"] = gate
            print(f"\n[plan] ratio {gate['plan_size_ratio']:.4f} against a "
                  f"floor of {gate['predicted_floor']:.4f} "
                  f"(+{gate['above_floor']:.4f})\n[plan] {gate['verdict']}",
                  flush=True)
    print(f"\n[plan] {json.dumps(result, indent=2, default=str)}", flush=True)
    return result


@app.function(image=export_image, timeout=1800, memory=16_000)
def inspect_onnxscript_passes() -> dict:
    """Can the exporter's optimiser be run in halves? CPU, seconds.

    This decides the whole `optimize=False` strategy rather than one more
    assertion. The exporter's `optimize=True` does two separable things:

      * **constant folding**, which TensorRT depends on - it needs a
        ReduceMean's axes to be an initializer, and an unoptimised export feeds
        them from `Reshape(initializer, initializer)`, whose *result* is a
        computed tensor;
      * **rewriting and fusion**, which renames every tensor it touches -
        including `proj_out`, and that is what costs the keep-list the ability
        to name what it protects.

    Only the second is unwanted. Folding a constant creates a new name for the
    folded constant and leaves weights alone, so if the folding pass can be run
    on its own, both requirements are satisfied at once and the hand-written
    canonicalisations stop accumulating.

    Reports what the installed onnxscript actually exposes. The alternative is
    writing a constant folder for a "safe subset" of shape operators, which
    means evaluating operators rather than moving them - a different class of
    change, and one worth avoiding if a maintained implementation is one import
    away.
    """
    import inspect
    import json

    out: dict = {}
    try:
        import onnxscript

        out["onnxscript_version"] = getattr(onnxscript, "__version__", "n/a")
    except Exception as exc:                            # noqa: BLE001 - reported
        out["onnxscript"] = f"{type(exc).__name__}: {exc}"[:200]
        print(f"\n[pass] {json.dumps(out, indent=2)}", flush=True)
        return out

    for name in ("onnxscript.optimizer", "onnxscript.rewriter",
                 "onnxscript.ir.passes.common"):
        try:
            module = __import__(name, fromlist=["__doc__"])
        except Exception as exc:                        # noqa: BLE001 - reported
            out[name] = f"{type(exc).__name__}: {exc}"[:200]
            continue
        entry: dict = {"callables": sorted(
            n for n, o in vars(module).items()
            if callable(o) and not n.startswith("_"))}
        for interesting in ("optimize", "fold_constants", "basic_constant_propagation",
                            "inline", "rewrite"):
            fn = getattr(module, interesting, None)
            if fn is None:
                continue
            try:
                entry[f"{interesting}_signature"] = str(inspect.signature(fn))[:500]
            except (TypeError, ValueError):
                entry[f"{interesting}_signature"] = "unavailable"
        out[name] = entry

    # And what torch itself calls, since that is the behaviour being split.
    try:
        from torch.onnx._internal.exporter import _onnx_program

        source = inspect.getsource(_onnx_program.ONNXProgram.optimize)
        out["torch_optimize_body"] = source[-500:]
    except Exception as exc:                            # noqa: BLE001 - reported
        out["torch_optimize_body"] = f"{type(exc).__name__}: {exc}"[:200]

    print(f"\n[pass] {json.dumps(out, indent=2)}", flush=True)
    return out


@app.function(image=export_image, timeout=1800, memory=16_000)
def inspect_amax_guard() -> dict:
    """The one line that blocks dynamo on a quantised model. CPU, seconds.

    The frames put it exactly here:

        tensor_quant.py:619 in _tensor_quant: if min_amax < 0:

    which is a Python branch on a tensor value, and under torch.export that
    tensor is fake - so the comparison produces an unbacked symbol and tracing
    dies with `Eq(u0, 1)`. Precisely the shape of the diffusers line that
    blocked Wan's bf16 export (`self.scale_shift_table.to(temb.device)`), and
    that one turned out to be fixable without changing a number.

    This matters more than one export. The torch route calibrates in **PyTorch**,
    where attention fuses - Phase 2 ran the whole pipeline in 77.9 GB - while
    the ONNX route calibrates in onnxruntime, where attention does not fuse and
    one MatMul asks for 457 GB at this envelope. If dynamo can be unblocked, the
    better route reopens and that constraint disappears; the legacy exporter's
    1,674 GB is only a problem *because* dynamo was unavailable.

    So the question is whether the branch is a validation check that export can
    skip, or load-bearing arithmetic. Printed, not guessed: a patch over
    someone else's quantisation maths needs to be read first.
    """
    import inspect
    import json

    out: dict = {}
    try:
        from modelopt.torch.quantization import tensor_quant
    except Exception as exc:                            # noqa: BLE001 - reported
        out["error"] = f"{type(exc).__name__}: {exc}"[:200]
        print(f"\n[amax] {json.dumps(out, indent=2)}", flush=True)
        return out

    source = inspect.getsource(tensor_quant)
    lines = source.splitlines()
    out["module_file"] = tensor_quant.__file__

    # The guard in context, by searching for it rather than trusting a line
    # number that moves with every release.
    hits = [i for i, line in enumerate(lines) if "min_amax < 0" in line]
    out["guard_context"] = {}
    for i in hits:
        out["guard_context"][str(i + 1)] = "\n".join(
            lines[max(0, i - 14):i + 12])

    # And how the dispatch reaches it, since a non-legacy path might not.
    picks = [i for i, line in enumerate(lines)
             if "legacy_quant_func" in line or "_tensor_quant(" in line]
    out["dispatch"] = {str(i + 1): "\n".join(lines[max(0, i - 10):i + 4])
                       for i in picks[:3]}
    out["public_callables"] = sorted(
        n for n, o in vars(tensor_quant).items()
        if callable(o) and not n.startswith("__"))[:20]

    # On CUDA the quantiser traces, and then the *exporter* has nowhere to send
    # `tensorrt.quantize_op`. So the question changes from "can this be traced"
    # to "does ModelOpt ship the ONNX lowering for its own op, or a supported
    # dynamo export path". Asked of the package rather than assumed either way.
    for name in ("modelopt.torch.quantization.export_onnx",
                 "modelopt.torch.quantization.plugins",
                 "modelopt.torch.export"):
        try:
            module = __import__(name, fromlist=["__doc__"])
        except Exception as exc:                        # noqa: BLE001 - reported
            out[name] = f"{type(exc).__name__}: {exc}"[:160]
            continue
        out[name] = sorted(n for n, o in vars(module).items()
                           if callable(o) and not n.startswith("_"))[:24]

    # And whether a symbolic is registered for the legacy exporter, which would
    # be the thing to port into a dynamo translation table.
    try:
        import torch

        out["op_exists"] = hasattr(torch.ops, "tensorrt")
        if out["op_exists"]:
            out["tensorrt_ops"] = sorted(
                n for n in dir(torch.ops.tensorrt) if not n.startswith("_"))
    except Exception as exc:                            # noqa: BLE001 - reported
        out["op_exists"] = f"{type(exc).__name__}: {exc}"[:160]

    for key, value in out.items():
        if key in ("guard_context", "dispatch"):
            for where, snippet in value.items():
                print(f"\n[amax] === {key} at line {where} ===", flush=True)
                for line in snippet.splitlines():
                    print(f"[amax] {line[:150]}", flush=True)
        else:
            print(f"[amax] {key}: {str(value)[:300]}", flush=True)
    return out


@app.function(image=export_image, secrets=[HF_SECRET], gpu="H200",
              volumes={"/cache/hf": hf_cache, "/onnx": onnx_cache},
              memory=MAX_MEMORY_MIB, cpu=16.0, timeout=14400)
def capture_wan_amax(repo: str = WAN_CANDIDATES[0], expert: str = "high_noise",
                     precision: str = "fp16", samples: int = 8,
                     lightning: str = "", lora_scale: float = 1.0,
                     tag: str = "", force: bool = False) -> dict:
    """Per-module amax for one Wan expert, in PyTorch. The FP8 scales.

    Replaces the calibration half of a route that cannot run here. ModelOpt's
    ONNX path needs three forward passes through onnxruntime, which does not
    fuse attention and therefore asked for 457 GB for a single MatMul at this
    envelope. These are the same forwards in PyTorch, where attention fuses and
    Phase 2 ran the entire pipeline in 77.9 GB.

    The captured calibration is replayed rather than re-generated: it is already
    on the volume, already split by expert, and already checked so that every
    sample falls on its own side of the integer boundary. Nothing about the
    scales depends on re-running the pipeline.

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
    from video_engines import WAN22_A14B, capture_quant_amax

    spec = WAN22_A14B
    if expert not in spec.experts:
        raise ValueError(f"expert must be one of {spec.experts}, got {expert!r}")
    dtypes = {"bf16": torch.bfloat16, "fp16": torch.float16}
    if precision not in dtypes:
        raise ValueError(f"precision must be one of {sorted(dtypes)}")
    subfolder = "transformer" if expert == "high_noise" else "transformer_2"

    root = pathlib.Path("/onnx")
    calib_dir = root / f"{spec.name}-calibration"
    # Variant-scoped. Fusing Lightning rewrites every targeted weight, so its
    # per-module amax is a different measurement from the base model's; writing
    # both to one filename would silently quantise the fused graph with the
    # base model's scales. That is the precise shape of error this phase has
    # been bitten by repeatedly, and it would present as "the distillation does
    # not survive quantisation".
    suffix = f"-{tag}" if tag else ""
    out = root / f"{spec.name}-amax-{precision}-{expert}{suffix}.json"
    if out.exists() and not force:
        print(f"[amax] already captured, reusing {out}", flush=True)
        return {**json.loads(out.read_text()), "reused": True}

    path = calib_dir / f"samples-{expert}.pt"
    if not path.exists():
        raise RuntimeError(
            f"no calibration for {expert} at {path}; run "
            f"capture_wan_calibration first. The two experts see disjoint "
            f"sigma ranges, so one calibrated on the other's steps collects "
            f"ranges for forwards it never runs.")
    # nosemgrep: trailofbits.python.pickles-in-pytorch.pickles-in-pytorch -- our own captured tensors, written and read only by this repo inside one Modal volume, and every load passes weights_only=True
    captured = torch.load(path, map_location="cpu", weights_only=True)

    cfg = read_config(repo, f"{subfolder}/config.json")
    cls = getattr(diffusers, cfg["_class_name"])
    tf = cls.from_pretrained(repo, subfolder=subfolder,
                             dtype=dtypes[precision]).to("cuda").eval()

    # Fused before the forwards that measure amax, for the same reason the
    # export fuses before tracing: these scales describe the weights the engine
    # will carry, and the base model's weights are not those.
    fused = None
    if lightning:
        from video_engines import fuse_lightning_expert

        fused = fuse_lightning_expert(tf, expert, lightning, scale=lora_scale)
        print(f"[amax] fused {lightning} {expert}: {fused['keys']} LoRA keys, "
              f"{fused['moved']}/{fused['sampled']} sampled weights moved",
              flush=True)
    print(f"[amax] {cfg['_class_name']} {expert} in {precision}, "
          f"{sum(p.numel() for p in tf.parameters()) / 1e9:.2f}B params",
          flush=True)

    report = capture_quant_amax(tf, captured, spec, device="cuda",
                               limit=samples)
    report.update({"repo": repo, "expert": expert, "precision": precision,
                   "calibration": str(path)})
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
def write_wan_fp8(expert: str = "high_noise", keep_list: str = "conservative",
                  height: int = 720, width: int = 1280, frames: int = 81,
                  precision: str = "fp16", force: bool = False,
                  tag: str = "", demote_fp32: bool = True) -> dict:
    """Write the FP8 graph from PyTorch-captured scales. CPU, no ModelOpt.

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
    from video_engines import (WAN22_A14B, demote_fp32_in_graph,
                               graph_keep_list, insert_fp8_qdq,
                               inspect_fp8_graph, latent_shape, video_profiles)

    spec = WAN22_A14B
    if expert not in spec.experts:
        raise ValueError(f"expert must be one of {spec.experts}")
    if keep_list not in spec.keep_lists:
        raise ValueError(f"keep_list must be one of {sorted(spec.keep_lists)}")
    keep = spec.keep_lists[keep_list]
    subfolder = "transformer" if expert == "high_noise" else "transformer_2"
    shape = latent_shape(spec, height, width, frames)
    root = pathlib.Path("/onnx")
    # `tag` carries a variant through every artifact: the source graph, the
    # scales, and the FP8 output. The scales are the dangerous one - fusing
    # Lightning rewrites the weights, so the base model's amax would quantise
    # the fused graph with scales measured on different tensors, silently.
    stem = f"{spec.name}-{width}x{height}-{frames}f"
    suffix = f"-{tag}" if tag else ""
    src_dir = root / f"{stem}-{precision}-{expert}{suffix}"
    out = root / f"{stem}-fp8-{keep_list}-{expert}{suffix}"
    amax_path = root / f"{spec.name}-amax-{precision}-{expert}{suffix}.json"

    if (out / "transformer.onnx").exists() and not force:
        print(f"[fp8] already written, reusing {out}", flush=True)
        onnx_cache.commit()
        return {"onnx_dir": str(out), "reused": True, "expert": expert}
    if not (src_dir / "transformer.onnx").exists():
        raise RuntimeError(f"no {precision} graph at {src_dir}")
    if not amax_path.exists():
        raise RuntimeError(
            f"no scales at {amax_path}; run capture_wan_amax --expert "
            f"{expert} first. Writing Q/DQ without them would be writing "
            f"scales of nothing.")
    amax = json.loads(amax_path.read_text())

    graph_report = graph_keep_list(src_dir / "transformer.onnx", keep)
    cfg = read_config("Wan-AI/Wan2.2-T2V-A14B-Diffusers",
                      f"{subfolder}/config.json")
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
    # Before the Q/DQ, not after. An FP8 build is strongly typed, so it gets
    # exactly the precisions the graph declares - and these graphs declare fp32
    # wherever the model writes .float(). Measured on the first FP8 plans:
    #
    #     fp16 plan   5,059 Half (92%)    254 Float (4.6%)      0 FP8
    #     fp8  plan   2,394 Half (39%)  2,829 Float (46%)     723 FP8
    #
    # 1.008x on Wan and 0.939x on Hunyuan. The weakly-typed fp16 reference
    # already demotes those regions - that is what 92% Half means - so
    # declaring fp16 here brings the FP8 build to parity with the engine it is
    # measured against rather than below it.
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
        "onnx_dir": str(out), "source": str(src_dir), "expert": expert,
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


@app.function(image=export_image, gpu="H200",
              volumes={"/onnx": onnx_cache, "/engines": engine_cache},
              memory=MAX_MEMORY_MIB, cpu=16.0, timeout=14400)
def benchmark_video_plans(plans: str = "", warmup: int = 3, iters: int = 20,
                          reference_precision: str = "bf16",
                          text_len: int = 0) -> dict:
    """Time the transformer engines against each other. The speed answer.

    Section 8.5 measured plan *size* and the share predicted it to within 0.34%
    on four engines. Size is not speed, and this is the step that closes the
    gap - without a serving pipeline, which is not approved and is not needed.

    Phase 2 priced the transformer at **99.5% of Hunyuan's wall clock and 98.6%
    of Wan's**, so the engine's own forward is very nearly the whole generation.
    Timing it directly answers "does FP8 pay" without a scheduler, a VAE, a text
    encoder or any of the rest - and it answers it per call, which is the number
    a step count multiplies.

    Deliberately unpaired with the quality gate. A faster engine that renders a
    different clip is not a faster engine, and that comparison needs the fp16
    reference re-measured; this reports latency only, and says so.

    Shapes come from each plan's own `dims.json`, so an engine is timed at the
    shape it was built for rather than at one assumed here.
    """
    import gc
    import json
    import pathlib
    import sys
    import time

    import torch

    sys.path.insert(0, "/root/pipelines")
    sys.path.insert(0, "/root/inference")
    from trt_runtime import TRTEngine

    from video_engines import HUNYUAN_15_720P, WAN22_A14B, video_dummies

    specs = {s.name: s for s in (HUNYUAN_15_720P, WAN22_A14B)}
    engines_dir = pathlib.Path("/engines")
    onnx_root = pathlib.Path("/onnx")

    wanted = [p.strip() for p in plans.split(",") if p.strip()]
    found = sorted(engines_dir.glob("*.plan"))
    targets = [p for p in found if not wanted or p.stem in wanted]
    if not targets:
        raise RuntimeError(
            f"no plans matched {wanted or '(all)'}; {engines_dir} holds "
            f"{[p.stem for p in found]}")

    rows: dict = {}
    for plan in targets:
        # The graph directory this plan came from, for its dims.json. The plan
        # name is the graph directory name, which is why they are built that
        # way rather than named by hand.
        onnx_dir = onnx_root / plan.stem
        if not (onnx_dir / "dims.json").exists():
            rows[plan.stem] = {"error": f"no dims.json at {onnx_dir}"}
            print(f"[bench] {plan.stem}: SKIPPED, no dims.json", flush=True)
            continue
        dims = json.loads((onnx_dir / "dims.json").read_text())
        spec = next((s for n, s in specs.items() if plan.stem.startswith(n)),
                    None)
        if spec is None:
            rows[plan.stem] = {"error": "no spec matches this plan name"}
            continue

        engine = TRTEngine(plan)
        # Built shapes, not invented ones: the latent is pinned by section 8.1
        # and the text length is whatever the plan's profile admits, which for
        # Wan is a static 512 and for Hunyuan is the pinned length FP8 forced.
        length = text_len or spec.text_len
        feeds = video_dummies(spec, {"latent": dims["latent"]},
                              device="cuda", dtype=torch.float16,
                              text_len=length)
        feeds = {name: feeds[name] for name in engine.inputs if name in feeds}
        missing = [n for n in engine.inputs if n not in feeds]
        if missing:
            rows[plan.stem] = {"error": f"no dummy for engine inputs {missing}"}
            print(f"[bench] {plan.stem}: SKIPPED, {missing} unbound", flush=True)
            del engine
            continue

        # Validate before timing. A plan that outputs NaN benchmarks perfectly
        # - this function fed random tensors and never looked at the result,
        # and every fp16 Wan figure it produced came from an engine whose
        # output was 100% NaN. A latency number for a dead engine is worse
        # than no number, because it is reproducible.
        probe = engine.infer(feeds)
        health: dict = {}
        for name, value in probe.items():
            flat = value.detach().float()
            nan = int(torch.isnan(flat).sum())
            inf = int(torch.isinf(flat).sum())
            uniq = int(torch.unique(flat).numel())
            health[name] = {"nan": nan, "inf": inf, "unique": uniq}
            if nan or inf or uniq <= 1:
                rows[plan.stem] = {
                    "error": "degenerate output, not timed",
                    "health": health,
                    "plan_bytes": plan.stat().st_size,
                }
                print(f"[bench] {plan.stem}: REFUSED - output '{name}' has "
                      f"{nan} NaN, {inf} inf, {uniq} unique value(s). The "
                      f"engine runs and computes nothing; timing it would "
                      f"produce a reproducible meaningless number.",
                      flush=True)
                break
        else:
            del probe
            for _ in range(warmup):
                engine.infer(feeds)
            torch.cuda.synchronize()
            rows[plan.stem] = {"health": health}
        if "error" in rows.get(plan.stem, {}):
            del engine
            continue

        samples = []
        for _ in range(iters):
            start = time.perf_counter()
            engine.infer(feeds)
            torch.cuda.synchronize()
            samples.append((time.perf_counter() - start) * 1000.0)
        samples.sort()
        rows[plan.stem] = {
            "health": rows[plan.stem].get("health", {}),
            "plan_bytes": plan.stat().st_size,
            "median_ms": round(samples[len(samples) // 2], 2),
            "min_ms": round(samples[0], 2),
            "max_ms": round(samples[-1], 2),
            "iters": iters, "text_len": length,
            "tokens": dims.get("tokens"),
            "latent": dims["latent"],
        }
        print(f"[bench] {plan.stem}: {rows[plan.stem]['median_ms']:.1f} ms "
              f"median over {iters} ({rows[plan.stem]['min_ms']:.1f}-"
              f"{rows[plan.stem]['max_ms']:.1f}), {plan.stat().st_size / 1e9:.2f} GB",
              flush=True)
        # Released deterministically, not by rebinding. Each Wan plan holds
        # 25.4 GiB of weights plus 63.1 GiB of activation scratch, and
        # TensorRT's pybind objects do not return device memory on refcount
        # alone - that cost this phase a day.
        engine.close()
        del engine
        gc.collect()
        torch.cuda.empty_cache()

    # Pair each FP8 plan with the reference of the same model and shape.
    out: dict = {"plans": rows, "speedups": {}}
    for name, row in rows.items():
        if "fp8" not in name or "error" in row:
            continue
        reference = name.split("-fp8-")[0] + f"-{reference_precision}"
        # Find the expert anywhere in the tail, not just as the last segment.
        # A tagged plan ends in its variant (`...-high_noise-v20`), so taking
        # the last segment read "v20" as the expert and then looked for a
        # reference that cannot exist - reporting "no usable reference" for a
        # plan whose reference was sitting right there.
        tail = name.split("-fp8-")[-1]
        expert_in_name = next(
            (e for e in ("high_noise", "low_noise") if e in tail), "")
        if expert_in_name:
            reference = f"{reference}-{expert_in_name}"
        base = rows.get(reference)
        if not base or "error" in base:
            out["speedups"][name] = (
                f"no usable {reference_precision} reference: {reference} was "
                f"not timed (refused as degenerate, or absent)")
            continue
        out["speedups"][name] = {
            "reference": reference,
            # Named for what it is, not for what it used to be. This key said
            # "fp16_ms" after the reference moved to bf16, which is the kind of
            # stale label that makes a later reader believe the wrong
            # comparison was run.
            "reference_precision": reference_precision,
            "reference_ms": base["median_ms"],
            "fp8_ms": row["median_ms"],
            "speedup": round(base["median_ms"] / row["median_ms"], 3),
            "plan_size_ratio": round(row["plan_bytes"] / base["plan_bytes"], 4),
        }
        pair = out["speedups"][name]
        print(f"\n[bench] {name}\n"
              f"[bench]   {reference_precision} {pair['reference_ms']:.1f} ms "
              f"-> fp8 {pair['fp8_ms']:.1f} ms = **{pair['speedup']:.3f}x**, "
              f"plan ratio {pair['plan_size_ratio']:.4f}", flush=True)
    print(f"\n[bench] {json.dumps(out, indent=2)}", flush=True)
    print("\n[bench] latency only - a faster engine that renders a different "
          "clip is not a faster engine, and that comparison needs the "
          "reference re-measured for quality.", flush=True)
    return out


# An H200, and not any-available. A TensorRT plan is bound to the compute
# capability it was built for, so deserializing an H200 plan on an L4 fails
# with a bare "failed to deserialize" - which is also worth knowing for
# serving: these plans are H200-only and cannot be moved to another card.
@app.function(image=export_image, gpu="H200",
              volumes={"/engines": engine_cache},
              memory=MAX_MEMORY_MIB, cpu=8.0, timeout=5400)
def inspect_plan_precision(plan: str = "") -> dict:
    """What precision a built plan's layers actually run in. Ground truth.

    The benchmark says the FP8 Wan engine is **1.008x** the fp16 one while its
    plan is 0.5102 the size, and that gap has two very different explanations:

      * attention is 72% of this model's FLOPs by Phase 2's count and is not
        quantised, so Amdahl caps the win low whatever the GEMMs do;
      * or TensorRT stored the weights in FP8 and is running the GEMMs in fp16
        anyway, dequantising on the way in - in which case the engine is a
        smaller plan and nothing else.

    A plan's *size* cannot tell those apart. TensorRT's EngineInspector can,
    and modal_flux_build.inspect_engine records why that matters: "the first
    version of this smoke asserted only that the engine ran, and passed happily
    on an engine TensorRT had built as INT8 - which is exactly what shipped to
    the 12B run."

    Needs DETAILED profiling verbosity, which build_engines sets for exactly
    this reason, and the **same GPU the plan was built on** - a plan carries
    the compute capability it was tuned for and an H200 plan will not
    deserialize on an L4.
    """
    import json
    import pathlib
    from collections import Counter

    import tensorrt as trt

    root = pathlib.Path("/engines")
    found = sorted(root.glob("*.plan"))
    targets = ([root / f"{plan}.plan"] if plan
               else [p for p in found if "fp8" in p.stem or "fp16" in p.stem])
    missing = [p for p in targets if not p.exists()]
    if missing:
        raise RuntimeError(f"no such plan: {[p.name for p in missing]}; "
                           f"{root} holds {[p.stem for p in found]}")

    logger = trt.Logger(trt.Logger.ERROR)
    out: dict = {"tensorrt": trt.__version__, "plans": {}}
    for path in targets:
        engine = trt.Runtime(logger).deserialize_cuda_engine(path.read_bytes())
        if engine is None:
            out["plans"][path.stem] = {"error": "failed to deserialize"}
            continue
        inspector = engine.create_engine_inspector()
        dtypes: Counter = Counter()
        kinds: Counter = Counter()
        parsed = 0
        for index in range(engine.num_layers):
            try:
                record = json.loads(inspector.get_layer_information(
                    index, trt.LayerInformationFormat.JSON))
            except Exception:                           # noqa: BLE001 - optional
                continue
            if not isinstance(record, dict):
                continue
            parsed += 1
            kinds[str(record.get("LayerType", "?"))] += 1
            for side in ("Inputs", "Outputs"):
                for tensor in record.get(side) or []:
                    if not isinstance(tensor, dict):
                        continue
                    for key in ("Format/Datatype", "Datatype", "Format"):
                        if key in tensor:
                            dtypes[str(tensor[key])] += 1
                            break

        total = sum(dtypes.values())
        fp8 = sum(n for d, n in dtypes.items() if "fp8" in d.lower()
                  or "e4m3" in d.lower())
        row = {
            "plan_bytes": path.stat().st_size,
            "layers": engine.num_layers, "layer_records": parsed,
            "tensor_dtypes": dict(dtypes.most_common(10)),
            "fp8_tensors": fp8, "tensors_described": total,
            "fp8_share": round(fp8 / total, 4) if total else None,
            "layer_kinds": dict(kinds.most_common(8)),
        }
        out["plans"][path.stem] = row
        print(f"\n[insp] {path.stem}: {engine.num_layers} layers, "
              f"{parsed} records, {path.stat().st_size / 1e9:.2f} GB", flush=True)
        if total:
            print(f"[insp]   FP8 tensors {fp8} of {total} "
                  f"({row['fp8_share']:.1%})", flush=True)
        for dtype, count in dtypes.most_common(6):
            print(f"[insp]   {count:7d}  {dtype}", flush=True)
        del inspector, engine

    print(f"\n[insp] {json.dumps(out, indent=2)}", flush=True)
    return out



def _decode_wan_latents(pipe, latents):
    """The decode half of WanPipeline.__call__, run after the engines are freed.

    Copied from diffusers' source rather than approximated, because the VAE has
    to be the *reference render's* VAE in every respect for a quality comparison
    to attribute a difference to the transformer:

        latents = latents.to(vae.device, vae.dtype)
        mean = tensor(config.latents_mean).view(1, z_dim, 1, 1, 1)
        std  = 1.0 / tensor(config.latents_std).view(1, z_dim, 1, 1, 1)
        latents = latents / std + mean
        video = vae.decode(latents, return_dict=False)[0]
        video = video_processor.postprocess_video(video, output_type=...)

    It is split out because both plans plus their shared scratch hold ~122 GB
    while they are idle during decode, and the fp32 VAE then has under a
    gigabyte to work in - the first attempt died there with 823 MB free, trying
    to allocate 1022 MB. Rendering to a latent, freeing the engines and
    decoding afterwards is the only ordering that fits, and a latent is 9.7 MB
    so holding several costs nothing.
    """
    import torch

    vae = pipe.vae
    # `no_grad` is not a precaution, it is the difference between 3.9 GiB and
    # 137 GiB. The pipeline's decode inherits it from `@torch.no_grad()` on
    # `__call__`; lifting the decode out of the pipeline lost it, so the VAE
    # retained an autograd graph over 21 latent frames and every tile. That
    # cost five failed runs and five wrong explanations - dtype and tiling both
    # looked irrelevant precisely because graph retention dominated them, and
    # the isolated probe only disagreed with the render because the probe
    # happened to use no_grad.
    with torch.no_grad():
        latents = latents.to(vae.device, dtype=vae.dtype)
        z_dim = vae.config.z_dim
        mean = (torch.tensor(vae.config.latents_mean)
                .view(1, z_dim, 1, 1, 1).to(latents.device, latents.dtype))
        std = (1.0 / torch.tensor(vae.config.latents_std)
               .view(1, z_dim, 1, 1, 1).to(latents.device, latents.dtype))
        latents = latents / std + mean
        video = vae.decode(latents, return_dict=False)[0]
        return pipe.video_processor.postprocess_video(video, output_type="np")

@app.function(image=engine_render_image, secrets=[HF_SECRET], gpu="H200",
              volumes={"/cache/hf": hf_cache, "/clips": clips,
                       "/onnx": onnx_cache, "/engines": engine_cache},
              memory=MAX_MEMORY_MIB, cpu=16.0, timeout=14400)
def render_wan_through_plans(tag: str = "trt-fp16", plan_high: str = "",
                             plan_low: str = "", repo: str = WAN_CANDIDATES[0],
                             prompt_index: int = 0, steps: int = 40,
                             seed: int = 20261019, runs: int = 1,
                             run_offset: int = 0,
                             gif: bool = True, fp32_vae: bool = True,
                             tile_vae: bool = True,
                             guidance: float | None = None,
                             guidance_2: float | None = None) -> dict:
    """Render a clip with the two Wan experts replaced by their TensorRT plans.

    This is the half of the quality gate that did not exist. `render_wan` renders
    the model; `benchmark_video_plans` times a plan on random tensors and says in
    its own docstring that it is deliberately unpaired with quality. Neither
    answers "does the engine produce the reference clip", because nothing put an
    engine inside the real pipeline.

    The shape of the comparison matters more than the code: the VAE, the
    scheduler, the text encoder and the prompt are the reference render's, and
    the *only* thing that changes is which object the denoising loop calls. That
    is what makes a metric difference attributable to the engine.

    Two experts, not one. Wan 2.2 selects `transformer` or `transformer_2` per
    step by comparing the timestep against `boundary_ratio * num_train_timesteps`
    - read off diffusers' source, not assumed - so a single shim bound to both
    slots would render part of the trajectory with the wrong expert and look
    entirely plausible.

    Height, width and frames are deliberately *not* parameters: they come from
    each plan's own `dims.json`. A plan is built for one envelope and the frames
    axis is static, so an envelope passed in here could only ever disagree with
    the engine.
    """
    import gc
    import json
    import pathlib
    import sys
    import time

    import torch

    sys.path.insert(0, "/root/pipelines")
    sys.path.insert(0, "/root/inference")
    from render_timing import peak_vram_gb, reset_peak_vram, save_frames
    from trt_runtime import free_engines, load_engines_sharing_scratch
    from video_score import SCORING_PROMPTS

    from video_engines import WAN22_A14B, EngineTransformer

    from diffusers import AutoencoderKLWan, WanPipeline

    if not plan_high or not plan_low:
        raise ValueError(
            "both plan_high and plan_low are required. Wan 2.2 runs two experts "
            "over disjoint halves of the trajectory; rendering with one plan in "
            "both slots produces a clip that looks fine and is not the model.")

    spec = WAN22_A14B
    engines_dir = pathlib.Path("/engines")
    onnx_root = pathlib.Path("/onnx")

    loaded: dict = {}
    envelopes: dict = {}
    for role, stem in (("high", plan_high), ("low", plan_low)):
        plan = engines_dir / f"{stem}.plan"
        if not plan.exists():
            raise FileNotFoundError(
                f"no plan at {plan}; {engines_dir} holds "
                f"{sorted(p.stem for p in engines_dir.glob('*.plan'))}")
        dims_path = onnx_root / stem / "dims.json"
        if not dims_path.exists():
            raise FileNotFoundError(
                f"no dims.json at {dims_path}. The shim reports the envelope to "
                f"the pipeline before the first call, so it cannot be inferred.")
        dims = json.loads(dims_path.read_text())
        # Printed next to the size, for the same reason every timing in this
        # phase is: a render that reads a stale plan is otherwise undetectable.
        print(f"[wtrt] {role}: {plan.name} ({plan.stat().st_size // (1 << 20)} MB), "
              f"latent {dims['latent']}, {dims.get('tokens')} tokens, "
              f"{dims.get('precision')}", flush=True)
        loaded[role] = (plan, dims)
        envelopes[role] = tuple(dims["latent"])

    if envelopes["high"] != envelopes["low"]:
        raise ValueError(
            f"the two experts' plans disagree about the envelope: "
            f"{envelopes['high']} against {envelopes['low']}. They share a graph "
            f"and differ only in weights, so this is a build mismatch.")

    # The pixel envelope, back-derived from the latent the plan was built for.
    # Deriving rather than accepting it is what keeps the render and the engine
    # from disagreeing about the one axis that is static.
    _, _, latent_f, latent_h, latent_w = envelopes["high"]
    height = latent_h * spec.vae_spatial_downsample
    width = latent_w * spec.vae_spatial_downsample
    frames = (latent_f - 1) * spec.vae_temporal_downsample + 1
    prompt = SCORING_PROMPTS[prompt_index]
    print(f"[wtrt] envelope from the plan: {width}x{height}, {frames} frames, "
          f"{steps} steps, seed {seed}, runs {runs}", flush=True)
    print(f"[wtrt] prompt {prompt_index}: {prompt}", flush=True)

    load_start = time.perf_counter()
    kwargs = {"torch_dtype": torch.float16}
    if fp32_vae:
        kwargs["vae"] = AutoencoderKLWan.from_pretrained(
            repo, subfolder="vae", torch_dtype=torch.float32)
    pipe = WanPipeline.from_pretrained(repo, **kwargs)

    # Drop the real transformers before anything moves to the GPU. Both experts
    # are 28.6 GB of weights that this render will never call, and holding them
    # alongside two plans would be ~114 GB of an H200's 141 for no reason.
    # `DiffusionPipeline.to` filters its components on isinstance(nn.Module) -
    # read, not assumed - so the shims are skipped by the move and the VAE and
    # text encoder are what actually travel.
    real = (pipe.transformer, pipe.transformer_2)
    pipe.transformer = None
    pipe.transformer_2 = None
    del real
    gc.collect()
    torch.cuda.empty_cache()

    # One activation buffer for both experts. Measured, not precautionary: each
    # Wan plan at 720p asks TensorRT for 67.8 GB of scratch on top of 27.3 GB of
    # weights, so two independently-allocated contexts need ~190 GB on a 141 GB
    # card and the second one comes back as None. The experts never run at the
    # same time - the loop picks one per step by timestep and synchronises - so
    # one buffer is correct as well as necessary, and brings this to ~122 GB.
    engines = load_engines_sharing_scratch(
        [loaded["high"][0], loaded["low"][0]], labels=["high", "low"])
    shims = {}
    for role in ("high", "low"):
        _, dims = loaded[role]
        shims[role] = EngineTransformer(engines[role], spec, dims,
                                        device="cuda", dtype=torch.float16,
                                        expert=f"{role}_noise")
    shared = engines["high"].device_memory_bytes
    print(f"[wtrt] shared activation scratch "
          f"{max(e.device_memory_bytes for e in engines.values()) / (1 << 30):.1f} GiB "
          f"(high needs {shared / (1 << 30):.1f} GiB)", flush=True)
    pipe.transformer = shims["high"]
    pipe.transformer_2 = shims["low"]
    pipe.to("cuda")
    load_seconds = time.perf_counter() - load_start
    print(f"[wtrt] loaded in {load_seconds:.0f}s, "
          f"{peak_vram_gb():.1f} GB peak so far", flush=True)

    # Matched to the reference render, not chosen for this one. The floor and
    # the candidate have to differ in the transformer and in nothing else, so
    # every VAE setting here is whatever the reference used - Phase 3's existing
    # 720p floor was rendered with tiling on, and `fp32_vae` follows diffusers'
    # guidance for Wan. A tiled decode and an untiled one are different
    # functions; either is fine, but they must be the same on both sides.
    # Reported, not assumed. `hasattr` guarding a method that does not exist
    # makes a requested setting silently a no-op, and Phase 3's floor recorded
    # `vae_tiling: true` as the *parameter* it was passed rather than as
    # something that took effect - which is why this one records whether the
    # call was actually available.
    tiling_applied = False
    if tile_vae and hasattr(pipe.vae, "enable_tiling"):
        pipe.vae.enable_tiling()
        tiling_applied = True
    elif tile_vae:
        print(f"[wtrt] WARNING tile_vae requested but "
              f"{type(pipe.vae).__name__} has no enable_tiling; the decode "
              f"will be untiled", flush=True)
    out_vae = {"fp32_vae": fp32_vae, "vae_tiling": tile_vae,
               "vae_tiling_applied": tiling_applied}

    boundary = pipe.config.get("boundary_ratio")
    print(f"[wtrt] boundary_ratio {boundary}: the high-noise plan runs while "
          f"t >= {boundary} * num_train_timesteps; vae fp32 {fp32_vae}, "
          f"tiling {tile_vae}", flush=True)

    out: dict = {
        "repo": repo, "prompt": prompt, "prompt_index": prompt_index,
        "height": height, "width": width, "frames": frames, "steps": steps,
        "seed": seed, "runs": [], "boundary_ratio": boundary,
        "plan_high": plan_high, "plan_low": plan_low,
        "plan_high_bytes": loaded["high"][0].stat().st_size,
        "plan_low_bytes": loaded["low"][0].stat().st_size,
        "precision": loaded["high"][1].get("precision"),
        "load_seconds": round(load_seconds, 1), **out_vae,
    }

    call_kwargs = {}
    if guidance is not None:
        call_kwargs["guidance_scale"] = guidance
    if guidance_2 is not None:
        call_kwargs["guidance_scale_2"] = guidance_2

    # Denoise every run to a latent first; decode once the engines are gone.
    pending = []
    for index in range(runs):
        run = run_offset + index          # see render_wan, same reason
        reset_peak_vram()
        for shim in shims.values():
            shim.calls = 0
        start = time.perf_counter()
        result = pipe(prompt=prompt, height=height, width=width,
                      num_frames=frames, num_inference_steps=steps,
                      generator=torch.Generator("cuda").manual_seed(seed),
                      output_type="latent", **call_kwargs)
        seconds = time.perf_counter() - start
        high_calls = shims["high"].calls
        low_calls = shims["low"].calls
        # Both experts must actually have run. A boundary that never trips would
        # render the whole trajectory on one plan and still produce a clip.
        if not high_calls or not low_calls:
            raise RuntimeError(
                f"expert split degenerate: {high_calls} high-noise and "
                f"{low_calls} low-noise calls at boundary_ratio {boundary}. "
                f"One plan ran the whole trajectory, which is not the model.")
        pending.append({
            "run": run, "latents": result.frames,
            "denoise_seconds": round(seconds, 1),
            "peak_vram_gb": round(peak_vram_gb(), 1),
            "engine_calls_high": high_calls, "engine_calls_low": low_calls,
        })
        print(f"[wtrt] run{run} denoised in {seconds:.0f}s, "
              f"{peak_vram_gb():.1f} GB peak, {high_calls} high-noise + "
              f"{low_calls} low-noise engine calls", flush=True)

    denoise_peak = max(i["peak_vram_gb"] for i in pending)
    # Order: the pipeline's references go first, then the shims that hold the
    # engines, then the engines themselves - and the release is *measured*,
    # because the first version of this assumed a dict.clear() plus
    # gc.collect() was enough and the VAE then had 249 MB to decode into.
    pipe.transformer = None
    pipe.transformer_2 = None
    shims.clear()
    freed = free_engines(engines, label="wan experts")
    gc.collect()
    torch.cuda.empty_cache()
    reset_peak_vram()
    out["denoise_peak_vram_gb"] = denoise_peak
    out["freed"] = freed
    print(f"[wtrt] engines freed: released {freed['freed_gib']:.1f} GiB, "
          f"{freed['free_gib']:.1f} GiB now free (denoise peak "
          f"{denoise_peak:.1f} GB)", flush=True)
    if freed["free_gib"] < 30.0:
        raise RuntimeError(
            f"only {freed['free_gib']:.1f} GiB free after closing both "
            f"engines. Phase 2 puts Wan's fp32 VAE decode at roughly 20 GiB at "
            f"this envelope, so decoding now would fail inside the VAE with a "
            f"message about a few hundred megabytes and no mention of the "
            f"engines. Something still holds a reference to the plans or their "
            f"shared activation buffer.")
    # The text encoder has done its one job - the prompt was encoded before the
    # first denoising step - and UMT5-XXL is several GB that the decode cannot
    # use. Moved off the card rather than kept for symmetry with a reference
    # render that never had to decode 81 frames beside two engines.
    encoder_freed = 0.0
    if getattr(pipe, "text_encoder", None) is not None:
        free_before = torch.cuda.mem_get_info()[0]
        pipe.text_encoder.to("cpu")
        gc.collect()
        torch.cuda.empty_cache()
        encoder_freed = (torch.cuda.mem_get_info()[0] - free_before) / (1 << 30)
    free_gib = torch.cuda.mem_get_info()[0] / (1 << 30)
    out["text_encoder_freed_gib"] = round(encoder_freed, 1)
    out["free_before_decode_gib"] = round(free_gib, 1)
    print(f"[wtrt] text encoder off the card (+{encoder_freed:.1f} GiB); "
          f"{free_gib:.1f} GiB free, decoding {len(pending)} latent(s) with "
          f"the reference VAE (fp32 {fp32_vae}, tiling applied "
          f"{tiling_applied})", flush=True)

    for item in pending:
        run = item["run"]
        where = f"/clips/wan/{tag}/run{run}"
        start = time.perf_counter()
        video = _decode_wan_latents(pipe, item.pop("latents"))
        decode_seconds = time.perf_counter() - start
        # postprocess_video returns the batch: a list for PIL output, and for
        # "np" an array shaped [B, T, H, W, C]. save_frames wants one clip, and
        # it refuses the wrong rank rather than writing 81 unreadable PNGs -
        # which is how this surfaced immediately instead of as a bad score.
        if isinstance(video, list):
            video = video[0]
        elif getattr(video, "ndim", 0) == 5:
            video = video[0]
        save_frames(video, where)
        if gif:
            _write_gif(video, f"/clips/wan/{tag}/run{run}.gif")
        clips.commit()
        item["where"] = where
        item["decode_seconds"] = round(decode_seconds, 1)
        item["decode_peak_vram_gb"] = round(peak_vram_gb(), 1)
        out["runs"].append(item)
        print(f"[wtrt] run{run} decoded in {decode_seconds:.0f}s "
              f"({peak_vram_gb():.1f} GB peak) -> {where}", flush=True)

    print("[wtrt] " + json.dumps(out, indent=2), flush=True)
    return out


@app.function(image=render_image, secrets=[HF_SECRET], gpu="H200",
              volumes={"/cache/hf": hf_cache}, memory=MAX_MEMORY_MIB,
              timeout=3600)
def probe_wan_vae_decode_memory(repo: str = WAN_CANDIDATES[0],
                                frame_counts: str = "49,81",
                                dtypes: str = "float16,float32",
                                tilings: str = "off,on") -> dict:
    """What Wan's VAE decode actually costs, isolated from everything else.

    Five runs of the gate render failed in this decode, and five explanations
    were proposed and refuted: the plans were too big, the engines leaked,
    tiling was missing, fp32 was the cause, the dtype was the cause. All five
    were guesses made around a measurement instead of one.

    This is the measurement. No engines, no transformer, no denoising - a
    random latent of exactly the shape the plan emits, decoded in a fresh
    container, with peak memory reported per (frames, dtype, tiling). Phase 2
    decoded 81 frames inside a 77.9 GB total peak, so roughly 20 GB was
    available to it; the gate render sees 137 GB with 138 free. One of those
    two is not what it appears, and this says which.

    49 as well as 81 because Phase 3's floor is at 49 and worked, so the frame
    count is the one axis known to separate a success from a failure.
    """
    import gc
    import json

    import torch

    from diffusers import AutoencoderKLWan

    spec_down_t, spec_down_s = 4, 8
    z_dim = None
    rows: dict = {}

    for dtype_name in [d.strip() for d in dtypes.split(",") if d.strip()]:
        dtype = getattr(torch, dtype_name)
        vae = AutoencoderKLWan.from_pretrained(repo, subfolder="vae",
                                               torch_dtype=dtype).to("cuda")
        vae.eval()
        z_dim = vae.config.z_dim
        for tiling in [t.strip() for t in tilings.split(",") if t.strip()]:
            if tiling == "on":
                vae.enable_tiling()
            else:
                if hasattr(vae, "disable_tiling"):
                    vae.disable_tiling()
                else:
                    vae.use_tiling = False
            for frames_s in [f.strip() for f in frame_counts.split(",")
                             if f.strip()]:
                frames = int(frames_s)
                latent_f = (frames - 1) // spec_down_t + 1
                latent = torch.randn(1, z_dim, latent_f, 720 // spec_down_s,
                                     1280 // spec_down_s,
                                     device="cuda", dtype=dtype)
                key = f"{frames}f-{dtype_name}-tiling_{tiling}"
                gc.collect()
                torch.cuda.empty_cache()
                torch.cuda.reset_peak_memory_stats()
                before = torch.cuda.memory_allocated() / (1 << 30)
                try:
                    with torch.no_grad():
                        out = vae.decode(latent, return_dict=False)[0]
                    peak = torch.cuda.max_memory_allocated() / (1 << 30)
                    rows[key] = {
                        "ok": True,
                        "latent": list(latent.shape),
                        "out": list(out.shape),
                        "resident_before_gib": round(before, 2),
                        "peak_gib": round(peak, 1),
                        "decode_gib": round(peak - before, 1),
                        "tiled_path": bool(getattr(vae, "use_tiling", False)),
                    }
                    del out
                except torch.OutOfMemoryError as exc:
                    rows[key] = {
                        "ok": False,
                        "latent": list(latent.shape),
                        "peak_gib": round(
                            torch.cuda.max_memory_allocated() / (1 << 30), 1),
                        "error": str(exc).split("\n")[0][:200],
                    }
                del latent
                gc.collect()
                torch.cuda.empty_cache()
                row = rows[key]
                mark = "OK " if row["ok"] else "OOM"
                print(f"[vmem] {mark} {key}: peak {row['peak_gib']} GiB"
                      + (f", decode {row['decode_gib']} GiB"
                         if row["ok"] else f" ({row['error']})"), flush=True)
        del vae
        gc.collect()
        torch.cuda.empty_cache()

    print("[vmem] " + json.dumps(rows, indent=2), flush=True)
    return {"repo": repo, "z_dim": z_dim, "rows": rows}


@app.function(image=export_image, secrets=[HF_SECRET], gpu="H200",
              volumes={"/cache/hf": hf_cache, "/onnx": onnx_cache,
                       "/engines": engine_cache},
              memory=MAX_MEMORY_MIB, cpu=16.0, timeout=5400)
def verify_plan_numerics(plan: str = "", expert: str = "high_noise",
                         share_scratch: bool = False,
                         compare_torch: bool = True,
                         repo: str = WAN_CANDIDATES[0]) -> dict:
    """Does this plan compute the right answer? The check that was missing.

    `benchmark_video_plans` feeds random tensors and times the forward, so a
    numerically dead engine benchmarks perfectly - and one did. The fp16 Wan
    plans produced a clip of pure black (every pixel 0, one unique value) while
    timing at 9.15 s/call, and every latency figure in this phase was taken on
    plans whose output had never been looked at. The ONNX graph had an
    equivalence gate against PyTorch; the built plan did not.

    Two questions, in order, because the first needs no reference:

      1. Is the engine's own output finite and non-degenerate? NaN, inf, or a
         constant tensor is conclusive on its own.
      2. Does it match the PyTorch transformer on the same inputs?

    The engine runs first and its output is copied to the host, then the engine
    is released before the PyTorch model loads. Sequentially, because together
    they need ~117 GiB and the point of this function is to not fail for a
    reason unrelated to what it is testing.

    `share_scratch` reproduces the render's configuration, where both experts
    bind one activation buffer. Off by default so a failure here is attributable
    to the plan alone rather than to the sharing - that is the first thing to
    separate.
    """
    import gc
    import json
    import pathlib
    import sys

    import torch

    sys.path.insert(0, "/root/pipelines")
    sys.path.insert(0, "/root/inference")
    from trt_runtime import TRTEngine, free_engines, load_engines_sharing_scratch

    from video_engines import HUNYUAN_15_720P, WAN22_A14B, video_dummies

    engines_dir = pathlib.Path("/engines")
    stem = plan or f"wan22-a14b-t2v-1280x720-81f-fp16-{expert}"
    # The spec comes from the plan's own name, as benchmark_video_plans does.
    # Hardcoding Wan's made this refuse every Hunyuan plan with "no dummy for
    # encoder_hidden_states_2" - a check that cannot run on half the artifacts
    # is not a gate.
    spec = next((s for s in (HUNYUAN_15_720P, WAN22_A14B)
                 if stem.startswith(s.name)), None)
    if spec is None:
        raise ValueError(
            f"no spec matches plan name {stem!r}; expected it to start with "
            f"one of {[s.name for s in (HUNYUAN_15_720P, WAN22_A14B)]}")
    print(f"[vnum] spec {spec.name}, inputs {list(spec.transformer_inputs)}",
          flush=True)
    plan_path = engines_dir / f"{stem}.plan"
    if not plan_path.exists():
        raise FileNotFoundError(
            f"no plan at {plan_path}; have "
            f"{sorted(p.stem for p in engines_dir.glob('*.plan'))}")
    dims = json.loads((pathlib.Path("/onnx") / stem / "dims.json").read_text())
    print(f"[vnum] {plan_path.name} "
          f"({plan_path.stat().st_size // (1 << 20)} MB), latent "
          f"{dims['latent']}, {dims.get('precision')}", flush=True)

    # Deterministic inputs, identical for both sides.
    torch.manual_seed(0)
    feeds = video_dummies(spec, {"latent": dims["latent"]}, device="cuda",
                          dtype=torch.float16, text_len=spec.text_len)
    host = {k: v.detach().cpu().clone() for k, v in feeds.items()}

    if share_scratch:
        other = "low_noise" if "high_noise" in stem else "high_noise"
        sibling = engines_dir / f"{stem.replace(expert, other)}.plan"
        engines = load_engines_sharing_scratch([plan_path, sibling],
                                               labels=["target", "sibling"])
        engine = engines["target"]
        print(f"[vnum] sharing one buffer with {sibling.name}", flush=True)
    else:
        engine = TRTEngine(plan_path)
        engines = {"target": engine}
        print(f"[vnum] engine alone, {engine.device_memory_bytes / (1 << 30):.1f} "
              f"GiB of its own scratch", flush=True)

    bound = {n: feeds[n] for n in engine.inputs if n in feeds}
    missing = [n for n in engine.inputs if n not in bound]
    if missing:
        raise RuntimeError(f"no dummy for engine inputs {missing}")
    out = engine.infer(bound)
    name, tensor = next(iter(out.items()))
    engine_out = tensor.detach().float().cpu()

    finite = torch.isfinite(engine_out)
    report: dict = {
        "plan": stem,
        "plan_bytes": plan_path.stat().st_size,
        "share_scratch": share_scratch,
        "output_name": name,
        "output_shape": list(engine_out.shape),
        "nan": int(torch.isnan(engine_out).sum()),
        "inf": int(torch.isinf(engine_out).sum()),
        "finite_fraction": float(finite.float().mean()),
        "unique": int(torch.unique(engine_out).numel()),
        "min": float(engine_out[finite].min()) if finite.any() else None,
        "max": float(engine_out[finite].max()) if finite.any() else None,
        "mean": float(engine_out[finite].mean()) if finite.any() else None,
        "std": float(engine_out[finite].std()) if finite.any() else None,
    }
    verdict = "finite and varied"
    if report["nan"] or report["inf"]:
        verdict = f"DEGENERATE: {report['nan']} NaN, {report['inf']} inf"
    elif report["unique"] <= 1:
        verdict = "DEGENERATE: constant output"
    report["engine_verdict"] = verdict
    print(f"[vnum] engine output {report['output_shape']}: {verdict}", flush=True)
    print(f"[vnum]   nan {report['nan']}, inf {report['inf']}, "
          f"unique {report['unique']}, mean {report['mean']}, "
          f"std {report['std']}", flush=True)

    free_engines(engines, label="plan under test")
    del engine, out, tensor, bound, feeds
    gc.collect()
    torch.cuda.empty_cache()

    if compare_torch and spec is WAN22_A14B:
        from diffusers import WanPipeline

        sub = "transformer" if "high_noise" in stem else "transformer_2"
        print(f"[vnum] loading PyTorch {sub} for the same inputs", flush=True)
        pipe = WanPipeline.from_pretrained(repo, torch_dtype=torch.float16)
        model = getattr(pipe, sub)
        model.to("cuda").eval()
        kwargs = {k: v.to("cuda") for k, v in host.items()}
        with torch.no_grad():
            ref = model(**kwargs, return_dict=False)[0]
        ref = ref.detach().float().cpu()
        delta = (engine_out - ref).abs()
        scale = ref.abs().mean().clamp_min(1e-12)
        report.update({
            "torch_shape": list(ref.shape),
            "torch_mean": float(ref.mean()),
            "torch_std": float(ref.std()),
            "max_abs_delta": float(delta.max()),
            "mean_abs_delta": float(delta.mean()),
            "relative": float(delta.mean() / scale),
        })
        print(f"[vnum] torch output mean {report['torch_mean']:.4f} "
              f"std {report['torch_std']:.4f}", flush=True)
        print(f"[vnum] delta: max {report['max_abs_delta']:.4g}, "
              f"mean {report['mean_abs_delta']:.4g}, "
              f"relative {report['relative']:.4g}", flush=True)

    print("[vnum] " + json.dumps(report, indent=2), flush=True)
    return report


@app.function(image=probe_image, secrets=[HF_SECRET], timeout=900)
def find_lightning_loras(query: str = "Wan2.2-Lightning") -> dict:
    """Which Lightning distillation checkpoints exist, and under what licence.

    CPU only, no weights downloaded. Decision 4 of docs/video-launch-prompt.md
    makes distillation a launch precondition - an undistilled clip costs $0.814
    against a $0.10 line - and decision 5 of its engine gate requires the
    licence recorded, not assumed. lightx2v's Wan2.2-Lightning is cited there as
    Apache-2.0 with 4-step LoRAs for the A14B T2V and I2V models, one per
    expert; this checks that against the Hub rather than trusting the citation.

    Lists the repo's files too, because "one LoRA per expert" is the detail that
    decides whether the fuse step is one operation or two, and a wrong guess
    there produces a model that renders with half its trajectory undistilled.
    """
    import json

    from huggingface_hub import HfApi

    api = HfApi()
    out: dict = {"query": query, "models": []}
    try:
        found = list(api.list_models(search=query, limit=25))
    except Exception as exc:  # noqa: BLE001 - a Hub outage is not a finding
        return {"error": f"Hub search failed: {exc}"}

    for m in found:
        row = {"id": m.id, "likes": getattr(m, "likes", None),
               "downloads": getattr(m, "downloads", None)}
        try:
            info = api.model_info(m.id, files_metadata=False)
            row["license"] = (info.card_data or {}).get("license") \
                if info.card_data else None
            row["tags"] = [t for t in (info.tags or []) if "license" in t]
            names = [s.rfilename for s in (info.siblings or [])]
            row["n_files"] = len(names)
            # The files that matter: per-expert LoRA weights.
            row["lora_files"] = sorted(
                n for n in names
                if n.endswith((".safetensors", ".ckpt", ".pt"))
                and ("lora" in n.lower() or "lightning" in n.lower()
                     or "noise" in n.lower()))[:20]
        except Exception as exc:  # noqa: BLE001
            row["error"] = str(exc)[:200]
        out["models"].append(row)
        print(f"[light] {row['id']}  licence={row.get('license')}  "
              f"files={row.get('n_files')}", flush=True)
        for f in row.get("lora_files", [])[:8]:
            print(f"[light]     {f}", flush=True)

    print("[light] " + json.dumps(out, indent=2)[:3000], flush=True)
    return out


@app.function(image=probe_image, timeout=900)
def inspect_wan_lora_api() -> dict:
    """How a per-expert LoRA goes into Wan 2.2, read from diffusers' source.

    CPU only, no weights. Wan 2.2 A14B has two transformers and Lightning ships
    one LoRA per expert, so the fuse is two targeted loads rather than one. If
    `load_lora_weights` has no way to say *which* transformer, loading it twice
    would put the high-noise LoRA on both experts and render half the trajectory
    with the wrong distillation - a failure that produces a plausible clip, which
    is the species this phase has already been caught by.

    Reports the signature and the component-targeting argument if one exists,
    plus whether fuse_lora is available and what it takes.
    """
    import inspect
    import json

    out: dict = {}
    try:
        from diffusers import WanPipeline
    except ImportError as exc:
        return {"error": f"WanPipeline unavailable: {exc}"}

    out["mro"] = [c.__name__ for c in WanPipeline.__mro__][:12]
    out["lora_methods"] = sorted(
        n for n in dir(WanPipeline)
        if "lora" in n.lower() and not n.startswith("__"))

    for name in ("load_lora_weights", "load_lora_into_transformer",
                 "fuse_lora", "unfuse_lora", "lora_state_dict",
                 "_maybe_expand_lora_state_dict"):
        attr = getattr(WanPipeline, name, None)
        if attr is None:
            out[name] = {"error": "absent"}
            continue
        entry = {}
        try:
            entry["signature"] = str(inspect.signature(attr))
        except (TypeError, ValueError) as exc:
            entry["signature"] = f"unavailable: {exc}"
        try:
            src = inspect.getsource(attr)
            entry["lines"] = len(src.splitlines())
            # The one thing that decides the fuse: can the caller name a target?
            for needle in ("transformer_2", "load_into_transformer",
                           "components", "adapter_name", "target_module"):
                if needle in src:
                    entry.setdefault("mentions", []).append(needle)
        except (OSError, TypeError):
            pass
        out[name] = entry
        print(f"[lora] {name}{entry.get('signature', '')}", flush=True)
        if entry.get("mentions"):
            print(f"[lora]     mentions: {', '.join(entry['mentions'])}",
                  flush=True)

    print(f"[lora] lora methods on WanPipeline: {out['lora_methods']}",
          flush=True)
    print("[lora] " + json.dumps(out, indent=2)[:2500], flush=True)
    return out


@app.function(image=render_image, secrets=[HF_SECRET], gpu="H200",
              volumes={"/cache/hf": hf_cache, "/clips": clips},
              memory=MAX_MEMORY_MIB, timeout=3600)
def render_wan_lightning(tag: str = "lightning-4step", steps: int = 4,
                         task: str = "t2v", scale: float = 1.0,
                         repo: str = WAN_CANDIDATES[0], prompt_index: int = 0,
                         seed: int = 20261019, seeds: str = "", runs: int = 1,
                         run_offset: int = 0, shift: float = 5.0,
                         euler: bool = True, subdir: str = "",
                         height: int = 720,
                         width: int = 1280, frames: int = 81,
                         gif: bool = True, fp32_vae: bool = True,
                         tile_vae: bool = True) -> dict:
    """Wan 2.2 with the Lightning 4-step LoRA fused, rendered without CFG.

    The cheapest decisive test of the only configuration that can be sold.
    Decision 4 of docs/video-launch-prompt.md requires a video mode to price
    under the cheapest comparable seller; at 40 steps the measured engine is
    $0.814 a clip against a $0.10 line, and Lightning's 4 steps without CFG is
    4 transformer calls instead of 80.

    Run in PyTorch before anything is exported, because the expensive path
    (export, quantise, build, benchmark) is worth nothing if the LoRA does not
    fuse or 4 steps does not hold up. `fuse_lightning` refuses to continue if
    the fuse changed no weights.

    No CFG is not a tuning choice: Lightning is distilled to run without it, so
    guidance is pinned to 1.0 and the per-step call count drops to one. That is
    where the 20x comes from, and it is also why the quality gate matters - on
    this project every lever that skipped computation cost motion.
    """
    import json
    import sys
    import time

    import torch

    sys.path.insert(0, "/root/pipelines")
    sys.path.insert(0, "/root/inference")
    from render_timing import peak_vram_gb, reset_peak_vram, save_frames, timed_calls
    from video_score import SCORING_PROMPTS

    from video_engines import fuse_lightning

    from diffusers import AutoencoderKLWan, WanPipeline

    prompt = SCORING_PROMPTS[prompt_index]
    print(f"[light] {repo}, Lightning {task} at scale {scale}", flush=True)
    print(f"[light] {width}x{height}, {frames} frames, {steps} steps, "
          f"seed {seed}, no CFG", flush=True)

    load_start = time.perf_counter()
    kwargs = {"torch_dtype": torch.bfloat16}
    if fp32_vae:
        kwargs["vae"] = AutoencoderKLWan.from_pretrained(
            repo, subfolder="vae", torch_dtype=torch.float32)
    pipe = WanPipeline.from_pretrained(repo, **kwargs)

    fused = fuse_lightning(pipe, task=task, scale=scale, subdir=subdir)
    for role, entry in fused["experts"].items():
        print(f"[light] {role}: {entry['keys']} LoRA keys, "
              f"{entry['moved']}/{entry['sampled']} sampled weights moved",
              flush=True)

    # The sampler Lightning was distilled for, read off its published workflow
    # rather than assumed. `ModelSamplingSD3: 5.0` is the flow-match shift and
    # the workflow samples with `euler` on the `simple` schedule; this
    # checkpoint ships UniPCMultistepScheduler with flow_shift 3.0. The shift
    # decides where every step lands, so at four steps the wrong one is the
    # difference between a moving clip and a sharp static one - which is exactly
    # what the first run of this measured, at 86% less motion energy, before
    # any of these values had been checked.
    scheduler_before = type(pipe.scheduler).__name__
    if euler:
        from diffusers import FlowMatchEulerDiscreteScheduler

        pipe.scheduler = FlowMatchEulerDiscreteScheduler(
            num_train_timesteps=1000, shift=shift, use_dynamic_shifting=False)
    elif shift:
        pipe.scheduler.config.flow_shift = shift
    print(f"[light] scheduler {scheduler_before} -> "
          f"{type(pipe.scheduler).__name__}, shift {shift}", flush=True)

    pipe.to("cuda")
    if tile_vae and hasattr(pipe.vae, "enable_tiling"):
        pipe.vae.enable_tiling()
    load_seconds = time.perf_counter() - load_start
    print(f"[light] loaded and fused in {load_seconds:.0f}s", flush=True)

    out: dict = {"repo": repo, "task": task, "scale": scale, "steps": steps,
                 "subdir": fused["subdir"], "shift": shift, "euler": euler,
                 "scheduler": type(pipe.scheduler).__name__,
                 "prompt": prompt, "height": height, "width": width,
                 "frames": frames, "seed": seed, "fused": fused,
                 "fp32_vae": fp32_vae, "vae_tiling": tile_vae,
                 "load_seconds": round(load_seconds, 1), "runs": []}

    # Several seeds in one container, because the fuse costs 258 s and the render
    # costs 63 s - paying the fuse once per seed would quadruple the bill for a
    # four-seed gate comparison.
    seed_list = ([int(x) for x in seeds.split(",") if x.strip()]
                 if seeds else [seed] * runs)
    out["seeds"] = seed_list
    for index, this_seed in enumerate(seed_list):
        run = run_offset + index
        where = f"/clips/wan/{tag}/run{run}"
        reset_peak_vram()
        targets = [("transformer_high_noise", pipe.transformer, "forward"),
                   ("transformer_low_noise", pipe.transformer_2, "forward"),
                   ("vae_decode", pipe.vae, "decode")]
        start = time.perf_counter()
        with timed_calls(targets) as timing:
            result = pipe(prompt=prompt, height=height, width=width,
                          num_frames=frames, num_inference_steps=steps,
                          # Pinned, not tuned: Lightning is distilled without it.
                          guidance_scale=1.0, guidance_scale_2=1.0,
                          generator=torch.Generator("cuda").manual_seed(this_seed),
                          output_type="np")
        seconds = time.perf_counter() - start
        video = result.frames[0]
        save_frames(video, where)
        if gif:
            _write_gif(video, f"/clips/wan/{tag}/run{run}.gif")
        clips.commit()

        hi = timing.records.get("transformer_high_noise")
        lo = timing.records.get("transformer_low_noise")
        calls = (hi.calls if hi else 0) + (lo.calls if lo else 0)
        row = {"run": run, "seed": this_seed, "where": where,
               "seconds": round(seconds, 1),
               "transformer_calls": calls,
               "high_calls": hi.calls if hi else 0,
               "low_calls": lo.calls if lo else 0,
               "peak_vram_gb": round(peak_vram_gb(), 1),
               "gpu_cost_usd_at_4_per_hour": round(seconds / 3600 * 4.0, 4)}
        out["runs"].append(row)
        print(f"[light] run{run} seed {this_seed}: {seconds:.0f}s, "
              f"{calls} transformer calls "
              f"({row['high_calls']} high + {row['low_calls']} low), "
              f"{row['peak_vram_gb']:.1f} GB peak, "
              f"${row['gpu_cost_usd_at_4_per_hour']:.4f} of GPU", flush=True)
        if calls != steps:
            print(f"[light] NOTE {calls} calls for {steps} steps - expected "
                  f"one per step without CFG; if it is 2x, guidance did not "
                  f"actually switch off and the price is double", flush=True)

    print("[light] " + json.dumps(out, indent=2), flush=True)
    return out


@app.function(image=probe_image, secrets=[HF_SECRET], timeout=900,
              volumes={"/cache/hf": hf_cache}, memory=32_000)
def inspect_lightning_keys(task: str = "t2v", role: str = "high_noise",
                           repo: str = WAN_CANDIDATES[0]) -> dict:
    """Do the Lightning LoRA's keys match Wan's module names?

    The LoRA weights are small, and the transformer is materialised on the meta
    device, so this downloads a few hundred MB and no model weights at all.

    `fuse_lightning` refused its first real run, reporting that the fuse moved
    none of eight sampled weights. Two explanations fit: the LoRA keys do not
    address this checkpoint's modules, or the guard is comparing names that PEFT
    renamed underneath it (a fused `to_q.weight` becomes
    `to_q.base_layer.weight`). This separates them before either is "fixed".
    """
    import json
    import sys

    import torch
    from huggingface_hub import hf_hub_download
    from safetensors.torch import load_file

    sys.path.insert(0, "/root/pipelines")
    from model_probe import materialise_from_config, read_config

    from video_engines import LIGHTNING_DIRS, LIGHTNING_REPO

    weight_name = f"{LIGHTNING_DIRS[task]}/{role}_model.safetensors"
    path = hf_hub_download(LIGHTNING_REPO, weight_name)
    lora = load_file(path)
    print(f"[keys] {weight_name}: {len(lora)} tensors", flush=True)
    for k in sorted(lora)[:6]:
        print(f"[keys]   lora  {k}  {tuple(lora[k].shape)}", flush=True)

    cfg = read_config(repo, "transformer/config.json")
    with torch.device("meta"):
        tf = materialise_from_config(cfg)
    names = [n for n, p in tf.named_parameters() if p.ndim >= 2]
    print(f"[keys] transformer: {len(names)} 2-D+ parameters", flush=True)
    for n in names[:6]:
        print(f"[keys]   model {n}", flush=True)

    # Does a LoRA key, stripped of its lora_A/lora_B and prefix decoration,
    # name a real module?
    def base_of(key: str) -> str:
        k = key
        for strip in ("diffusion_model.", "transformer.", "base_model.model."):
            if k.startswith(strip):
                k = k[len(strip):]
        for suffix in (".lora_A.weight", ".lora_B.weight", ".lora_down.weight",
                       ".lora_up.weight", ".lora_A.default.weight",
                       ".lora_B.default.weight", ".alpha"):
            if k.endswith(suffix):
                return k[: -len(suffix)]
        return k

    modules = {n.rsplit(".", 1)[0] for n in names}
    bases = sorted({base_of(k) for k in lora})
    hit = [b for b in bases if b in modules]
    miss = [b for b in bases if b not in modules]
    report = {
        "weight_name": weight_name, "lora_tensors": len(lora),
        "lora_bases": len(bases), "model_modules": len(modules),
        "matched": len(hit), "unmatched": len(miss),
        "sample_matched": hit[:8], "sample_unmatched": miss[:8],
        "sample_lora_keys": sorted(lora)[:6],
        "sample_model_params": names[:6],
    }
    print(f"[keys] {len(hit)} of {len(bases)} LoRA target modules exist in the "
          f"model; {len(miss)} do not", flush=True)
    for b in miss[:8]:
        print(f"[keys]   MISS {b}", flush=True)
    for b in hit[:4]:
        print(f"[keys]   hit  {b}", flush=True)
    print("[keys] " + json.dumps(report, indent=2)[:2000], flush=True)
    return report


@app.function(image=probe_image, timeout=900)
def inspect_wan_lora_converter() -> dict:
    """Does diffusers already convert original-format Wan LoRAs?

    CPU only, no downloads. The Lightning LoRA addresses
    `diffusion_model.blocks.N.cross_attn.k` with `lora_down`/`lora_up`, while
    this checkpoint's modules are `blocks.N.attn2.to_k`; 0 of 400 target modules
    matched. diffusers ships `_convert_non_diffusers_*_lora_to_diffusers`
    helpers for several families, so the question is whether one exists for Wan
    and why `lora_state_dict` did not apply it.

    Writing the mapping by hand is the fallback, but a converter that already
    exists and is tested against released checkpoints is worth finding first -
    the mapping has about eight rules and each wrong one silently leaves part of
    the model undistilled.
    """
    import inspect
    import json

    out: dict = {}
    try:
        from diffusers.loaders import lora_conversion_utils as lcu
    except ImportError as exc:
        return {"error": f"lora_conversion_utils unavailable: {exc}"}

    converters = sorted(n for n in dir(lcu) if "convert" in n.lower())
    out["converters"] = converters
    out["wan_converters"] = [n for n in converters if "wan" in n.lower()]
    print(f"[conv] {len(converters)} converters; wan: {out['wan_converters']}",
          flush=True)

    for name in out["wan_converters"]:
        fn = getattr(lcu, name)
        entry = {"signature": str(inspect.signature(fn))}
        try:
            src = inspect.getsource(fn)
            entry["lines"] = len(src.splitlines())
            for needle in ("cross_attn", "self_attn", "lora_down", "ffn",
                           "diffusion_model", "alpha"):
                if needle in src:
                    entry.setdefault("handles", []).append(needle)
        except (OSError, TypeError):
            pass
        out[name] = entry
        print(f"[conv] {name}{entry['signature']}", flush=True)
        print(f"[conv]   handles: {', '.join(entry.get('handles', []))}",
              flush=True)

    # And why lora_state_dict did not reach for it.
    try:
        from diffusers.loaders.lora_pipeline import WanLoraLoaderMixin
        src = inspect.getsource(WanLoraLoaderMixin.lora_state_dict)
        out["lora_state_dict_lines"] = len(src.splitlines())
        picked = [ln.strip() for ln in src.splitlines()
                  if "convert" in ln or "is_original" in ln
                  or "diffusion_model" in ln or "any(" in ln]
        out["lora_state_dict_decision"] = picked[:12]
        print("[conv] WanLoraLoaderMixin.lora_state_dict decision lines:",
              flush=True)
        for ln in picked[:12]:
            print(f"[conv]   {ln}", flush=True)
    except Exception as exc:  # noqa: BLE001
        out["mixin_error"] = str(exc)[:200]

    print("[conv] " + json.dumps(out, indent=2)[:2000], flush=True)
    return out


@app.function(image=probe_image, secrets=[HF_SECRET], timeout=600,
              volumes={"/cache/hf": hf_cache})
def read_wan_scheduler_config(repo: str = WAN_CANDIDATES[0]) -> dict:
    """What shift does this checkpoint's scheduler default to?

    Lightning's own workflow sets `ModelSamplingSD3` to 5.0, which is the
    flow-match shift, and the shift determines the whole sigma schedule. At four
    steps a wrong schedule puts every step in the wrong place, which would
    produce a sharp but nearly static clip - the exact symptom measured. This
    reads the default rather than assuming it matches.
    """
    import json
    import sys

    sys.path.insert(0, "/root/pipelines")
    from model_probe import read_config

    out: dict = {"repo": repo}
    for sub in ("scheduler/scheduler_config.json", "model_index.json"):
        try:
            cfg = read_config(repo, sub)
        except Exception as exc:  # noqa: BLE001
            out[sub] = f"unavailable: {exc}"
            continue
        if sub.startswith("scheduler"):
            out["scheduler"] = cfg
            for k in ("_class_name", "shift", "use_dynamic_shifting",
                      "base_shift", "max_shift", "num_train_timesteps",
                      "flow_shift"):
                if k in cfg:
                    print(f"[sched] {k} = {cfg[k]}", flush=True)
        else:
            out["pipeline_class"] = cfg.get("_class_name")
            out["boundary_ratio"] = cfg.get("boundary_ratio")
            print(f"[sched] pipeline {cfg.get('_class_name')}, "
                  f"boundary_ratio {cfg.get('boundary_ratio')}", flush=True)
    print("[sched] " + json.dumps(out.get("scheduler", {}), indent=2)[:900],
          flush=True)
    print("[sched] Lightning's workflow uses shift 5.0, euler, the `simple` "
          "sigma schedule, cfg 1, and switches experts at step 2 of 4 "
          "(a fixed half, not a sigma boundary)", flush=True)
    return out


@app.function(image=probe_image, secrets=[HF_SECRET], timeout=600)
def read_lightning_card() -> dict:
    """What inference settings does Lightning actually require?

    CPU only, no weights. The 4-step and 8-step clips both come back at about
    2 px of flow per frame against the reference's 18 to 35, so the step count
    is not what costs the motion. Before concluding it is the CFG-free
    distillation, check the setting that would produce the same symptom and has
    not been verified: a flow-match scheduler's `shift`. Wan 2.2 and the
    Lightning LoRAs may expect a specific sigma schedule, and sampling the
    wrong one puts every step in the wrong place.

    This session has already paid twice for assuming a config rather than
    reading it, so the card and any config files are read before the conclusion
    is written.
    """
    import json

    from huggingface_hub import HfApi, hf_hub_download

    api = HfApi()
    repo = "lightx2v/Wan2.2-Lightning"
    out: dict = {"repo": repo}
    try:
        info = api.model_info(repo)
        names = [s.rfilename for s in (info.siblings or [])]
        out["files"] = [n for n in names if not n.endswith(".safetensors")]
    except Exception as exc:  # noqa: BLE001
        return {"error": f"model_info failed: {exc}"}

    print(f"[card] non-weight files: {out['files']}", flush=True)

    for candidate in ("README.md",):
        if candidate not in out["files"]:
            continue
        try:
            path = hf_hub_download(repo, candidate)
            with open(path, errors="replace") as fh:
                text = fh.read()
        except Exception as exc:  # noqa: BLE001
            out[candidate] = f"download failed: {exc}"
            continue
        # The lines that carry inference settings.
        keep = [ln.strip() for ln in text.splitlines()
                if any(k in ln.lower() for k in
                       ("shift", "guidance", "cfg", "step", "scheduler",
                        "flow", "sigma", "lora_scale", "strength"))]
        out["card_settings"] = keep[:40]
        print(f"[card] {len(keep)} setting-bearing lines in {candidate}:",
              flush=True)
        for ln in keep[:40]:
            print(f"[card]   {ln[:150]}", flush=True)

    print("[card] " + json.dumps({k: v for k, v in out.items()
                                  if k != "card_settings"}, indent=2)[:800],
          flush=True)
    return out


@app.function(image=probe_image, secrets=[HF_SECRET], timeout=600)
def read_lightning_workflow(
        subdir: str = "Wan2.2-T2V-A14B-4steps-lora-rank64-Seko-V1.1") -> dict:
    """The sampler settings Lightning's own workflow uses.

    The model card claims "the model retains excellent motion dynamics" at 4
    steps, and this phase measured 86% less motion energy. One of those is
    wrong, and the likeliest explanation is that the sampler is not configured
    the way the distillation expects - shift, sigma schedule, the boundary at
    which Wan 2.2 switches experts, or the guidance value - none of which were
    read before the first render.

    The published ComfyUI workflow is the authoritative record of those values,
    so it is read rather than inferred.
    """
    import json

    from huggingface_hub import hf_hub_download

    repo = "lightx2v/Wan2.2-Lightning"
    name = f"{subdir}/{subdir}-NativeComfy.json"
    try:
        path = hf_hub_download(repo, name)
    except Exception as exc:  # noqa: BLE001
        return {"error": f"{name}: {exc}"}
    with open(path, errors="replace") as fh:
        wf = json.load(fh)

    nodes = wf.get("nodes", wf) if isinstance(wf, dict) else wf
    interesting = ("KSampler", "Sampler", "Sigmas", "Scheduler", "ModelSampling",
                   "CFG", "Guid", "Shift", "LoraLoader", "Boundary", "Steps")
    out: dict = {"workflow": name, "nodes": []}
    seq = nodes if isinstance(nodes, list) else nodes.get("nodes", [])
    for n in seq:
        if not isinstance(n, dict):
            continue
        t = str(n.get("type") or n.get("class_type") or "")
        if not any(k.lower() in t.lower() for k in interesting):
            continue
        row = {"type": t,
               "widgets": n.get("widgets_values") or n.get("inputs")}
        out["nodes"].append(row)
        print(f"[wf] {t}: {json.dumps(row['widgets'])[:220]}", flush=True)

    if not out["nodes"]:
        # Fall back to dumping any node type present, so the shape is visible.
        types = sorted({str(n.get("type") or n.get("class_type"))
                        for n in seq if isinstance(n, dict)})
        out["all_types"] = types
        print(f"[wf] no sampler nodes matched; types present: {types}",
              flush=True)
    return out


@app.function(image=probe_image, secrets=[HF_SECRET], timeout=600)
def list_lightning_variants() -> dict:
    """Every Lightning variant with per-expert weights, and its workflow shift.

    CPU only. The phase concluded "Cinema does not launch on Wan2.2-Lightning"
    after testing one variant, Seko-V1.1. The repo carries several, and the
    README ships a `v1.1-vs-250928.mp4` comparison, which implies they trade off
    differently. A negative result about one checkpoint is not a negative result
    about the family, and the difference is a few minutes of GPU per variant.
    """
    import json

    from huggingface_hub import HfApi, hf_hub_download

    repo = "lightx2v/Wan2.2-Lightning"
    api = HfApi()
    info = api.model_info(repo)
    names = [s.rfilename for s in (info.siblings or [])]

    variants: dict = {}
    for n in names:
        if "/" not in n:
            continue
        subdir, leaf = n.split("/", 1)
        v = variants.setdefault(subdir, {"experts": [], "other": []})
        if leaf.endswith(".safetensors"):
            v["experts"].append(leaf)
        else:
            v["other"].append(leaf)

    out: dict = {"repo": repo, "variants": {}}
    for subdir in sorted(variants):
        v = variants[subdir]
        both = sorted(e for e in v["experts"]
                      if "high_noise" in e or "low_noise" in e)
        task = "i2v" if "I2V" in subdir else "t2v"
        row = {"task": task, "expert_files": both,
               "complete": len(both) >= 2, "other": v["other"][:4]}
        # The shift its own workflow asks for, where one is published.
        wf = [o for o in v["other"] if o.endswith("NativeComfy.json")]
        if wf:
            try:
                path = hf_hub_download(repo, f"{subdir}/{wf[0]}")
                with open(path, errors="replace") as fh:
                    text = fh.read()
                blob = json.loads(text)
                seq = blob.get("nodes", []) if isinstance(blob, dict) else []
                shifts, steps = [], []
                for node in seq:
                    t = str(node.get("type", ""))
                    wv = node.get("widgets_values") or []
                    if "ModelSamplingSD3" in t and wv:
                        shifts.append(wv[0])
                    if "KSampler" in t and len(wv) > 3:
                        steps.append(wv[3])
                row["workflow_shift"] = shifts[:1]
                row["workflow_steps"] = steps[:1]
            except Exception as exc:  # noqa: BLE001
                row["workflow_error"] = str(exc)[:120]
        out["variants"][subdir] = row
        mark = "OK " if row["complete"] else "   "
        print(f"[var] {mark}{subdir}", flush=True)
        print(f"[var]      task {task}, experts {len(both)}, "
              f"shift {row.get('workflow_shift')}, "
              f"steps {row.get('workflow_steps')}", flush=True)

    usable = [k for k, v in out["variants"].items()
              if v["complete"] and v["task"] == "t2v"]
    out["usable_t2v"] = usable
    print(f"[var] usable T2V variants with both experts: {usable}", flush=True)
    return out


@app.function(image=probe_image, timeout=600)
def inspect_transformer_lora_api() -> dict:
    """Can a bare WanTransformer3DModel load and fuse a LoRA on its own?

    CPU only, no weights. The export and calibration stages load one expert's
    transformer directly (`from_pretrained(subfolder=...)`), not a pipeline, so
    the pipeline-level fuse that is already tested does not apply. Either the
    model class carries `load_lora_adapter` and `fuse_lora` from
    PeftAdapterMixin, or those stages have to build a pipeline just to fuse -
    which costs both experts' weights to quantise one.
    """
    import inspect
    import json

    try:
        from diffusers import WanTransformer3DModel
    except ImportError as exc:
        return {"error": f"WanTransformer3DModel unavailable: {exc}"}

    out: dict = {"mro": [c.__name__ for c in WanTransformer3DModel.__mro__][:10]}
    out["lora_methods"] = sorted(
        n for n in dir(WanTransformer3DModel)
        if "lora" in n.lower() and not n.startswith("__"))
    print(f"[tfl] mro: {out['mro']}", flush=True)
    print(f"[tfl] lora methods: {out['lora_methods']}", flush=True)

    for name in ("load_lora_adapter", "fuse_lora", "unload_lora",
                 "set_adapters", "delete_adapters"):
        fn = getattr(WanTransformer3DModel, name, None)
        if fn is None:
            out[name] = "absent"
            print(f"[tfl] {name}: ABSENT", flush=True)
            continue
        try:
            sig = str(inspect.signature(fn))
        except (TypeError, ValueError) as exc:
            sig = f"unavailable: {exc}"
        out[name] = sig
        print(f"[tfl] {name}{sig}", flush=True)

    print("[tfl] " + json.dumps(out, indent=2)[:1200], flush=True)
    return out
