"""Qwen-Image engine builds on Modal.

A fourth architecture, chosen for two properties the existing three do not have.

**True classifier-free guidance.** SDXL runs CFG as a batch of 2; both FLUX
generations are guidance-distilled or guidance-embedded and run batch 1.
Qwen-Image takes `true_cfg_scale`, which means a real conditional and
unconditional pass per step. That is a different engine shape -- and a different
quantisation question, since the unconditional pass sees a distribution the
calibration set may not cover.

**Text that can be read.** The benchmark's quality metric has saturated: bf16 and
FP8 FLUX.2 both score 100 because CLIP cannot separate them, leaving mean pixel
delta as the only signal that anything changed. Qwen-Image renders legible text,
so quantisation damage can be OCR'd and counted in characters rather than inferred.
That is the first quality measure here that can actually fail.

Apache-2.0 on the 1.0 checkpoint. Note Qwen-Image-2.1 dropped that for a research
licence, so the version matters.

    modal run serverless/modal_qwen_build.py::qwen_config
    modal run serverless/modal_qwen_build.py::inspect_qwen_pipeline
"""

from __future__ import annotations

import modal

app = modal.App("fastdiff-qwen-build")

engines = modal.Volume.from_name("fastdiff-engines", create_if_missing=True)
hf_cache = modal.Volume.from_name("fastdiff-qwen-hf-cache", create_if_missing=True)
onnx_cache = modal.Volume.from_name("fastdiff-qwen-onnx", create_if_missing=True)

# Same stack as the FLUX.2 image, which is already proven to hold diffusers 0.40,
# transformers 5.x and ModelOpt 0.46 together. Qwen2_5_VLForConditionalGeneration
# needs torchvision for the same reason PixtralProcessor did.
qwen_build_image = (
    modal.Image.from_registry("nvcr.io/nvidia/tensorrt:24.12-py3")
    .pip_install(
        "torch>=2.8,<2.10",
        "torchvision",
        "diffusers>=0.40",
        "transformers>=4.57,<5.15",
        "accelerate>=1.0",
        "sentencepiece>=0.2",
        "protobuf>=4.25",
        "onnx>=1.17",
        "onnxscript>=0.1",
        "onnx-graphsurgeon>=0.5",
        "safetensors>=0.4",
        "huggingface_hub>=0.26",
        "nvidia-modelopt[torch]>=0.46",
        "pulp",
        "pydantic>=2.7",
        "pyyaml>=6.0",
        "pillow>=10.3",
        extra_index_url="https://download.pytorch.org/whl/cu128",
    )
    .env({
        "HF_HOME": "/cache/hf",
        "PYTHONPATH": "/root/pipelines",
        "PYTORCH_ALLOC_CONF": "expandable_segments:True",
        "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True",
    })
    .add_local_dir("pipelines", "/root/pipelines", copy=True)
    .add_local_dir("inference", "/root/inference", copy=True)
)

HF_SECRET = modal.Secret.from_name("huggingface-secret")

# 1.0, not 2.1: the original is Apache-2.0 and 2.1 moved to a research licence
# that bars commercial use.
QWEN_IMAGE = "Qwen/Qwen-Image"


@app.function(image=qwen_build_image, secrets=[HF_SECRET],
              volumes={"/cache/hf": hf_cache}, memory=64_000, timeout=1800)
def qwen_config(repo: str = QWEN_IMAGE) -> dict:
    """Read Qwen-Image's real shape off the checkpoint. Download no weights.

    Same discipline as flux2_config, for the same reason: on both FLUX bring-ups
    every expensive failure was a shape or a constant that nobody had read, and
    each of them rendered a plausible image rather than raising.
    """
    import json

    import torch
    from huggingface_hub import hf_hub_download

    out: dict = {"repo": repo}
    for key, path in (("model_index", "model_index.json"),
                      ("scheduler", "scheduler/scheduler_config.json"),
                      ("vae", "vae/config.json"),
                      ("transformer", "transformer/config.json"),
                      ("text_encoder", "text_encoder/config.json")):
        try:
            out[key] = json.load(open(hf_hub_download(repo_id=repo, filename=path)))
        except Exception as exc:                       # noqa: BLE001 - reported
            out[key] = {"_error": f"{type(exc).__name__}: {exc}"}
        print(f"\n[qcfg] === {key} ===\n{json.dumps(out[key], indent=2)[:2600]}",
              flush=True)

    tcfg, vcfg = out.get("transformer", {}), out.get("vae", {})
    ecfg = out.get("text_encoder", {})
    findings: dict = {
        "guidance_embeds": tcfg.get("guidance_embeds"),
        "has_pooled_projection": "pooled_projection_dim" in tcfg,
        "rope_axes": len(tcfg.get("axes_dims_rope") or []),
        "patch_size": tcfg.get("patch_size"),
        "in_channels": tcfg.get("in_channels"),
        "joint_attention_dim": tcfg.get("joint_attention_dim"),
        "num_layers": tcfg.get("num_layers"),
        "attention_head_dim": tcfg.get("attention_head_dim"),
        "num_attention_heads": tcfg.get("num_attention_heads"),
        "vae_latent_channels": vcfg.get("latent_channels") or vcfg.get("z_dim"),
        "vae_scaling_factor": vcfg.get("scaling_factor"),
        "vae_latents_mean": bool(vcfg.get("latents_mean")),
        "vae_latents_std": bool(vcfg.get("latents_std")),
        "vae_temporal": any(k in vcfg for k in
                            ("temperal_downsample", "temporal_downsample", "z_dim")),
    }
    # Qwen2.5-VL nests its dims, like Mistral3 did.
    text_cfg = ecfg.get("text_config", ecfg)
    findings["encoder_hidden_size"] = text_cfg.get("hidden_size")
    findings["encoder_layers"] = text_cfg.get("num_hidden_layers")

    try:
        from diffusers import QwenImageTransformer2DModel

        clean = {k: v for k, v in tcfg.items() if not k.startswith("_")}
        if not clean:
            raise RuntimeError(f"no transformer config read from {repo}: "
                               f"{tcfg.get('_error', 'empty')}")
        with torch.device("meta"):
            model = QwenImageTransformer2DModel.from_config(clean)
        n = sum(p.numel() for p in model.parameters())
        findings["transformer_params"] = n
        findings["transformer_bf16_gb"] = round(n * 2 / 1e9, 1)
        print(f"\n[qcfg] transformer: {n / 1e9:.1f}B params, {n * 2 / 1e9:.1f} GB bf16",
              flush=True)

        import re

        shapes = sorted({re.sub(r"\.\d+(?=\.|$)", ".N", n_)
                         for n_, _ in model.named_modules() if n_})
        findings["module_shapes"] = shapes
        print(f"[qcfg] {len(shapes)} distinct module name shapes:", flush=True)
        for sh in shapes:
            print(f"[qcfg]   {sh}", flush=True)
    except Exception as exc:                           # noqa: BLE001
        findings["transformer_params"] = f"{type(exc).__name__}: {exc}"
        print(f"\n[qcfg] could not materialise the transformer: {exc}", flush=True)

    out["findings"] = findings
    print(f"\n[qcfg] === FINDINGS ===\n"
          f"{json.dumps({k: v for k, v in findings.items() if k != 'module_shapes'}, indent=2, default=str)}",
          flush=True)
    return out


@app.function(image=qwen_build_image, timeout=1800)
def inspect_qwen_pipeline() -> None:
    """Read the reference implementation for what no config file records.

    Four things decide whether a Qwen-Image engine renders the right picture, and
    none of them is in a config:

      1. The transformer's forward signature -- which inputs the engine must carry.
         `_add_explicit_profile` raises on a missing one, so it has to be known
         before the profile table exists.
      2. Whether true CFG is one batched forward or two separate ones. That is the
         difference between a batch-2 engine and running a batch-1 engine twice,
         and it changes both the profile and what FP8 calibration must cover.
      3. How a Qwen2.5-VL encoder is read for conditioning -- which layer, what
         template, and whether a mask travels with it. FLUX.2 needed a chat
         template and three specific hidden layers, neither guessable.
      4. How latents are packed and normalised. FLUX.1 used two scalars, FLUX.2
         used BatchNorm statistics; a third convention is entirely possible and
         getting it wrong is a wrongly-exposed image with nothing in the logs.
    """
    import inspect
    import re

    from diffusers import QwenImagePipeline, QwenImageTransformer2DModel

    print("=" * 70, flush=True)
    print("1. QwenImageTransformer2DModel.forward", flush=True)
    print("=" * 70, flush=True)
    sig = inspect.signature(QwenImageTransformer2DModel.forward)
    for name, p in sig.parameters.items():
        if name != "self":
            print(f"  {name:32s} default={p.default!r}", flush=True)

    src = inspect.getsource(QwenImagePipeline)

    print("\n" + "=" * 70, flush=True)
    print("2. prompt encoding", flush=True)
    print("=" * 70, flush=True)
    for name, member in inspect.getmembers(QwenImagePipeline, inspect.isfunction):
        if "prompt" in name or "embed" in name:
            print(f"\n--- {name} ---\n{inspect.getsource(member)}", flush=True)

    print("\n" + "=" * 70, flush=True)
    print("3. true CFG, latents, packing and normalisation", flush=True)
    print("=" * 70, flush=True)
    wanted = re.compile(r"true_cfg|negative|latent|_pack|_unpack|scal|shift|mean|std"
                        r"|vae_|sigma|mu\b|guidance|txt_seq|attention_mask")
    for i, line in enumerate(src.splitlines()):
        if wanted.search(line):
            print(f"  {i:5d}| {line}", flush=True)

    print("\n" + "=" * 70, flush=True)
    print("4. helpers in full", flush=True)
    print("=" * 70, flush=True)
    for name in ("_pack_latents", "_unpack_latents", "prepare_latents"):
        member = getattr(QwenImagePipeline, name, None)
        print(f"\n--- {name} ---", flush=True)
        print(inspect.getsource(member) if member else "  NOT PRESENT", flush=True)
