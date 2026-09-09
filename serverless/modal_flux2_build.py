"""FLUX.2 engine builds on Modal - a third app and a third image.

FLUX.2 is a different architecture from FLUX.1, not another precision of it, so it
gets its own image and app for the same reason FLUX.1 got one from SDXL: the
working paths must not be able to break. Concretely, FLUX.2 needs

  * diffusers >= 0.40 for Flux2Pipeline / Flux2Transformer2DModel / AutoencoderKLFlux2,
  * transformers >= 4.57 for the Qwen3 text encoder that replaces T5+CLIP,
  * a ModelOpt new enough to accept that transformers,

and the FLUX.1 image is pinned to `transformers<4.52` precisely because ModelOpt
0.23-0.30 imports `transformers.modeling_utils.Conv1D`. That cap cannot be lifted
in place without putting FLUX.1 at risk, and it does not need to be: ModelOpt 0.46
*requires* `transformers>=4.57`, so moving both forward together resolves the
conflict rather than fighting it.

Run in this order - each step is cheap and kills a class of unknown:

    # 1. does the toolchain even import together? ~3 min, no GPU, no weights
    modal run serverless/modal_flux2_build.py::check_deps

    # 2. what is FLUX.2-dev actually shaped like? no weights downloaded
    modal run serverless/modal_flux2_build.py::flux2_config

Both must pass before any export or build code is written. The FLUX.1 bring-up
paid for that lesson: the expensive failures there were all silent, and all
downstream of a shape or a dtype that nobody had read off the checkpoint.
"""

from __future__ import annotations

import modal

app = modal.App("fastdiff-flux2-build")

engines = modal.Volume.from_name("fastdiff-engines", create_if_missing=True)
hf_cache = modal.Volume.from_name("fastdiff-flux2-hf-cache", create_if_missing=True)
onnx_cache = modal.Volume.from_name("fastdiff-flux2-onnx", create_if_missing=True)

# Same NGC base as the FLUX.1 image (TRT 10.7, CUDA 12.6) -- it already builds FP8
# DiT engines correctly, so the base is not the variable being changed here. Only
# the Python stack moves, which is what FLUX.2 actually requires.
flux2_build_image = (
    modal.Image.from_registry("nvcr.io/nvidia/tensorrt:24.12-py3")
    .pip_install(
        # ModelOpt 0.46 requires torch>=2.8; the cu128 wheels ship their own CUDA
        # runtime alongside the container's 12.6, which TensorRT keeps using.
        "torch>=2.8,<2.10",
        "diffusers>=0.40",               # Flux2Pipeline, AutoencoderKLFlux2
        "transformers>=4.57,<5.15",      # Qwen3ForCausalLM; also ModelOpt 0.46's own floor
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
        # inference/ is mounted for scoring, and it imports these.
        "pydantic>=2.7",
        "pyyaml>=6.0",
        "pillow>=10.3",
        extra_index_url="https://download.pytorch.org/whl/cu128",
    )
    .env({
        "HF_HOME": "/cache/hf",
        "PYTHONPATH": "/root/pipelines",
        "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True",
    })
    .add_local_dir("pipelines", "/root/pipelines", copy=True)
    .add_local_dir("inference", "/root/inference", copy=True)
)

HF_SECRET = modal.Secret.from_name("huggingface-secret")

FLUX2_DEV = "black-forest-labs/FLUX.2-dev"
# Ungated and Apache-2.0. Useful as a stand-in whenever the question is about the
# FLUX.2 *architecture* rather than about dev specifically, because it needs no
# gate acceptance and downloads in a fraction of the time.
FLUX2_KLEIN_4B = "black-forest-labs/FLUX.2-klein-4B"


@app.function(image=flux2_build_image, timeout=1800)
def check_deps() -> dict:
    """Prove the toolchain imports together, before anything depends on it.

    The FLUX.1 image cannot host FLUX.2 because ModelOpt 0.23-0.30 pins
    transformers below the version Qwen3 needs. This asserts the newer
    combination actually resolves, and that the three FLUX.2 classes and the
    ModelOpt quantisation API this repo uses are all present -- an import error
    here costs three minutes, whereas the same error inside an export costs an
    hour of downloading first.
    """
    import torch

    versions = {"torch": torch.__version__}
    print(f"[deps] torch {torch.__version__}", flush=True)

    import diffusers
    import transformers

    versions["diffusers"] = diffusers.__version__
    versions["transformers"] = transformers.__version__
    print(f"[deps] diffusers {diffusers.__version__}", flush=True)
    print(f"[deps] transformers {transformers.__version__}", flush=True)

    # The three classes FLUX.2 needs that FLUX.1 did not have.
    missing = [n for n in ("Flux2Pipeline", "Flux2Transformer2DModel",
                          "AutoencoderKLFlux2") if not hasattr(diffusers, n)]
    if missing:
        raise RuntimeError(f"diffusers {diffusers.__version__} lacks {missing} -- "
                           "FLUX.2 needs >=0.40")
    print("[deps] OK diffusers exposes Flux2Pipeline, Flux2Transformer2DModel, "
          "AutoencoderKLFlux2", flush=True)

    if not hasattr(transformers, "Qwen3ForCausalLM"):
        raise RuntimeError(f"transformers {transformers.__version__} lacks "
                           "Qwen3ForCausalLM -- FLUX.2's text encoder")
    print("[deps] OK transformers exposes Qwen3ForCausalLM", flush=True)

    # This import is the one the FLUX.1 image's transformers cap actually broke.
    import modelopt
    import modelopt.torch.quantization as mtq

    versions["modelopt"] = modelopt.__version__
    print(f"[deps] modelopt {modelopt.__version__} imported with "
          f"transformers {transformers.__version__} -- the Conv1D conflict is gone",
          flush=True)

    for attr in ("quantize", "FP8_DEFAULT_CFG"):
        if not hasattr(mtq, attr):
            raise RuntimeError(f"modelopt.torch.quantization lacks {attr}")
    print("[deps] OK mtq.quantize and mtq.FP8_DEFAULT_CFG present", flush=True)

    # Whether the 127/448 INT8-Q/DQ workaround in pipelines/flux_engines.py is
    # still needed, or whether this ModelOpt exports FP8 to ONNX natively. If it
    # does, prepare_fp8_export/convert_fp8_zero_points should be deleted for
    # FLUX.2 rather than ported -- see the plan's Phase 3.
    native_fp8 = []
    try:
        import modelopt.onnx as monnx

        native_fp8 = [n for n in dir(monnx) if "fp8" in n.lower() or "quant" in n.lower()]
    except ImportError:
        pass
    print(f"[deps] modelopt.onnx surface hints: {native_fp8[:12]}", flush=True)
    versions["modelopt_onnx_hints"] = native_fp8[:12]

    import tensorrt as trt

    versions["tensorrt"] = trt.__version__
    print(f"[deps] tensorrt {trt.__version__}", flush=True)
    print(f"[deps] has FP8 DataType: {hasattr(trt.DataType, 'FP8')}", flush=True)

    print("\n[deps] ALL IMPORTS RESOLVED", flush=True)
    return versions


@app.function(image=flux2_build_image, secrets=[HF_SECRET],
              volumes={"/cache/hf": hf_cache}, timeout=1800)
def flux2_config(repo: str = FLUX2_DEV) -> dict:
    """Read FLUX.2's real shape off the checkpoint. Download no weights.

    Every number the build and serving code needs comes from here rather than
    from a guess, because on FLUX.1 the constants that turned out to be
    checkpoint-specific -- the scheduler shift, the VAE shift factor, the position-id
    rank -- each render a perfectly plausible, subtly wrong image when they are
    wrong. There is no error to catch, so they are read.

    The transformer is materialised on the meta device from its config: that costs
    no download and no memory, but gives exact parameter counts and the real
    `named_modules()` names, which is what the FP8 keep-list must be derived from.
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
        except Exception as exc:                       # noqa: BLE001 - reported, not raised
            out[key] = {"_error": f"{type(exc).__name__}: {exc}"}
        print(f"\n[cfg] === {key} ===\n{json.dumps(out[key], indent=2)}", flush=True)

    tcfg, vcfg = out.get("transformer", {}), out.get("vae", {})
    ecfg = out.get("text_encoder", {})

    # --- the questions the plan says must be answered before code is written ---
    findings: dict = {}

    findings["guidance_embeds"] = tcfg.get("guidance_embeds")
    findings["has_pooled_projection"] = "pooled_projection_dim" in tcfg
    findings["rope_axes"] = len(tcfg.get("axes_dims_rope") or [])
    findings["transformer_patch"] = tcfg.get("patch_size")
    findings["transformer_in_channels"] = tcfg.get("in_channels")
    findings["joint_attention_dim"] = tcfg.get("joint_attention_dim")
    findings["blocks"] = (tcfg.get("num_layers"), tcfg.get("num_single_layers"))

    findings["vae_latent_channels"] = vcfg.get("latent_channels")
    findings["vae_patch_size"] = vcfg.get("patch_size")
    findings["vae_scaling_factor"] = vcfg.get("scaling_factor")
    findings["vae_shift_factor"] = vcfg.get("shift_factor")
    # diffusers' convention: one downsampler between consecutive stages.
    n_blocks = len(vcfg.get("block_out_channels") or [])
    findings["vae_spatial_downsample"] = 2 ** max(0, n_blocks - 1) if n_blocks else None

    hidden = ecfg.get("hidden_size")
    findings["encoder_hidden_size"] = hidden
    findings["encoder_layers"] = ecfg.get("num_hidden_layers")
    if hidden and findings["joint_attention_dim"]:
        ratio = findings["joint_attention_dim"] / hidden
        findings["joint_dim_over_encoder_hidden"] = ratio
        print(f"\n[cfg] joint_attention_dim / encoder hidden_size = {ratio:g} "
              f"-- if this is an integer, the pipeline concatenates that many "
              f"hidden layers", flush=True)

    # --- effective compression, which decides the sequence length ---
    down, vpatch = findings["vae_spatial_downsample"], findings["vae_patch_size"]
    tpatch = findings["transformer_patch"]
    if down and vpatch and tpatch:
        vp = vpatch[0] if isinstance(vpatch, (list, tuple)) else vpatch
        pixels_per_token = down * vp * tpatch
        findings["pixels_per_token"] = pixels_per_token
        for size in (512, 1024):
            findings[f"seq_len_{size}"] = (size // pixels_per_token) ** 2
        print(f"\n[cfg] one token per {pixels_per_token}x{pixels_per_token} pixels "
              f"-> {findings.get('seq_len_512')} tokens at 512, "
              f"{findings.get('seq_len_1024')} at 1024", flush=True)

    # --- parameter counts and module names, from config, on the meta device ---
    try:
        from diffusers import Flux2Transformer2DModel

        clean = {k: v for k, v in tcfg.items() if not k.startswith("_")}
        # Without this guard, a failed config fetch leaves `clean` empty and
        # from_config quietly builds diffusers' DEFAULT transformer -- which is
        # itself a 32.2B FLUX.2-dev-shaped model, so the dump reports a real-looking
        # parameter count for a checkpoint it never read. That is the exact failure
        # this whole function exists to prevent.
        if not clean:
            raise RuntimeError(
                f"no transformer config was read from {repo} "
                f"({tcfg.get('_error', 'empty config')}); refusing to report "
                "diffusers' default architecture as though it were the checkpoint's")
        with torch.device("meta"):
            model = Flux2Transformer2DModel.from_config(clean)
        n_params = sum(p.numel() for p in model.parameters())
        findings["transformer_params"] = n_params
        findings["transformer_bf16_gb"] = round(n_params * 2 / 1e9, 1)
        print(f"\n[cfg] transformer: {n_params / 1e9:.1f}B params, "
              f"{n_params * 2 / 1e9:.1f} GB in bf16", flush=True)

        names = [n for n, _ in model.named_modules() if n]
        findings["n_modules"] = len(names)
        # The FP8 keep-list is built from these. Under-matching does not raise --
        # it renders as quality loss -- so the real names are printed rather than
        # the FLUX.1 patterns being assumed to carry over.
        import re

        top = sorted({re.sub(r"\.\d+(?=\.|$)", ".N", n) for n in names})
        print(f"\n[cfg] {len(names)} modules, {len(top)} distinct name shapes:",
              flush=True)
        for t in top:
            print(f"[cfg]   {t}", flush=True)
        findings["module_shapes"] = top
    except Exception as exc:                           # noqa: BLE001
        findings["transformer_params"] = f"{type(exc).__name__}: {exc}"
        print(f"\n[cfg] could not materialise the transformer: {exc}", flush=True)

    if hidden and findings.get("encoder_layers"):
        print(f"[cfg] text encoder: hidden {hidden} x {findings['encoder_layers']} layers",
              flush=True)

    out["findings"] = findings
    print(f"\n[cfg] === FINDINGS ===\n{json.dumps(findings, indent=2, default=str)}",
          flush=True)
    return out


@app.function(image=flux2_build_image, timeout=1800)
def inspect_pipeline() -> None:
    """Read the reference implementation, rather than inferring it from configs.

    Three things decide whether a FLUX.2 engine renders the right image, and none
    of them is in a config file:

      1. Does the transformer's forward take a `guidance` argument? That is a 7th
         TensorRT binding or not, and `_add_explicit_profile` raises on a missing
         one, so it must be known before the profile table is written.
      2. How does Flux2Pipeline build `encoder_hidden_states` from a Mistral3 VLM?
         `joint_attention_dim` is 15360 = 5120 x 3, so three hidden layers are
         concatenated -- but *which* three is not derivable, and picking wrong
         gives a fluent, wrongly-conditioned image.
      3. How are latents normalised? FLUX.2's VAE config carries neither
         `scaling_factor` nor `shift_factor`, so FLUX.1's `(x / 0.3611) + 0.1159`
         has no FLUX.2 equivalent and copying it would be silently wrong.

    Every one of these fails by rendering something plausible. None raises.
    """
    import inspect
    import re

    from diffusers import Flux2Pipeline, Flux2Transformer2DModel

    print("=" * 70, flush=True)
    print("1. Flux2Transformer2DModel.forward signature", flush=True)
    print("=" * 70, flush=True)
    sig = inspect.signature(Flux2Transformer2DModel.forward)
    for name, p in sig.parameters.items():
        if name == "self":
            continue
        print(f"  {name:32s} default={p.default!r}", flush=True)
    has_guidance = "guidance" in sig.parameters
    print(f"\n  -> guidance argument present: {has_guidance}", flush=True)
    print(f"  -> pooled_projections present: {'pooled_projections' in sig.parameters}",
          flush=True)

    src = inspect.getsource(Flux2Pipeline)

    print("\n" + "=" * 70, flush=True)
    print("2. how the text encoder is read (encode_prompt / _get_*_embeds)", flush=True)
    print("=" * 70, flush=True)
    for name, member in inspect.getmembers(Flux2Pipeline, inspect.isfunction):
        if "prompt" in name or "embed" in name:
            print(f"\n--- {name} ---", flush=True)
            print(inspect.getsource(member), flush=True)

    print("\n" + "=" * 70, flush=True)
    print("3. latent normalisation, packing, and ids", flush=True)
    print("=" * 70, flush=True)
    # The lines that actually touch latents, VAE scaling, ids and guidance.
    wanted = re.compile(r"latent|scal|shift|pack|_ids|guidance|vae_|sigma|mu\b")
    for i, line in enumerate(src.splitlines()):
        if wanted.search(line):
            print(f"  {i:5d}| {line}", flush=True)

    print("\n" + "=" * 70, flush=True)
    print("4. helper methods worth reading in full", flush=True)
    print("=" * 70, flush=True)
    for name in ("_prepare_latent_image_ids", "_pack_latents", "_unpack_latents",
                 "prepare_latents"):
        member = getattr(Flux2Pipeline, name, None)
        if member is None:
            print(f"\n--- {name}: NOT PRESENT on Flux2Pipeline ---", flush=True)
            continue
        print(f"\n--- {name} ---", flush=True)
        print(inspect.getsource(member), flush=True)


@app.function(image=flux2_build_image, timeout=1800)
def inspect_pipeline_details() -> None:
    """The last four things that fail silently, read from the reference source.

    `inspect_pipeline` established the transformer's signature, the Mistral layer
    stack and the packing. These four remain, and each renders a plausible image
    when wrong:

      * `compute_empirical_mu` -- FLUX.2 does NOT use FLUX.1's linear
        `calculate_shift` (`inference/flux_runtime.py:49-58`). A wrong mu shifts
        the whole sigma schedule and changes the image without erroring.
      * `_prepare_latent_ids` / `_prepare_text_ids` -- the call site comments
        `img_ids` as `B, image_seq_len, 4`, i.e. rank 3 with four columns, where
        FLUX.1 is rank 2 with three. Wrong ids scramble RoPE.
      * `_unpack_latents_with_ids` -- there is no plain `_unpack_latents`.
      * the VAE decode call -- FLUX.2's VAE config has neither `scaling_factor`
        nor `shift_factor` but does carry `batch_norm_eps`/`batch_norm_momentum`,
        which suggests it normalises internally and needs no rescale at all.
        FLUX.1's `(x / 0.3611) + 0.1159` would then be actively wrong.
    """
    import inspect

    import diffusers.pipelines.flux2.pipeline_flux2 as mod
    from diffusers import AutoencoderKLFlux2, Flux2Pipeline

    for fn in ("compute_empirical_mu", "calculate_shift", "format_input"):
        obj = getattr(mod, fn, None)
        print(f"\n{'=' * 70}\nmodule-level {fn}\n{'=' * 70}", flush=True)
        print(inspect.getsource(obj) if obj else "  NOT PRESENT", flush=True)

    print(f"\n{'=' * 70}\nSYSTEM_MESSAGE\n{'=' * 70}", flush=True)
    print(repr(getattr(mod, "SYSTEM_MESSAGE", None)), flush=True)

    for name in ("_prepare_latent_ids", "_prepare_text_ids", "_prepare_image_ids",
                 "_unpack_latents_with_ids", "_encode_vae_image"):
        member = getattr(Flux2Pipeline, name, None)
        print(f"\n{'=' * 70}\nFlux2Pipeline.{name}\n{'=' * 70}", flush=True)
        print(inspect.getsource(member) if member else "  NOT PRESENT", flush=True)

    # The decode path: is there any rescale between the loop and the VAE?
    print(f"\n{'=' * 70}\nthe tail of __call__ (decode)\n{'=' * 70}", flush=True)
    src = inspect.getsource(Flux2Pipeline.__call__).splitlines()
    tail = [line for line in src if any(k in line for k in
            ("decode", "vae", "unpack", "image_processor", "postprocess", "latents ="))]
    for line in tail:
        print(f"  {line}", flush=True)

    print(f"\n{'=' * 70}\nAutoencoderKLFlux2.decode / _decode\n{'=' * 70}", flush=True)
    for name in ("decode", "_decode"):
        member = getattr(AutoencoderKLFlux2, name, None)
        if member:
            print(f"--- {name} ---\n{inspect.getsource(member)}", flush=True)


@app.function(image=flux2_build_image, gpu="L40S", timeout=1800)
def smoke_flux2() -> None:
    """Whole toolchain on a tiny Flux2, with no weights and no download.

    A ~2M-parameter Flux2Transformer2DModel has the same module names, the same
    forward signature and the same export hazards as the 32B one, and it rebuilds
    in two minutes rather than several hours. On FLUX.1 this smoke earned its cost
    twice - it caught the RMSNorm export failure and the collapsed dynamic axis
    before either reached a real build.

    What it is really checking is the FLUX.2 spec: that `guidance` is wired in and
    `pooled_projections` is gone, that rank-3 four-column position ids survive the
    trace, and that TensorRT will accept the profile table for the new input set.
    Any of those wrong is an hour wasted on the real model.

    Runs on an L40S because it only needs to be a GPU, not a big one - the plan
    built here is thrown away.
    """
    import pathlib
    import sys

    import torch

    sys.path.insert(0, "/root/pipelines")
    from build_engines import _build_engine
    from diffusers import Flux2Transformer2DModel
    from flux_engines import (
        FLUX2_DEV,
        export_transformer,
        transformer_dummies,
        transformer_profiles,
    )

    SEQ, TXT, JOINT = 64, 16, 96
    HEAD_DIM, HEADS = 32, 2

    out = pathlib.Path("/tmp/smoke2")
    out.mkdir(parents=True, exist_ok=True)

    # axes_dims_rope must sum to attention_head_dim; four axes, as FLUX.2 has.
    model = Flux2Transformer2DModel(
        patch_size=FLUX2_DEV.transformer_patch,
        in_channels=FLUX2_DEV.packed_features,     # 128, as the real checkpoint
        num_layers=1,
        num_single_layers=1,
        attention_head_dim=HEAD_DIM,
        num_attention_heads=HEADS,
        joint_attention_dim=JOINT,
        axes_dims_rope=(HEAD_DIM // 4,) * 4,
        mlp_ratio=3.0,
        rope_theta=2000,
        timestep_guidance_channels=256,
    ).to(torch.bfloat16).eval()
    n = sum(p.numel() for p in model.parameters())
    print(f"[smoke2] tiny Flux2Transformer2DModel: {n / 1e6:.1f}M params", flush=True)

    names = list(FLUX2_DEV.transformer_inputs)
    print(f"[smoke2] inputs: {names}", flush=True)
    assert "guidance" in names and "pooled_projections" not in names

    # 1. does it even run in torch with the spec's dummies?
    dummies = transformer_dummies(SEQ, TXT, JOINT, None, dtype=torch.bfloat16,
                                  spec=FLUX2_DEV)
    for name, d in zip(names, dummies):
        print(f"[smoke2]   {name:24s} {tuple(d.shape)} {d.dtype}", flush=True)
    with torch.no_grad():
        ref = model(**dict(zip(names, dummies)), return_dict=False)[0]
    assert torch.isfinite(ref.float()).all(), "torch forward produced non-finite output"
    print(f"[smoke2] OK torch forward -> {tuple(ref.shape)}", flush=True)

    # 2. ONNX export through the generic wrapper
    onnx_path = export_transformer(model, out, seq_len=SEQ, txt_len=TXT,
                                   joint_dim=JOINT, spec=FLUX2_DEV)
    print(f"[smoke2] OK exported {onnx_path.name} "
          f"({onnx_path.stat().st_size / 1e6:.1f} MB)", flush=True)

    import onnx

    graph_inputs = [i.name for i in onnx.load(str(onnx_path)).graph.input]
    assert graph_inputs == names, f"ONNX inputs {graph_inputs} != spec {names}"
    print("[smoke2] OK ONNX graph inputs match the spec exactly", flush=True)

    # 3. TensorRT build with the FLUX.2 profile table
    plan = out / "transformer.plan"
    profiles = transformer_profiles(TXT, JOINT, None, seq_len=SEQ, spec=FLUX2_DEV)
    _build_engine(onnx_path, plan, "bf16", profiles=profiles)
    print(f"[smoke2] OK built plan ({plan.stat().st_size / 1e6:.1f} MB)", flush=True)

    # 4. run it, and check the engine kept the shapes it was asked for
    import tensorrt as trt

    logger = trt.Logger(trt.Logger.WARNING)
    engine = trt.Runtime(logger).deserialize_cuda_engine(plan.read_bytes())
    ctx = engine.create_execution_context()

    feeds = {name: d.cuda().contiguous() for name, d in zip(names, dummies)}
    for name, t in feeds.items():
        want = engine.get_tensor_dtype(name)
        ok = ctx.set_input_shape(name, tuple(t.shape))
        assert ok, f"set_input_shape rejected {name} at {tuple(t.shape)}"
        print(f"[smoke2]   binding {name:24s} {want} {tuple(t.shape)}", flush=True)
        ctx.set_tensor_address(name, t.data_ptr())

    out_name = "output"
    out_shape = tuple(ctx.get_tensor_shape(out_name))
    assert all(d > 0 for d in out_shape), f"unresolved output shape {out_shape}"
    out_t = torch.empty(out_shape, dtype=torch.bfloat16, device="cuda")
    ctx.set_tensor_address(out_name, out_t.data_ptr())
    ctx.execute_async_v3(torch.cuda.current_stream().cuda_stream)
    torch.cuda.synchronize()

    assert torch.isfinite(out_t.float()).all(), "engine produced non-finite output"
    err = (out_t.float() - ref.float().cuda()).abs().max().item()
    print(f"[smoke2] OK engine ran -> {out_shape}, max |TRT - torch| = {err:.2e}",
          flush=True)
    assert err < 0.5, f"engine disagrees with torch by {err}"

    print("\n[smoke2] FLUX.2 TOOLCHAIN SMOKE PASSED", flush=True)
