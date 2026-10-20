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
        # PixtralProcessor - FLUX.2's tokenizer is a VLM processor and refuses
        # to instantiate without it, even for text-only prompts.
        "torchvision",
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
        # torch 2.9 renamed this; both are set so the setting applies whichever
        # torch the resolver picks, rather than being silently ignored.
        "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True",
        "PYTORCH_ALLOC_CONF": "expandable_segments:True",
    })
    .add_local_dir("pipelines", "/root/pipelines", copy=True)
    .add_local_dir("inference", "/root/inference", copy=True)
)

HF_SECRET = modal.Secret.from_name("huggingface-secret")

# Modal's hard ceiling on container memory, in MiB: a request above this is
# rejected at launch with "Function memory request out of bounds. Must be
# between 128 and 344064 MiB." Named rather than written inline because three
# functions here asked for more than the cap - including two FLUX.2 ones that
# predate this work and would fail at launch today - and the error arrives after
# the image build, so it costs a few minutes every time.
MAX_MEMORY_MIB = 344_000


FLUX2_DEV_REPO = "black-forest-labs/FLUX.2-dev"
# Text encoder and processor are staged separately from the engines, on their
# own path: FLUX.2 uses a Mistral3 VLM where FLUX.1 used T5+CLIP, so the two
# families cannot share _flux-encoders/.
ENCODERS2_DIR = "_flux2-encoders"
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
def flux2_config(repo: str = FLUX2_DEV_REPO) -> dict:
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


@app.function(image=flux2_build_image, timeout=900)
def inspect_unpatchify() -> None:
    """The last unread step between the denoise loop and the VAE.

    The plan is to bake BatchNorm denormalisation, unpatchify and decode all into
    the exported VAE graph, so serving does no latent arithmetic at all and cannot
    get the checkpoint's BN statistics wrong. That requires knowing exactly what
    unpatchify does -- a 2x2 pixel-shuffle has several plausible orderings and the
    wrong one is a subtly scrambled image, not an error.
    """
    import inspect

    from diffusers import Flux2Pipeline

    for name in ("_unpatchify_latents", "_patchify_latents",
                 "_unpack_latents_with_ids"):
        member = getattr(Flux2Pipeline, name, None)
        print(f"\n{'=' * 70}\n{name}\n{'=' * 70}", flush=True)
        print(inspect.getsource(member) if member else "  NOT PRESENT", flush=True)


def _flux2_dims(repo: str) -> dict:
    """Shapes read from the checkpoint's configs, in one place.

    Read rather than assumed, and read once rather than in both the export and the
    build -- FLUX.1 hardcoded `txt_len = 256` in two functions, which is a drift
    waiting to happen between an ONNX and the engine built from it.
    """
    import json

    from flux_engines import FLUX2_DEV
    from huggingface_hub import hf_hub_download

    tcfg = json.load(open(hf_hub_download(repo_id=repo,
                                          filename="transformer/config.json")))
    return {
        "joint_dim": tcfg["joint_attention_dim"],       # 15360 = Mistral 5120 x 3
        "txt_len": FLUX2_DEV.txt_len,                   # 512, the pipeline's default
        "in_channels": tcfg["in_channels"],
    }


@app.function(image=flux2_build_image, gpu="H200", secrets=[HF_SECRET],
              volumes={"/cache/hf": hf_cache, "/onnx": onnx_cache},
              memory=MAX_MEMORY_MIB, cpu=16.0, timeout=28800)
def export_flux2_onnx(precision: str = "bf16", height: int = 512, width: int = 512,
                      repo: str = FLUX2_DEV_REPO, force_export: bool = False) -> str:
    """Trace FLUX.2-dev to ONNX. Device-agnostic, so it runs on the biggest card.

    H200 rather than H100 because the transformer alone is 64.4 GB in bf16 and the
    ONNX tracer keeps every intermediate of the forward pass alive on top of that.
    The FLUX.1 equivalent needed 141 GB at 12B and 4352 tokens; this is 32B, which
    is why 512x512 (1024 tokens) is the first target rather than 1024x1024.

    `memory=` is set explicitly. No function in this repo set it before, and the
    export writes a ~64 GB ONNX -- host RAM is as likely to be the wall as VRAM.
    """
    import json
    import pathlib
    import sys

    import torch

    sys.path.insert(0, "/root/pipelines")
    from diffusers import AutoencoderKLFlux2, Flux2Transformer2DModel
    from flux_engines import FLUX2_DEV, export_flux2_vae_decoder, export_transformer

    def vram(tag: str) -> None:
        free, total = torch.cuda.mem_get_info()
        print(f"[flux2] {tag}: {(total - free) / 1e9:.1f} GB of {total / 1e9:.1f} GB",
              flush=True)

    dims = _flux2_dims(repo)
    seq = FLUX2_DEV.seq_len_for(height, width)
    latent_hw = height // FLUX2_DEV.pixels_per_token
    print(f"[flux2] {repo} at {height}x{width} -> {seq} tokens "
          f"(latent {latent_hw}x{latent_hw}), txt {dims['txt_len']}, "
          f"joint {dims['joint_dim']}", flush=True)

    onnx_dir = pathlib.Path("/onnx") / f"{repo.split('/')[-1]}-{height}x{width}-{precision}"
    onnx_dir.mkdir(parents=True, exist_ok=True)

    # Written before the export, not after. These are known up front and cost
    # nothing, whereas the transformer export is hours and 64 GB -- and when a
    # dropped connection killed the container between the export finishing and
    # this line, the artifact survived but was unusable because the build could
    # not read its shapes.
    (onnx_dir / "dims.json").write_text(json.dumps({
        **dims, "seq_len": seq, "latent_hw": latent_hw,
        "height": height, "width": width, "precision": precision}))
    onnx_cache.commit()

    # --- VAE decoder: seconds, always redone --------------------------------
    vae = AutoencoderKLFlux2.from_pretrained(repo, subfolder="vae",
                                             torch_dtype=torch.bfloat16).to("cuda").eval()
    vram("vae loaded")
    export_flux2_vae_decoder(vae, onnx_dir, latent_hw=latent_hw)
    print("[flux2] vae_decoder.onnx written (bn + unpatchify + decode)", flush=True)
    del vae
    torch.cuda.empty_cache()

    # --- transformer: the expensive half, cached ----------------------------
    tf_onnx = onnx_dir / "transformer.onnx"
    if tf_onnx.exists() and not force_export:
        print(f"[flux2] transformer.onnx already exported, reusing {onnx_dir}", flush=True)
        onnx_cache.commit()
        return str(onnx_dir)

    tf = Flux2Transformer2DModel.from_pretrained(repo, subfolder="transformer",
                                                 torch_dtype=torch.bfloat16).to("cuda").eval()
    n = sum(p.numel() for p in tf.parameters())
    print(f"[flux2] transformer loaded: {n / 1e9:.1f}B params", flush=True)
    vram("transformer loaded")

    # bf16 uses torch's default exporter (dynamo on torch 2.9), which is what makes
    # this export cost only the weights. FP8 cannot: ModelOpt's Q/DQ does not
    # survive the dynamo path -- measured, not inherited, in smoke_flux2_fp8, where
    # dynamo raises ConversionError and the legacy exporter succeeds.
    dynamo = None

    if precision == "fp8":
        import modelopt.torch.quantization as mtq
        from flux_engines import (
            convert_fp8_zero_points,
            disable_fp8_on_fragile_layers,
            prepare_fp8_export,
        )

        calib_path = pathlib.Path("/onnx") / "flux2-calibration.pt"
        if not calib_path.exists():
            raise RuntimeError(f"no calibration at {calib_path}; run "
                               "capture_flux2_calibration first")
        # nosemgrep: trailofbits.python.pickles-in-pytorch.pickles-in-pytorch -- our own calibration tensor; weights_only=True loads tensors only, never pickled code
        contexts = torch.load(calib_path, map_location="cpu", weights_only=True)
        print(f"[flux2] calibrating on {tuple(contexts.shape)} real conditioning "
              f"vectors", flush=True)

        mtq.quantize(tf, mtq.FP8_DEFAULT_CFG,
                     lambda m: _flux2_calibration_loop(m, contexts, seq, height, width))
        vram("after PTQ")

        # 10, and it does NOT scale with depth. FLUX.2 hoists modulation to three
        # shared top-level modules instead of one pair per block, so the keep-list
        # matches the same ~11 modules on a 6-block toy and on this 56-block model
        # -- measured on both. FLUX.1's list matches 4 here, so the threshold still
        # discriminates; an earlier value of 20, guessed by scaling from the toy,
        # was wrong for exactly the reason that makes FLUX.2's keep-list cheap.
        kept = disable_fp8_on_fragile_layers(tf, spec=FLUX2_DEV, min_expected=10)
        print(f"[flux2] kept {kept} fragile modules out of FP8", flush=True)

        rescaled = prepare_fp8_export(tf)
        print(f"[flux2] rescaled {rescaled} quantizers for export "
              f"(FP8 amax x 127/448 -> INT8 Q/DQ)", flush=True)
        dynamo = False

        # Calibrate on the GPU, trace on the CPU. The legacy exporter runs a real
        # forward and keeps every intermediate alive, which is the cost dynamo
        # avoids for bf16 -- on this model it needed ~74 GB on top of 64.4 GB of
        # weights and OOMed a 140 GB H200 outright. Host RAM is the only tank big
        # enough, and torch.onnx does not need CUDA to trace. Slower, but the
        # export is cached on the volume and paid once.
        print("[flux2] moving the model to CPU for the trace (the legacy exporter "
              "retains activations and will not fit on the card)", flush=True)
        tf = tf.to("cpu")
        torch.cuda.empty_cache()
        vram("after moving to CPU")

    export_transformer(tf, onnx_dir, seq_len=seq, txt_len=dims["txt_len"],
                       joint_dim=dims["joint_dim"], spec=FLUX2_DEV, dynamo=dynamo)
    vram("after export")

    if precision == "fp8":
        n_zp = convert_fp8_zero_points(onnx_dir / "transformer.onnx")
        print(f"[flux2] rewrote {n_zp} zero-points to E4M3", flush=True)

    # Every file, not just transformer.onnx*: the FP8 path's graph rewrite saves
    # external data under its own names, and the pre-rewrite export leaves a file
    # per initializer behind, so a narrower glob under-reports what is on the volume.
    total = sum(f.stat().st_size for f in onnx_dir.iterdir() if f.is_file())
    print(f"[flux2] transformer.onnx written ({total / 1e9:.1f} GB in "
          f"{sum(1 for _ in onnx_dir.iterdir())} files)", flush=True)
    onnx_cache.commit()
    return str(onnx_dir)


@app.function(image=flux2_build_image, gpu="H200", secrets=[HF_SECRET],
              volumes={"/engines": engines, "/cache/hf": hf_cache, "/onnx": onnx_cache},
              memory=MAX_MEMORY_MIB, cpu=16.0, timeout=28800)
def build_flux2_engine(engine: str = "bf16-flux2-dev", precision: str = "bf16",
                       height: int = 512, width: int = 512,
                       repo: str = FLUX2_DEV_REPO,
                       opt_level: int | None = None, only: str = "") -> None:
    """Build the plans. Must run on the architecture that serves them.

    TensorRT plans are SM-specific, so this is pinned to the serving card. H100 and
    H200 are both compute capability 9.0, so a plan built here loads on either --
    unlike the SM89/SM90 split that kept the FLUX.1 build on an L40S.
    """
    import json
    import pathlib
    import sys

    sys.path.insert(0, "/root/pipelines")
    from build_engines import _build_engine
    from flux_engines import (
        FLUX2_DEV,
        flux2_vae_profiles,
        transformer_profiles,
    )

    onnx_dir = pathlib.Path("/onnx") / f"{repo.split('/')[-1]}-{height}x{width}-{precision}"
    if not (onnx_dir / "transformer.onnx").exists():
        raise RuntimeError(f"no export at {onnx_dir}; run export_flux2_onnx first")
    dims = json.loads((onnx_dir / "dims.json").read_text())

    bundle = pathlib.Path("/engines") / engine
    bundle.mkdir(parents=True, exist_ok=True)

    # Transformer first, VAE second, and the order matters. Building the
    # weakly-typed bf16 VAE first left the process in a state where the
    # strongly-typed FP8 transformer build failed with "INT8 mode and FP8 mode
    # aren't allowed to be enabled together" -- an error that names no layer, on a
    # network with 465 FP8 tensors and zero INT8 ones, which built cleanly on its
    # own. Strongly-typed builds go first so the quantised engine is never the one
    # paying for its neighbour, and `only` exists to build them one at a time when
    # that is not enough.
    plans = (
        ("transformer", precision,
         transformer_profiles(dims["txt_len"], dims["joint_dim"], None,
                              seq_len=dims["seq_len"], spec=FLUX2_DEV)),
        ("vae_decoder", "bf16", flux2_vae_profiles(dims["latent_hw"])),
    )
    for name, prec, profiles in plans:
        # `only` exists because building the VAE and the transformer in one process
        # is itself a variable: the first strongly-typed transformer build failed
        # with "INT8 mode and FP8 mode aren't allowed to be enabled together" right
        # after a weakly-typed bf16 VAE build, while the identical network built
        # cleanly on its own in diag_flux2_parse. Being able to build one plan at a
        # time separates the engine from its neighbour.
        if only and name != only:
            print(f"[flux2] skipping {name} (only={only})", flush=True)
            continue
        _build_engine(onnx_dir / f"{name}.onnx", bundle / f"{name}.plan", prec,
                      profiles=profiles, opt_level=opt_level)
        print(f"[flux2] {name}.plan built", flush=True)
        engines.commit()

    meta = {
        "architecture": "flux2",
        "engine": engine,
        "precision": precision,
        "base_model": repo,
        "resolution": height,
        "width": width,
        "engines": ["transformer", "vae_decoder"],
        "seq_len": dims["seq_len"],
        "latent_hw": dims["latent_hw"],
        "latent_channels": FLUX2_DEV.latent_channels,
        "packed_features": FLUX2_DEV.packed_features,
        "pixels_per_token": FLUX2_DEV.pixels_per_token,
        "joint_dim": dims["joint_dim"],
        "max_sequence_length": dims["txt_len"],
        "transformer_inputs": list(FLUX2_DEV.transformer_inputs),
        # Denormalisation is baked into vae_decoder.plan, so serving must NOT
        # rescale latents. Recorded so that stays a decision rather than a
        # coincidence.
        "vae_denorm": "baked-into-engine",
        "encoders_dir": ENCODERS2_DIR,
        "text_encoder": "mistral3",
    }
    (bundle / "metadata.json").write_text(json.dumps(meta, indent=2))
    engines.commit()
    print(f"[flux2] wrote metadata.json for {engine}", flush=True)


@app.function(image=flux2_build_image, secrets=[HF_SECRET],
              volumes={"/engines": engines, "/cache/hf": hf_cache},
              memory=120_000, timeout=7200)
def stage_encoders_flux2(repo: str = FLUX2_DEV_REPO) -> None:
    """Stage the Mistral3 text encoder and its processor onto the engine volume.

    Serving is HF-free by design: everything it needs travels in the bundle, so a
    request never depends on huggingface.co being up or on a gate still being
    accepted. FLUX.1 stages CLIP + T5 into `_flux-encoders/`; FLUX.2 needs its own
    directory because the stack is entirely different - one Mistral3 VLM and a
    PixtralProcessor rather than two encoders and two tokenizers.

    The processor matters as much as the weights here. FLUX.2 does not tokenize the
    prompt directly: it goes through `apply_chat_template` with a system message,
    so a bundle carrying only a tokenizer would produce different conditioning from
    the reference for the same prompt.

    Kept whole for now. Only hidden layers 10, 20 and 30 are ever read, so layers
    31-40, the LM head and the Pixtral vision tower are dead weight - about 13 GB -
    but that is an optimisation, and it comes after an image that is known correct.
    """
    import json
    import pathlib
    import shutil

    import torch
    from transformers import AutoProcessor, Mistral3ForConditionalGeneration

    dest = pathlib.Path("/engines") / ENCODERS2_DIR
    if (dest / "text_encoder" / "config.json").exists():
        print(f"[stage2] {dest} already staged", flush=True)
        return
    tmp = pathlib.Path("/tmp/stage2")
    shutil.rmtree(tmp, ignore_errors=True)
    tmp.mkdir(parents=True)

    print(f"[stage2] downloading the {repo} text encoder ...", flush=True)
    enc = Mistral3ForConditionalGeneration.from_pretrained(
        repo, subfolder="text_encoder", torch_dtype=torch.bfloat16)
    n = sum(p.numel() for p in enc.parameters())
    print(f"[stage2] text encoder: {n / 1e9:.1f}B params, "
          f"{n * 2 / 1e9:.1f} GB in bf16", flush=True)
    enc.save_pretrained(tmp / "text_encoder", safe_serialization=True)
    del enc

    proc = AutoProcessor.from_pretrained(repo, subfolder="tokenizer")
    proc.save_pretrained(tmp / "tokenizer")
    print(f"[stage2] processor: {type(proc).__name__}", flush=True)

    # The system message is part of the conditioning contract, and it lives in the
    # diffusers source rather than in any checkpoint file -- so it is captured here
    # instead of being restated in the serving code, where it could drift.
    import diffusers.pipelines.flux2.pipeline_flux2 as mod

    (tmp / "encode.json").write_text(json.dumps({
        "system_message": getattr(mod, "SYSTEM_MESSAGE", None),
        "hidden_states_layers": [10, 20, 30],
        "max_sequence_length": 512,
        "processor_class": type(proc).__name__,
        "encoder_class": "Mistral3ForConditionalGeneration",
        "encoder_params": n,
    }, indent=2))

    dest.parent.mkdir(parents=True, exist_ok=True)
    shutil.rmtree(dest, ignore_errors=True)
    shutil.move(str(tmp), str(dest))
    engines.commit()
    size = sum(f.stat().st_size for f in dest.rglob("*") if f.is_file())
    print(f"[stage2] staged {dest} ({size / 1e9:.1f} GB)", flush=True)


@app.function(image=flux2_build_image, secrets=[HF_SECRET],
              volumes={"/cache/hf": hf_cache}, timeout=1800)
def verify_flux2_scheduler(repo: str = FLUX2_DEV_REPO) -> None:
    """Our scheduler must produce diffusers' sigmas exactly, or the image changes.

    Flux2FlowMatchScheduler reimplements FlowMatchEulerDiscreteScheduler's dynamic
    shifting so serving does not need diffusers. That reimplementation is written
    from the reference's formulas, and a wrong one does not raise -- it warps the
    whole noise schedule and produces a different, still-plausible image. So it is
    checked against the real scheduler, loaded from the real checkpoint config, at
    the step counts and resolutions that will actually be served.
    """
    import sys

    import numpy as np
    import torch

    sys.path.insert(0, "/root/inference")
    from diffusers import FlowMatchEulerDiscreteScheduler
    from flux2_runtime import Flux2FlowMatchScheduler, compute_empirical_mu
    from diffusers.pipelines.flux2.pipeline_flux2 import (
        compute_empirical_mu as ref_mu,
    )

    ref_sched = FlowMatchEulerDiscreteScheduler.from_pretrained(repo, subfolder="scheduler")
    print(f"[sched] reference config: shift={ref_sched.config.shift} "
          f"dynamic={ref_sched.config.use_dynamic_shifting} "
          f"time_shift_type={getattr(ref_sched.config, 'time_shift_type', None)}",
          flush=True)

    worst = 0.0
    for seq_len, steps in ((1024, 4), (1024, 28), (1024, 50), (4096, 28), (4096, 50),
                           (4096, 4), (16384, 50)):
        # 1. mu itself
        mine_mu = compute_empirical_mu(seq_len, steps)
        theirs_mu = ref_mu(image_seq_len=seq_len, num_steps=steps)
        assert abs(mine_mu - theirs_mu) < 1e-9, \
            f"mu mismatch at seq={seq_len} steps={steps}: {mine_mu} vs {theirs_mu}"

        # 2. the sigma schedule, driven exactly as Flux2Pipeline drives it
        sigmas = np.linspace(1.0, 1 / steps, steps)
        ref = FlowMatchEulerDiscreteScheduler.from_pretrained(repo, subfolder="scheduler")
        ref.set_timesteps(sigmas=sigmas, mu=theirs_mu, device="cpu")
        theirs = ref.sigmas.tolist()

        mine_sched = Flux2FlowMatchScheduler(
            num_train_timesteps=ref.config.num_train_timesteps,
            time_shift_type=getattr(ref.config, "time_shift_type", "exponential"))
        mine_sched.set_timesteps(steps, image_seq_len=seq_len)
        mine = mine_sched.sigmas

        assert len(mine) == len(theirs), \
            f"length {len(mine)} vs {len(theirs)} at seq={seq_len} steps={steps}"
        err = max(abs(a - b) for a, b in zip(mine, theirs))
        worst = max(worst, err)
        print(f"[sched] seq={seq_len:5d} steps={steps:3d} mu={mine_mu:.4f} "
              f"max|dsigma|={err:.3e}  first={mine[0]:.4f} last={mine[-2]:.4f}",
              flush=True)
        assert err < 1e-6, (
            f"sigma mismatch {err:.3e} at seq={seq_len} steps={steps}\n"
            f"  ours   {[round(x, 5) for x in mine[:6]]}\n"
            f"  theirs {[round(x, 5) for x in theirs[:6]]}")

        # 3. the timesteps the transformer is actually fed
        mine_t = mine_sched.set_timesteps(steps, image_seq_len=seq_len)
        t_err = max(abs(a - b) for a, b in zip(mine_t, ref.timesteps.tolist()))
        assert t_err < 1e-3, f"timestep mismatch {t_err} at seq={seq_len} steps={steps}"

    print(f"\n[sched] OK our scheduler matches diffusers exactly "
          f"(worst sigma error {worst:.2e}) across every seq/step pair tested",
          flush=True)

    # And the velocity step, against a hand-computed flow-match update.
    sched = Flux2FlowMatchScheduler()
    sched.set_timesteps(4, image_seq_len=1024)
    x = torch.randn(1, 8, 4)
    v = torch.randn(1, 8, 4)
    got = sched.step(v, 0, x)
    want = x + (sched.sigmas[1] - sched.sigmas[0]) * v
    assert torch.allclose(got, want, atol=1e-6)
    print("[sched] OK the velocity update is the closed-form flow-match step", flush=True)


@app.function(image=flux2_build_image, gpu="H200", secrets=[HF_SECRET],
              volumes={"/engines": engines, "/cache/hf": hf_cache},
              memory=120_000, timeout=5400)
def generate_flux2(variant: str = "bf16-flux2-dev", prompt: str = "", steps: int = 28,
                   height: int = 512, width: int = 512, seed: int = 1234,
                   guidance: float = 4.0, n: int = 2) -> None:
    """Generate through the real serving backend and write the images out.

    Driven through Flux2TensorRTBackend rather than a separate loop, so what is
    verified here is the code that will serve. And the images are written to the
    volume, not merely checked for finiteness: on the FLUX.1 bring-up, finite
    latents and a plausible-looking metric both held while the image was wrong.
    """
    import pathlib
    import sys
    import time

    import torch

    sys.path.insert(0, "/root/inference")
    sys.path.insert(0, "/root/pipelines")

    import base64
    import io

    from flux2_pipelines import Flux2TensorRTBackend
    from PIL import Image
    from pipelines import Serving
    from schemas import GenerationParams, Variant

    prompts = [p for p in (prompt,) if p] or [
        "a lighthouse at dusk, dramatic sky",
        "portrait of an elderly fisherman, weathered face, natural light",
        "a red fox in a snowy forest, wildlife photography",
    ][:n]

    backend = Flux2TensorRTBackend(pathlib.Path("/engines"), max_resident=1)
    v = Variant(id=variant, label=variant, precision="BF16", style="Base",
                base="FLUX.2 [dev]", sizeGB=0.0, vramGB=0.0, stepsPerSec=0.0,
                quality=0, defaultSteps=steps, blurb="bring-up",
                licence="FLUX Non-Commercial")
    serving = Serving(engine=variant, precision="bf16", architecture="flux2")

    outdir = pathlib.Path("/engines/_flux2-samples") / f"{width}x{height}"
    outdir.mkdir(parents=True, exist_ok=True)

    for i, p in enumerate(prompts):
        params = GenerationParams(prompt=p, variant_id=variant, steps=steps,
                                  seed=seed + i, width=width, height=height,
                                  guidance=guidance)
        t0 = time.perf_counter()
        out = backend.generate(v, serving, params, lambda e: None)
        wall = time.perf_counter() - t0

        raw = base64.b64decode(out.image_url.split(",", 1)[1])
        img = Image.open(io.BytesIO(raw)).convert("RGB")
        name = f"{variant}-{i:02d}.png"
        img.save(outdir / name)

        arr = torch.frombuffer(bytearray(img.tobytes()), dtype=torch.uint8).float()
        print(f"[gen2] {name}: {wall:.1f}s wall | cold {out.cold_load_ms} ms | "
              f"encode {out.text_encode_ms} ms | denoise {out.denoise_ms} ms | "
              f"vae {out.vae_ms} ms | {out.throughput} steps/s | "
              f"peak {out.vram_peak_gb:.1f} GB", flush=True)
        # A uniformly grey or black image is the classic silent failure; say so here
        # rather than letting a viewer discover it.
        print(f"[gen2]   pixels mean {arr.mean():.1f} std {arr.std():.1f} "
              f"min {arr.min():.0f} max {arr.max():.0f}", flush=True)
        if arr.std() < 5:
            print("[gen2]   WARNING: near-uniform image -- this is a failure, "
                  "not a picture", flush=True)
        engines.commit()

    print(f"\n[gen2] wrote {len(prompts)} images to {outdir}", flush=True)


@app.function(image=flux2_build_image, gpu="H200",
              volumes={"/engines": engines}, memory=120_000, timeout=3600)
def diag_flux2_engine(variant: str = "bf16-flux2-dev", plan: str = "transformer") -> None:
    """Run one plan in isolation on synthetic inputs.

    The generate path faulted inside the engine with the shapes all accepted, which
    leaves two very different causes: the plan itself is bad, or it is fine and the
    48 GB text encoder resident alongside it left no room. This separates them by
    loading nothing but the plan.

    Deliberately allocates every buffer from the engine's own declared dtype and
    shape. Assuming an output dtype is what produced a false NaN on the INT8
    bring-up and sent that investigation chasing a non-existent engine bug for
    about fifteen build cycles.
    """
    import json
    import pathlib

    import tensorrt as trt
    import torch

    def vram(tag: str) -> None:
        free, total = torch.cuda.mem_get_info()
        print(f"[diag2] {tag}: {(total - free) / 1e9:.1f} GB used, "
              f"{free / 1e9:.1f} GB free of {total / 1e9:.1f}", flush=True)

    d = pathlib.Path("/engines") / variant
    meta = json.loads((d / "metadata.json").read_text())
    path = d / f"{plan}.plan"
    print(f"[diag2] {path} ({path.stat().st_size / 1e9:.1f} GB)", flush=True)
    vram("before load")

    logger = trt.Logger(trt.Logger.WARNING)
    engine = trt.Runtime(logger).deserialize_cuda_engine(path.read_bytes())
    if engine is None:
        raise RuntimeError("deserialize returned None")
    vram("after deserialize")

    dev_mem = getattr(engine, "device_memory_size_v2", None) or engine.device_memory_size
    print(f"[diag2] engine wants {dev_mem / 1e9:.2f} GB of activation memory",
          flush=True)

    ctx = engine.create_execution_context()
    if ctx is None:
        raise RuntimeError("create_execution_context returned None -- no room for "
                           "the engine's activation memory")
    vram("after context")

    seq, txt = meta["seq_len"], meta["max_sequence_length"]
    joint, feats = meta["joint_dim"], meta["packed_features"]
    shapes = {
        "hidden_states": (1, seq, feats),
        "encoder_hidden_states": (1, txt, joint),
        "timestep": (1,),
        "img_ids": (1, seq, 4),
        "txt_ids": (1, txt, 4),
        "guidance": (1,),
        "latent": (1, feats, meta["latent_hw"], meta["latent_hw"]),
    }

    feeds = {}
    for i in range(engine.num_io_tensors):
        name = engine.get_tensor_name(i)
        if engine.get_tensor_mode(name) != trt.TensorIOMode.INPUT:
            continue
        dtype = _trt_to_torch(engine.get_tensor_dtype(name), torch)
        shape = shapes[name]
        t = (torch.randn(shape, device="cuda", dtype=dtype)
             if dtype.is_floating_point else torch.zeros(shape, device="cuda", dtype=dtype))
        feeds[name] = t.contiguous()
        ok = ctx.set_input_shape(name, shape)
        print(f"[diag2]   in  {name:24s} {dtype} {shape} set_input_shape={ok}",
              flush=True)
        if not ok:
            raise RuntimeError(f"engine rejected {name} at {shape}")
        ctx.set_tensor_address(name, feeds[name].data_ptr())

    outs = {}
    for i in range(engine.num_io_tensors):
        name = engine.get_tensor_name(i)
        if engine.get_tensor_mode(name) != trt.TensorIOMode.OUTPUT:
            continue
        shape = tuple(ctx.get_tensor_shape(name))
        dtype = _trt_to_torch(engine.get_tensor_dtype(name), torch)
        print(f"[diag2]   out {name:24s} {dtype} {shape}", flush=True)
        if any(dim < 0 for dim in shape):
            raise RuntimeError(f"output {name} has unresolved shape {shape}")
        outs[name] = torch.empty(shape, dtype=dtype, device="cuda")
        ctx.set_tensor_address(name, outs[name].data_ptr())

    vram("before execute")
    ok = ctx.execute_async_v3(torch.cuda.current_stream().cuda_stream)
    torch.cuda.current_stream().synchronize()
    print(f"[diag2] execute_async_v3 -> {ok}", flush=True)
    vram("after execute")

    for name, t in outs.items():
        f = t.float()
        print(f"[diag2] {name}: finite={torch.isfinite(f).all().item()} "
              f"mean={f.mean().item():.4f} std={f.std().item():.4f} "
              f"min={f.min().item():.4f} max={f.max().item():.4f}", flush=True)

    # What precision is this engine actually running in? The label on the bundle is
    # not evidence: the FLUX.1 "FP8" engine was silently INT8 for a whole build
    # cycle because the check asserted that it ran rather than what it was. The
    # inspector is the ground truth, and it only carries precision when the plan
    # was built with DETAILED profiling verbosity, which _build_engine sets.
    from collections import Counter

    import json as _json

    insp = engine.create_engine_inspector()
    insp.execution_context = ctx
    seen, n_layers = Counter(), 0
    for i in range(getattr(engine, "num_layers", 0)):
        try:
            rec = _json.loads(insp.get_layer_information(i, trt.LayerInformationFormat.JSON))
        except _json.JSONDecodeError:
            continue
        if not isinstance(rec, dict):
            continue
        n_layers += 1
        for io in ("Inputs", "Outputs"):
            for t in rec.get(io) or []:
                if not isinstance(t, dict):
                    continue
                for key in ("Format/Datatype", "Datatype", "Format", "dtype"):
                    if key in t:
                        seen[t[key]] += 1
                        break
    total = sum(seen.values())
    fp8 = sum(v for k, v in seen.items() if "FP8" in k.upper() or "E4M3" in k.upper())
    print(f"[diag2] {n_layers} layers inspected, {total} tensor descriptors",
          flush=True)
    for k, v in seen.most_common(10):
        print(f"[diag2]   {v:6d}  {k}", flush=True)
    pct = 100.0 * fp8 / total if total else 0.0
    print(f"[diag2] FP8/E4M3 tensors: {fp8} of {total} ({pct:.1f}%)", flush=True)
    if meta.get("precision") == "fp8":
        assert fp8 > 0, ("metadata says fp8 but the engine contains no FP8 tensors "
                         "-- it is a bf16 engine wearing an FP8 label")
        print("[diag2] OK the engine is genuinely FP8, not just labelled so",
              flush=True)

    print("\n[diag2] ENGINE RAN IN ISOLATION", flush=True)


def _trt_to_torch(trt_dtype, torch):
    """Engine binding dtype -> torch dtype, raising on anything unmapped."""
    import tensorrt as trt

    mapping = {trt.DataType.FLOAT: torch.float32, trt.DataType.HALF: torch.float16,
               trt.DataType.INT32: torch.int32, trt.DataType.INT8: torch.int8}
    for trt_name, torch_name in (("BF16", "bfloat16"), ("INT64", "int64"),
                                 ("BOOL", "bool"), ("FP8", "float8_e4m3fn")):
        member = getattr(trt.DataType, trt_name, None)
        dtype = getattr(torch, torch_name, None)
        if member is not None and dtype is not None:
            mapping[member] = dtype
    try:
        return mapping[trt_dtype]
    except KeyError:
        raise NotImplementedError(f"unmapped TRT dtype {trt_dtype}") from None


@app.function(image=flux2_build_image, gpu="L40S", timeout=2700)
def smoke_flux2_fp8() -> None:
    """FP8 on a tiny Flux2, before spending an H200 on 32B.

    Answers three questions the FLUX.1 experience leaves open, all of which decide
    how the real FP8 path is written:

      1. Does the FLUX.2 keep-list match a plausible number of modules? Reusing
         FLUX.1's would match four of seven patterns and look like success.
      2. Does ModelOpt 0.46 emit FP8 Q/DQ to ONNX directly, or does it still need
         the 127/448 rescale plus the E4M3 zero-point rewrite that FLUX.1 needed
         on ModelOpt 0.23? If it is native, those two helpers should be deleted
         for FLUX.2 rather than ported.
      3. Does the dynamo exporter survive ModelOpt's Q/DQ? build_engines.py says
         it did not on torch 2.4, but dynamo is what made the 32B bf16 export cost
         only its weights, so it is worth retesting rather than inheriting.

    Asserts the engine is genuinely FP8 by counting FP8 tensors, not by checking
    that it runs. The FLUX.1 FP8 engine was silently INT8 for a whole build cycle
    because the smoke asserted a proxy instead of the property.
    """
    import pathlib
    import sys
    from collections import Counter

    import torch

    sys.path.insert(0, "/root/pipelines")
    import modelopt.torch.quantization as mtq
    import onnx
    from build_engines import _build_engine
    from diffusers import Flux2Transformer2DModel
    from flux_engines import (
        FLUX2_DEV,
        convert_fp8_zero_points,
        disable_fp8_on_fragile_layers,
        export_transformer,
        prepare_fp8_export,
        transformer_dummies,
        transformer_profiles,
    )

    # Bigger than the bf16 smoke's model on purpose. At hidden 64 TensorRT declined
    # FP8 tactics entirely and the plan came out FP32 -- dimensions below the FP8
    # tensor-core tile size make the engine-level FP8 check meaningless. Hidden 512
    # with a 768-wide context is still ~30M parameters and a two-minute run, but it
    # is large enough that FP8 kernels are actually eligible, so "no FP8 tensors"
    # means something.
    SEQ, TXT, JOINT = 256, 64, 768
    HEAD_DIM, HEADS = 64, 8
    out = pathlib.Path("/tmp/smoke2fp8")
    out.mkdir(parents=True, exist_ok=True)

    def build_model():
        return Flux2Transformer2DModel(
            patch_size=FLUX2_DEV.transformer_patch,
            in_channels=FLUX2_DEV.packed_features,
            num_layers=2, num_single_layers=4,
            attention_head_dim=HEAD_DIM, num_attention_heads=HEADS,
            joint_attention_dim=JOINT, axes_dims_rope=(HEAD_DIM // 4,) * 4,
            mlp_ratio=3.0, rope_theta=2000, timestep_guidance_channels=256,
        ).to(torch.bfloat16).eval().cuda()

    names = list(FLUX2_DEV.transformer_inputs)
    dummies = tuple(d.cuda() for d in transformer_dummies(
        SEQ, TXT, JOINT, None, dtype=torch.bfloat16, spec=FLUX2_DEV))

    model = build_model()
    n_linear = sum(1 for m in model.modules() if isinstance(m, torch.nn.Linear))
    print(f"[fp8] tiny Flux2: {sum(p.numel() for p in model.parameters()) / 1e6:.1f}M "
          f"params, {n_linear} Linear modules", flush=True)

    def forward_loop(m):
        with torch.no_grad():
            for _ in range(2):
                m(**dict(zip(names, dummies)), return_dict=False)

    mtq.quantize(model, mtq.FP8_DEFAULT_CFG, forward_loop)
    quantized = [n for n, m in model.named_modules() if hasattr(m, "input_quantizer")]
    print(f"[fp8] mtq.quantize -> {len(quantized)} quantised modules", flush=True)

    # --- 1. the keep-list ---------------------------------------------------
    kept = disable_fp8_on_fragile_layers(model, spec=FLUX2_DEV)
    print(f"[fp8] FLUX.2 keep-list protected {kept} of {len(quantized)} modules",
          flush=True)
    assert 0 < kept < len(quantized), \
        "the keep-list must protect some modules and leave the hot path quantisable"

    # What FLUX.1's list would have done here -- the silent-failure comparison.
    from flux_engines import FLUX1_SCHNELL

    probe = build_model()
    mtq.quantize(probe, mtq.FP8_DEFAULT_CFG, lambda m: forward_loop(m))
    try:
        would = disable_fp8_on_fragile_layers(probe, spec=FLUX1_SCHNELL)
        print(f"[fp8] NOTE: FLUX.1's keep-list would have matched {would} modules here "
              f"vs {kept} -- it does not raise, which is the whole hazard", flush=True)
    except RuntimeError as exc:
        print(f"[fp8] FLUX.1's keep-list raises on FLUX.2: {str(exc)[:90]}", flush=True)
    del probe
    torch.cuda.empty_cache()

    # --- 2 & 3. export, both exporters --------------------------------------
    # FP8 quantizers have no ONNX representation, so they export to nothing at all
    # -- measured here as Q=0, DQ=0 before this call was added. prepare_fp8_export
    # rescales each amax by 127/448 and marks the quantizers 8-bit so the graph
    # comes out as INT8 Q/DQ; convert_fp8_zero_points then flips the zero-points to
    # E4M3 afterwards. Carried over from FLUX.1 and ModelOpt 0.23, and still
    # required on 0.46 -- retested rather than assumed, which is the point of this
    # function.
    n_rescaled = prepare_fp8_export(model)
    print(f"[fp8] prepare_fp8_export rescaled {n_rescaled} quantizers "
          f"(FP8 amax x 127/448 -> INT8 Q/DQ)", flush=True)
    assert n_rescaled > 0, "nothing was rescaled; the export will carry no Q/DQ"

    results = {}
    for label, dynamo in (("dynamo", True), ("legacy", False)):
        d = out / label
        d.mkdir(exist_ok=True)
        try:
            path = export_transformer(model, d, seq_len=SEQ, txt_len=TXT,
                                      joint_dim=JOINT, spec=FLUX2_DEV, dynamo=dynamo)
        except Exception as exc:                       # noqa: BLE001 - reported
            print(f"[fp8] {label} exporter FAILED: {type(exc).__name__}: "
                  f"{str(exc)[:160]}", flush=True)
            continue

        # Flip the INT8 zero-points the exporter wrote to real E4M3 ones. Skipped
        # if the graph has no Q/DQ at all, so the failure is reported rather than
        # masked by a second exception.
        pre = Counter(n.op_type for n in onnx.load(str(path)).graph.node)
        if pre["QuantizeLinear"]:
            n_zp = convert_fp8_zero_points(path)
            print(f"[fp8] {label}: rewrote {n_zp} zero-points to E4M3", flush=True)

        graph = onnx.load(str(path)).graph
        ops = Counter(n.op_type for n in graph.node)
        zp_types = Counter()
        inits = {i.name: i for i in graph.initializer}
        consts = {n.output[0]: n for n in graph.node if n.op_type == "Constant"}
        for node in graph.node:
            if node.op_type not in ("QuantizeLinear", "DequantizeLinear"):
                continue
            if len(node.input) < 3:
                zp_types["<implicit>"] += 1
                continue
            zp = node.input[2]
            if zp in inits:
                zp_types[onnx.TensorProto.DataType.Name(inits[zp].data_type)] += 1
            elif zp in consts:
                t = consts[zp].attribute[0].t
                zp_types[onnx.TensorProto.DataType.Name(t.data_type)] += 1
            else:
                zp_types["<computed>"] += 1

        print(f"[fp8] {label}: Q={ops['QuantizeLinear']} DQ={ops['DequantizeLinear']} "
              f"zero-point dtypes={dict(zp_types)}", flush=True)
        results[label] = (path, ops["QuantizeLinear"], dict(zp_types))

    native = [k for k, (_, q, zp) in results.items()
              if q > 0 and any("FLOAT8" in t for t in zp)]
    int8_zp = [k for k, (_, q, zp) in results.items()
               if q > 0 and any(t == "INT8" for t in zp)]
    print(f"\n[fp8] exporters emitting native FP8 zero-points: {native or 'none'}",
          flush=True)
    print(f"[fp8] exporters emitting INT8 zero-points (need the rewrite): "
          f"{int8_zp or 'none'}", flush=True)

    usable = native or int8_zp
    if not usable:
        raise RuntimeError("no exporter produced QuantizeLinear nodes -- FP8 PTQ did "
                           "not survive the export at all")

    # --- build and prove the engine is really FP8 ---------------------------
    label = usable[0]
    path = results[label][0]
    plan = out / "transformer.plan"
    _build_engine(path, plan, "fp8",
                  profiles=transformer_profiles(TXT, JOINT, None, seq_len=SEQ,
                                                spec=FLUX2_DEV))
    print(f"[fp8] built strongly-typed plan from the {label} export "
          f"({plan.stat().st_size / 1e6:.1f} MB)", flush=True)

    import tensorrt as trt

    eng = trt.Runtime(trt.Logger(trt.Logger.ERROR)).deserialize_cuda_engine(
        plan.read_bytes())
    insp = eng.create_engine_inspector()
    insp.execution_context = eng.create_execution_context()
    import json as _json

    # Per layer, not the engine summary. The summary is names only, and the summary
    # JSON is not reliably parseable either; precision lives on each layer's tensor
    # descriptors, and only when the plan carried DETAILED profiling verbosity.
    seen = Counter()
    layers = 0
    for i in range(getattr(eng, "num_layers", 0)):
        try:
            rec = _json.loads(insp.get_layer_information(i, trt.LayerInformationFormat.JSON))
        except _json.JSONDecodeError:
            continue
        if not isinstance(rec, dict):
            continue
        layers += 1
        for io in ("Inputs", "Outputs"):
            for t in rec.get(io) or []:
                if not isinstance(t, dict):
                    continue
                for key in ("Format/Datatype", "Datatype", "Format", "dtype"):
                    if key in t:
                        seen[t[key]] += 1
                        break
    print(f"[fp8] parsed {layers} per-layer records", flush=True)
    fp8 = sum(v for k, v in seen.items() if "FP8" in k.upper() or "E4M3" in k.upper())
    total = sum(seen.values())
    print(f"[fp8] engine tensor datatypes: {dict(seen)}", flush=True)
    print(f"[fp8] FP8/E4M3 tensors: {fp8} of {total}", flush=True)

    # Stated rather than asserted, because at this size the check cannot decide.
    # TensorRT fuses a model this small into Myelin blocks the inspector does not
    # enumerate -- it reported 0 layers here and 967 on the real FLUX.1 engine, with
    # DETAILED verbosity set in both cases. Claiming "verified FP8" off an empty
    # sample would be exactly the proxy-instead-of-property mistake this smoke
    # exists to prevent, so the engine-level proof is deferred to inspect_engine on
    # the real plan. What IS proven here is everything upstream of the builder.
    if total == 0:
        print("[fp8] NOTE: the inspector returned no layer records, so engine-level "
              "FP8 is UNVERIFIED at this size. Prove it on the real engine with "
              "inspect_flux2_engine before publishing any FP8 number.", flush=True)
    else:
        assert fp8 > 0, ("the plan built but contains no FP8 tensors -- it is a bf16 "
                         "or INT8 engine wearing an FP8 label, the FLUX.1 failure")
        print(f"[fp8] OK engine is genuinely FP8 ({fp8}/{total} tensors)", flush=True)

    print("\n[fp8] FLUX.2 FP8 EXPORT PATH PROVEN "
          "(quantise -> keep-list -> rescale -> legacy export -> E4M3 -> "
          "strongly-typed build)", flush=True)


CALIB_PROMPTS = [
    "a lighthouse at dusk, dramatic sky",
    "portrait of an elderly fisherman, weathered face, natural light",
    "a bustling tokyo street at night, neon signs, rain reflections",
    "a red fox in a snowy forest, wildlife photography",
    "an oil painting of a sunflower field, impressionist style",
    "a futuristic humanoid robot in a laboratory, highly detailed",
    "a plate of colourful macarons on white marble",
    "a mountain peak at sunrise, alpine glow, dramatic clouds",
]


@app.function(image=flux2_build_image, gpu="H200", secrets=[HF_SECRET],
              volumes={"/engines": engines, "/onnx": onnx_cache},
              memory=120_000, timeout=5400)
def capture_flux2_calibration(n: int = 8) -> str:
    """Encode the calibration prompts once and store the conditioning.

    Separate from the export because the two halves do not fit together: the
    encoder is 48 GB and the transformer 64.4 GB, and the FP8 export needs room for
    fake-quant on top of the transformer. Running them sequentially keeps each
    comfortably inside the card.

    Conditioning comes from `encode_prompt` -- the same function serving calls --
    so the quantiser is calibrated on the distribution it will actually see.
    Calibrating on anything else tunes the scales for the wrong inputs and reports
    nothing.
    """
    import json
    import pathlib
    import sys

    import torch

    sys.path.insert(0, "/root/inference")
    from flux2_pipelines import encode_prompt
    from transformers import AutoProcessor, Mistral3ForConditionalGeneration

    enc_dir = pathlib.Path("/engines") / ENCODERS2_DIR
    cfg = json.loads((enc_dir / "encode.json").read_text())

    encoder = Mistral3ForConditionalGeneration.from_pretrained(
        enc_dir / "text_encoder", torch_dtype=torch.bfloat16,
        local_files_only=True).to("cuda").eval()
    processor = AutoProcessor.from_pretrained(enc_dir / "tokenizer",
                                              local_files_only=True)

    contexts = []
    for i, prompt in enumerate(CALIB_PROMPTS[:n]):
        contexts.append(encode_prompt(encoder, processor, prompt, cfg).cpu())
        print(f"[calib2] {i + 1}/{min(n, len(CALIB_PROMPTS))} "
              f"{tuple(contexts[-1].shape)}", flush=True)

    out = pathlib.Path("/onnx") / "flux2-calibration.pt"
    # nosemgrep: trailofbits.python.pickles-in-pytorch.pickles-in-pytorch -- a plain tensor, read back with weights_only=True
    torch.save(torch.cat(contexts, dim=0), out)
    onnx_cache.commit()
    total = torch.cat(contexts, dim=0)
    print(f"[calib2] saved {tuple(total.shape)} to {out}", flush=True)
    return str(out)


def _flux2_calibration_loop(model, contexts, seq_len: int, height: int, width: int,
                            steps: int = 4, guidance: float = 4.0):
    """Replay real denoising through the transformer, for mtq.quantize.

    Real conditioning, the real scheduler, the real position ids and a real
    guidance value -- the quantiser's activation ranges come from the distribution
    serving produces, not from random noise that happens to have the right shape.
    """
    import sys

    import torch

    sys.path.insert(0, "/root/inference")
    from flux2_runtime import (
        FLUX2_PACKED_FEATURES,
        FLUX2_PIXELS_PER_TOKEN,
        Flux2FlowMatchScheduler,
        pack_latents,
        prepare_latent_ids,
        prepare_text_ids,
    )

    dev, dt = "cuda", torch.bfloat16
    img_ids = prepare_latent_ids(height, width, device=dev, dtype=dt)
    g = torch.full((1,), guidance, device=dev, dtype=dt)

    for i in range(contexts.shape[0]):
        context = contexts[i:i + 1].to(dev, dt)
        txt_ids = prepare_text_ids(context.shape[1], device=dev, dtype=dt)
        sched = Flux2FlowMatchScheduler()
        timesteps = sched.set_timesteps(steps, image_seq_len=seq_len)

        gen = torch.Generator(device=dev).manual_seed(1234 + i)
        latents = torch.randn((1, FLUX2_PACKED_FEATURES,
                               height // FLUX2_PIXELS_PER_TOKEN,
                               width // FLUX2_PIXELS_PER_TOKEN),
                              generator=gen, device=dev, dtype=dt)
        packed = pack_latents(latents)

        with torch.no_grad():
            for step, t in enumerate(timesteps):
                ts = (torch.as_tensor(t, dtype=torch.float32, device=dev)
                      / 1000.0).reshape(1).to(dt)
                v = model(hidden_states=packed, encoder_hidden_states=context,
                          timestep=ts, img_ids=img_ids, txt_ids=txt_ids,
                          guidance=g, return_dict=False)[0]
                packed = sched.step(v, step, packed).to(dt)
        print(f"[calib2]   replayed prompt {i + 1}/{contexts.shape[0]}", flush=True)



@app.function(image=flux2_build_image, volumes={"/onnx": onnx_cache},
              memory=64_000, cpu=8.0, timeout=3600)
def inspect_flux2_onnx(precision: str = "fp8", height: int = 512, width: int = 512,
                       repo: str = FLUX2_DEV_REPO) -> None:
    """Count Q/DQ nodes and their zero-point dtypes in the exported graph.

    Loaded with `load_external_data=False`: zero-points are tiny inline Constants
    and small initializers, so none of the 64 GB of weights needs to be read to
    answer this. That also happens to be the fix `convert_fp8_zero_points` needs --
    it currently materialises the whole model to rewrite a few hundred scalars.

    The question this answers is whether the graph is *uniformly* FP8. TensorRT
    refuses to build a strongly-typed network that mixes INT8 and FP8 quantisation,
    and the export produces INT8 Q/DQ by construction (that is the whole workaround)
    -- so any zero-point the rewrite failed to reach leaves the graph mixed, and the
    builder rejects it with an API usage error rather than anything that names the
    node.
    """
    import pathlib
    from collections import Counter

    import onnx

    onnx_dir = pathlib.Path("/onnx") / f"{repo.split('/')[-1]}-{height}x{width}-{precision}"
    path = onnx_dir / "transformer.onnx"
    print(f"[onnx2] {path} ({path.stat().st_size / 1e6:.1f} MB of graph proto)",
          flush=True)

    model = onnx.load(str(path), load_external_data=False)
    graph = model.graph
    ops = Counter(n.op_type for n in graph.node)
    print(f"[onnx2] {len(graph.node)} nodes; Q={ops['QuantizeLinear']} "
          f"DQ={ops['DequantizeLinear']} Cast={ops['Cast']}", flush=True)

    inits = {i.name: i for i in graph.initializer}
    consts = {n.output[0]: n for n in graph.node if n.op_type == "Constant"}
    producer = {out: n for n in graph.node for out in n.output}

    zp_types = Counter()
    offenders = []
    for node in graph.node:
        if node.op_type not in ("QuantizeLinear", "DequantizeLinear"):
            continue
        if len(node.input) < 3:
            zp_types["<implicit:uint8>"] += 1
            offenders.append((node.name, "implicit"))
            continue
        zp = node.input[2]
        if zp in inits:
            name = onnx.TensorProto.DataType.Name(inits[zp].data_type)
        elif zp in consts:
            name = onnx.TensorProto.DataType.Name(consts[zp].attribute[0].t.data_type)
        else:
            src = producer.get(zp)
            name = f"<computed:{src.op_type if src else '?'}>"
        zp_types[name] += 1
        if "FLOAT8" not in name:
            offenders.append((node.name, name))

    print(f"[onnx2] zero-point dtypes: {dict(zp_types)}", flush=True)

    # The scale's dtype decides what TensorRT thinks the quantisation is. FP8 Q/DQ
    # wants an FP32 (or FP16) scale; a bf16 one is the kind of detail that makes the
    # builder classify the node as something else entirely.
    scale_types = Counter()
    for node in graph.node:
        if node.op_type not in ("QuantizeLinear", "DequantizeLinear"):
            continue
        sc = node.input[1]
        if sc in inits:
            scale_types[onnx.TensorProto.DataType.Name(inits[sc].data_type)] += 1
        elif sc in consts:
            scale_types[onnx.TensorProto.DataType.Name(consts[sc].attribute[0].t.data_type)] += 1
        else:
            src = producer.get(sc)
            scale_types[f"<computed:{src.op_type if src else '?'}>"] += 1
    print(f"[onnx2] scale dtypes: {dict(scale_types)}", flush=True)
    if offenders:
        print(f"[onnx2] {len(offenders)} Q/DQ nodes are NOT FP8 -- these are what "
              f"make the graph mixed and the strongly-typed build fail:", flush=True)
        for name, kind in offenders[:15]:
            print(f"[onnx2]   {kind:24s} {name}", flush=True)
    else:
        print("[onnx2] OK every Q/DQ zero-point is FLOAT8E4M3FN -- the graph is "
              "uniformly FP8", flush=True)

    # A uniformly-FP8 set of Q/DQ nodes is not enough. TensorRT decides "INT8 mode"
    # from any INT8 tensor in the network, and the export produces INT8 by
    # construction -- convert_fp8_zero_points repoints Q/DQ *past* the exporter's
    # Cast-to-INT8 rather than removing it, so a Cast whose output is still consumed
    # leaves INT8 in the graph and the strongly-typed build fails with an API usage
    # error that names nothing.
    consumed = {i for n in graph.node for i in n.input}
    outputs = {o.name for o in graph.output}
    casts = Counter()
    live_int8 = []
    for node in graph.node:
        if node.op_type != "Cast":
            continue
        to = next((a.i for a in node.attribute if a.name == "to"), None)
        name = onnx.TensorProto.DataType.Name(to) if to is not None else "?"
        casts[name] += 1
        if name in ("INT8", "UINT8"):
            still_used = any(o in consumed or o in outputs for o in node.output)
            if still_used:
                live_int8.append(node.name)

    print(f"[onnx2] Cast targets: {dict(casts)}", flush=True)
    int8_inits = [i.name for i in graph.initializer
                  if onnx.TensorProto.DataType.Name(i.data_type) in ("INT8", "UINT8")]
    print(f"[onnx2] INT8/UINT8 initializers: {len(int8_inits)}", flush=True)
    if live_int8:
        print(f"[onnx2] {len(live_int8)} Cast-to-INT8 nodes are still CONSUMED -- "
              f"this is why the build reports INT8 mode:", flush=True)
        for name in live_int8[:10]:
            print(f"[onnx2]   {name}", flush=True)
    else:
        print("[onnx2] no live Cast-to-INT8 nodes", flush=True)


@app.function(image=flux2_build_image, gpu="L40S", volumes={"/onnx": onnx_cache},
              memory=300_000, cpu=16.0, timeout=7200)
def diag_flux2_parse(precision: str = "fp8", height: int = 512, width: int = 512,
                     repo: str = FLUX2_DEV_REPO) -> None:
    """Parse the ONNX into a TensorRT network and report what types it sees.

    The graph is uniformly FP8 by every ONNX-level measure -- FLOAT scales, E4M3
    zero-points, no INT8 casts or initializers -- and the same code path builds a
    strongly-typed FP8 plan from the tiny model. Yet the real build fails with
    "INT8 mode and FP8 mode aren't allowed to be enabled together", which names no
    layer. So stop asking the ONNX and ask the parser: walk the parsed network and
    find which layers actually carry INT8.

    No build, so this costs a parse rather than hours.
    """
    import pathlib
    from collections import Counter

    import tensorrt as trt

    onnx_dir = pathlib.Path("/onnx") / f"{repo.split('/')[-1]}-{height}x{width}-{precision}"
    path = onnx_dir / "transformer.onnx"

    logger = trt.Logger(trt.Logger.WARNING)
    builder = trt.Builder(logger)
    flags = 1 << int(trt.NetworkDefinitionCreationFlag.STRONGLY_TYPED)
    network = builder.create_network(flags)
    parser = trt.OnnxParser(network, logger)
    print(f"[parse2] parsing {path} ...", flush=True)
    if not parser.parse_from_file(str(path)):
        errs = "; ".join(str(parser.get_error(i)) for i in range(parser.num_errors))
        raise RuntimeError(f"parse failed: {errs}")
    print(f"[parse2] parsed {network.num_layers} layers, "
          f"{network.num_inputs} inputs, {network.num_outputs} outputs", flush=True)

    kinds = Counter()
    dtypes = Counter()
    int8_layers = []
    fp8_layers = []
    for i in range(network.num_layers):
        layer = network.get_layer(i)
        kinds[str(layer.type).rsplit(".", 1)[-1]] += 1
        for j in range(layer.num_outputs):
            t = layer.get_output(j)
            name = str(t.dtype).rsplit(".", 1)[-1]
            dtypes[name] += 1
            if name == "INT8":
                int8_layers.append((i, layer.name, str(layer.type)))
            elif name in ("FP8", "FP8E4M3"):
                fp8_layers.append(i)

    print(f"[parse2] layer types: {dict(kinds.most_common(12))}", flush=True)
    print(f"[parse2] output tensor dtypes: {dict(dtypes)}", flush=True)
    print(f"[parse2] FP8 output tensors: {len(fp8_layers)}", flush=True)
    print(f"[parse2] INT8 output tensors: {len(int8_layers)}", flush=True)
    for i, name, typ in int8_layers[:20]:
        print(f"[parse2]   layer {i:6d} {typ:28s} {name}", flush=True)
    if int8_layers:
        print("[parse2] ^ these are what put the network in INT8 mode alongside FP8",
              flush=True)
    else:
        print("[parse2] no INT8 tensors in the parsed network -- the conflict is not "
              "coming from the graph", flush=True)

    # Ask the builder itself. It failed fast last time, so this costs a config and
    # a few seconds rather than a build, and VERBOSE captures whatever TensorRT
    # says immediately before an error that names no layer.
    class _Collect(trt.ILogger):
        def __init__(self):
            trt.ILogger.__init__(self)
            self.lines: list[str] = []

        def log(self, severity, msg):
            self.lines.append(f"{severity}: {msg}")

    collect = _Collect()
    builder2 = trt.Builder(collect)
    network2 = builder2.create_network(flags)
    parser2 = trt.OnnxParser(network2, collect)
    parser2.parse_from_file(str(path))
    cfg = builder2.create_builder_config()
    cfg.set_memory_pool_limit(trt.MemoryPoolType.WORKSPACE, 8 << 30)
    cfg.profiling_verbosity = trt.ProfilingVerbosity.DETAILED

    print(f"[parse2] builder flags set by us: none (strongly typed). "
          f"INT8 flag reported as: {cfg.get_flag(trt.BuilderFlag.INT8)}", flush=True)
    for name in ("FP8", "BF16", "FP16", "INT8"):
        flag = getattr(trt.BuilderFlag, name, None)
        if flag is not None:
            print(f"[parse2]   BuilderFlag.{name} = {cfg.get_flag(flag)}", flush=True)

    profile = builder2.create_optimization_profile()
    for i in range(network2.num_inputs):
        t = network2.get_input(i)
        shape = tuple(t.shape)
        profile.set_shape(t.name, shape, shape, shape)
    cfg.add_optimization_profile(profile)

    print("[parse2] attempting the build to capture the error context ...", flush=True)
    result = builder2.build_serialized_network(network2, cfg)
    print(f"[parse2] build returned {'a plan' if result else 'None'}", flush=True)
    tail = [line for line in collect.lines
            if "INT8" in line or "FP8" in line or "Error" in line][-25:]
    for line in tail:
        print(f"[parse2] LOG {line[:220]}", flush=True)


# The same prompts score_flux uses for FLUX.1, so the CLIP numbers are comparable
# across catalogs -- and the same ones FP8 calibrates on.
#
# That overlap is a real weakness and it flatters the quantised variant: its
# activation ranges were tuned on exactly these prompts. FLUX.1 has it too, so the
# bf16-vs-FP8 delta is biased the same way in both and they remain comparable with
# each other. It should be fixed with a held-out set for both at once, not for one
# model in isolation, which would break the comparability it is meant to protect.
SCORE_PROMPTS = CALIB_PROMPTS


@app.function(image=flux2_build_image, gpu="H200", secrets=[HF_SECRET],
              volumes={"/engines": engines, "/cache/hf": hf_cache},
              memory=200_000, timeout=10800)
def score_flux2(variants: str = "bf16-flux2-dev,fp8-flux2-dev", steps: int = 28,
                height: int = 512, width: int = 512, seed: int = 1234,
                guidance: float = 4.0, prompts: int = 6) -> None:
    """Score each variant against the first, through the real serving backend.

    The same two metrics score_flux uses for FLUX.1, for the same reasons. CLIP
    score says whether the image still matches the prompt and is comparable across
    every catalog here because the metric is build_flow's. Mean pixel delta against
    the bf16 baseline says how far quantisation moved the picture - a variant can
    hold its CLIP score while producing a visibly different image, and for a
    precision comparison that drift is the thing being traded away.

    Images are written to the volume, because a CLIP score cannot tell a good image
    from a plausible-but-wrong one.
    """
    import base64
    import io
    import pathlib
    import statistics
    import sys

    import torch

    sys.path.insert(0, "/root/inference")
    sys.path.insert(0, "/root/pipelines")

    import numpy as np
    from flux2_pipelines import Flux2TensorRTBackend
    from PIL import Image
    from pipelines import Serving
    from schemas import GenerationParams, Variant
    from transformers import CLIPModel, CLIPProcessor

    ids = [v.strip() for v in variants.split(",") if v.strip()]
    todo = SCORE_PROMPTS[:prompts]
    backend = Flux2TensorRTBackend(pathlib.Path("/engines"), max_resident=1)
    outdir = pathlib.Path("/engines/_flux2-scores") / f"{width}x{height}"
    outdir.mkdir(parents=True, exist_ok=True)

    clip = CLIPModel.from_pretrained("openai/clip-vit-base-patch32").to("cuda").eval()
    proc = CLIPProcessor.from_pretrained("openai/clip-vit-base-patch32")

    def clip_sim(img, prompt):
        inputs = proc(text=[prompt], images=img, return_tensors="pt",
                      padding=True, truncation=True).to("cuda")
        with torch.no_grad():
            out = clip(**inputs)
        ie = out.image_embeds / out.image_embeds.norm(dim=-1, keepdim=True)
        te = out.text_embeds / out.text_embeds.norm(dim=-1, keepdim=True)
        return float((ie * te).sum(dim=-1).item())

    results, reference = {}, None
    for vid in ids:
        prec = "FP8" if vid.startswith("fp8") else "BF16"
        v = Variant(id=vid, label=vid, precision=prec, style="Base",
                    base="FLUX.2 [dev]", sizeGB=0.0, vramGB=0.0, stepsPerSec=0.0,
                    quality=0, defaultSteps=steps, blurb="scoring",
                    licence="FLUX Non-Commercial")
        serving = Serving(engine=vid, precision=prec.lower(), architecture="flux2")

        sims, images, denoise, vram, encode = [], [], [], [], []
        for i, prompt in enumerate(todo):
            params = GenerationParams(prompt=prompt, variant_id=vid, steps=steps,
                                      seed=seed + i, width=width, height=height,
                                      guidance=guidance)
            out = backend.generate(v, serving, params, lambda e: None)
            img = Image.open(io.BytesIO(
                base64.b64decode(out.image_url.split(",", 1)[1]))).convert("RGB")
            images.append(img)
            img.save(outdir / f"{vid}-{i:02d}.png")
            sims.append(clip_sim(img, prompt))
            denoise.append(out.denoise_ms)
            encode.append(out.text_encode_ms)
            vram.append(out.vram_peak_gb)
            print(f"[score2] {vid} {i + 1}/{len(todo)} clip={sims[-1]:.4f} "
                  f"denoise={out.denoise_ms}ms", flush=True)

        entry = {"clip": 100.0 * statistics.mean(sims), "vram_gb": max(vram),
                 "denoise_ms": statistics.median(denoise),
                 "encode_ms": statistics.median(encode), "images": images}
        if reference is None:
            reference, entry["pixel_delta"] = entry, 0.0
        else:
            entry["pixel_delta"] = statistics.mean(
                float(np.abs(np.asarray(a, dtype=np.float32)
                             - np.asarray(b, dtype=np.float32)).mean())
                for a, b in zip(entry["images"], reference["images"]))
        results[vid] = entry
        backend._cache.clear()
        backend._free()
        torch.cuda.empty_cache()
        engines.commit()

    ref_clip = results[ids[0]]["clip"]
    print(f"\n[score2] {len(todo)} prompts at {width}x{height}, {steps} steps, "
          f"guidance {guidance}", flush=True)
    print(f"[score2] {'variant':18s} {'CLIP':>7s} {'quality':>8s} {'pixel':>7s} "
          f"{'denoise':>9s} {'steps/s':>8s} {'VRAM':>8s}", flush=True)
    for vid in ids:
        r = results[vid]
        # The same 0-100 rescale build_flow applies to SDXL, so a FLUX.2 quality
        # number means what an SDXL or FLUX.1 one means.
        quality = min(100, round(100.0 * r["clip"] / ref_clip)) if ref_clip else 0
        sps = steps / (r["denoise_ms"] / 1000.0) if r["denoise_ms"] else 0.0
        print(f"[score2] {vid:18s} {r['clip']:7.2f} {quality:8d} {r['pixel_delta']:7.2f} "
              f"{r['denoise_ms']:8.0f}ms {sps:8.2f} {r['vram_gb']:7.1f}G", flush=True)
    print(f"[score2] images written to {outdir}", flush=True)
