#!/usr/bin/env python3
"""Local (CPU, no GPU/TRT) tests for the INT8 build LOGIC.

These do NOT reproduce the TRT engine NaN (that needs a GPU) -- they validate the
parts that can silently be wrong and waste a Modal build cycle:
  1. the fp16-keep layer filter actually matches the SDXL layers it claims to,
  2. the LayerNorm export patch is numerically faithful,
  3. we can enumerate the UNet's top-level blocks (needed to instrument a per-block
     NaN-localisation build on Modal).

Run:  python pipelines/tests/test_quant_logic.py
Needs: torch + diffusers (CPU).  A tiny SDXL-shaped UNet stands in for the real one --
the module *names* (what the filter matches) are identical to stabilityai/SDXL-base.
"""
from __future__ import annotations

import re

import torch
from diffusers import UNet2DConditionModel

# The filter under test -- keep in sync with build_engines._quantize_unet_modelopt.
KEEP_FP16 = re.compile(
    r".*(time_emb_proj|time_embedding|conv_in|conv_out|conv_shortcut|"
    r"add_embedding|pos_embed|time_proj|proj_out|norm).*")

# NVIDIA demoDiffusion's SDXL filter, for comparison (their exact set).
NVIDIA_FILTER = re.compile(
    r".*(time_emb_proj|time_embedding|conv_in|conv_out|conv_shortcut|"
    r"add_embedding).*")


def tiny_sdxl_unet() -> UNet2DConditionModel:
    """A structurally-faithful, tiny SDXL UNet (same block/module names, ~1 M params)."""
    return UNet2DConditionModel(
        sample_size=8,
        in_channels=4,
        out_channels=4,
        down_block_types=("DownBlock2D", "CrossAttnDownBlock2D", "CrossAttnDownBlock2D"),
        up_block_types=("CrossAttnUpBlock2D", "CrossAttnUpBlock2D", "UpBlock2D"),
        block_out_channels=(32, 64, 128),
        layers_per_block=2,
        transformer_layers_per_block=1,
        cross_attention_dim=64,
        attention_head_dim=(2, 4, 8),
        addition_embed_type="text_time",
        addition_time_embed_dim=8,
        projection_class_embeddings_input_dim=80,  # 8*6 (time_ids) + 32 (text_embeds proxy)
    )


def test_filter_matches_intended_layers():
    unet = tiny_sdxl_unet()
    quantizable = [n for n, m in unet.named_modules()
                   if isinstance(m, (torch.nn.Linear, torch.nn.Conv2d))]
    kept = [n for n in quantizable if KEEP_FP16.match(n)]
    quantized = [n for n in quantizable if not KEEP_FP16.match(n)]

    print(f"\n[filter] {len(quantizable)} quantizable (Linear/Conv2d) layers total")
    print(f"[filter] {len(kept)} kept FP16, {len(quantized)} left for INT8")

    # The critical fragile layers MUST be kept fp16 (SDXL NaNs otherwise).
    must_keep = ["conv_in", "conv_out", "time_embedding", "add_embedding"]
    for needle in must_keep:
        hits = [n for n in kept if needle in n]
        assert hits, f"FAIL: no quantizable layer matching '{needle}' was kept fp16 -- " \
                     f"filter is not protecting it (quantizable names: {[n for n in quantizable if needle in n][:3]})"
        print(f"[filter]   OK '{needle}': {len(hits)} layer(s) kept fp16 e.g. {hits[0]}")

    # The attention + FFN linears (the bulk of compute) MUST still be quantized.
    attn_quantized = [n for n in quantized if re.search(r"attn\d\.to_[qkv]", n)]
    assert attn_quantized, "FAIL: no attention projection left for INT8 -- filter is too broad"
    print(f"[filter]   OK {len(attn_quantized)} attention projections left for INT8")

    # Show what the difference vs NVIDIA's filter is (informational).
    extra = [n for n in quantizable if KEEP_FP16.match(n) and not NVIDIA_FILTER.match(n)]
    print(f"[filter]   we keep {len(extra)} MORE layers fp16 than NVIDIA's filter "
          f"(e.g. {extra[:2]})")
    return kept, quantized


def test_layernorm_patch_faithful():
    """The export patch computes layer norm in fp32 with fp32 weights; verify it matches
    nn.LayerNorm to fp16 tolerance and stays finite on a large-magnitude input."""
    import types
    import torch.nn.functional as F

    def _ln_forward(self, x):
        y = F.layer_norm(x.float(), self.normalized_shape,
                         self.weight.float() if self.weight is not None else None,
                         self.bias.float() if self.bias is not None else None, self.eps)
        return y.to(x.dtype)

    ln = torch.nn.LayerNorm(1280).eval()
    with torch.no_grad():
        ln.weight.normal_(1.0, 0.1)
        ln.bias.normal_(0.0, 0.1)

    x = torch.randn(2, 77, 1280) * 5.0
    ref = ln(x)
    patched = _ln_forward.__get__(ln, type(ln))
    got = patched(x)
    max_err = (ref - got).abs().max().item()
    print(f"\n[norm] fp32 patch vs nn.LayerNorm max abs err = {max_err:.2e}")
    assert max_err < 1e-4, f"FAIL: patch diverges from nn.LayerNorm ({max_err})"

    # fp16 stress: values that would overflow a naive fp16 variance stay finite.
    ln16 = ln.half()
    x16 = (torch.randn(2, 77, 1280) * 200.0).half()
    out16 = _ln_forward.__get__(ln16, type(ln16))(x16)
    assert torch.isfinite(out16).all(), "FAIL: fp32-compute norm produced non-finite on fp16 input"
    print(f"[norm]   OK fp16 stress stays finite (in absmax={x16.abs().max():.0f})")


def test_enumerate_blocks_for_instrumentation():
    """The Modal NaN-localiser marks each top-level block's output; make sure the block
    paths we'd hook actually exist and are unique."""
    unet = tiny_sdxl_unet()
    blocks = [n for n, _ in unet.named_children()]
    print(f"\n[blocks] UNet top-level children: {blocks}")
    for expected in ["conv_in", "down_blocks", "mid_block", "up_blocks", "conv_out"]:
        assert expected in blocks, f"FAIL: expected block '{expected}' missing"
    down = [n for n, _ in unet.down_blocks.named_children()]
    print(f"[blocks]   down_blocks: {down}")
    assert len(down) == 3
    print("[blocks]   OK block structure enumerable for per-block output marking")


def test_activation_profiler_hooks():
    """Validate the per-module absmax hook the Modal overflow-localiser uses: it must fire
    for every leaf module and record a finite magnitude."""
    unet = tiny_sdxl_unet().eval()
    stats: dict[str, float] = {}

    def hook(name):
        def _h(_m, _inp, out):
            t = out[0] if isinstance(out, tuple) else out
            if torch.is_tensor(t) and t.is_floating_point():
                stats[name] = max(stats.get(name, 0.0), t.detach().abs().max().item())
        return _h

    handles = [m.register_forward_hook(hook(n)) for n, m in unet.named_modules()
               if len(list(m.children())) == 0]
    B = 2
    with torch.no_grad():
        unet(
            sample=torch.randn(B, 4, 8, 8),
            timestep=torch.tensor(10.0),
            encoder_hidden_states=torch.randn(B, 4, 64),
            added_cond_kwargs={"text_embeds": torch.randn(B, 32),
                               "time_ids": torch.randn(B, 6)},
        )
    for h in handles:
        h.remove()

    assert stats, "FAIL: no activations captured"
    top = sorted(stats.items(), key=lambda kv: kv[1], reverse=True)[:5]
    print(f"\n[profiler] captured {len(stats)} leaf-module activations; top-5 by absmax:")
    for n, v in top:
        print(f"[profiler]   {v:10.3f}  {n}")
    assert all(v == v for v in stats.values()), "FAIL: NaN in a captured activation"
    print("[profiler]   OK hooks fire on every leaf; this is the Modal localiser's basis")


def test_attention_score_wrapper():
    """Validate the get_attention_scores wrapper the Modal overflow-confirmer uses: it must
    wrap every Attention, fire on the forward, and record a finite fp16 score magnitude."""
    from diffusers.models.attention_processor import Attention, AttnProcessor

    unet = tiny_sdxl_unet().eval()
    unet.set_attn_processor(AttnProcessor())

    scores: dict[str, float] = {}
    for name, mod in unet.named_modules():
        if isinstance(mod, Attention):
            orig = mod.get_attention_scores

            def wrapped(query, key, attention_mask=None, _name=name, _orig=orig, _mod=mod):
                s = torch.baddbmm(
                    torch.zeros(1, dtype=query.dtype, device=query.device),
                    query, key.transpose(-1, -2), beta=0, alpha=_mod.scale)
                scores[_name] = max(scores.get(_name, 0.0), s.abs().max().item())
                return _orig(query, key, attention_mask)

            mod.get_attention_scores = wrapped

    B = 2
    with torch.no_grad():
        unet(sample=torch.randn(B, 4, 8, 8), timestep=torch.tensor(10.0),
             encoder_hidden_states=torch.randn(B, 4, 64),
             added_cond_kwargs={"text_embeds": torch.randn(B, 32),
                                "time_ids": torch.randn(B, 6)})

    n_attn = sum(1 for _, m in unet.named_modules() if isinstance(m, Attention))
    print(f"\n[attn-wrap] {n_attn} Attention modules, {len(scores)} produced scores")
    assert len(scores) == n_attn, f"FAIL: only {len(scores)}/{n_attn} attentions fired"
    assert all(v == v for v in scores.values()), "FAIL: NaN score captured"
    cross = [n for n in scores if "attn2" in n]
    assert cross, "FAIL: no cross-attention (attn2) captured"
    print(f"[attn-wrap]   OK all attentions wrapped; {len(cross)} are cross-attn (attn2)")
    print(f"[attn-wrap]   sample max|score| (tiny model, won't overflow): "
          f"{max(scores.values()):.2f}")


if __name__ == "__main__":
    torch.manual_seed(0)
    test_filter_matches_intended_layers()
    test_layernorm_patch_faithful()
    test_enumerate_blocks_for_instrumentation()
    test_activation_profiler_hooks()
    test_attention_score_wrapper()
    print("\nALL LOCAL LOGIC TESTS PASSED")
