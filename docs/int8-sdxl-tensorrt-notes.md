# INT8 SDXL on our custom TensorRT pipeline — what broke, and why

> **Internal engineering note.** These issues were **self-inflicted**: this repo builds its
> own quantize → ONNX → TensorRT path (`pipelines/build_engines.py`) instead of using
> NVIDIA's `Model-Optimizer` `examples/diffusers/quantization/quantize.py`, which already
> handles INT8 SDXL correctly. **Nothing here is an upstream bug** — an earlier draft of this
> file framed it as a TensorRT/PyTorch/ModelOpt contribution; that framing was wrong (see
> "Reality check" below). Kept as a record of our fixes. Numbers: SDXL 1.0, L40S (Ada),
> TensorRT 10.3, ModelOpt 0.23, torch 2.4.1, opset 20.

## Reality check (why this is not an upstream contribution)

- **NVIDIA's official recipe already works and is strongly-typed.** Their
  `ONNX-TRT-Deployment.md` builds INT8 SDXL with
  `trtexec --stronglyTyped --builderOptimizationLevel=4`, and `quantize.py` exposes
  `--model-dtype` / `--trt-high-precision-dtype` to keep the exported graph type-consistent.
  No LayerNorm/dtype problems on their path.
- **`torch.onnx` is not at fault.** A bare fp16 `nn.LayerNorm` exports cleanly
  (input=fp16, scale=fp16, onnxruntime loads it) at opset 17/18/20. The mixed-type
  LayerNorm we hit came from **our** ModelOpt-Q/DQ + naive export combination (a
  DequantizeLinear feeding the norm made its input fp32 while the scale stayed fp16), not
  from PyTorch.
- **The "weakly-typed is faster" result is an artifact of our pipeline.** Our strongly-typed
  path was slow only because we bolted on an fp32 LayerNorm rewrite to force type
  consistency, and that rewrite broke INT8 fusion. NVIDIA's strongly-typed path avoids the
  rewrite, so it stays fast. Weakly-typed happened to be the easiest correct build **for our
  hand-rolled export** — it is not a general improvement over the official recipe.

**If starting fresh, prefer NVIDIA's `quantize.py` pipeline.** The notes below only matter if
you keep the custom `build_engines.py` path.

## The two fixes that made our custom path correct + fast

### 1. Serving: cast every input to its binding dtype (`inference/trt_runtime.py`)

This was the actual cause of the black (NaN) image, and it is a **general TRT-integration
bug, independent of the build**. Diffusers' Euler `scale_model_input` divides fp16 latents by
an fp32 `sigma` and `step()` mixes fp16 latents with fp32 tensors, so from **step 1** the
`sample` tensor is fp32. Binding an fp32 tensor to the UNet's fp16 `sample` binding makes TRT
reinterpret the raw bytes → NaN, from step 1 only (step 0 is fine). Our FP16 engine built
weakly-typed with fp32-tolerant bindings and silently swallowed it, which is why the bug
looked INT8-specific.

```python
want = torch_dtype(engine.get_tensor_dtype(name))
t = feeds[name].to(want).contiguous()
context.set_input_shape(name, tuple(t.shape))
context.set_tensor_address(name, t.data_ptr())
```

Also allocate **outputs** from `engine.get_tensor_dtype` / `context.get_tensor_shape`. The
UNet's `noise_pred` output is fp32; a diagnostic that assumed `empty_like(sample)` (fp16)
read it back as garbage and reported a **false NaN** — which sent us chasing non-existent
engine bugs for a long time. (Biggest single time sink of the whole investigation.)

### 2. Build: weakly-typed INT8 for our export (`pipelines/build_engines.py`)

Because our export produces a mixed-type LayerNorm (see Reality check), a strongly-typed
build only parses after an fp32 norm rewrite that kills INT8 fusion (~3× slower than fp16;
TRT logs `setComputePrecision ignored for strongly typed network`). For the custom path,
build weakly-typed instead — TRT reads the Q/DQ scales, keeps INT8 tensor-core tactics, and
auto-casts the mixed LayerNorm:

```python
network = builder.create_network(0)          # not STRONGLY_TYPED
config.set_flag(trt.BuilderFlag.INT8)        # honour Q/DQ + INT8 tactics
config.set_flag(trt.BuilderFlag.FP16)        # non-quantised layers run fp16
config.builder_optimization_level = 3
```

FP8 still needs strongly-typed (no weakly-typed FP8 path) and hence the norm rewrite.

## Result (SDXL 1.0, 1024², 30 steps, L40S, warm)

| Variant | Denoise | Throughput | VRAM |
|---|---|---|---|
| FP16 | 2436 ms | 12.3 steps/s | 12.58 GB |
| INT8 (weakly-typed, fixed) | **1663 ms** | **18.0 steps/s** | **10.35 GB** |

Correct images; 1.46× faster, −18% VRAM.

## Red herrings ruled out by measurement

fp16 activation overflow (max 854), attention-score overflow (max 482), zero/bad quantizer
scales (1498 clean), `do_constant_folding` breaking the graph (ORT ran it), opt-level-3
fusion (final engine is opt 3), cross-device engine portability. See
`pipelines/tests/test_quant_logic.py` and the `diag_*` functions in `serverless/modal_build.py`.
