/**
 * A static snapshot of the engine catalog.
 *
 * The landing page is the first thing anyone sees, and it rendered nothing at
 * all where the models should be whenever the inference service was
 * unreachable -- which includes every moment the GPU is scaled down or stopped.
 * A marketing page going blank because a GPU is asleep is the wrong tradeoff.
 * The catalog only changes when the service redeploys, so it is perfectly good
 * static content.
 *
 * The live service is still preferred; this is only the fallback. Regenerate
 * with scripts/catalog.py. These are the service's own published figures, not
 * measurements taken here.
 */

import type { InferenceVariant } from "@/lib/api/inference";

export const FALLBACK_VARIANTS: InferenceVariant[] = [
  {
    id: "fp16-base",
    label: "FP16 - Base",
    precision: "FP16",
    style: "Base",
    base: "SDXL 1.0",
    loraName: null,
    sizeGB: 13.0,
    vramGB: 12.4,
    stepsPerSec: 12.3,
    quality: 100,
    defaultSteps: 30,
    blurb: "Reference quality. The baseline every variant is measured against.",
    licence: "CreativeML OpenRAIL++-M",
  },
  {
    id: "int8-base",
    label: "INT8 - Base",
    precision: "INT8",
    style: "Base",
    base: "SDXL 1.0",
    loraName: null,
    sizeGB: 7.1,
    vramGB: 10.6,
    stepsPerSec: 16.5,
    quality: 99,
    defaultSteps: 30,
    blurb:
      "TensorRT INT8 with SmoothQuant. Keeps FP16's prompt adherence, ~1.4x faster, ~45% lighter.",
    licence: "CreativeML OpenRAIL++-M",
  },
  {
    id: "fp8-base",
    label: "FP8 - Base",
    precision: "FP8",
    style: "Base",
    base: "SDXL 1.0",
    loraName: null,
    sizeGB: 6.6,
    vramGB: 9.6,
    stepsPerSec: 16.4,
    quality: 92,
    defaultSteps: 28,
    blurb: "TensorRT FP8 on Ada/Hopper. Fits comfortably, fastest base.",
    licence: "CreativeML OpenRAIL++-M",
  },
  {
    id: "fp16-lora",
    label: "FP16 - LoRA",
    precision: "FP16",
    style: "LoRA",
    base: "SDXL 1.0",
    loraName: "Neon Atlas",
    sizeGB: 13.2,
    vramGB: 18.7,
    stepsPerSec: 7.6,
    quality: 97,
    defaultSteps: 30,
    blurb:
      "Custom DreamBooth-LoRA fused into an FP16 engine. Signature look, full fidelity.",
    licence: "OpenRAIL++-M + LoRA (CC-BY)",
  },
  {
    id: "fp8-lora",
    label: "FP8 - LoRA",
    precision: "FP8",
    style: "LoRA",
    base: "SDXL 1.0",
    loraName: "Neon Atlas",
    sizeGB: 6.8,
    vramGB: 9.9,
    stepsPerSec: 15.8,
    quality: 90,
    defaultSteps: 28,
    blurb:
      "The LoRA style fused into an FP8 engine. The cheapest way to ship the brand look.",
    licence: "OpenRAIL++-M + LoRA (CC-BY)",
  },
  {
    id: "bf16-schnell",
    label: "BF16 - Base",
    precision: "BF16",
    style: "Base",
    base: "FLUX.1 [schnell]",
    loraName: null,
    sizeGB: 24.0,
    vramGB: 35.9,
    stepsPerSec: 2.5,
    quality: 100,
    defaultSteps: 4,
    blurb:
      "Reference FLUX.1-schnell. Four steps, no classifier-free guidance -- the baseline the FP8 engine is measured against.",
    licence: "Apache-2.0",
  },
  {
    id: "fp8-schnell",
    label: "FP8 - Base",
    precision: "FP8",
    style: "Base",
    base: "FLUX.1 [schnell]",
    loraName: null,
    sizeGB: 0.0,
    vramGB: 0.0,
    stepsPerSec: 0.0,
    quality: 0,
    defaultSteps: 4,
    blurb:
      "FLUX.1-schnell quantised to FP8 on Ada tensor cores. Guidance is ignored: the model is guidance-distilled.",
    licence: "Apache-2.0",
  },
  {
    id: "bf16-flux2-dev",
    label: "BF16 - Base",
    precision: "BF16",
    style: "Base",
    base: "FLUX.2 [dev]",
    loraName: null,
    sizeGB: 64.7,
    vramGB: 107.6,
    stepsPerSec: 6.5,
    quality: 100,
    defaultSteps: 28,
    blurb:
      "FLUX.2 [dev], the 32B open-weight flagship. Guidance-embedded and not step-distilled -- the baseline the FP8 engine is measured against.",
    licence: "FLUX Non-Commercial",
  },
  {
    id: "fp8-flux2-dev",
    label: "FP8 - Base",
    precision: "FP8",
    style: "Base",
    base: "FLUX.2 [dev]",
    loraName: null,
    sizeGB: 33.2,
    vramGB: 79.1,
    stepsPerSec: 8.8,
    quality: 100,
    defaultSteps: 28,
    blurb:
      "FLUX.2 [dev] quantised to FP8 on Hopper tensor cores. Half the plan, a quarter less VRAM, and 1.35x faster than bf16 at the same CLIP score.",
    licence: "FLUX Non-Commercial",
  },
];
