/**
 * Request and response schemas.
 *
 * These are the single source of truth twice over: they validate at runtime and
 * they generate the OpenAPI document (lib/api/openapi.ts). Nothing about the
 * published contract is hand-written, so it cannot drift from what the server
 * actually accepts.
 *
 * Bounds mirror `inference/schemas.py::GenerationParams`. Keep them in step; a
 * value this layer accepts and the backend rejects becomes a 502 instead of a
 * clean 400.
 */

import { z } from "zod";

import { ASPECT_IDS } from "@/lib/aspects";
import { MODE_IDS } from "@/lib/pricing/config";
import { VIDEO_FORMAT_IDS, VIDEO_MODE_IDS } from "@/lib/pricing/video";
import { PRESET_IDS } from "@/lib/video/presets";

export const GENERATION_STATUSES = [
  "queued",
  "running",
  "succeeded",
  "failed",
  "canceled",
] as const;

/* ------------------------------------------------------------- requests -- */

export const createGenerationBody = z
  .object({
    prompt: z.string().min(1).max(2000).meta({
      description: "Text prompt to render.",
      example: "a lighthouse at dusk, dramatic sky",
    }),
    variantId: z.string().min(1).meta({
      description: "Which precision x style engine to run. See GET /v1/variants.",
      example: "fp16-base",
    }),
    negativePrompt: z.string().max(2000).default(""),
    steps: z.int().min(1).max(60).default(30),
    guidance: z.number().min(0).max(20).default(6.5),
    seed: z.int().min(0).max(2_147_483_647).default(0).meta({
      description: "Fixed seed for reproducible output. 0 means pick one.",
    }),
    width: z.int().min(256).max(1024).default(1024),
    height: z.int().min(256).max(1024).default(1024),
  })
  .meta({ id: "CreateGenerationRequest" });

/**
 * The studio's request: a creator mode and a batch, not an engine and steps.
 * Not part of the public API (it is served under /api/studio, not /v1), so it
 * can follow the product rather than a published contract.
 */
export const studioGenerationBody = z.object({
  prompt: z.string().min(1).max(2000),
  mode: z.enum(MODE_IDS).default("fast"),
  negativePrompt: z.string().max(2000).default(""),
  guidance: z.number().min(0).max(20).default(6.5),
  seed: z.int().min(0).max(2_147_483_647).default(0),
  n: z.int().min(1).max(8).default(4),
  aspect: z.enum(ASPECT_IDS).default("1:1"),
});

/** The part of a start image to use, as fractions of its width and height. */
export const cropBox = z
  .object({
    x: z.number().min(0).max(1),
    y: z.number().min(0).max(1),
    width: z.number().gt(0).max(1),
    height: z.number().gt(0).max(1),
  })
  .refine((box) => box.x + box.width <= 1.000001 && box.y + box.height <= 1.000001, {
    message: "The crop must lie inside the image.",
  })
  .meta({ id: "CropBox", description: "Fractions of the start image's width and height." });

/** A clip: from a prompt, or from a start image and a prompt describing the motion (docs/video-launch-prompt.md, 7.3). */
export const createVideoBody = z
  .object({
    prompt: z.string().trim().min(1).max(2000).meta({
      description: "What to make, or with a start image, how it should move.",
      example: "A slow push-in on a lone lighthouse at blue hour, its beam sweeping the dark sky, one continuous shot.",
    }),
    mode: z.enum(VIDEO_MODE_IDS).default("cinema").meta({ description: "quick (Wan 2.2 TI2V-5B) or cinema (Wan 2.2 A14B)." }),
    format: z.enum(VIDEO_FORMAT_IDS).default("16:9"),
    preset: z.enum(PRESET_IDS).nullable().default(null).meta({ description: "A camera move to start the prompt with. See GET /v1/videos/presets." }),
    seed: z.int().min(0).max(2_147_483_647).default(0).meta({ description: "0 picks one, recorded on the job." }),
    image: z
      .union([z.object({ generationId: z.string().min(1) }), z.object({ uploadId: z.string().min(1) })])
      .optional()
      .meta({ description: "Start from a finished image of yours, or an approved upload." }),
    crop: cropBox.optional(),
  })
  .meta({ id: "CreateVideoBody" });

export const beginUploadBody = z
  .object({
    contentType: z.enum(["image/jpeg", "image/png", "image/webp"]).meta({ description: "The type you will PUT; the upload URL accepts that type and no other." }),
  })
  .meta({ id: "BeginUploadBody" });

export const listVideosQuery = z
  .object({
    limit: z.coerce.number().int().min(1).max(100).default(20),
    offset: z.coerce.number().int().min(0).default(0),
    status: z.enum(GENERATION_STATUSES).optional(),
  })
  .meta({ id: "ListVideosQuery" });

export const listGenerationsQuery = z
  .object({
    limit: z.coerce.number().int().min(1).max(100).default(20),
    offset: z.coerce.number().int().min(0).default(0),
    status: z.enum(GENERATION_STATUSES).optional(),
    variantId: z.string().min(1).optional(),
    sort: z.literal("created_at").default("created_at"),
    order: z.enum(["asc", "desc"]).default("desc"),
  })
  .meta({ id: "ListGenerationsQuery" });

export const createKeyBody = z
  .object({
    name: z.string().min(1).max(64).meta({
      description: "Label shown in the console, so you can tell keys apart.",
      example: "production",
    }),
  })
  .meta({ id: "CreateApiKeyRequest" });

export const usageQuery = z
  .object({
    days: z.coerce.number().int().min(1).max(90).default(30),
  })
  .meta({ id: "UsageQuery" });

/* ------------------------------------------------------------ responses -- */

export const metricsSchema = z
  .object({
    cold: z.boolean().meta({ description: "Engine had to be loaded for this run." }),
    latencyMs: z.object({
      coldLoad: z.number(),
      denoise: z.number(),
      vaeDecode: z.number(),
      total: z.number(),
    }),
    throughputStepsPerSec: z.number(),
    vramPeakGB: z.number(),
  })
  .meta({ id: "GenerationMetrics" });

export const generationSchema = z
  .object({
    id: z.string(),
    status: z.enum(GENERATION_STATUSES),
    variantId: z.string(),
    prompt: z.string(),
    negativePrompt: z.string(),
    steps: z.int(),
    guidance: z.number(),
    seed: z.int(),
    width: z.int(),
    height: z.int(),
    mode: z.enum(MODE_IDS).nullable().meta({
      description: "The creator mode this was charged as, or null when priced by steps beyond every mode.",
    }),
    priceMicros: z.int().meta({
      description:
        "What it cost, in millionths of a US dollar, debited when queued. Refunded in full if the job fails or is canceled.",
      example: 1400,
    }),
    sourceId: z.string().nullable().meta({
      description: "The image this one is an Upscale 2x of, or null for a generation from a prompt.",
    }),
    imageUrl: z.string().nullable().meta({
      description: "Base64 data URL of the image. Null until the job succeeds.",
    }),
    metrics: metricsSchema.nullable(),
    error: z.string().nullable(),
    createdAt: z.string(),
    startedAt: z.string().nullable(),
    completedAt: z.string().nullable(),
  })
  .meta({ id: "Generation" });

const signedUrlSchema = z
  .object({
    url: z.string().meta({ description: "A signed URL; fetch the job again for a fresh one once it expires." }),
    expiresAt: z.string(),
  })
  .meta({ id: "SignedUrl" });

export const videoMetricsSchema = z
  .object({
    cold: z.boolean().meta({ description: "The GPU had to wake for this clip." }),
    coldStartSeconds: z.number(),
    gpuSeconds: z.number().meta({ description: "How long the clip held the GPU: what it cost us to make." }),
    renderSeconds: z.number(),
  })
  .meta({ id: "VideoMetrics" });

export const videoSchema = z
  .object({
    id: z.string(),
    status: z.enum(GENERATION_STATUSES),
    mode: z.enum(VIDEO_MODE_IDS),
    model: z.string().nullable(),
    task: z.enum(["t2v", "i2v"]).meta({ description: "From a prompt (t2v) or from a start image (i2v)." }),
    format: z.enum(VIDEO_FORMAT_IDS),
    width: z.int(),
    height: z.int(),
    frames: z.int(),
    fps: z.int(),
    seconds: z.number().nullable(),
    prompt: z.string().meta({ description: "What the engine was given, the camera preset's sentence included." }),
    preset: z.string().nullable(),
    seed: z.int().meta({
      description: "Makes the clip again, though not bit-identically: the engine is not reproducible across GPU containers.",
    }),
    priceMicros: z.int().meta({
      description: "What it cost, in millionths of a US dollar, debited when queued. Refunded in full if it fails or is withheld.",
    }),
    sourceId: z.string().nullable(),
    uploadId: z.string().nullable(),
    crop: cropBox.nullable().meta({ description: "The part of the start image used, when it was not the whole of it." }),
    video: signedUrlSchema.nullable().meta({ description: "The MP4, silent. Null until the job succeeds." }),
    poster: signedUrlSchema.nullable(),
    metrics: videoMetricsSchema.nullable(),
    error: z.string().nullable(),
    estimate: z.object({ renderSeconds: z.number(), coldStartSeconds: z.number() }).nullable(),
    createdAt: z.string(),
    startedAt: z.string().nullable(),
    completedAt: z.string().nullable(),
  })
  .meta({ id: "Video" });

export const cameraPresetSchema = z
  .object({ id: z.string(), name: z.string(), line: z.string(), template: z.string() })
  .meta({ id: "CameraPreset" });

export const variantSchema = z
  .object({
    id: z.string(),
    label: z.string(),
    precision: z.enum(["FP16", "INT8", "FP8"]),
    style: z.enum(["Base", "LoRA"]),
    base: z.string(),
    loraName: z.string().nullish(),
    sizeGB: z.number(),
    vramGB: z.number(),
    stepsPerSec: z.number(),
    quality: z.number(),
    defaultSteps: z.int(),
    blurb: z.string(),
    licence: z.string(),
  })
  .meta({ id: "Variant" });

export const apiKeySchema = z
  .object({
    id: z.string(),
    name: z.string(),
    prefix: z.string().meta({ description: "First characters, to identify the key." }),
    createdAt: z.string(),
    lastUsedAt: z.string().nullable(),
    revokedAt: z.string().nullable(),
  })
  .meta({ id: "ApiKey" });

export const createdApiKeySchema = apiKeySchema
  .extend({
    key: z.string().meta({
      description:
        "The secret, returned exactly once. It is not recoverable afterwards.",
      example: "fd_live_xxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxx",
    }),
  })
  .meta({ id: "CreatedApiKey" });

export const usageSchema = z
  .object({
    windowDays: z.int(),
    totalRequests: z.int(),
    errorRequests: z.int(),
    generationsThisMonth: z.int(),
    monthlyQuota: z.int(),
    byDay: z.array(
      z.object({ day: z.string(), requests: z.int(), errors: z.int() }),
    ),
    recent: z.array(
      z.object({
        route: z.string(),
        method: z.string(),
        status: z.int(),
        durationMs: z.int(),
        createdAt: z.string(),
      }),
    ),
  })
  .meta({ id: "Usage" });

export const errorSchema = z
  .object({
    error: z.object({
      code: z.enum([
        "invalid_request",
        "unauthorized",
        "forbidden",
        "not_found",
        "conflict",
        "rate_limited",
        "quota_exceeded",
        "upstream_error",
        "internal_error",
      ]),
      message: z.string(),
      details: z.unknown().optional(),
      requestId: z.string(),
    }),
  })
  .meta({ id: "Error" });

export function paginated<T extends z.ZodType>(item: T, id: string) {
  return z
    .object({
      data: z.array(item),
      pagination: z.object({
        total: z.int(),
        limit: z.int(),
        offset: z.int(),
        hasMore: z.boolean(),
      }),
    })
    .meta({ id });
}

export const generationListSchema = paginated(generationSchema, "GenerationList");
