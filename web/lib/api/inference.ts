/**
 * Client for the FastAPI inference service (inference/main.py), usually running
 * on Modal.
 *
 * This is the only place that talks to the GPU. It is server-side only: the
 * backend has no authentication of its own, so its URL must never reach the
 * browser. Public access is gated by this API's keys, not by the backend.
 *
 * We call the OpenAI-shaped `/v1/images/generations` rather than the SSE
 * `/generate`, because a job worker wants one response, not a stream.
 */

import { upstreamError } from "./errors";
import type { GenerationMetrics } from "@/lib/db/schema";

/** Generous: one warm L40S serializes generations, so a queued job waits. */
const GENERATE_TIMEOUT_MS = 120_000;
const CATALOG_TIMEOUT_MS = 10_000;

function baseUrl(): string {
  const url = process.env.INFERENCE_URL;
  if (!url) throw upstreamError("Inference backend is not configured.");
  return url.replace(/\/$/, "");
}

function headers(): Record<string, string> {
  const token = process.env.INFERENCE_TOKEN;
  return {
    "Content-Type": "application/json",
    ...(token ? { Authorization: `Bearer ${token}` } : {}),
  };
}

export type InferenceVariant = {
  id: string;
  label: string;
  precision: "FP16" | "INT8" | "FP8";
  style: "Base" | "LoRA";
  base: string;
  loraName?: string | null;
  sizeGB: number;
  vramGB: number;
  stepsPerSec: number;
  quality: number;
  defaultSteps: number;
  blurb: string;
  licence: string;
  /**
   * Whether the engine bundle is actually on the serving volume. The service
   * does not send this yet -- see lib/models.ts, which falls back to a known
   * list until it does.
   */
  available?: boolean;
};

export async function fetchVariants(): Promise<InferenceVariant[]> {
  let response: Response;
  try {
    response = await fetch(`${baseUrl()}/variants`, {
      headers: headers(),
      signal: AbortSignal.timeout(CATALOG_TIMEOUT_MS),
      // The catalog changes only on redeploy; a short cache spares the backend.
      next: { revalidate: 60 },
    });
  } catch {
    throw upstreamError("Inference backend is unreachable.");
  }

  if (!response.ok) {
    throw upstreamError(`Inference backend returned ${response.status} for /variants.`);
  }
  return (await response.json()) as InferenceVariant[];
}

export type GenerateRequest = {
  prompt: string;
  negativePrompt: string;
  variantId: string;
  steps: number;
  guidance: number;
  seed: number;
  width: number;
  height: number;
};

export type GenerateResult = { imageUrl: string; metrics: GenerationMetrics };

export async function runGeneration(input: GenerateRequest): Promise<GenerateResult> {
  let response: Response;
  try {
    response = await fetch(`${baseUrl()}/v1/images/generations`, {
      method: "POST",
      headers: headers(),
      signal: AbortSignal.timeout(GENERATE_TIMEOUT_MS),
      cache: "no-store",
      body: JSON.stringify({
        prompt: input.prompt,
        model: input.variantId,
        negative_prompt: input.negativePrompt,
        size: `${input.width}x${input.height}`,
        steps: input.steps,
        guidance: input.guidance,
        seed: input.seed,
        n: 1,
        response_format: "b64_json",
      }),
    });
  } catch (error) {
    const timedOut = error instanceof Error && error.name === "TimeoutError";
    throw upstreamError(
      timedOut
        ? "Inference backend did not respond in time."
        : "Inference backend is unreachable.",
    );
  }

  if (!response.ok) {
    // Surface the backend's own message when it sent one; it is usually precise
    // ("unknown model/variant 'x'; served variants: ...").
    let detail = `status ${response.status}`;
    try {
      const body = (await response.json()) as { detail?: unknown };
      if (typeof body.detail === "string") detail = body.detail;
    } catch {
      /* non-JSON error body; keep the status */
    }
    throw upstreamError(`Inference backend rejected the request: ${detail}`);
  }

  const body = (await response.json()) as {
    data?: { b64_json?: string | null; url?: string | null }[];
    fastdiff?: { metrics?: GenerationMetrics };
  };

  const image = body.data?.[0];
  const b64 = image?.b64_json;
  const imageUrl = b64 ? `data:image/png;base64,${b64}` : image?.url;
  if (!imageUrl) throw upstreamError("Inference backend returned no image.");
  if (!body.fastdiff?.metrics) throw upstreamError("Inference backend returned no metrics.");

  return { imageUrl, metrics: body.fastdiff.metrics };
}
