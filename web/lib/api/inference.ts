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

/**
 * The GPU services, in priority order.
 *
 * There is more than one because TensorRT plans are not portable across
 * versions: the FLUX engines are built on TRT 10.7 and the SDXL ones on 10.3, so
 * one process genuinely cannot serve both. That is a hardware-shaped constraint
 * leaking into the API layer, and merging the catalogs here is what keeps it
 * from leaking any further -- callers of /v1/variants see one list.
 *
 * FLUX is optional. Without FLUX_INFERENCE_URL the app behaves exactly as it did
 * with a single backend, which is what makes this safe to deploy before the
 * second GPU is up.
 */
function backends(): string[] {
  return [process.env.INFERENCE_URL, process.env.FLUX_INFERENCE_URL]
    .filter((url): url is string => Boolean(url))
    .map((url) => url.replace(/\/$/, ""));
}

function baseUrl(): string {
  const [primary] = backends();
  if (!primary) throw upstreamError("Inference backend is not configured.");
  return primary;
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
  precision: "BF16" | "FP16" | "INT8" | "FP8";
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

async function catalogOf(url: string): Promise<InferenceVariant[]> {
  const response = await fetch(`${url}/variants`, {
    headers: headers(),
    signal: AbortSignal.timeout(CATALOG_TIMEOUT_MS),
    // The catalog changes only on redeploy; a short cache spares the backend.
    next: { revalidate: 60 },
  });
  if (!response.ok) {
    throw upstreamError(`Inference backend returned ${response.status} for /variants.`);
  }
  return (await response.json()) as InferenceVariant[];
}

/**
 * Every variant every backend serves, as one list.
 *
 * A backend that is down contributes nothing rather than failing the call: one
 * asleep GPU should not blank the catalog of the other. Only when *all* of them
 * are unreachable does this throw, which is the condition the callers already
 * treat as "no catalog".
 */
export async function fetchVariants(): Promise<InferenceVariant[]> {
  const urls = backends();
  if (urls.length === 0) throw upstreamError("Inference backend is not configured.");

  const results = await Promise.allSettled(urls.map(catalogOf));
  const variants = results.flatMap((r) => (r.status === "fulfilled" ? r.value : []));
  if (variants.length === 0) throw upstreamError("Inference backend is unreachable.");
  return variants;
}

/**
 * Which backend serves a given variant.
 *
 * Deliberately not a field on InferenceVariant: that type is serialized straight
 * out of GET /v1/variants, so a `backendUrl` on it would publish the GPU
 * services' addresses to every browser -- and those have no authentication of
 * their own. The mapping stays here, server-side, and is rebuilt from the same
 * cached catalog fetches.
 */
async function backendFor(variantId: string): Promise<string> {
  const urls = backends();
  for (const url of urls) {
    try {
      const catalog = await catalogOf(url);
      if (catalog.some((variant) => variant.id === variantId)) return url;
    } catch {
      // A backend that cannot answer cannot own the variant either.
    }
  }
  // Unknown id: let the primary reject it, so the caller sees the backend's own
  // "unknown model/variant 'x'; served variants: ..." rather than a vaguer one.
  return baseUrl();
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
    response = await fetch(`${await backendFor(input.variantId)}/v1/images/generations`, {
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
