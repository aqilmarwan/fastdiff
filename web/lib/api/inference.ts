/**
 * Client for the FastAPI inference service (inference/main.py), usually running
 * on Modal.
 *
 * This is the only place that talks to the GPU. It is server-side only: the
 * backend has no authentication of its own, so its URL must never reach the
 * browser. Public access is gated by this API's keys, not by the backend.
 *
 * Generations use the streaming `/generate`: it reports progress and, when
 * asked, live preview frames, which the studio relays to the browser as each
 * image forms. A job worker that wants only the result simply reads to the end.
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
 * versions, and the architectures do not even share a container: SDXL is built
 * on TRT 10.3, FLUX.1 and FLUX.2 on 10.7, and FLUX.2 wants an H200 rather than
 * an L40S. One process genuinely cannot serve them, so the split is hardware
 * shaped. Merging the catalogs here is what stops it leaking further -- callers
 * of /v1/variants see one list.
 *
 * INFERENCE_URLS is a comma-separated list, because the count keeps growing and
 * a named variable per architecture would mean editing this file every time a
 * model family lands. INFERENCE_URL and FLUX_INFERENCE_URL are still read so
 * existing deployments keep working unchanged.
 */
export function backends(): string[] {
  const raw = [
    ...(process.env.INFERENCE_URLS ?? "").split(","),
    process.env.INFERENCE_URL,
    process.env.FLUX_INFERENCE_URL,
  ];
  const seen = new Set<string>();
  const urls: string[] = [];
  for (const entry of raw) {
    const url = (entry ?? "").trim().replace(/\/$/, "");
    if (!url || seen.has(url)) continue;
    seen.add(url);
    urls.push(url);
  }
  return urls;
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
  /** The (width, height) pairs its engines serve. Older services do not send it: square only. */
  sizes?: number[][];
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
  // Probed in parallel, not in sequence. A stopped app burns the full catalog
  // timeout before it answers, and asking them one at a time would add that to
  // every generation for each backend that happens to be asleep -- which, with
  // one app per architecture, is the normal state rather than the exception.
  const owners = await Promise.all(
    urls.map(async (url) => {
      try {
        const catalog = await catalogOf(url);
        return catalog.some((variant) => variant.id === variantId) ? url : null;
      } catch {
        return null; // A backend that cannot answer cannot own the variant.
      }
    }),
  );
  const owner = owners.find((url): url is string => url !== null);
  if (owner) return owner;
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

/**
 * What the backend reports while a generation runs. `preview` frames are small
 * real images of the generation as it forms -- the engine's prediction at that
 * step (inference/previews.py) -- sent only when the caller listens for them.
 */
export type GenerationEvent =
  | { type: "status"; stage: string; message: string; cold?: boolean }
  | { type: "progress"; step: number; totalSteps: number }
  | { type: "preview"; step: number; totalSteps: number; image: string };

type StreamFrame =
  | GenerationEvent
  | { type: "done"; result: { imageUrl: string; metrics: GenerationMetrics } }
  | { type: "error"; message: string };

/** Split a Server-Sent Events body into its `data:` payloads, as they arrive. */
async function* sseFrames(body: ReadableStream<Uint8Array>): AsyncGenerator<StreamFrame> {
  const reader = body.getReader();
  const decoder = new TextDecoder();
  let buffer = "";
  for (;;) {
    const { value, done } = await reader.read();
    if (done) break;
    buffer += decoder.decode(value, { stream: true });
    let boundary: number;
    while ((boundary = buffer.indexOf("\n\n")) !== -1) {
      const frame = buffer.slice(0, boundary);
      buffer = buffer.slice(boundary + 2);
      const data = frame
        .split("\n")
        .filter((line) => line.startsWith("data:"))
        .map((line) => line.slice(5).trimStart())
        .join("\n");
      if (data) yield JSON.parse(data) as StreamFrame;
    }
  }
}

/**
 * Run one generation on the backend's streaming endpoint (POST /generate).
 *
 * `onEvent` hears progress and, because passing it asks for them, live preview
 * frames. Without it the backend computes no previews, so callers that do not
 * show them -- the public API, the showcase renderer -- pay nothing for them.
 */
export async function runGeneration(
  input: GenerateRequest,
  onEvent?: (event: GenerationEvent) => void,
): Promise<GenerateResult> {
  let response: Response;
  try {
    response = await fetch(`${await backendFor(input.variantId)}/generate`, {
      method: "POST",
      headers: headers(),
      signal: AbortSignal.timeout(GENERATE_TIMEOUT_MS),
      cache: "no-store",
      body: JSON.stringify({
        prompt: input.prompt,
        negativePrompt: input.negativePrompt,
        variantId: input.variantId,
        steps: input.steps,
        guidance: input.guidance,
        seed: input.seed,
        width: input.width,
        height: input.height,
        preview: Boolean(onEvent),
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

  if (!response.ok || !response.body) {
    // Surface the backend's own message when it sent one; it is usually precise.
    let detail = `status ${response.status}`;
    try {
      const body = (await response.json()) as { detail?: unknown };
      if (typeof body.detail === "string") detail = body.detail;
    } catch {
      /* non-JSON error body; keep the status */
    }
    throw upstreamError(`Inference backend rejected the request: ${detail}`);
  }

  try {
    for await (const frame of sseFrames(response.body)) {
      if (frame.type === "done") {
        const { imageUrl, metrics } = frame.result;
        if (!imageUrl) throw upstreamError("Inference backend returned no image.");
        if (!metrics) throw upstreamError("Inference backend returned no metrics.");
        return { imageUrl, metrics };
      }
      if (frame.type === "error") throw upstreamError(`Inference backend failed: ${frame.message}`);
      onEvent?.(frame);
    }
  } catch (error) {
    if (error instanceof Error && error.name === "TimeoutError") {
      throw upstreamError("Inference backend did not finish in time.");
    }
    throw error;
  }
  throw upstreamError("Inference backend closed the stream without a result.");
}
