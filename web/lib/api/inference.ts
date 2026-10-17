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
// Long enough for a GPU app that scales to zero to wake and then generate: a
// cold Sharp request measured 102.5 s end to end, a cold SDXL one 126 s
// (2026-10-17). Inside the 300 s the generation routes may run (vercel.json).
const GENERATE_TIMEOUT_MS = 240_000;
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
 *
 * An entry may name a second address for its catalog, `generate-url|catalog-url`.
 * An app that scales to zero (Sharp's, gate 2) answers /variants and /healthz
 * from a CPU endpoint there, so looking at its catalog never wakes its GPU:
 * on Modal any request to the GPU endpoint starts a container, and the catalog
 * is read on every studio visit and every health check.
 */
export type Backend = { url: string; catalog: string };

export function backends(): Backend[] {
  const raw = [
    ...(process.env.INFERENCE_URLS ?? "").split(","),
    process.env.INFERENCE_URL,
    process.env.FLUX_INFERENCE_URL,
  ];
  const clean = (url: string | undefined) => (url ?? "").trim().replace(/\/$/, "");
  const seen = new Set<string>();
  const list: Backend[] = [];
  for (const entry of raw) {
    const [generate, catalog] = (entry ?? "").split("|").map(clean);
    if (!generate || seen.has(generate)) continue;
    seen.add(generate);
    list.push({ url: generate, catalog: catalog || generate });
  }
  return list;
}

function baseUrl(): string {
  const [primary] = backends();
  if (!primary) throw upstreamError("Inference backend is not configured.");
  return primary.url;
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

async function catalogOf(url: string, timeoutMs = CATALOG_TIMEOUT_MS): Promise<InferenceVariant[]> {
  const response = await fetch(`${url}/variants`, {
    headers: headers(),
    signal: AbortSignal.timeout(timeoutMs),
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
  const list = backends();
  if (list.length === 0) throw upstreamError("Inference backend is not configured.");

  const results = await Promise.allSettled(list.map((backend) => catalogOf(backend.catalog)));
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
  const list = backends();
  // Probed in parallel, not in sequence. A stopped app burns the full catalog
  // timeout before it answers, and asking them one at a time would add that to
  // every generation for each backend that happens to be asleep -- which, with
  // one app per architecture, is the normal state rather than the exception.
  const probe = async (backend: Backend, timeoutMs?: number) => {
    try {
      const catalog = await catalogOf(backend.catalog, timeoutMs);
      return { backend, owns: catalog.some((variant) => variant.id === variantId), answered: true };
    } catch {
      return { backend, owns: false, answered: false };
    }
  };
  const first = await Promise.all(list.map((backend) => probe(backend)));
  const owner = first.find((result) => result.owns);
  if (owner) return owner.backend.url;
  // Nobody that answered owns it, so it may belong to one that is asleep: an app
  // that scales to zero (Sharp's, gate 2) takes a cold start to answer at all.
  // Ask those again with a generation's patience; the question wakes them, and
  // the generation that follows finds them warm.
  const asleep = first.filter((result) => !result.answered).map((result) => result.backend);
  const second = await Promise.all(asleep.map((backend) => probe(backend, GENERATE_TIMEOUT_MS)));
  const woken = second.find((result) => result.owns);
  if (woken) return woken.backend.url;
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
  | { type: "done"; result: Record<string, unknown> }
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
 * POST a job to one of the backend's streaming endpoints and return its result:
 * events go to `onEvent` as they arrive, and an error frame, a timeout or a
 * stream that closes without a result each throw an upstream error.
 */
async function streamJob(
  path: "/generate" | "/upscale",
  variantId: string,
  body: Record<string, unknown>,
  onEvent?: (event: GenerationEvent) => void,
): Promise<Record<string, unknown>> {
  let response: Response;
  try {
    response = await fetch(`${await backendFor(variantId)}${path}`, {
      method: "POST",
      headers: headers(),
      signal: AbortSignal.timeout(GENERATE_TIMEOUT_MS),
      cache: "no-store",
      body: JSON.stringify(body),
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
      const json = (await response.json()) as { detail?: unknown };
      if (typeof json.detail === "string") detail = json.detail;
    } catch {
      /* non-JSON error body; keep the status */
    }
    throw upstreamError(`Inference backend rejected the request: ${detail}`);
  }

  try {
    for await (const frame of sseFrames(response.body)) {
      if (frame.type === "done") return frame.result;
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
  const result = await streamJob(
    "/generate",
    input.variantId,
    {
      prompt: input.prompt,
      negativePrompt: input.negativePrompt,
      variantId: input.variantId,
      steps: input.steps,
      guidance: input.guidance,
      seed: input.seed,
      width: input.width,
      height: input.height,
      preview: Boolean(onEvent),
    },
    onEvent,
  );
  const { imageUrl, metrics } = result as { imageUrl?: string; metrics?: GenerationMetrics };
  if (!imageUrl) throw upstreamError("Inference backend returned no image.");
  if (!metrics) throw upstreamError("Inference backend returned no metrics.");
  return { imageUrl, metrics };
}

/**
 * Upscale 2x an image on the backend (POST /upscale, decision 23): super-
 * resolution alone, strength 0, as gate 2 settled. The result is recorded like
 * a generation's, its GPU time as the denoise figure and nothing for VRAM or
 * steps, which it does not measure.
 */
export async function runUpscale(input: { image: string; variantId: string }): Promise<GenerateResult> {
  const result = (await streamJob("/upscale", input.variantId, {
    image: input.image,
    prompt: "upscale",
    variantId: input.variantId,
    strength: 0,
  })) as { imageUrl?: string; superResolutionMs?: number; totalMs?: number };
  if (!result.imageUrl) throw upstreamError("Inference backend returned no image.");
  const total = result.totalMs ?? 0;
  return {
    imageUrl: result.imageUrl,
    metrics: {
      cold: false,
      latencyMs: { coldLoad: 0, denoise: result.superResolutionMs ?? total, vaeDecode: 0, total },
      throughputStepsPerSec: 0,
      vramPeakGB: 0,
    },
  };
}
