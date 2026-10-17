/**
 * The inference client reads the backend's SSE stream (lib/api/inference.ts):
 * progress and preview events reach the caller as they arrive, even when a
 * frame is split across network chunks, and the result, an error or an early
 * close each end the call the right way. The rest of the suite mocks the
 * client; this file drives the real one against a scripted stream.
 */

import { afterEach, describe, expect, it, vi } from "vitest";

import type * as Inference from "@/lib/api/inference";

const { runGeneration } = await vi.importActual<typeof Inference>("@/lib/api/inference");

const REQUEST = {
  prompt: "a lighthouse",
  negativePrompt: "",
  variantId: "int8-base",
  steps: 30,
  guidance: 6.5,
  seed: 7,
  width: 1024,
  height: 1024,
};
const METRICS = {
  cold: false,
  latencyMs: { coldLoad: 0, denoise: 1800, vaeDecode: 150, total: 1950 },
  throughputStepsPerSec: 16.6,
  vramPeakGB: 11.2,
};

const frame = (event: unknown) => `data: ${JSON.stringify(event)}\n\n`;

/** A Response whose body arrives in the given chunks, split wherever the test likes. */
function streamed(chunks: string[]): Response {
  const encoder = new TextEncoder();
  return new Response(
    new ReadableStream({
      start(controller) {
        for (const chunk of chunks) controller.enqueue(encoder.encode(chunk));
        controller.close();
      },
    }),
    { headers: { "Content-Type": "text/event-stream" } },
  );
}

function backendReplies(response: Response) {
  vi.stubEnv("INFERENCE_URLS", "https://backend.test");
  const fetchMock = vi.fn(async (url: string, init?: RequestInit) => {
    if (url.endsWith("/variants")) return Response.json([{ id: "int8-base" }]);
    void init;
    return response;
  });
  vi.stubGlobal("fetch", fetchMock);
  return fetchMock;
}

afterEach(() => {
  vi.unstubAllGlobals();
  vi.unstubAllEnvs();
});

describe("runGeneration over SSE", () => {
  it("relays progress and previews as they arrive, then returns the result", async () => {
    const preview = frame({ type: "preview", step: 3, totalSteps: 30, image: "data:image/webp;base64,AAAA" });
    const fetchMock = backendReplies(
      streamed([
        frame({ type: "status", stage: "denoise", message: "Running" }),
        frame({ type: "progress", step: 1, totalSteps: 30 }),
        // One frame split across three network chunks.
        preview.slice(0, 20),
        preview.slice(20, 41),
        preview.slice(41),
        frame({ type: "done", result: { imageUrl: "data:image/png;base64,iVBORw0KGgo=", metrics: METRICS } }),
      ]),
    );
    const events: string[] = [];
    const result = await runGeneration(REQUEST, (event) => events.push(event.type === "preview" ? `preview ${event.step}` : event.type));

    expect(events).toEqual(["status", "progress", "preview 3"]);
    expect(result).toEqual({ imageUrl: "data:image/png;base64,iVBORw0KGgo=", metrics: METRICS });
    // Listening is what asks the backend for previews.
    const call = fetchMock.mock.calls.find(([url]) => url.endsWith("/generate"))!;
    expect(JSON.parse(String(call[1]?.body))).toMatchObject({ variantId: "int8-base", preview: true });
  });

  it("does not ask for previews when nobody listens", async () => {
    const fetchMock = backendReplies(
      streamed([frame({ type: "done", result: { imageUrl: "data:image/png;base64,x", metrics: METRICS } })]),
    );
    await runGeneration(REQUEST);
    const call = fetchMock.mock.calls.find(([url]) => url.endsWith("/generate"))!;
    expect(JSON.parse(String(call[1]?.body)).preview).toBe(false);
  });

  it("turns an error frame into an upstream error", async () => {
    backendReplies(streamed([frame({ type: "error", message: "CUDA out of memory" })]));
    await expect(runGeneration(REQUEST)).rejects.toThrow(/CUDA out of memory/);
  });

  it("fails when the stream ends without a result", async () => {
    backendReplies(streamed([frame({ type: "progress", step: 1, totalSteps: 30 })]));
    await expect(runGeneration(REQUEST, () => {})).rejects.toThrow(/without a result/);
  });
});

describe("routing to a backend that is asleep", () => {
  it("waits for it to wake instead of sending the request to the wrong one", async () => {
    // Sharp's app scales to zero (gate 2): its first /variants answer takes as
    // long as a cold start, far past the quick catalog probe.
    vi.stubEnv("INFERENCE_URLS", "https://sdxl.test,https://flux.test");
    let fluxCalls = 0;
    const fetchMock = vi.fn(async (url: string, init?: RequestInit) => {
      if (url === "https://sdxl.test/variants") return Response.json([{ id: "int8-base" }]);
      if (url === "https://flux.test/variants") {
        fluxCalls += 1;
        // Asleep on the quick probe; answers once given time to wake.
        if (fluxCalls === 1) throw Object.assign(new Error("timed out"), { name: "TimeoutError" });
        return Response.json([{ id: "bf16-schnell" }]);
      }
      void init;
      return streamed([frame({ type: "done", result: { imageUrl: "data:image/png;base64,iVBORw0KGgo=", metrics: METRICS } })]);
    });
    vi.stubGlobal("fetch", fetchMock);

    await runGeneration({ ...REQUEST, variantId: "bf16-schnell", steps: 4, guidance: 0 });
    const generate = fetchMock.mock.calls.find(([url]) => String(url).endsWith("/generate"));
    expect(generate?.[0]).toBe("https://flux.test/generate");
  });
});

describe("a backend with its own catalog address", () => {
  it("is asked for its catalog there, and only generates on its GPU address", async () => {
    vi.stubEnv("INFERENCE_URLS", "https://sdxl.test,https://flux-gpu.test|https://flux-catalog.test");
    const fetchMock = vi.fn(async (url: string) => {
      if (url === "https://sdxl.test/variants") return Response.json([{ id: "int8-base" }]);
      if (url === "https://flux-catalog.test/variants") return Response.json([{ id: "bf16-schnell" }]);
      if (url === "https://flux-gpu.test/variants") throw new Error("the GPU address must never be asked for its catalog");
      return streamed([frame({ type: "done", result: { imageUrl: "data:image/png;base64,iVBORw0KGgo=", metrics: METRICS } })]);
    });
    vi.stubGlobal("fetch", fetchMock);

    await runGeneration({ ...REQUEST, variantId: "bf16-schnell", steps: 4, guidance: 0 });
    const called = fetchMock.mock.calls.map(([url]) => String(url));
    expect(called).toContain("https://flux-gpu.test/generate");
    expect(called).not.toContain("https://flux-gpu.test/variants");
  });
});
