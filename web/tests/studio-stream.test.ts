/**
 * The studio's live stream (POST /api/studio/generations with Accept:
 * text/event-stream; docs/frontend-rebuild-prompt.md, decision 22): the batch
 * is created and paid for exactly as with JSON, the stream relays each image's
 * previews as the GPU makes them, then each recorded job, then ends. A client
 * that stops listening changes nothing about the work.
 */

import { describe, expect, it, vi } from "vitest";

import { POST as studioRoute } from "@/app/api/studio/generations/route";
import { runGeneration } from "@/lib/api/inference";
import { auth } from "@/lib/auth";
import { modeById } from "@/lib/pricing/config";
import { balanceMicros } from "@/lib/repo/credits";
import { getGenerationsByIds } from "@/lib/repo/generations";

import { makeUser, request } from "./helpers";

vi.mock("@/lib/auth", () => ({ auth: vi.fn(async () => null) }));
const signedInAs = (userId: string) =>
  vi.mocked(auth as unknown as () => Promise<unknown>).mockResolvedValueOnce({ user: { id: userId } });

const METRICS = {
  cold: false,
  latencyMs: { coldLoad: 0, denoise: 1800, vaeDecode: 150, total: 1950 },
  throughputStepsPerSec: 16.6,
  vramPeakGB: 11.2,
};

function generate(n: number, stream: boolean) {
  return studioRoute(
    request("/api/studio/generations", {
      method: "POST",
      body: { prompt: "a lighthouse at dusk", mode: "fast", n },
      headers: { "x-forwarded-for": "203.0.113.200", ...(stream ? { accept: "text/event-stream" } : {}) },
    }),
    undefined,
  );
}

async function events(response: Response): Promise<Record<string, unknown>[]> {
  const text = await response.text();
  return text
    .split("\n\n")
    .filter((frame) => frame.startsWith("data: "))
    .map((frame) => JSON.parse(frame.slice(6)));
}

describe("the studio stream", () => {
  it("creates the batch as JSON would, then relays previews and each finished job", async () => {
    // The GPU, scripted for this batch's two images: two previews, then the image.
    for (let i = 0; i < 2; i++) {
      vi.mocked(runGeneration).mockImplementationOnce(async (_input, onEvent) => {
        onEvent?.({ type: "preview", step: 4, totalSteps: 30, image: "data:image/webp;base64,AAAA" });
        onEvent?.({ type: "preview", step: 8, totalSteps: 30, image: "data:image/webp;base64,BBBB" });
        return { imageUrl: "data:image/png;base64,iVBORw0KGgo=", metrics: METRICS };
      });
    }
    const user = await makeUser("stream-paid");
    const before = await balanceMicros(user.actor);
    signedInAs(user.id);

    const response = await generate(2, true);
    expect(response.status).toBe(202);
    expect(response.headers.get("content-type")).toContain("text/event-stream");
    const frames = await events(response);

    const [created, ...rest] = frames;
    expect(created.type).toBe("created");
    const ids = (created.data as { id: string }[]).map((job) => job.id);
    expect(ids).toHaveLength(2);
    expect(await balanceMicros(user.actor)).toBe(before - 2 * modeById("fast")!.priceMicros);

    for (const id of ids) {
      expect(rest.filter((e) => e.type === "preview" && e.id === id).map((e) => e.step)).toEqual([4, 8]);
      const finished = rest.find((e) => e.type === "job" && (e.job as { id: string }).id === id);
      expect((finished?.job as { status: string }).status).toBe("succeeded");
    }
    expect(rest.at(-1)).toEqual({ type: "end" });
    // Listening is what asked the GPU for previews.
    expect(vi.mocked(runGeneration).mock.calls.at(-1)?.[1]).toBeTypeOf("function");

    const stored = await getGenerationsByIds(user.actor, ids);
    expect(stored.map((job) => job.status)).toEqual(["succeeded", "succeeded"]);
  });

  it("tells the stream when an image fails, and refunds it", async () => {
    vi.mocked(runGeneration).mockRejectedValueOnce(new Error("CUDA out of memory"));
    const user = await makeUser("stream-failed");
    const before = await balanceMicros(user.actor);
    signedInAs(user.id);

    const frames = await events(await generate(1, true));
    const finished = frames.find((e) => e.type === "job")?.job as { status: string };
    expect(finished.status).toBe("failed");
    expect(await balanceMicros(user.actor)).toBe(before);
  });

  it("still answers JSON to a client that does not ask for a stream", async () => {
    const user = await makeUser("stream-json");
    signedInAs(user.id);
    const calls = vi.mocked(runGeneration).mock.calls.length;
    const response = await generate(1, false);
    expect(response.status).toBe(202);
    expect(response.headers.get("content-type")).toContain("application/json");
    // Wait for this batch's own GPU call: one still in flight when the test ends would take the
    // next test's scripted outcome (a failure queued with mockRejectedValueOnce) as its own.
    await vi.waitFor(() => expect(vi.mocked(runGeneration).mock.calls.length).toBe(calls + 1));
    // Without a listener the GPU is not asked for previews.
    expect(vi.mocked(runGeneration).mock.calls[calls][1]).toBeUndefined();
  });
});
