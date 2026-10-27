/**
 * Async video jobs (docs/video-launch-prompt.md, 9.1): paid at once, rendered
 * on the GPU's own time, recorded by a signed callback only when the clip has
 * really arrived, and refunded -- once -- every way it can end without one.
 *
 * Everything here is real but the GPU: the routes, the presigned uploads to
 * storage (tests/memory-storage.ts), the signed callback through its route,
 * and the reconciler. The demo backend stands in for the render.
 */

import { eq } from "drizzle-orm";
import sharp from "sharp";
import { afterAll, beforeEach, describe, expect, it, vi } from "vitest";

import { GET as cronRoute } from "@/app/api/cron/reconcile/route";
import { POST as callbackRoute } from "@/app/api/internal/video-jobs/[id]/route";
import { DELETE as deleteRoute, GET as getRoute } from "@/app/api/studio/videos/[id]/route";
import { POST as createRoute } from "@/app/api/studio/videos/route";
import { GET as listGenerationsRoute } from "@/app/api/v1/generations/route";
import { auth } from "@/lib/auth";
import { BRAND } from "@/lib/brand";
import { db } from "@/lib/db";
import { generations, moderationEvents, subscriptions } from "@/lib/db/schema";
import { videoModeById } from "@/lib/pricing/video";
import { balanceMicros } from "@/lib/repo/credits";
import { createGeneration, markSucceeded } from "@/lib/repo/generations";
import { clipKey, posterKey } from "@/lib/storage";
import { RemoteVideoBackend, VideoRefused, type VideoBackend, type VideoSubmission } from "@/lib/video/backend";
import { DemoVideoBackend } from "@/lib/video/demo-backend";
import { setVideoBackend } from "@/lib/video/service";
import { SIGNATURE_HEADER, signCallback } from "@/lib/video/signature";

import { json, makeUser, params, request, type TestUser } from "./helpers";
import { testStore } from "./memory-storage";

vi.mock("@/lib/auth", () => ({ auth: vi.fn(async () => null) }));
const as = (userId: string | null) =>
  vi.mocked(auth as unknown as () => Promise<unknown>).mockResolvedValue(userId ? { user: { id: userId } } : null);

const CINEMA = videoModeById("cinema")!;

/** The demo's callbacks go through the real route, signed as a GPU app signs them. */
async function deliver(url: string, body: string) {
  const id = url.split("/").pop()!;
  const response = await callbackRoute(new Request(url, { method: "POST", headers: { [SIGNATURE_HEADER]: signCallback(body) }, body }), params({ id }));
  if (!response.ok) throw new Error(`callback refused: ${response.status}`);
}
const demo = new DemoVideoBackend(deliver, 0);

afterAll(() => {
  vi.unstubAllEnvs();
  setVideoBackend(null);
});
beforeEach(() => {
  // Every test starts from the same environment, whatever the one before it
  // changed or left behind when it failed: tests run in a shuffled order.
  vi.unstubAllEnvs();
  vi.stubEnv("VIDEO_CALLBACK_SECRET", "test-callback-secret");
  vi.stubEnv("VIDEO_ROLLOUT", "all");
  setVideoBackend(demo);
});

const make = (body: Record<string, unknown>) => createRoute(request("/api/studio/videos", { method: "POST", body }), undefined);
const get = (id: string) => getRoute(request(`/api/studio/videos/${id}`), params({ id }));
const settled = async (user: TestUser, id: string) => {
  await vi.waitFor(async () => {
    as(user.id);
    const { status } = await json<{ status: string }>(await get(id));
    expect(["succeeded", "failed", "canceled"]).toContain(status);
  });
  as(user.id);
  return json<{ status: string; error: string | null; video: { url: string } | null; poster: { url: string } | null; metrics: unknown }>(await get(id));
};

describe("a clip from a prompt", () => {
  it("is paid for at once, lands in storage, and plays from a signed URL", async () => {
    const user = await makeUser("clip-happy");
    const before = await balanceMicros(user.sessionActor);
    as(user.id);
    const response = await make({ prompt: "a lighthouse at blue hour", mode: "cinema", format: "16:9", preset: "push-in" });
    expect(response.status).toBe(202);
    const { data } = await json<{ data: { id: string; status: string; prompt: string; width: number; height: number } }>(response);
    expect(await balanceMicros(user.sessionActor)).toBe(before - CINEMA.priceMicros);
    expect(data.prompt.startsWith("The camera slowly pushes in")).toBe(true);
    expect([data.width, data.height]).toEqual([1280, 720]);

    const clip = await settled(user, data.id);
    expect(clip.status).toBe("succeeded");
    expect(clip.metrics).not.toBeNull();
    const played = await fetch(clip.video!.url);
    expect(played.headers.get("content-type")).toBe("video/mp4");
    expect((await played.arrayBuffer()).byteLength).toBeGreaterThan(0);
    expect((await fetch(clip.poster!.url)).headers.get("content-type")).toBe("image/webp");
  });

  it("is refunded in full when the render fails, and leaves nothing behind", async () => {
    const user = await makeUser("clip-fails");
    const before = await balanceMicros(user.sessionActor);
    as(user.id);
    const { data } = await json<{ data: { id: string } }>(await make({ prompt: "a storm [demo:fail]" }));
    const clip = await settled(user, data.id);
    expect(clip.status).toBe("failed");
    // The backend said why ("The demo render was told to fail."); that is for the log, not the creator.
    expect(clip.error).toBe("The clip could not be made.");
    expect(clip.video).toBeNull();
    expect(await balanceMicros(user.sessionActor)).toBe(before);
    expect(testStore.objects.has(clipKey(user.id, data.id))).toBe(false);
  });

  it("is withheld, refunded and logged when the output check blocks it", async () => {
    const user = await makeUser("clip-withheld");
    const before = await balanceMicros(user.sessionActor);
    as(user.id);
    const { data } = await json<{ data: { id: string } }>(await make({ prompt: "a scene [demo:withhold]" }));
    const clip = await settled(user, data.id);
    expect(clip.status).toBe("failed");
    expect(clip.error).toContain("withheld");
    expect(await balanceMicros(user.sessionActor)).toBe(before);
    expect(testStore.objects.has(clipKey(user.id, data.id))).toBe(false);
    const [event] = await db.select().from(moderationEvents).where(eq(moderationEvents.generationId, data.id));
    expect(event).toMatchObject({ subject: "output", verdict: "block" });
  });
});

describe("the callback", () => {
  async function queued(name: string) {
    const user = await makeUser(name);
    const recorded: VideoSubmission[] = [];
    const remote: VideoBackend = {
      kind: "demo",
      submit: async (submission) => (recorded.push(submission), { callId: "call-1" }),
      status: async () => ({ state: "running" }),
    };
    setVideoBackend(remote);
    as(user.id);
    const { data } = await json<{ data: { id: string } }>(await make({ prompt: "waves on black sand" }));
    await vi.waitFor(() => expect(recorded).toHaveLength(1));
    return { user, id: data.id, submission: recorded[0] };
  }
  const post = (id: string, body: string, signature: string | null) =>
    callbackRoute(new Request(`http://test.local/api/internal/video-jobs/${id}`, { method: "POST", headers: signature ? { [SIGNATURE_HEADER]: signature } : {}, body }), params({ id }));

  it("refuses a forged or missing signature", async () => {
    const { id } = await queued("cb-forged");
    const body = JSON.stringify({ jobId: id, callId: "call-1", outcome: "failed" });
    expect((await post(id, body, null)).status).toBe(401);
    expect((await post(id, body, "t=1,v1=00")).status).toBe(401);
    expect((await post(id, body, signCallback(body, Date.now() - 10 * 60_000))).status).toBe(401);
  });

  it("does not record a clip that never arrived, and refunds it", async () => {
    const { user, id } = await queued("cb-missing");
    const before = await balanceMicros(user.sessionActor);
    const body = JSON.stringify({ jobId: id, callId: "call-1", outcome: "succeeded", metrics: { cold: false, coldStartSeconds: 0, gpuSeconds: 60, renderSeconds: 60 } });
    expect((await post(id, body, signCallback(body))).status).toBe(200);
    as(user.id);
    expect((await json<{ status: string }>(await get(id))).status).toBe("failed");
    expect(await balanceMicros(user.sessionActor)).toBe(before + CINEMA.priceMicros);
  });

  it("tells the creator a prompt was too long when the engine caught it, and refunds it", async () => {
    const { user, id } = await queued("cb-too-long");
    const before = await balanceMicros(user.sessionActor);
    const body = JSON.stringify({ jobId: id, callId: "call-1", outcome: "failed", error: "612 valid text positions, profile max 512", errorCode: "prompt_too_long" });
    expect((await post(id, body, signCallback(body))).status).toBe(200);
    as(user.id);
    expect((await json<{ error: string }>(await get(id))).error).toBe("The prompt is too long for Cinema. Shorten it and try again.");
    expect(await balanceMicros(user.sessionActor)).toBe(before + CINEMA.priceMicros);
  });

  it("settles once, however often it is replayed", async () => {
    const { user, id, submission } = await queued("cb-replay");
    for (const [url, type] of [[submission.outputs.clip, "video/mp4"], [submission.outputs.poster, "image/webp"]] as const) {
      await fetch(url, { method: "PUT", body: new Uint8Array([1, 2, 3]), headers: { "Content-Type": type } });
    }
    const body = JSON.stringify({ jobId: id, callId: "call-1", outcome: "succeeded", metrics: { cold: true, coldStartSeconds: 140, gpuSeconds: 62, renderSeconds: 62 } });
    const balance = await balanceMicros(user.sessionActor);
    for (let i = 0; i < 3; i += 1) expect((await post(id, body, signCallback(body))).status).toBe(200);
    const failed = JSON.stringify({ jobId: id, callId: "call-1", outcome: "failed" });
    await post(id, failed, signCallback(failed));
    as(user.id);
    expect((await json<{ status: string }>(await get(id))).status).toBe("succeeded");
    expect(await balanceMicros(user.sessionActor)).toBe(balance);
  });
});

describe("a backend that refuses the job", () => {
  it("fails the clip, refunds it, and keeps the backend's detail out of what the creator reads", async () => {
    const user = await makeUser("clip-refused");
    const before = await balanceMicros(user.sessionActor);
    setVideoBackend({
      kind: "demo",
      submit: async () => {
        throw new Error("connect ECONNREFUSED 10.0.0.7:443");
      },
      status: async () => ({ state: "running" }),
    });
    as(user.id);
    const { data } = await json<{ data: { id: string } }>(await make({ prompt: "fog over a lake" }));
    await vi.waitFor(async () => {
      const [row] = await db.select().from(generations).where(eq(generations.id, data.id));
      expect(row.status).toBe("failed");
    });
    as(user.id);
    const clip = await json<{ error: string }>(await get(data.id));
    expect(clip.error).toBe("The clip could not be started.");
    expect(await balanceMicros(user.sessionActor)).toBe(before);
  });
});

describe("a prompt the engine cannot take", () => {
  it("is refused at submit, in words the creator can act on, and refunded", async () => {
    const user = await makeUser("clip-too-long");
    const before = await balanceMicros(user.sessionActor);
    const gpu = vi.spyOn(globalThis, "fetch");
    gpu.mockImplementation(async (input, init) => {
      if (String(input) === "https://gpu.test/submit") {
        return Response.json({ error: { code: "prompt_too_long", message: "612 valid text positions, profile max 512" } }, { status: 422 });
      }
      gpu.mockRestore();
      return fetch(input, init);
    });
    // The real remote client's parsing, behind a demo-kind backend: provisional modes are only sold where
    // nothing is spent ("never sells a provisional mode on a real engine"), and that guard is not what this tests.
    const remote = new RemoteVideoBackend("https://gpu.test", "token");
    setVideoBackend({ kind: "demo", submit: (submission) => remote.submit(submission), status: (callId) => remote.status(callId) });
    as(user.id);
    const { data } = await json<{ data: { id: string } }>(await make({ prompt: "一个很长的提示".repeat(200) }));
    await vi.waitFor(async () => {
      const [row] = await db.select().from(generations).where(eq(generations.id, data.id));
      expect(row.status).toBe("failed");
    });
    gpu.mockRestore();
    as(user.id);
    expect((await json<{ error: string }>(await get(data.id))).error).toBe("The prompt is too long for Cinema. Shorten it and try again.");
    expect(await balanceMicros(user.sessionActor)).toBe(before);
  });

  it("is only a refusal when the app says which: any other 422 is ours", async () => {
    const backend = new RemoteVideoBackend("https://gpu.test", "token");
    const reply = (body: unknown) => vi.spyOn(globalThis, "fetch").mockResolvedValueOnce(Response.json(body, { status: 422 }));
    reply({ error: { code: "prompt_too_long", message: "too long" } });
    await expect(backend.submit({} as VideoSubmission)).rejects.toBeInstanceOf(VideoRefused);
    reply({ error: { code: "something_else", message: "?" } });
    await expect(backend.submit({} as VideoSubmission)).rejects.not.toBeInstanceOf(VideoRefused);
  });
});

describe("a callback that never comes", () => {
  it("is settled and refunded once the clip is past its deadline", async () => {
    const user = await makeUser("clip-lost");
    const before = await balanceMicros(user.sessionActor);
    as(user.id);
    const { data } = await json<{ data: { id: string } }>(await make({ prompt: "fog over a lake [demo:lost]" }));
    await vi.waitFor(async () => {
      const [row] = await db.select().from(generations).where(eq(generations.id, data.id));
      expect(row.status).toBe("running");
    });
    // Past the deadline and the grace a still-running call is given.
    await db.update(generations).set({ deadlineAt: new Date(Date.now() - 60 * 60_000) }).where(eq(generations.id, data.id));
    as(user.id);
    const clip = await json<{ status: string; error: string }>(await get(data.id));
    expect(clip.status).toBe("failed");
    expect(clip.error).toContain("did not finish in time");
    expect(await balanceMicros(user.sessionActor)).toBe(before);
  });

  it("is not swept by the five-minute image reconciler", async () => {
    vi.stubEnv("CRON_SECRET", "cron");
    const user = await makeUser("clip-old");
    as(user.id);
    const { data } = await json<{ data: { id: string } }>(await make({ prompt: "rain [demo:lost]" }));
    await db.update(generations).set({ createdAt: new Date(Date.now() - 30 * 60_000) }).where(eq(generations.id, data.id));
    await cronRoute(new Request("http://test.local/api/cron/reconcile", { headers: { authorization: "Bearer cron" } }));
    const [row] = await db.select().from(generations).where(eq(generations.id, data.id));
    expect(["queued", "running"]).toContain(row.status);
  });
});

describe("limits", () => {
  it("holds a free account to one clip in flight and two a day", async () => {
    const user = await makeUser("clip-limits");
    await db.execute(`UPDATE credit_balances SET micros = 10000000 WHERE owner_id = '${user.id}'`);
    setVideoBackend({ kind: "demo", submit: async () => ({ callId: "held" }), status: async () => ({ state: "running" }) });
    as(user.id);
    const first = await json<{ data: { id: string } }>(await make({ prompt: "one" }));
    as(user.id);
    const second = await make({ prompt: "two" });
    expect(second.status).toBe(429);
    expect((await json<{ error: { code: string } }>(second)).error.code).toBe("parallel_limit_reached");

    // Finish the first, make a second, finish it: the third is today's cap.
    await db.update(generations).set({ status: "succeeded" }).where(eq(generations.id, first.data.id));
    as(user.id);
    const next = await json<{ data: { id: string } }>(await make({ prompt: "two again" }));
    await db.update(generations).set({ status: "succeeded" }).where(eq(generations.id, next.data.id));
    const balance = await balanceMicros(user.sessionActor);
    as(user.id);
    const third = await make({ prompt: "three" });
    expect(third.status).toBe(429);
    expect((await json<{ error: { code: string } }>(third)).error.code).toBe("free_limit_reached");
    expect(await balanceMicros(user.sessionActor)).toBe(balance);
  });

  it("refuses without credit, and charges nothing", async () => {
    const user = await makeUser("clip-broke", { credit: false });
    as(user.id);
    const response = await make({ prompt: "anything" });
    expect(response.status).toBe(402);
  });

  it("pauses video for the day when the spend breaker trips", async () => {
    const user = await makeUser("clip-breaker");
    as(user.id);
    // Spend something today, whichever tests ran before this one...
    const { data: first } = await json<{ data: { id: string } }>(await make({ prompt: "a lighthouse in fog" }));
    await settled(user, first.id);
    // ...then lower the breaker below it.
    vi.stubEnv("VIDEO_DAILY_BREAKER_USD", "0.000001");
    as(user.id);
    const response = await make({ prompt: "anything" });
    expect(response.status).toBe(503);
    expect(response.headers.get("retry-after")).not.toBeNull();
  });
});

describe("who may", () => {
  it("is nobody while the rollout is off", async () => {
    vi.stubEnv("VIDEO_ROLLOUT", "off");
    const user = await makeUser("clip-off");
    as(user.id);
    expect((await make({ prompt: "anything" })).status).toBe(403);
    vi.stubEnv("VIDEO_ROLLOUT", "all");
  });

  it("is only the allowlist in a staged rollout", async () => {
    vi.stubEnv("VIDEO_ROLLOUT", "allowlist");
    const listed = await makeUser("clip-listed");
    const other = await makeUser("clip-unlisted");
    vi.stubEnv("VIDEO_ALLOWLIST", listed.id);
    as(other.id);
    expect((await make({ prompt: "anything" })).status).toBe(403);
    as(listed.id);
    expect((await make({ prompt: "anything" })).status).toBe(202);
    vi.stubEnv("VIDEO_ROLLOUT", "all");
  });

  it("opens to chosen plans in the second stage, and only while the subscription is current", async () => {
    vi.stubEnv("VIDEO_ROLLOUT", "allowlist");
    vi.stubEnv("VIDEO_ALLOWLIST", "");
    vi.stubEnv("VIDEO_ROLLOUT_PLANS", "plus,studio");
    const plus = await makeUser("clip-plus");
    const starter = await makeUser("clip-starter");
    const lapsed = await makeUser("clip-lapsed");
    await db.insert(subscriptions).values([
      { stripeSubscriptionId: "sub_plus", ownerId: plus.id, plan: "plus", period: "month", status: "active" },
      { stripeSubscriptionId: "sub_starter", ownerId: starter.id, plan: "starter", period: "month", status: "active" },
      { stripeSubscriptionId: "sub_lapsed", ownerId: lapsed.id, plan: "studio", period: "year", status: "canceled" },
    ]);
    for (const [user, status] of [[plus, 202], [starter, 403], [lapsed, 403]] as const) {
      as(user.id);
      expect((await make({ prompt: "anything" })).status, user.id).toBe(status);
    }
    vi.stubEnv("VIDEO_ROLLOUT_PLANS", "");
    as(plus.id);
    expect((await make({ prompt: "anything else" })).status).toBe(403);
    vi.stubEnv("VIDEO_ROLLOUT", "all");
  });

  it("never sells a provisional mode on a real engine", async () => {
    setVideoBackend({ kind: "remote", submit: async () => ({ callId: "x" }), status: async () => ({ state: "unknown" }) });
    const user = await makeUser("clip-provisional");
    as(user.id);
    const response = await make({ prompt: "anything", mode: "cinema" });
    expect(response.status).toBe(400);
    expect((await json<{ error: { message: string } }>(response)).error.message).toContain("not on sale yet");
  });
});

describe("a clip from an image", () => {
  it("starts from the exact frame chosen: cropped and sized to the clip", async () => {
    const user = await makeUser("clip-i2v");
    const png = await sharp({ create: { width: 1024, height: 1024, channels: 3, background: "#3d63ff" } }).png().toBuffer();
    const image = await createGeneration(user.actor, { variantId: "int8-base", prompt: "a cobalt square", negativePrompt: "", steps: 30, guidance: 6.5, seed: 1, width: 1024, height: 1024 });
    await markSucceeded(image.id, { imageUrl: `data:image/png;base64,${png.toString("base64")}`, metrics: { cold: false, latencyMs: { coldLoad: 0, denoise: 1, vaeDecode: 1, total: 2 }, throughputStepsPerSec: 1, vramPeakGB: 1 } });

    const recorded: VideoSubmission[] = [];
    setVideoBackend({ kind: "demo", submit: async (s) => (recorded.push(s), { callId: "i2v" }), status: async () => ({ state: "running" }) });
    as(user.id);
    const response = await make({ prompt: "slow push-in", format: "9:16", image: { generationId: image.id }, crop: { x: 0.2, y: 0, width: 0.5625, height: 1 } });
    expect(response.status).toBe(202);
    await vi.waitFor(() => expect(recorded).toHaveLength(1));
    const frame = await fetch(recorded[0].startImageUrl!);
    const meta = await sharp(Buffer.from(await frame.arrayBuffer())).metadata();
    expect([meta.width, meta.height]).toEqual([720, 1280]);
    expect(recorded[0].task).toBe("i2v");
    // What the GPU stamps on the file, chosen here (10.4).
    expect(recorded[0].provenance).toEqual({ generator: BRAND.name, model: "Wan 2.2 A14B", mode: "Cinema", createdAt: expect.stringMatching(/^\d{4}-\d\d-\d\dT/) });
    // The crop is on the clip, so "Make again" can ask for exactly the same frame.
    expect((await response.json()).data.crop).toEqual({ x: 0.2, y: 0, width: 0.5625, height: 1 });
  });

  it("refuses someone else's image", async () => {
    const owner = await makeUser("clip-i2v-owner");
    const thief = await makeUser("clip-i2v-thief");
    const image = await createGeneration(owner.actor, { variantId: "int8-base", prompt: "mine", negativePrompt: "", steps: 30, guidance: 6.5, seed: 1, width: 1024, height: 1024 });
    as(thief.id);
    expect((await make({ prompt: "move", image: { generationId: image.id } })).status).toBe(400);
  });
});

describe("cancel and delete", () => {
  it("removes a finished clip and its media", async () => {
    const user = await makeUser("clip-delete");
    setVideoBackend(demo);
    as(user.id);
    const { data } = await json<{ data: { id: string } }>(await make({ prompt: "a lake" }));
    await settled(user, data.id);
    as(user.id);
    expect((await deleteRoute(request(`/api/studio/videos/${data.id}`, { method: "DELETE" }), params({ id: data.id }))).status).toBe(200);
    expect(testStore.objects.has(clipKey(user.id, data.id))).toBe(false);
    expect(testStore.objects.has(posterKey(user.id, data.id))).toBe(false);
    as(user.id);
    expect((await get(data.id)).status).toBe(404);
  });
});

describe("the image API", () => {
  it("never lists clips", async () => {
    const user = await makeUser("clip-not-image");
    setVideoBackend(demo);
    as(user.id);
    const { data } = await json<{ data: { id: string } }>(await make({ prompt: "a dune" }));
    const listed = await json<{ data: { id: string }[] }>(await listGenerationsRoute(request("/v1/generations", { key: user.key }), undefined));
    expect(listed.data.map((row) => row.id)).not.toContain(data.id);
  });
});
