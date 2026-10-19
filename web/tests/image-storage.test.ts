/**
 * Images in private storage (docs/video-launch-prompt.md, decision 11): with
 * IMAGE_STORAGE=r2 a new image is kept in storage, not in the row, and every
 * reader -- the public API, the studio, the image route, an upscale -- gets
 * exactly what it got before. The backfill moves old rows only once it has a
 * verified copy, and a run can stop and resume anywhere.
 */

import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";

import { GET as imageRoute } from "@/app/api/images/[id]/route";
import { GET as getRoute } from "@/app/api/v1/generations/[id]/route";
import { POST as createRoute } from "@/app/api/v1/generations/route";
import { db } from "@/lib/db";
import { generations } from "@/lib/db/schema";
import { auth } from "@/lib/auth";
import { createGeneration, getGeneration, markSucceeded } from "@/lib/repo/generations";
import { backfillImages } from "@/lib/storage/backfill";
import { imageKey } from "@/lib/storage";
import { eq } from "drizzle-orm";

import { json, makeUser, params, request } from "./helpers";
import { testStore } from "./memory-storage";

vi.mock("@/lib/auth", () => ({ auth: vi.fn(async () => null) }));

// What the mocked GPU returns (tests/setup.ts).
const FROM_GPU = "data:image/png;base64,iVBORw0KGgo=";
const METRICS = { cold: false, latencyMs: { coldLoad: 0, denoise: 1, vaeDecode: 1, total: 2 }, throughputStepsPerSec: 1, vramPeakGB: 1 };
const INPUT = { variantId: "int8-base", prompt: "a cobalt square", negativePrompt: "", steps: 30, guidance: 6.5, seed: 1, width: 1024, height: 1024 };

afterEach(() => {
  vi.unstubAllEnvs();
});

describe("with IMAGE_STORAGE=r2", () => {
  beforeEach(() => {
    vi.stubEnv("IMAGE_STORAGE", "r2");
  });

  it("keeps a new image in storage and still answers the API with its data URL", async () => {
    const user = await makeUser("stored-image");
    const created = await createRoute(request("/v1/generations", { method: "POST", key: user.key, body: { prompt: "a lighthouse", variantId: "int8-base", steps: 30 } }), undefined);
    expect(created.status).toBe(202);
    const { id } = await json<{ id: string }>(created);

    await vi.waitFor(async () => expect((await getGeneration(user.actor, id))?.status).toBe("succeeded"));
    const row = (await getGeneration(user.actor, id))!;
    expect(row.imageUrl).toBeNull();
    expect(row.mediaKey).toBe(imageKey(user.id, id));
    expect(testStore.objects.get(row.mediaKey!)?.contentType).toBe("image/png");

    const fetched = await json<{ imageUrl: string }>(await getRoute(request(`/v1/generations/${id}`, { key: user.key }), params({ id })));
    expect(fetched.imageUrl).toBe(FROM_GPU);
  });

  it("serves the stored bytes from the image route", async () => {
    const user = await makeUser("stored-route");
    const job = await createGeneration(user.actor, INPUT);
    testStore.objects.set(imageKey(user.id, job.id), { body: new Uint8Array([137, 80, 78, 71]), contentType: "image/png" });
    await markSucceeded(job.id, { imageUrl: null, mediaKey: imageKey(user.id, job.id), metrics: METRICS });

    vi.mocked(auth as unknown as () => Promise<unknown>).mockResolvedValueOnce({ user: { id: user.id } });
    const response = await imageRoute(new Request(`http://test.local/api/images/${job.id}`), params({ id: job.id }));
    expect(response.status).toBe(200);
    expect(new Uint8Array(await response.arrayBuffer())).toEqual(new Uint8Array([137, 80, 78, 71]));
  });
});

describe("the backfill", () => {
  async function oldImage(name: string) {
    const user = await makeUser(name);
    const job = await createGeneration(user.actor, INPUT);
    await markSucceeded(job.id, { imageUrl: FROM_GPU, metrics: METRICS });
    return { user, job };
  }

  it("moves an image only with a verified copy, and keeps serving it", async () => {
    const { user, job } = await oldImage("backfill-move");
    const report = await backfillImages({ batch: 500 });
    expect(report.failed).toEqual([]);
    expect(report.remaining).toBe(0);

    const row = (await getGeneration(user.actor, job.id))!;
    expect(row.imageUrl).toBeNull();
    expect(testStore.objects.get(row.mediaKey!)?.body.byteLength).toBeGreaterThan(0);
    const fetched = await json<{ imageUrl: string }>(await getRoute(request(`/v1/generations/${job.id}`, { key: user.key }), params({ id: job.id })));
    expect(fetched.imageUrl).toBe(FROM_GPU);
  });

  it("changes nothing on a dry run", async () => {
    const { user, job } = await oldImage("backfill-dry");
    const report = await backfillImages({ dryRun: true });
    expect(report.moved).toBe(0);
    expect((await getGeneration(user.actor, job.id))?.imageUrl).toBe(FROM_GPU);
  });

  it("leaves a row it could not copy exactly as it was", async () => {
    const { user, job } = await oldImage("backfill-fail");
    const original = testStore.put.bind(testStore);
    const put = vi.spyOn(testStore, "put").mockImplementation(async (key, body, type) => {
      if (key.includes(job.id)) throw new Error("storage unavailable");
      return original(key, body, type);
    });
    const report = await backfillImages({ batch: 500 });
    put.mockRestore();
    expect(report.failed.map((f) => f.id)).toContain(job.id);
    const [row] = await db.select().from(generations).where(eq(generations.id, job.id));
    expect(row.imageUrl).toBe(FROM_GPU);
    expect(row.mediaKey).toBeNull();
    // And the next run finishes the job.
    await backfillImages({ batch: 500 });
    expect((await getGeneration(user.actor, job.id))?.mediaKey).not.toBeNull();
  });
});
