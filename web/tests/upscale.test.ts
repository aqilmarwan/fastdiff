/**
 * Upscale 2x in the studio (POST /api/studio/generations/:id/upscale; decision
 * 23, priced at gate 2): paid from credit like an image, recorded as a job of
 * its own that points at its source, run on the GPU with the source image, and
 * refunded in full if the GPU fails it.
 */

import { describe, expect, it, vi } from "vitest";

import { POST as upscaleRoute } from "@/app/api/studio/generations/[id]/upscale/route";
import { runUpscale } from "@/lib/api/inference";
import { auth } from "@/lib/auth";
import { UPSCALE_PRICE_MICROS } from "@/lib/pricing/config";
import { balanceMicros } from "@/lib/repo/credits";
import { createGeneration, getGeneration, markSucceeded } from "@/lib/repo/generations";

import { json, makeUser, params, request } from "./helpers";

vi.mock("@/lib/auth", () => ({ auth: vi.fn(async () => null) }));
const signedInAs = (userId: string) =>
  vi.mocked(auth as unknown as () => Promise<unknown>).mockResolvedValueOnce({ user: { id: userId } });

const METRICS = {
  cold: false,
  latencyMs: { coldLoad: 0, denoise: 1800, vaeDecode: 150, total: 1950 },
  throughputStepsPerSec: 16.6,
  vramPeakGB: 11.2,
};
const SOURCE_IMAGE = "data:image/png;base64,iVBORw0KGgoSOURCE";

/** A finished 1536 x 640 image the user owns. */
async function finishedImage(user: Awaited<ReturnType<typeof makeUser>>, { finished = true } = {}) {
  const job = await createGeneration(user.sessionActor, {
    prompt: "a lone lighthouse on a black basalt sea stack",
    negativePrompt: "",
    variantId: "int8-base",
    steps: 30,
    guidance: 6.5,
    seed: 717879009,
    width: 1536,
    height: 640,
  });
  if (finished) await markSucceeded(job.id, { imageUrl: SOURCE_IMAGE, metrics: METRICS });
  return job;
}

const upscale = (id: string) => upscaleRoute(request(`/api/studio/generations/${id}/upscale`, { method: "POST" }), params({ id }));

describe("Upscale 2x", () => {
  it("charges its price, records a 2x job of its source, and runs it on that image", async () => {
    const user = await makeUser("upscale-paid");
    const source = await finishedImage(user);
    const before = await balanceMicros(user.sessionActor);
    signedInAs(user.id);

    const response = await upscale(source.id);
    expect(response.status).toBe(202);
    const body = await json<{ data: { id: string; sourceId: string; width: number; height: number; priceMicros: number }[] }>(response);
    const [job] = body.data;
    expect(job).toMatchObject({ sourceId: source.id, width: 3072, height: 1280, priceMicros: UPSCALE_PRICE_MICROS });
    expect(await balanceMicros(user.sessionActor)).toBe(before - UPSCALE_PRICE_MICROS);

    await vi.waitFor(async () => expect((await getGeneration(user.sessionActor, job.id))?.status).toBe("succeeded"));
    expect(vi.mocked(runUpscale).mock.calls.at(-1)?.[0]).toEqual({ image: SOURCE_IMAGE, variantId: "int8-base" });
  });

  it("refunds it in full when the GPU fails", async () => {
    vi.mocked(runUpscale).mockRejectedValueOnce(new Error("CUDA out of memory"));
    const user = await makeUser("upscale-failed");
    const source = await finishedImage(user);
    const before = await balanceMicros(user.sessionActor);
    signedInAs(user.id);

    const [job] = (await json<{ data: { id: string }[] }>(await upscale(source.id))).data;
    await vi.waitFor(async () => expect((await getGeneration(user.sessionActor, job.id))?.status).toBe("failed"));
    expect(await balanceMicros(user.sessionActor)).toBe(before);
  });

  it("refuses what cannot be upscaled, and charges nothing for it", async () => {
    const owner = await makeUser("upscale-owner");
    const stranger = await makeUser("upscale-stranger");
    const unfinished = await finishedImage(owner, { finished: false });
    const image = await finishedImage(owner);
    const before = await balanceMicros(owner.sessionActor);

    signedInAs(stranger.id);
    expect((await upscale(image.id)).status).toBe(404);

    signedInAs(owner.id);
    expect((await upscale(unfinished.id)).status).toBe(400);

    signedInAs(owner.id);
    const [job] = (await json<{ data: { id: string }[] }>(await upscale(image.id))).data;
    await vi.waitFor(async () => expect((await getGeneration(owner.sessionActor, job.id))?.status).toBe("succeeded"));
    signedInAs(owner.id);
    expect((await upscale(job.id)).status).toBe(400);

    // A visitor has no credit to pay with.
    expect((await upscale(image.id)).status).toBe(401);
    expect(await balanceMicros(owner.sessionActor)).toBe(before - UPSCALE_PRICE_MICROS);
  });

  it("is refused without the credit to pay for it", async () => {
    const user = await makeUser("upscale-broke", { credit: false });
    const source = await finishedImage(user);
    signedInAs(user.id);
    const response = await upscale(source.id);
    expect(response.status).toBe(402);
  });
});
