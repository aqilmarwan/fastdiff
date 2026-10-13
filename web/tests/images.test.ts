/**
 * The image route: an owner's image as real image bytes, a thumbnail on
 * request, and nobody else's -- ever.
 */

import sharp from "sharp";
import { beforeAll, describe, expect, it, vi } from "vitest";

import { GET as imageRoute } from "@/app/api/images/[id]/route";
import { auth } from "@/lib/auth";
import { createGeneration, markSucceeded } from "@/lib/repo/generations";
import { makeUser, params, type TestUser } from "./helpers";

vi.mock("@/lib/auth", () => ({ auth: vi.fn(async () => null) }));
const as = (userId: string | null) =>
  vi.mocked(auth as unknown as () => Promise<unknown>).mockResolvedValue(userId ? { user: { id: userId } } : null);

let owner: TestUser;
let imageId: string;
let pendingId: string;

beforeAll(async () => {
  owner = await makeUser("image-owner");
  // A real 1024x1024 PNG, as the backend returns them.
  const png = await sharp({ create: { width: 1024, height: 1024, channels: 3, background: "#3d63ff" } }).png().toBuffer();
  const input = {
    variantId: "int8-base",
    prompt: "a cobalt square",
    negativePrompt: "",
    steps: 30,
    guidance: 6.5,
    seed: 1,
    width: 1024,
    height: 1024,
  };
  const job = await createGeneration(owner.actor, input);
  await markSucceeded(job.id, {
    imageUrl: `data:image/png;base64,${png.toString("base64")}`,
    metrics: { cold: false, latencyMs: { coldLoad: 0, denoise: 1, vaeDecode: 1, total: 2 }, throughputStepsPerSec: 1, vramPeakGB: 1 },
  });
  imageId = job.id;
  pendingId = (await createGeneration(owner.actor, input)).id;
});

const get = (id: string, query = "") => imageRoute(new Request(`http://test.local/api/images/${id}${query}`), params({ id }));

describe("the owner", () => {
  it("gets the original PNG, cacheable privately and for good", async () => {
    as(owner.id);
    const response = await get(imageId);
    expect(response.status).toBe(200);
    expect(response.headers.get("content-type")).toBe("image/png");
    expect(response.headers.get("cache-control")).toBe("private, max-age=31536000, immutable");
    const meta = await sharp(Buffer.from(await response.arrayBuffer())).metadata();
    expect([meta.width, meta.height]).toEqual([1024, 1024]);
  });

  it("gets a WebP thumbnail at an offered width, and only those", async () => {
    as(owner.id);
    const thumb = await get(imageId, "?w=384");
    expect(thumb.headers.get("content-type")).toBe("image/webp");
    expect((await sharp(Buffer.from(await thumb.arrayBuffer())).metadata()).width).toBe(384);

    as(owner.id);
    // An arbitrary width would let anyone make the server resize to any size.
    expect((await get(imageId, "?w=4000")).headers.get("content-type")).toBe("image/png");
  });

  it("can download it as a file", async () => {
    as(owner.id);
    const response = await get(imageId, "?download=1");
    expect(response.headers.get("content-disposition")).toMatch(/^attachment; filename=".+\.png"$/);
  });

  it("gets a 404 for a job that has not finished", async () => {
    as(owner.id);
    expect((await get(pendingId)).status).toBe(404);
  });
});

describe("anyone else", () => {
  it("gets a 404, signed in as someone else or not at all", async () => {
    const other = await makeUser("image-other");
    as(other.id);
    expect((await get(imageId)).status).toBe(404);
    as(null);
    expect((await get(imageId)).status).toBe(404);
  });
});
