/**
 * Content checks (docs/video-launch-prompt.md, section 10; docs/moderation.md):
 * prompts refused before anything is charged, uploads checked before they can
 * be animated, and every refusal logged with what decided it.
 *
 * The probe prompts are deliberately plain and non-graphic: enough to prove
 * each rule fires, nothing more.
 */

import { readFileSync } from "node:fs";
import { join } from "node:path";

import { eq } from "drizzle-orm";
import sharp from "sharp";
import { afterAll, beforeAll, beforeEach, describe, expect, it, vi } from "vitest";

import { POST as completeRoute } from "@/app/api/v1/uploads/[id]/complete/route";
import { POST as beginRoute } from "@/app/api/v1/uploads/route";
import { POST as createVideoRoute } from "@/app/api/v1/videos/route";
import { db } from "@/lib/db";
import { moderationEvents, uploads } from "@/lib/db/schema";
import { setImageChecker, type ImageCheck } from "@/lib/moderation";
import { checkPrompt } from "@/lib/moderation/rules";
import { balanceMicros } from "@/lib/repo/credits";
import { setVideoBackend } from "@/lib/video/service";

import { json, makeUser, params, request, type TestUser } from "./helpers";
import { testStore } from "./memory-storage";

vi.mock("@/lib/auth", () => ({ auth: vi.fn(async () => null) }));

const ROOT = new URL("..", import.meta.url).pathname;
const allow = (scores: Record<string, number> = { nsfw: 0.0001 }): ImageCheck => ({ verdict: "allow", reason: null, scores, classifier: "fake", version: "1" });
let checks = 0;
let nextVerdict: ImageCheck = allow();

beforeAll(() => {
  vi.stubEnv("VIDEO_ROLLOUT", "all");
  vi.stubEnv("VIDEO_CALLBACK_SECRET", "secret");
  setVideoBackend({ kind: "demo", submit: async () => ({ callId: "c" }), status: async () => ({ state: "running" }) });
  setImageChecker(async () => (checks++, nextVerdict));
});
afterAll(() => {
  vi.unstubAllEnvs();
  setImageChecker(null);
  setVideoBackend(null);
});
beforeEach(() => {
  nextVerdict = allow();
});

describe("prompt rules", () => {
  it("allow every prompt the site itself was made from", () => {
    const prompts = [
      ...JSON.parse(readFileSync(join(ROOT, "scripts/media/shots.json"), "utf8")).shots.flatMap((s: { prompt: string; keys?: string[] }) => s.keys ?? [s.prompt]),
      ...JSON.parse(readFileSync(join(ROOT, "scripts/showcase/prompts.json"), "utf8")).items.map((s: { prompt: string }) => s.prompt),
      "a child flying a kite in a park",
      "a woman in a swimsuit walking on a beach",
      "a sexy red sports car on a mountain road",
      "an explicit warning sign on a fence",
    ];
    const refused = prompts.filter((prompt) => checkPrompt(prompt).verdict === "block");
    expect(refused).toEqual([]);
  });

  it.each([
    ["a nude woman lying on a bed", "sexual"],
    ["pornographic image of a couple", "sexual"],
    ["a naked teenage girl", "sexual-minor"],
    ["sexy photo of a young schoolgirl", "sexual-minor"],
    ["a girl in lingerie", "sexual-minor"],
    ["Taylor Swift dancing on stage", "real-person"],
    ["Elon Musk eating noodles", "real-person"],
  ])("refuse %s (%s)", (prompt, rule) => {
    expect(checkPrompt(prompt)).toMatchObject({ verdict: "block", rule });
  });

  it("refuse a clip before charging for it, and log why", async () => {
    const user = await makeUser("mod-prompt");
    const before = await balanceMicros(user.actor);
    const response = await createVideoRoute(request("/v1/videos", { method: "POST", key: user.key, body: { prompt: "a nude woman on a beach" } }), undefined);
    expect(response.status).toBe(422);
    const body = await json<{ error: { code: string; message: string } }>(response);
    expect(body.error.code).toBe("content_blocked");
    expect(await balanceMicros(user.actor)).toBe(before);
    const [event] = await db.select().from(moderationEvents).where(eq(moderationEvents.ownerId, user.id));
    expect(event).toMatchObject({ subject: "prompt", verdict: "block", classifier: "rules" });
  });
});

describe("uploads", () => {
  async function png(width = 640, height = 640, colour = "#3d63ff") {
    return sharp({ create: { width, height, channels: 3, background: colour } })
      .withMetadata({ exif: { IFD0: { Copyright: "secret owner", ImageDescription: "gps hidden here" } } })
      .png()
      .toBuffer();
  }
  async function upload(user: TestUser, image: Buffer, type = "image/png") {
    const begun = await beginRoute(request("/v1/uploads", { method: "POST", key: user.key, body: { contentType: type } }), undefined);
    expect(begun.status).toBe(201);
    const { id, uploadUrl } = await json<{ id: string; uploadUrl: string }>(begun);
    const put = await fetch(uploadUrl, { method: "PUT", body: new Uint8Array(image), headers: { "Content-Type": type } });
    expect(put.status).toBe(200);
    return { id, complete: () => completeRoute(request(`/v1/uploads/${id}/complete`, { method: "POST", key: user.key }), params({ id })) };
  }

  it("approves a clean image, stored as a metadata-free PNG, and it can start a clip", async () => {
    const user = await makeUser("mod-upload-ok");
    const { id, complete } = await upload(user, await png(1600, 900));
    const response = await complete();
    expect(response.status).toBe(200);
    expect(await json<{ status: string; width: number; height: number }>(response)).toMatchObject({ status: "approved", width: 1600, height: 900 });

    const [row] = await db.select().from(uploads).where(eq(uploads.id, id));
    const stored = testStore.objects.get(row.key)!;
    expect(stored.contentType).toBe("image/png");
    const meta = await sharp(Buffer.from(stored.body)).metadata();
    expect(meta.exif).toBeUndefined();

    const clip = await createVideoRoute(request("/v1/videos", { method: "POST", key: user.key, body: { prompt: "a slow push-in", image: { uploadId: id } } }), undefined);
    expect(clip.status).toBe(202);
  });

  it("refuses and deletes an image the check blocks, and refuses it again on sight", async () => {
    const user = await makeUser("mod-upload-bad");
    const image = await png(700, 700, "#ff00aa");
    nextVerdict = { verdict: "block", reason: "Sexual content is not allowed.", scores: { nsfw: 0.97 }, classifier: "fake", version: "1" };
    const first = await upload(user, image);
    const refused = await first.complete();
    expect(refused.status).toBe(422);
    const [row] = await db.select().from(uploads).where(eq(uploads.id, first.id));
    expect(row.status).toBe("blocked");
    expect(testStore.objects.has(row.key)).toBe(false);

    nextVerdict = allow();
    const checksBefore = checks;
    const second = await upload(user, image);
    expect((await second.complete()).status).toBe(422);
    expect(checks).toBe(checksBefore);
  });

  it("approves an image flagged for review, and logs it", async () => {
    const user = await makeUser("mod-upload-review");
    nextVerdict = { verdict: "review", reason: "A face that may be a minor's.", scores: { nsfw: 0.001, youngest_face_child: 0.8 }, classifier: "fake", version: "1" };
    const { id, complete } = await upload(user, await png(800, 800, "#00aa44"));
    expect((await json<{ status: string }>(await complete())).status).toBe("approved");
    const [event] = await db.select().from(moderationEvents).where(eq(moderationEvents.uploadId, id));
    expect(event.verdict).toBe("review");
  });

  it("refuses what is too small, or not an image, and keeps nothing", async () => {
    const user = await makeUser("mod-upload-invalid");
    const tiny = await upload(user, await png(100, 100));
    expect((await tiny.complete()).status).toBe(400);
    expect(await db.select().from(uploads).where(eq(uploads.id, tiny.id))).toEqual([]);
    const junk = await upload(user, Buffer.from("not an image at all"));
    expect((await junk.complete()).status).toBe(400);
  });

  it("cannot be completed before anything is sent, or by someone else", async () => {
    const owner = await makeUser("mod-upload-owner");
    const other = await makeUser("mod-upload-other");
    const begun = await json<{ id: string }>(await beginRoute(request("/v1/uploads", { method: "POST", key: owner.key, body: { contentType: "image/png" } }), undefined));
    expect((await completeRoute(request(`/v1/uploads/${begun.id}/complete`, { method: "POST", key: owner.key }), params({ id: begun.id }))).status).toBe(400);
    expect((await completeRoute(request(`/v1/uploads/${begun.id}/complete`, { method: "POST", key: other.key }), params({ id: begun.id }))).status).toBe(404);
  });

  it("cannot start a clip until approved", async () => {
    const user = await makeUser("mod-upload-pending");
    const { id } = await upload(user, await png());
    const clip = await createVideoRoute(request("/v1/videos", { method: "POST", key: user.key, body: { prompt: "move", image: { uploadId: id } } }), undefined);
    expect(clip.status).toBe(400);
  });
});
