/**
 * /v1/videos (docs/video-launch-prompt.md, section 11): the same clip as the
 * studio makes, behind an API key, with retries made safe by Idempotency-Key
 * and a contract published only while video is rolled out.
 */

import { afterAll, beforeAll, beforeEach, describe, expect, it, vi } from "vitest";

import { GET as openapiRoute } from "@/app/api/openapi/route";
import { GET as getGenerationRoute } from "@/app/api/v1/generations/[id]/route";
import { GET as getVideoRoute } from "@/app/api/v1/videos/[id]/route";
import { GET as presetsRoute } from "@/app/api/v1/videos/presets/route";
import { POST as createRoute } from "@/app/api/v1/videos/route";
import { POST as callbackRoute } from "@/app/api/internal/video-jobs/[id]/route";
import { videoModeById } from "@/lib/pricing/video";
import { balanceMicros } from "@/lib/repo/credits";
import { DemoVideoBackend } from "@/lib/video/demo-backend";
import { setVideoBackend } from "@/lib/video/service";
import { SIGNATURE_HEADER, signCallback } from "@/lib/video/signature";

import { json, makeUser, params, request } from "./helpers";

vi.mock("@/lib/auth", () => ({ auth: vi.fn(async () => null) }));

const CINEMA = videoModeById("cinema")!;

beforeEach(() => {
  // The same environment for every test, whatever the one before it changed or
  // left behind when it failed: tests run in a shuffled order.
  vi.unstubAllEnvs();
  vi.stubEnv("VIDEO_CALLBACK_SECRET", "test-callback-secret");
  vi.stubEnv("VIDEO_ROLLOUT", "all");
});
beforeAll(() => {
  setVideoBackend(
    new DemoVideoBackend(async (url, body) => {
      const id = url.split("/").pop()!;
      await callbackRoute(new Request(url, { method: "POST", headers: { [SIGNATURE_HEADER]: signCallback(body) }, body }), params({ id }));
    }, 0),
  );
});
afterAll(() => {
  vi.unstubAllEnvs();
  setVideoBackend(null);
});

const post = (key: string, body: unknown, headers: Record<string, string> = {}) =>
  createRoute(request("/v1/videos", { method: "POST", key, body, headers }), undefined);

describe("POST /v1/videos", () => {
  it("queues and charges a clip, and points at it", async () => {
    const user = await makeUser("api-video");
    const before = await balanceMicros(user.actor);
    const response = await post(user.key, { prompt: "a dune at dawn", mode: "cinema", format: "9:16" });
    expect(response.status).toBe(202);
    const video = await json<{ id: string; status: string; priceMicros: number; width: number; height: number }>(response);
    expect(response.headers.get("location")).toBe(`/v1/videos/${video.id}`);
    expect(video).toMatchObject({ status: "queued", priceMicros: CINEMA.priceMicros, width: 720, height: 1280 });
    expect(await balanceMicros(user.actor)).toBe(before - CINEMA.priceMicros);

    await vi.waitFor(async () => {
      const fetched = await json<{ status: string; video: { url: string } | null }>(await getVideoRoute(request(`/v1/videos/${video.id}`, { key: user.key }), params({ id: video.id })));
      expect(fetched.status).toBe("succeeded");
      expect(fetched.video?.url).toBeTruthy();
    });
  });

  it("makes a retry with the same Idempotency-Key the same, already-paid job", async () => {
    const user = await makeUser("api-idempotent");
    const before = await balanceMicros(user.actor);
    const headers = { "Idempotency-Key": "clip-0001" };
    const first = await post(user.key, { prompt: "fog" }, headers);
    const again = await post(user.key, { prompt: "fog" }, headers);
    expect(first.status).toBe(202);
    expect(again.status).toBe(200);
    expect((await json<{ id: string }>(again)).id).toBe((await json<{ id: string }>(first)).id);
    expect(await balanceMicros(user.actor)).toBe(before - CINEMA.priceMicros);
  });

  it("charges once when two identical requests race", async () => {
    const user = await makeUser("api-race");
    const before = await balanceMicros(user.actor);
    const headers = { "Idempotency-Key": "race-1" };
    const [a, b] = await Promise.all([post(user.key, { prompt: "rain" }, headers), post(user.key, { prompt: "rain" }, headers)]);
    expect([a.status, b.status].sort()).toEqual([200, 202]);
    expect((await json<{ id: string }>(a)).id).toBe((await json<{ id: string }>(b)).id);
    expect(await balanceMicros(user.actor)).toBe(before - CINEMA.priceMicros);
  });

  it("refuses a malformed Idempotency-Key", async () => {
    const user = await makeUser("api-bad-key");
    expect((await post(user.key, { prompt: "x" }, { "Idempotency-Key": "has spaces in it" })).status).toBe(400);
  });
});

describe("the two APIs stay apart", () => {
  it("does not show a clip as a generation", async () => {
    const user = await makeUser("api-apart");
    const { id } = await json<{ id: string }>(await post(user.key, { prompt: "a tram at night" }));
    expect((await getGenerationRoute(request(`/v1/generations/${id}`, { key: user.key }), params({ id }))).status).toBe(404);
  });
});

describe("presets", () => {
  it("lists the eight camera moves", async () => {
    const user = await makeUser("api-presets");
    const { data } = await json<{ data: { id: string }[] }>(await presetsRoute(request("/v1/videos/presets", { key: user.key }), undefined));
    expect(data.map((preset) => preset.id)).toEqual(["push-in", "pull-back", "orbit", "crane-up", "track", "handheld", "fpv", "locked"]);
  });
});

describe("the published contract", () => {
  const paths = async () => Object.keys((await json<{ paths: Record<string, unknown> }>(await openapiRoute(new Request("http://test.local/openapi.json")))).paths);

  it("includes video only while it is rolled out", async () => {
    expect(await paths()).toContain("/v1/videos");
    vi.stubEnv("VIDEO_ROLLOUT", "off");
    expect(await paths()).not.toContain("/v1/videos");
  });
});
