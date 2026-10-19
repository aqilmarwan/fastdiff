/**
 * Private storage (docs/video-launch-prompt.md, 9.2): one prefix per user, and
 * signed URLs that work for exactly what they were signed for, until they
 * expire. Runs against the in-memory store, whose URLs are checked the way
 * R2 checks its own.
 */

import { afterEach, describe, expect, it, vi } from "vitest";

import { clipKey, posterKey, storage, uploadKey, userPrefix } from "@/lib/storage";

import { testStore } from "./memory-storage";

const MP4 = new Uint8Array([0, 0, 0, 24, 102, 116, 121, 112]);

afterEach(() => {
  testStore.clockOffsetMs = 0;
});

describe("keys", () => {
  it("keep everything a user owns under one prefix", () => {
    for (const key of [clipKey("u1", "j1"), posterKey("u1", "j1"), uploadKey("u1", "up1", "png")]) {
      expect(key.startsWith(userPrefix("u1"))).toBe(true);
    }
    expect(clipKey("u1", "j1")).toBe("u/u1/j1/clip.mp4");
  });
});

describe("a presigned PUT", () => {
  it("stores what is sent to it", async () => {
    const { url } = await storage().presignPut("u/a/put/clip.mp4", "video/mp4");
    const response = await fetch(url, { method: "PUT", body: MP4, headers: { "Content-Type": "video/mp4" } });
    expect(response.status).toBe(200);
    expect(await storage().head("u/a/put/clip.mp4")).toEqual({ bytes: MP4.byteLength, contentType: "video/mp4" });
  });

  it("refuses another content type", async () => {
    const { url } = await storage().presignPut("u/a/type/clip.mp4", "video/mp4");
    const response = await fetch(url, { method: "PUT", body: MP4, headers: { "Content-Type": "text/html" } });
    expect(response.status).toBe(403);
    expect(await storage().head("u/a/type/clip.mp4")).toBeNull();
  });

  it("refuses once it has expired", async () => {
    const { url } = await storage().presignPut("u/a/late/clip.mp4", "video/mp4", 60);
    testStore.clockOffsetMs = 61_000;
    const response = await fetch(url, { method: "PUT", body: MP4, headers: { "Content-Type": "video/mp4" } });
    expect(response.status).toBe(403);
  });

  it("cannot be pointed at another key", async () => {
    const { url } = await storage().presignPut("u/a/mine/clip.mp4", "video/mp4");
    const forged = url.replace("/u/a/mine/", "/u/b/theirs/");
    const response = await fetch(forged, { method: "PUT", body: MP4, headers: { "Content-Type": "video/mp4" } });
    expect(response.status).toBe(403);
  });
});

describe("a presigned GET", () => {
  it("serves the object, as a download when named", async () => {
    await storage().put("u/a/get/clip.mp4", MP4, "video/mp4");
    const { url } = await storage().presignGet("u/a/get/clip.mp4", { filename: "centshot-clip.mp4" });
    const response = await fetch(url);
    expect(response.status).toBe(200);
    expect(new Uint8Array(await response.arrayBuffer())).toEqual(MP4);
    expect(response.headers.get("content-disposition")).toContain("centshot-clip.mp4");
  });

  it("serves the type it was minted for, whatever was stored", async () => {
    await storage().put("u/a/typed/clip.mp4", MP4, "text/html");
    const { url } = await storage().presignGet("u/a/typed/clip.mp4", { contentType: "video/mp4" });
    expect((await fetch(url)).headers.get("content-type")).toBe("video/mp4");
  });

  it("cannot be used to write", async () => {
    const { url } = await storage().presignGet("u/a/ro/clip.mp4");
    const response = await fetch(url, { method: "PUT", body: MP4, headers: { "Content-Type": "video/mp4" } });
    expect(response.status).toBe(403);
  });
});

describe("closing an account", () => {
  it("removes everything under the user's prefix and nothing else", async () => {
    await storage().put(clipKey("closing", "j1"), MP4, "video/mp4");
    await storage().put(uploadKey("closing", "up1", "png"), MP4, "image/png");
    await storage().put(clipKey("staying", "j1"), MP4, "video/mp4");
    expect(await storage().deletePrefix(userPrefix("closing"))).toBe(2);
    expect(await storage().head(clipKey("staying", "j1"))).not.toBeNull();
  });
});

describe("the R2 store", () => {
  it("sends the bytes themselves, so a PUT has a length R2 accepts", async () => {
    const { R2Store } = await import("@/lib/storage");
    const store = new R2Store({ accountId: "acct", accessKeyId: "id", secretAccessKey: "secret", bucket: "user" });
    const sent: { url: string; init: RequestInit | undefined }[] = [];
    const spy = vi.spyOn(globalThis, "fetch").mockImplementation(async (input, init) => {
      sent.push({ url: String(input), init });
      return new Response(null, { status: 200 });
    });
    try {
      await store.put("u/a/b/start.png", MP4, "image/png");
    } finally {
      spy.mockRestore();
    }
    // A stream body goes out chunked, and R2 refuses a chunked PUT (411).
    expect(sent).toHaveLength(1);
    expect(sent[0].url).toBe("https://acct.r2.cloudflarestorage.com/user/u/a/b/start.png");
    expect(sent[0].init?.body).toBe(MP4);
    expect(new Headers(sent[0].init?.headers).get("authorization")).toMatch(/^AWS4-HMAC-SHA256 /);
  });
});
