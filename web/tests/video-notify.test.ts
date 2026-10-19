/**
 * "Your clip is ready" (docs/video-launch-prompt.md, decision 9): sent only to
 * those who asked for it, only when email is configured, and saying which clip.
 */

import { afterEach, describe, expect, it, vi } from "vitest";

import { db } from "@/lib/db";
import { userSettings } from "@/lib/db/schema";
import { clipReadyEmail, notifyClipReady } from "@/lib/video/notify";

import { makeUser } from "./helpers";

afterEach(() => {
  vi.unstubAllEnvs();
  vi.restoreAllMocks();
});

describe("the email", () => {
  it("names the mode, quotes the prompt and links to the clip", () => {
    const email = clipReadyEmail({ id: "abc", mode: "cinema", prompt: "a lighthouse <at> dusk" }, "https://example.test");
    expect(email.subject).toBe("Your Cinema clip is ready");
    expect(email.text).toContain("https://example.test/library/abc");
    expect(email.html).toContain("a lighthouse &lt;at&gt; dusk");
  });
});

describe("sending it", () => {
  it("goes only to someone who opted in, and only with email configured", async () => {
    vi.stubEnv("AUTH_RESEND_KEY", "re_test");
    vi.stubEnv("AUTH_EMAIL_FROM", "clips@example.test");
    vi.stubEnv("AUTH_URL", "https://example.test");
    const send = vi.spyOn(globalThis, "fetch").mockResolvedValue(new Response("{}", { status: 200 }));

    const quiet = await makeUser("notify-off");
    expect(await notifyClipReady({ id: "j1", ownerId: quiet.id, mode: "quick", prompt: "x" })).toBe(false);

    const keen = await makeUser("notify-on");
    await db.insert(userSettings).values({ ownerId: keen.id, notifyVideoEmail: true });
    expect(await notifyClipReady({ id: "j2", ownerId: keen.id, mode: "quick", prompt: "x" })).toBe(true);
    expect(send).toHaveBeenCalledTimes(1);
    expect(String(send.mock.calls[0][0])).toBe("https://api.resend.com/emails");

    vi.stubEnv("AUTH_RESEND_KEY", "");
    expect(await notifyClipReady({ id: "j3", ownerId: keen.id, mode: "quick", prompt: "x" })).toBe(false);
  });
});
