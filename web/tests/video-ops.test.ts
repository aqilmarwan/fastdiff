/**
 * What video costs and earns, and telling the admins when it needs them
 * (docs/video-launch-prompt.md, V5). The days are fixed in 2031 so other
 * tests' clips, made today, never land in them.
 */

import { afterEach, describe, expect, it, vi } from "vitest";

import { db } from "@/lib/db";
import { generations, moderationEvents } from "@/lib/db/schema";
import { gpuCostUsd, videoModeById } from "@/lib/pricing/video";
import { claimAlert, recentAlerts, settledBetween, spendByDay } from "@/lib/repo/ops";
import { alertsFor, checkVideoAlerts } from "@/lib/video/alerts";

import { makeUser } from "./helpers";

const DAY = new Date("2031-03-10T12:00:00Z");
const CINEMA = videoModeById("cinema")!;
const QUICK = videoModeById("quick")!;

afterEach(() => {
  vi.unstubAllEnvs();
  vi.restoreAllMocks();
});

async function clip(ownerId: string, values: Partial<typeof generations.$inferInsert>) {
  const [row] = await db
    .insert(generations)
    .values({
      ownerId,
      kind: "video",
      variantId: CINEMA.variants.t2v,
      prompt: "fog over a lake, one continuous shot",
      steps: 4,
      guidance: 1,
      seed: 7,
      width: 1280,
      height: 720,
      mode: "cinema",
      status: "succeeded",
      priceMicros: CINEMA.priceMicros,
      createdAt: DAY,
      completedAt: DAY,
      ...values,
    })
    .returning();
  return row;
}

const metrics = (gpuSeconds: number) => ({ cold: false, coldStartSeconds: 0, gpuSeconds, renderSeconds: gpuSeconds });

describe("spend by day", () => {
  it("counts what was delivered, failed, withheld and refunded, and what the GPU cost", async () => {
    const user = await makeUser("ops-spend");
    await clip(user.id, { videoMetrics: metrics(62) });
    await clip(user.id, { videoMetrics: metrics(70) });
    await clip(user.id, { status: "failed", videoMetrics: metrics(30) });
    const withheld = await clip(user.id, { status: "failed", videoMetrics: metrics(64) });
    await db.insert(moderationEvents).values({
      ownerId: user.id,
      subject: "output",
      verdict: "block",
      classifier: "falconsai",
      version: "1",
      scores: { nsfw: 0.9 },
      generationId: withheld.id,
      createdAt: DAY,
    });
    await clip(user.id, { mode: "quick", priceMicros: QUICK.priceMicros, videoMetrics: metrics(18) });
    await db.insert(moderationEvents).values({ ownerId: user.id, subject: "prompt", verdict: "block", classifier: "rules", version: "1", scores: {}, createdAt: DAY });

    const [today, yesterday] = await spendByDay(2, DAY);
    expect(today.day).toBe("2031-03-10");
    const cinema = today.modes.find((row) => row.mode === "cinema")!;
    expect([cinema.made, cinema.failed, cinema.withheld]).toEqual([2, 1, 1]);
    expect(cinema.gpuSeconds).toBe(62 + 70 + 30 + 64);
    expect(cinema.gpuUsd).toBeCloseTo(gpuCostUsd(CINEMA, 226), 6);
    expect(cinema.revenueUsd).toBeCloseTo(0.18, 6);
    expect(cinema.refundedUsd).toBeCloseTo(0.18, 6);
    expect(today.modes.find((row) => row.mode === "quick")!.made).toBe(1);
    expect(today.blocks).toEqual({ prompt: 1, upload: 0, output: 1 });
    expect(yesterday.modes.every((row) => row.made === 0)).toBe(true);
  });
});

describe("the alerts", () => {
  const quiet = { made: 10, failed: 0 };

  it("warn at 80% of the breaker, and say so when it trips", () => {
    expect(alertsFor({ spendUsd: 39, breakerUsd: 50, lastHour: quiet })).toEqual([]);
    expect(alertsFor({ spendUsd: 40, breakerUsd: 50, lastHour: quiet }).map((alert) => alert.kind)).toEqual(["breaker-near"]);
    expect(alertsFor({ spendUsd: 50, breakerUsd: 50, lastHour: quiet }).map((alert) => alert.kind)).toEqual(["breaker-tripped"]);
  });

  it("call out an hour in which a quarter of clips failed, but not a handful", () => {
    expect(alertsFor({ spendUsd: 0, breakerUsd: 50, lastHour: { made: 3, failed: 1 } })).toEqual([]);
    expect(alertsFor({ spendUsd: 0, breakerUsd: 50, lastHour: { made: 1, failed: 3 } })).toEqual([]);
    const [alert] = alertsFor({ spendUsd: 0, breakerUsd: 50, lastHour: { made: 6, failed: 2 } });
    expect(alert.kind).toBe("failures");
    expect(alert.subject).toBe("2 of the last hour's 8 clips failed");
  });

  it("count the last hour's failures, leaving out what moderation withheld", async () => {
    const user = await makeUser("ops-hour");
    const at = new Date("2031-04-02T09:30:00Z");
    await clip(user.id, { createdAt: at, completedAt: at });
    await clip(user.id, { status: "failed", createdAt: at, completedAt: at });
    const withheld = await clip(user.id, { status: "failed", createdAt: at, completedAt: at });
    await db.insert(moderationEvents).values({ subject: "output", verdict: "block", classifier: "falconsai", version: "1", scores: {}, generationId: withheld.id });
    expect(await settledBetween(new Date("2031-04-02T09:00:00Z"), new Date("2031-04-02T10:00:00Z"))).toEqual({ made: 1, failed: 1 });
  });

  it("are claimed once a day per kind", async () => {
    const now = new Date("2031-05-01T08:00:00Z");
    expect(await claimAlert("breaker-near", { spendUsd: 41 }, now)).toBe(true);
    expect(await claimAlert("breaker-near", { spendUsd: 45 }, now)).toBe(false);
    expect(await claimAlert("breaker-near", { spendUsd: 41 }, new Date("2031-05-02T08:00:00Z"))).toBe(true);
    expect((await recentAlerts(2, new Date("2031-05-02T09:00:00Z"))).map((alert) => alert.day)).toEqual(["2031-05-02", "2031-05-01"]);
  });

  it("email the admins once, and try again next hour if the email did not go", async () => {
    vi.stubEnv("ADMIN_EMAILS", "founder@example.test");
    vi.stubEnv("AUTH_RESEND_KEY", "re_test");
    vi.stubEnv("AUTH_EMAIL_FROM", "ops@example.test");
    vi.stubEnv("VIDEO_DAILY_BREAKER_USD", "0.01");
    const user = await makeUser("ops-breaker");
    const now = new Date("2031-06-01T15:00:00Z");
    await clip(user.id, { createdAt: now, completedAt: now, videoMetrics: metrics(600) });

    const send = vi.spyOn(globalThis, "fetch").mockResolvedValueOnce(new Response("down", { status: 500 }));
    await expect(checkVideoAlerts(now)).rejects.toThrow(/Resend refused/);
    send.mockResolvedValue(new Response("{}", { status: 200 }));
    expect(await checkVideoAlerts(now)).toEqual(["breaker-tripped"]);
    expect(await checkVideoAlerts(now)).toEqual([]);
    expect(send).toHaveBeenCalledTimes(2);
    const body = JSON.parse(String(send.mock.calls[1][1]?.body));
    expect(body.to).toEqual(["founder@example.test"]);
    expect(body.subject).toContain("daily spend breaker tripped");
  });

  it("send nothing, and claim nothing, without email or anyone to send to", async () => {
    vi.stubEnv("ADMIN_EMAILS", "");
    expect(await checkVideoAlerts(new Date("2031-07-01T00:00:00Z"))).toEqual([]);
  });
});
