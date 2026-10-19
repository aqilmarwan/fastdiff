/**
 * Video pricing (docs/video-launch-prompt.md, decision 4): a video mode is sold
 * only below the cheapest comparable seller, and every comparison is like for
 * like -- same model, same resolution, same length -- sourced and dated.
 */

import { describe, expect, it } from "vitest";

import { microsToUsd } from "@/lib/pricing/config";
import { VIDEO_MARKET_PRICES, clipPriceFor, videoMarketReference } from "@/lib/pricing/market";
import {
  VIDEO_FORMAT_IDS,
  VIDEO_MODES,
  VIDEO_TASKS,
  clipSeconds,
  videoModeById,
  videoSaving,
} from "@/lib/pricing/video";

const VERIFIED = new Date("2026-10-19T12:00:00Z");

describe("normalising a seller's billing to one clip", () => {
  it("prices a per-video seller by resolution, and not at all where they do not sell it", () => {
    const billing = { kind: "per_video" as const, usd: { "720p": 0.15 } };
    expect(clipPriceFor(billing, { resolution: "720p", frames: 121 })).toBe(0.15);
    expect(clipPriceFor(billing, { resolution: "480p", frames: 81 })).toBeNull();
  });

  it("counts a per-second seller's seconds at their own frame rate", () => {
    // fal counts at 16 fps: 81 frames bill as 5.0625 s.
    const billing = { kind: "per_second" as const, usd: { "720p": 0.08 }, countedFps: 16 };
    expect(clipPriceFor(billing, { resolution: "720p", frames: 81 })).toBeCloseTo(0.405, 6);
  });
});

describe("the market reference", () => {
  it("is the cheapest fresh comparable price", () => {
    const reference = videoMarketReference("wan2.2-a14b-t2v", { resolution: "720p", frames: 81 }, VERIFIED);
    expect(reference?.price.competitor).toBe("Replicate");
    expect(reference?.usd).toBe(0.1);
  });

  it("is null once every price on file is stale", () => {
    const later = new Date("2027-01-01T00:00:00Z");
    expect(videoMarketReference("wan2.2-5b", { resolution: "720p", frames: 121 }, later)).toBeNull();
  });

  it("is sourced and dated for every entry", () => {
    for (const price of VIDEO_MARKET_PRICES) {
      expect(price.source, price.product).toMatch(/^https:\/\//);
      expect(price.verifiedOn, price.product).toMatch(/^\d{4}-\d{2}-\d{2}$/);
    }
  });
});

describe("the video modes", () => {
  it.each(VIDEO_MODES.map((mode) => [mode.id, mode] as const))("%s is priced below the cheapest comparable seller for every task", (_, mode) => {
    for (const task of VIDEO_TASKS) {
      const saving = videoSaving(mode, task, VERIFIED);
      expect(saving, `${mode.id} ${task}`).not.toBeNull();
      expect(microsToUsd(mode.priceMicros)).toBeLessThan(saving!.reference.usd);
    }
  });

  it("are five-second clips in both formats, rendered natively", () => {
    for (const mode of VIDEO_MODES) {
      expect(clipSeconds(mode)).toBeGreaterThanOrEqual(5);
      expect(clipSeconds(mode)).toBeLessThan(5.2);
      for (const format of VIDEO_FORMAT_IDS) {
        const { width, height } = mode.sizes[format];
        expect(format === "16:9" ? width > height : height > width, `${mode.id} ${format}`).toBe(true);
        // Every size a video engine renders is a multiple of 16.
        expect(width % 16, `${mode.id} ${format}`).toBe(0);
        expect(height % 16, `${mode.id} ${format}`).toBe(0);
      }
    }
  });

  it("are found by id, and only real ones", () => {
    expect(videoModeById("cinema")?.label).toBe("Cinema");
    expect(videoModeById("fast")).toBeUndefined();
  });
});
