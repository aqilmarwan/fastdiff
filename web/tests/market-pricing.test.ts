/**
 * Market pricing: every savings claim understates rather than overstates.
 *
 * "Cheapest" and "you saved X" are comparative advertising. These tests pin the
 * rules that keep them defensible: normalise to a comparable image, compare
 * against the cheapest fresh price, and say nothing when there is nothing true
 * to say.
 */

import { describe, expect, it } from "vitest";

import {
  MARKET_PRICES,
  MAX_AGE_DAYS,
  isFresh,
  marketReference,
  priceFor,
  savingAgainstMarket,
} from "@/lib/pricing/market";

const SQUARE = { width: 1024, height: 1024, steps: 30 };
const VERIFIED = new Date("2026-10-13T12:00:00Z");

describe("normalising a competitor's billing to one image", () => {
  it("rounds megapixels up where the competitor does", () => {
    // 1024x1024 is 1.05 MP, which fal bills as 2.
    expect(priceFor({ kind: "per_megapixel", usd: 0.003, rounding: "ceil" }, SQUARE)).toBeCloseTo(
      0.006,
    );
  });

  it("bills exact megapixels where rounding is unstated", () => {
    expect(
      priceFor({ kind: "per_megapixel", usd: 0.0019, rounding: "exact" }, SQUARE),
    ).toBeCloseTo(0.0019 * 1.048576, 8);
  });

  it("picks the step tier the image falls in", () => {
    const tiers = {
      kind: "per_image_by_steps" as const,
      tiers: [
        { maxSteps: 25, usd: 0.002 },
        { maxSteps: 50, usd: 0.0025 },
        { maxSteps: Infinity, usd: 0.01 },
      ],
    };
    expect(priceFor(tiers, { ...SQUARE, steps: 25 })).toBe(0.002);
    expect(priceFor(tiers, { ...SQUARE, steps: 26 })).toBe(0.0025);
    expect(priceFor(tiers, { ...SQUARE, steps: 60 })).toBe(0.01);
  });
});

describe("the reference a saving is measured against", () => {
  it("is the cheapest comparable price, not the most flattering one", () => {
    // fal bills a square schnell image at $0.006; Replicate at $0.003.
    const reference = marketReference("flux1-schnell", { ...SQUARE, steps: 4 }, VERIFIED);
    expect(reference?.price.competitor).toBe("Replicate");
    expect(reference?.usd).toBeCloseTo(0.003);
  });

  it("drops a price once it is stale", () => {
    const later = new Date(VERIFIED.getTime() + (MAX_AGE_DAYS + 1) * 86_400_000);
    expect(marketReference("sdxl", SQUARE, later)).toBeNull();
  });

  it("every price on file names a source and a date", () => {
    for (const price of MARKET_PRICES) {
      expect(price.source, price.product).toMatch(/^https:\/\//);
      expect(price.verifiedOn, price.product).toMatch(/^\d{4}-\d{2}-\d{2}$/);
      expect(isFresh(price, new Date(`${price.verifiedOn}T00:00:00Z`))).toBe(true);
    }
  });
});

describe("savings claims", () => {
  it("reports the saving against the cheapest reference", () => {
    const saving = savingAgainstMarket("flux1-schnell", { ...SQUARE, steps: 4 }, 0.001, VERIFIED);
    expect(saving?.usd).toBeCloseTo(0.002);
    expect(saving?.fraction).toBeCloseTo(2 / 3);
  });

  it("says nothing when we are not cheaper", () => {
    expect(savingAgainstMarket("sdxl", SQUARE, 0.01, VERIFIED)).toBeNull();
    expect(savingAgainstMarket("sdxl", SQUARE, 0.0019 * 1.048576, VERIFIED)).toBeNull();
  });

  it("says nothing when no fresh reference exists", () => {
    const stale = new Date("2027-06-01T00:00:00Z");
    expect(savingAgainstMarket("qwen-image", SQUARE, 0.0001, stale)).toBeNull();
  });
});
