/**
 * The price list keeps its promises.
 *
 * "Cheapest per image" is the headline, and these are the checks that it is
 * still true of the numbers in lib/pricing/config.ts: if someone raises a price
 * past the market, or a plan stops beating pay-as-you-go, this fails before a
 * customer sees it.
 */

import { describe, expect, it } from "vitest";

import { FALLBACK_VARIANTS } from "@/lib/catalog";
import { isSellable } from "@/lib/licensing";
import {
  ANNUAL_DISCOUNT,
  DEFAULT_MODE,
  FREE,
  MODES,
  PLANS,
  annualUsd,
  effectivePriceMicros,
  grantMicros,
  imagesPerMonth,
  microsToUsd,
  modeById,
  usdToMicros,
} from "@/lib/pricing/config";
import { savingAgainstMarket } from "@/lib/pricing/market";

// The market prices were verified on this date; pinning it keeps the test
// deterministic as the dataset ages (staleness is tested in market-pricing).
const VERIFIED = new Date("2026-10-13T12:00:00Z");

describe("modes", () => {
  it.each(MODES)("$label undercuts the cheapest comparable market price", (mode) => {
    const saving = savingAgainstMarket(
      mode.comparable,
      { width: 1024, height: 1024, steps: mode.steps },
      microsToUsd(mode.priceMicros),
      VERIFIED,
    );
    expect(saving, `${mode.label} is not cheaper than the market`).not.toBeNull();
  });

  it.each(MODES)("$label runs on an engine we may sell", (mode) => {
    const variant = FALLBACK_VARIANTS.find((v) => v.id === mode.variantId);
    expect(variant, `${mode.variantId} is not in the catalog`).toBeDefined();
    expect(isSellable(variant!)).toBe(true);
  });

  it("orders cheapest to dearest, and the default exists", () => {
    const prices = MODES.map((mode) => mode.priceMicros);
    expect(prices).toEqual([...prices].sort((a, b) => a - b));
    expect(modeById(DEFAULT_MODE)).toBeDefined();
  });
});

describe("plans", () => {
  const fast = modeById("fast")!;

  it.each(PLANS)("$label beats pay-as-you-go", (plan) => {
    expect(effectivePriceMicros(plan, fast)).toBeLessThan(fast.priceMicros);
  });

  it("gets cheaper per image as the plan grows", () => {
    const effective = PLANS.map((plan) => effectivePriceMicros(plan, fast));
    expect(effective).toEqual([...effective].sort((a, b) => b - a));
  });

  it("grants more credit than it charges: the plan bonus", () => {
    for (const plan of PLANS) expect(plan.creditMicros).toBeGreaterThan(usdToMicros(plan.monthlyUsd));
  });

  it("saves exactly what annual billing says it saves", () => {
    for (const plan of PLANS) {
      const saved = 1 - annualUsd(plan) / (plan.monthlyUsd * 12);
      expect(saved).toBeCloseTo(ANNUAL_DISCOUNT, 1);
    }
  });

  it("recommends exactly one plan", () => {
    expect(PLANS.filter((plan) => plan.recommended)).toHaveLength(1);
  });

  it("counts images a plan buys", () => {
    expect(imagesPerMonth(PLANS[0], fast)).toBe(Math.floor(9_000_000 / 1_400));
  });
});

describe("free grants", () => {
  it("values image grants at the default mode's price", () => {
    expect(grantMicros(FREE.signupImages)).toBe(100 * modeById(DEFAULT_MODE)!.priceMicros);
  });

  it("is one batch for anonymous visitors", () => {
    expect(FREE.anonymousDailyImages).toBe(4);
  });
});
