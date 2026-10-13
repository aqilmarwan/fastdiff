/**
 * The identity directions clear WCAG AA before anyone gets attached to them.
 *
 * Measured from the same token data the /_brand showcase renders, so a palette
 * cannot look right in the lab and fail in production.
 */

import { describe, expect, it } from "vitest";

import { DIRECTIONS, PAIRINGS } from "@/lib/brand-lab/directions";
import { contrastRatio, hexToRgb } from "@/lib/color/contrast";

describe("contrast maths", () => {
  it("matches the WCAG reference values", () => {
    expect(contrastRatio("#000000", "#ffffff")).toBeCloseTo(21, 5);
    expect(contrastRatio("#ffffff", "#ffffff")).toBeCloseTo(1, 5);
    // #767676 on white is the classic just-passes-AA grey.
    expect(contrastRatio("#767676", "#ffffff")).toBeGreaterThanOrEqual(4.5);
    expect(contrastRatio("#777777", "#ffffff")).toBeLessThan(4.5);
  });

  it("expands short hex and refuses what it cannot measure", () => {
    expect(hexToRgb("#fff")).toEqual([255, 255, 255]);
    expect(() => hexToRgb("#ffffff10")).toThrow();
  });
});

describe.each(DIRECTIONS)("direction $letter, $name", (dir) => {
  it.each(PAIRINGS)("$fg on $bg clears its threshold ($use)", ({ fg, bg, min }) => {
    const ratio = contrastRatio(dir.tokens[fg], dir.tokens[bg]);
    expect(ratio, `${dir.tokens[fg]} on ${dir.tokens[bg]} is ${ratio.toFixed(2)}:1`).toBeGreaterThanOrEqual(min);
  });

  it("keeps money visually its own colour", () => {
    const { price, primary, accent1, accent2 } = dir.tokens;
    expect([primary, accent1, accent2]).not.toContain(price);
  });
});
