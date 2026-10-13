/**
 * Money formatting never makes a price look smaller than it is.
 *
 * Per-image prices live in fractions of a cent, where `toFixed(2)` prints
 * "$0.00" -- a free image nobody is giving away.
 */

import { describe, expect, it } from "vitest";

import { formatPercent, formatSeconds, formatUsd } from "@/lib/pricing/format";

describe("formatUsd", () => {
  it.each([
    [0, "$0"],
    [0.0014, "$0.0014"],
    [0.0056, "$0.0056"],
    [0.03, "$0.0300"],
    [0.25, "$0.25"],
    [24, "$24"],
    [1249.5, "$1,249.50"],
  ])("%s -> %s", (value, expected) => {
    expect(formatUsd(value)).toBe(expected);
  });

  it("never rounds a real price down to zero", () => {
    expect(formatUsd(0.00004)).toBe("<$0.0001");
  });

  it("refuses what is not a price", () => {
    expect(() => formatUsd(-1)).toThrow();
    expect(() => formatUsd(Number.NaN)).toThrow();
  });
});

describe("formatPercent and formatSeconds", () => {
  it("shows savings whole", () => {
    expect(formatPercent(2 / 3)).toBe("67%");
  });

  it("keeps a decimal only while it means something", () => {
    expect(formatSeconds(0.84)).toBe("0.8s");
    expect(formatSeconds(7.6)).toBe("7.6s");
    expect(formatSeconds(12.4)).toBe("12s");
  });
});
