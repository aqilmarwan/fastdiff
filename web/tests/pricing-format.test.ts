/**
 * Money formatting never makes a price look smaller than it is.
 *
 * Per-image prices live in fractions of a cent, where `toFixed(2)` prints
 * "$0.00" -- a free image nobody is giving away.
 */

import { describe, expect, it } from "vitest";

import { formatBalance, formatClipUsd, formatDay, formatPercent, formatSeconds, formatUsd } from "@/lib/pricing/format";

describe("formatClipUsd", () => {
  it.each([
    [0.09, "$0.09"],
    [0.02, "$0.02"],
    [0.025, "$0.025"],
    [0.0125, "$0.0125"],
    [0.1, "$0.10"],
    [0.122, "$0.12"],
    [0, "$0"],
  ])("%s -> %s", (value, expected) => {
    expect(formatClipUsd(value)).toBe(expected);
  });
});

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

describe("formatBalance", () => {
  it("rounds down, never up: nobody is shown money they do not have", () => {
    expect(formatBalance(4_996_500)).toBe("$4.99");
    expect(formatBalance(5_000_100)).toBe("$5.00");
    expect(formatBalance(1_234_567_890)).toBe("$1,234.56");
    // The floating-point trap: 4.99 * 100 is 498.99999...
    expect(formatBalance(4_990_000)).toBe("$4.99");
    expect(formatBalance(1_000_000)).toBe("$1.00");
    expect(formatBalance(999_999)).toBe("$0.9999");
  });

  it("keeps fractions of a cent visible under a dollar", () => {
    expect(formatBalance(140_000)).toBe("$0.1400");
    expect(formatBalance(139_100)).toBe("$0.1391");
    expect(formatBalance(0)).toBe("$0.0000");
  });
});

describe("formatDay", () => {
  it("reads like a date, whatever the viewer's timezone", () => {
    expect(formatDay("2026-10-13")).toBe("13 Oct 2026");
  });
});
