/**
 * Money and savings, formatted for people.
 *
 * Per-image prices here live in fractions of a cent, which is exactly where a
 * naive formatter lies: `toFixed(2)` turns $0.0014 into "$0.00", a free image
 * nobody is giving away. So the precision follows the magnitude, and anything
 * too small to show honestly says so instead of rounding to zero.
 */

export function formatUsd(value: number): string {
  if (!Number.isFinite(value) || value < 0) throw new Error(`not a price: ${value}`);
  if (value === 0) return "$0";
  // Below what four decimals can show: say it is below, never round to zero.
  if (value < 0.0001) return "<$0.0001";
  // Sub-dime prices are per-image territory: four decimals keep them distinct
  // and line up in a column.
  if (value < 0.1) return `$${value.toFixed(4)}`;
  // Whole dollars read as plan prices ("$24"), everything else as cents.
  if (Number.isInteger(value)) return `$${value.toLocaleString("en-US")}`;
  return `$${value.toLocaleString("en-US", { minimumFractionDigits: 2, maximumFractionDigits: 2 })}`;
}

/** 0.6667 -> "67%". Savings are shown whole: a decimal point implies precision we do not claim. */
export function formatPercent(fraction: number): string {
  return `${Math.round(fraction * 100)}%`;
}

/** Seconds as people say them: "0.8s", "7.6s", "12s". */
export function formatSeconds(seconds: number): string {
  return seconds < 10 ? `${seconds.toFixed(1)}s` : `${Math.round(seconds)}s`;
}
