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

/**
 * A clip's price. Clips cost cents, not fractions of one, so the four places
 * that keep image prices in a column would only pad them: "$0.09", "$0.025".
 * Never fewer than two places, and never rounded.
 */
export function formatClipUsd(value: number): string {
  if (value <= 0 || value >= 0.1) return formatUsd(value);
  return formatUsd(value).replace(/(\.\d\d\d*?)0+$/, "$1");
}

/** 0.6667 -> "67%". Savings are shown whole: a decimal point implies precision we do not claim. */
export function formatPercent(fraction: number): string {
  return `${Math.round(fraction * 100)}%`;
}

/** Seconds as people say them: "0.8s", "7.6s", "12s". */
export function formatSeconds(seconds: number): string {
  return seconds < 10 ? `${seconds.toFixed(1)}s` : `${Math.round(seconds)}s`;
}

/**
 * A balance, rounded down to the cent -- never up.
 *
 * Rounding $4.9965 to "$5.00" tells someone they have money they do not, and
 * hides the spend they just made. Below a dollar, four decimals, because a
 * welcome bonus of $0.14 spent a tenth of a cent at a time is all fractions.
 */
export function formatBalance(micros: number): string {
  if (!Number.isFinite(micros) || micros < 0) throw new Error(`not a balance: ${micros}`);
  // Integer division on micro-dollars: 4.99 * 100 in floating point is
  // 498.99999..., which would floor a real $4.99 to $4.98.
  if (micros < 1_000_000) {
    const tenThousandths = Math.floor(micros / 100);
    return `$0.${String(tenThousandths).padStart(4, "0")}`;
  }
  const cents = Math.floor(micros / 10_000);
  const dollars = Math.floor(cents / 100).toLocaleString("en-US");
  return `$${dollars}.${String(cents % 100).padStart(2, "0")}`;
}

/** An ISO date as people read it: "13 Oct 2026". */
export function formatDay(isoDate: string): string {
  return new Date(`${isoDate}T00:00:00Z`).toLocaleDateString("en-GB", {
    day: "numeric",
    month: "short",
    year: "numeric",
    timeZone: "UTC",
  });
}
