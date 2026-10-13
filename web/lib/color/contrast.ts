/**
 * WCAG 2.x contrast, computed rather than eyeballed.
 *
 * Every palette the rebrand considers has to clear AA before anyone falls in
 * love with it, so the brand lab and the token tests measure pairings with the
 * same function instead of trusting a swatch that looks fine on one monitor.
 */

/** "#rgb", "#rrggbb" -> [r, g, b] in 0..255. Alpha is not supported: blend first. */
export function hexToRgb(hex: string): [number, number, number] {
  const raw = hex.replace(/^#/, "");
  const full = raw.length === 3 ? [...raw].map((c) => c + c).join("") : raw;
  if (!/^[0-9a-f]{6}$/i.test(full)) throw new Error(`not an opaque hex colour: ${hex}`);
  return [0, 2, 4].map((i) => parseInt(full.slice(i, i + 2), 16)) as [number, number, number];
}

function channel(value: number): number {
  const c = value / 255;
  return c <= 0.04045 ? c / 12.92 : ((c + 0.055) / 1.055) ** 2.4;
}

export function relativeLuminance(hex: string): number {
  const [r, g, b] = hexToRgb(hex).map(channel);
  return 0.2126 * r + 0.7152 * g + 0.0722 * b;
}

/** Contrast ratio between two opaque colours, 1..21. Order does not matter. */
export function contrastRatio(a: string, b: string): number {
  const [hi, lo] = [relativeLuminance(a), relativeLuminance(b)].sort((x, y) => y - x);
  return (hi + 0.05) / (lo + 0.05);
}

/** AA: 4.5:1 for body text, 3:1 for large text (24px, or 18.66px bold) and UI. */
export const AA_TEXT = 4.5;
export const AA_LARGE = 3;
