/**
 * Whether /_brand is reachable.
 *
 * Always in development. In a production build only with BRAND_LAB=1, so a
 * Vercel preview can show the founder the directions while the live site never
 * serves a page of illustrative prices and placeholder art.
 */
export function brandLabEnabled(): boolean {
  return process.env.NODE_ENV !== "production" || process.env.BRAND_LAB === "1";
}
