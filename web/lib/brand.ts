/**
 * The brand, in one place.
 *
 * The product is Centshot (chosen 2026-10-13 from docs/brand/naming.md), and a
 * future rename has to stay a one-line change. So every surface reads it from
 * here, and tests/design-system.test.ts fails the build on a brand string
 * written out anywhere else -- the current name or the old one.
 *
 * Two identifiers deliberately do not live here, because they are protocol, not
 * branding, and changing them breaks callers rather than relabelling a page:
 *   * the API key prefix `fd_live_` (lib/api/keys.ts) -- every key ever issued
 *     carries it, and clients may match on it;
 *   * the `fastdiff` field in the inference service's response body
 *     (lib/api/inference.ts) -- that is the backend's wire format.
 */

export const BRAND = {
  /** The product name as it appears in copy. */
  name: "Centshot",
  /**
   * Public origin, no trailing slash. Used in code samples and absolute URLs.
   * The domain the product answers on. The vercel.app deployment stays reachable
   * and stays in the backends' CORS list, so a DNS problem degrades to the old
   * URL still working rather than to an outage.
   */
  origin: "https://centshot.ai",
  /** The environment variable the docs tell developers to keep their key in. */
  apiKeyEnv: "CENTSHOT_API_KEY",
} as const;
