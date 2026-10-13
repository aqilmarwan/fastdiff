/**
 * The brand, in one place.
 *
 * The product is being renamed (docs/brand/naming.md), and the name must be a
 * one-line change when it lands. So every surface reads it from here, and
 * tests/design-system.test.ts fails the build on a brand string written out
 * anywhere else.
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
  name: "fastdiff",
  /** Public origin, no trailing slash. Used in code samples and absolute URLs. */
  origin: "https://fastdiff.vercel.app",
  /** The environment variable the docs tell developers to keep their key in. */
  apiKeyEnv: "FASTDIFF_API_KEY",
} as const;
