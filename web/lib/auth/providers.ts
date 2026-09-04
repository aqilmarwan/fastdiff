/**
 * The OAuth providers the console offers.
 *
 * Deliberately free of any `@/lib/auth` import. The test suite replaces that
 * whole module with `vi.mock`, so anything reachable from it becomes untestable;
 * keeping the ids and their guards here means the interesting logic stays
 * exercisable while `lib/auth.ts` remains thin config.
 */

export const PROVIDERS = ["github", "google"] as const;

export type ProviderId = (typeof PROVIDERS)[number];

export const PROVIDER_LABELS: Record<ProviderId, string> = {
  github: "GitHub",
  google: "Google",
};

/**
 * Narrow an untrusted value to a provider id.
 *
 * Takes `unknown` rather than `string` on purpose: callers feed it
 * `formData.get()`, which returns `File | string | null`, and a `File` would
 * sail straight through a naive `includes` check on a widened type.
 */
export function isProviderId(value: unknown): value is ProviderId {
  return typeof value === "string" && (PROVIDERS as readonly string[]).includes(value);
}
