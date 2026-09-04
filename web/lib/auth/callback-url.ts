/**
 * Where to send someone after they sign in.
 *
 * The value arrives from a query string, so it is attacker-controlled: an open
 * redirect here would let a phishing link bounce a freshly-authenticated user
 * onto another origin. Auth.js's own `redirect` callback already rejects
 * cross-origin absolutes, so this is defence in depth, but it is also the one
 * piece of this feature that is cheap to unit test, which is why it is a
 * function rather than an inline check.
 */

export const DEFAULT_CALLBACK = "/console";

export function safeCallbackUrl(raw: unknown): string {
  if (typeof raw !== "string" || raw.length === 0) return DEFAULT_CALLBACK;

  // Must be site-relative. A leading-slash test alone is not enough: browsers
  // read `//evil.com` as protocol-relative, and `/\evil.com` the same way.
  if (!raw.startsWith("/")) return DEFAULT_CALLBACK;
  if (raw.startsWith("//") || raw.startsWith("/\\")) return DEFAULT_CALLBACK;

  // Control characters can smuggle a newline into a header or split the URL.
  // Written as escapes, never literal bytes, which would be invisible here.
  if (/[\u0000-\u001f]/.test(raw)) return DEFAULT_CALLBACK;

  return raw;
}
