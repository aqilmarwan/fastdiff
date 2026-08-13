/**
 * CORS, set explicitly rather than left to a default.
 *
 * The allowlist comes from `API_CORS_ORIGINS` (comma separated) and is empty by
 * default, which means same-origin only. We never reply with `*` and never set
 * `Allow-Credentials`: `/v1` authenticates with a Bearer token, so a browser has
 * no reason to send cookies, and echoing an arbitrary origin with credentials is
 * how CSRF-adjacent bugs start.
 *
 * Calling `/v1` from a browser with a live key exposes that key to the user
 * anyway. The allowlist exists for first-party dashboards, not for shipping keys
 * into client-side apps.
 */

const allowlist = (): string[] =>
  (process.env.API_CORS_ORIGINS ?? "")
    .split(",")
    .map((origin) => origin.trim())
    .filter(Boolean);

export function corsHeaders(request: Request): Record<string, string> {
  const origin = request.headers.get("origin");
  if (!origin || !allowlist().includes(origin)) return {};

  return {
    "Access-Control-Allow-Origin": origin,
    "Access-Control-Allow-Methods": "GET,POST,DELETE,OPTIONS",
    "Access-Control-Allow-Headers": "Authorization,Content-Type,X-Request-Id",
    "Access-Control-Max-Age": "86400",
    Vary: "Origin",
  };
}

/** Shared preflight responder for `/v1` routes. */
export function preflight(request: Request): Response {
  return new Response(null, { status: 204, headers: corsHeaders(request) });
}
