/**
 * Who a request is acting as.
 *
 * Every function in `lib/repo/*` takes an Actor as its first argument and scopes
 * its query by `actor.userId`. That is deliberate and load-bearing: it means
 * there is no repository function capable of expressing an unscoped read, so a
 * route handler cannot leak another user's rows by forgetting a filter. The
 * authorization tests in tests/authorization.test.ts assert this directly.
 *
 * Construct one only via lib/api/context.ts, which derives it from a verified
 * session or a verified API key. Never from anything the client sends.
 */
export type Actor = {
  userId: string;
  /** Set when acting through an API key; null for console sessions. */
  apiKeyId: string | null;
  /**
   * `anonymous` is a no-signup visitor acting as its shadow user (see
   * anonymousSessions in lib/db/schema.ts). Only routes that opt in with
   * `anonymous` in lib/api/handler.ts ever see one.
   */
  via: "session" | "api_key" | "anonymous";
};
