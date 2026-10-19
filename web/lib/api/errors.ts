/**
 * Error taxonomy.
 *
 * Everything the API returns on a non-2xx path is an `ApiError`, so the wire
 * shape is `{ error: { code, message, details? } }` without exception. Handlers
 * throw; the wrapper in lib/api/handler.ts serialises.
 *
 * `code` is the stable, machine-readable contract. `message` is for humans and
 * may be reworded. Clients should branch on `code`.
 */

export type ErrorCode =
  | "invalid_request"
  | "content_blocked"
  | "unauthorized"
  | "forbidden"
  | "not_found"
  | "conflict"
  | "rate_limited"
  | "quota_exceeded"
  | "insufficient_credit"
  | "free_limit_reached"
  | "parallel_limit_reached"
  | "upstream_error"
  | "unavailable"
  | "internal_error";

const STATUS: Record<ErrorCode, number> = {
  invalid_request: 400,
  // 422: the request is well formed; what it asks for is not allowed.
  content_blocked: 422,
  unauthorized: 401,
  forbidden: 403,
  not_found: 404,
  conflict: 409,
  rate_limited: 429,
  quota_exceeded: 429,
  // 402 Payment Required: the request is fine, the balance is not.
  insufficient_credit: 402,
  free_limit_reached: 429,
  parallel_limit_reached: 429,
  upstream_error: 502,
  unavailable: 503,
  internal_error: 500,
};

export class ApiError extends Error {
  readonly code: ErrorCode;
  readonly status: number;
  readonly details?: unknown;
  /** Extra response headers, e.g. Retry-After on a rate limit. */
  readonly headers?: Record<string, string>;

  constructor(
    code: ErrorCode,
    message: string,
    options: { details?: unknown; headers?: Record<string, string> } = {},
  ) {
    super(message);
    this.name = "ApiError";
    this.code = code;
    this.status = STATUS[code];
    this.details = options.details;
    this.headers = options.headers;
  }

  toBody(requestId: string) {
    return {
      error: {
        code: this.code,
        message: this.message,
        ...(this.details === undefined ? {} : { details: this.details }),
        requestId,
      },
    };
  }
}

export const invalidRequest = (message: string, details?: unknown) =>
  new ApiError("invalid_request", message, { details });

export const unauthorized = (message = "Missing or invalid credentials.") =>
  new ApiError("unauthorized", message);

export const notFound = (resource: string) =>
  new ApiError("not_found", `No such ${resource}.`);

export const conflict = (message: string) => new ApiError("conflict", message);

export const rateLimited = (retryAfterSeconds: number) =>
  new ApiError("rate_limited", "Rate limit exceeded. Slow down and retry.", {
    details: { retryAfterSeconds },
    headers: { "Retry-After": String(retryAfterSeconds) },
  });

export const quotaExceeded = (limit: number) =>
  new ApiError(
    "quota_exceeded",
    `Monthly generation quota of ${limit} reached. It resets at the start of next month.`,
    { details: { limit } },
  );

export const insufficientCredit = (requiredMicros: number, balanceMicros: number) =>
  new ApiError(
    "insufficient_credit",
    "Not enough credit for this generation. Top up or choose a plan to keep going.",
    { details: { requiredMicros, balanceMicros } },
  );

/** A no-signup visitor has used today's free images. Retry-After is honest: it is when they reset. */
export const freeLimitReached = (remaining: number, now = new Date()) => {
  const reset = new Date(Date.UTC(now.getUTCFullYear(), now.getUTCMonth(), now.getUTCDate() + 1));
  return new ApiError(
    "free_limit_reached",
    remaining > 0
      ? `Only ${remaining} free ${remaining === 1 ? "image" : "images"} left today. Sign up to make more.`
      : "That's today's free images. Sign up to keep going.",
    {
      details: { remaining, resetsAt: reset.toISOString() },
      headers: { "Retry-After": String(Math.ceil((reset.getTime() - now.getTime()) / 1000)) },
    },
  );
};

export const upstreamError = (message: string) =>
  new ApiError("upstream_error", message);

/** Seconds until the next UTC midnight, when daily limits reset. */
function untilMidnight(now: Date): { reset: Date; seconds: number } {
  const reset = new Date(Date.UTC(now.getUTCFullYear(), now.getUTCMonth(), now.getUTCDate() + 1));
  return { reset, seconds: Math.ceil((reset.getTime() - now.getTime()) / 1000) };
}

/** Today's clips on free credit are used (docs/video-launch-prompt.md, decision 20). */
export const freeVideoLimitReached = (limit: number, now = new Date()) => {
  const { reset, seconds } = untilMidnight(now);
  return new ApiError(
    "free_limit_reached",
    `That's today's ${limit} clips on free credit. Add credit or choose a plan to keep going, or come back tomorrow.`,
    { details: { limit, resetsAt: reset.toISOString() }, headers: { "Retry-After": String(seconds) } },
  );
};

/** As many clips are rendering as the plan makes at once. */
export const parallelLimitReached = (limit: number) =>
  new ApiError(
    "parallel_limit_reached",
    `${limit === 1 ? "A clip is" : `${limit} clips are`} already rendering, which is as many as your plan makes at once. This one can start when one finishes.`,
    { details: { limit } },
  );

/** Video is paused for the day by the spend breaker (decision 19); it resets at midnight UTC. */
export const videoPaused = (now = new Date()) => {
  const { reset, seconds } = untilMidnight(now);
  return new ApiError("unavailable", "Video is paused for the rest of the day. Images are unaffected. It resumes at midnight UTC.", {
    details: { resumesAt: reset.toISOString() },
    headers: { "Retry-After": String(seconds) },
  });
};

/** A prompt or an image our content checks refused (docs/video-launch-prompt.md, section 10). */
export const contentBlocked = (reason: string) =>
  new ApiError("content_blocked", `${reason} See the acceptable use policy.`, { details: { policy: "/acceptable-use" } });

