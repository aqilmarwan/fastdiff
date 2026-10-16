/**
 * The request pipeline every `/v1` route is wrapped in.
 *
 * Responsibilities, in order: assign or adopt a request id, authenticate into an
 * `Actor`, enforce the per-key rate limit, run the handler, convert any thrown
 * `ApiError` into the standard envelope, and record the request for usage and
 * limiting. The last step and the key's `last_used_at` stamp run in `after()`,
 * so bookkeeping never delays the response.
 *
 * Handlers get an authenticated `Actor` or they don't run. There is no path
 * through here that reaches a handler unauthenticated, and no way for a handler
 * to learn who the caller is other than from this `Actor` -- client-supplied
 * identity is never consulted.
 */

import { after } from "next/server";

import { ApiError, unauthorized } from "./errors";
import { bearerFrom } from "./keys";
import { corsHeaders } from "./cors";
import { withContext, type Logger } from "./logger";
import { enforceRateLimit } from "./ratelimit";
import { auth } from "@/lib/auth";
import type { Actor } from "@/lib/repo/actor";
import { ANON_COOKIE, createVisitor, findVisitor, hashIp, newVisitorToken } from "@/lib/repo/anonymous";
import { touchKey, verifyKey } from "@/lib/repo/keys";
import { record } from "@/lib/repo/usage";

export type RequestContext = {
  request: Request;
  requestId: string;
  actor: Actor;
  log: Logger;
};

/** Response body helper; handlers return this rather than building Responses. */
export type Json = Record<string, unknown> | unknown[];

export type HandlerResult = {
  body: Json;
  status?: number;
  headers?: Record<string, string>;
  /**
   * Server-Sent Events instead of a JSON body. For routes that report work as
   * it happens (the studio's live previews); `body` is ignored when set.
   */
  stream?: ReadableStream<Uint8Array>;
};

export function ok(body: Json, status = 200, headers?: Record<string, string>): HandlerResult {
  return { body, status, headers };
}

function newRequestId(request: Request): string {
  // Adopt an upstream id when there is one, so traces join up across hops.
  return request.headers.get("x-request-id")?.slice(0, 128) || crypto.randomUUID();
}

/**
 * Who may call a route, beyond a signed-in session (always accepted).
 *
 *   * `keys`: API keys. On for the public API; off for the studio's own
 *     routes, which are not part of the product a key buys.
 *   * `anonymous`: no-signup visitors, by cookie. "read" accepts a visitor who
 *     already has one; "create" also mints one, so only the route that starts
 *     a visitor's first generation ever writes a shadow user. Off everywhere
 *     else, which is what keeps /v1 from becoming anonymous by accident.
 */
export type Access = { keys: boolean; anonymous: "off" | "read" | "create" };

const API_ACCESS: Access = { keys: true, anonymous: "off" };

const VISITOR_MAX_AGE_S = 60 * 60 * 24 * 30;

function cookieFrom(request: Request, name: string): string | null {
  const header = request.headers.get("cookie") ?? "";
  for (const part of header.split(";")) {
    const [key, ...value] = part.trim().split("=");
    if (key === name) return decodeURIComponent(value.join("="));
  }
  return null;
}

/** The client address, as the platform's proxy reports it. */
function clientIp(request: Request): string {
  return request.headers.get("x-forwarded-for")?.split(",")[0]?.trim() || "unknown";
}

function visitorCookie(token: string): string {
  const secure = process.env.NODE_ENV === "production" ? "; Secure" : "";
  return `${ANON_COOKIE}=${token}; Path=/; Max-Age=${VISITOR_MAX_AGE_S}; HttpOnly; SameSite=Lax${secure}`;
}

/**
 * Who is calling, by the same rules every route uses. Exported for the few
 * routes that answer with something other than JSON (images), so they apply
 * exactly these rules rather than a second copy of them.
 */
export async function resolveActor(
  request: Request,
  access: Access,
): Promise<{ actor: Actor | null; setCookie?: string }> {
  const token = bearerFrom(request.headers.get("authorization"));
  if (token && access.keys) {
    const verified = await verifyKey(token);
    if (!verified) return { actor: null };
    return { actor: { userId: verified.userId, apiKeyId: verified.apiKeyId, via: "api_key" } };
  }

  // A console session, so the dashboard and studio can call their own API.
  const session = await auth();
  if (session?.user?.id) {
    return { actor: { userId: session.user.id, apiKeyId: null, via: "session" } };
  }

  if (access.anonymous === "off") return { actor: null };

  const visitorToken = cookieFrom(request, ANON_COOKIE);
  const visitor = visitorToken ? await findVisitor(visitorToken) : null;
  if (visitor) return { actor: visitor };
  if (access.anonymous === "read") return { actor: null };

  const fresh = newVisitorToken();
  return { actor: await createVisitor(fresh, hashIp(clientIp(request))), setCookie: visitorCookie(fresh) };
}

export function authenticated<C = unknown>(
  routeName: string,
  handler: (ctx: RequestContext, routeCtx: C) => Promise<HandlerResult>,
  access: Access = API_ACCESS,
) {
  return async (request: Request, routeCtx: C): Promise<Response> => {
    const requestId = newRequestId(request);
    const startedAt = Date.now();
    const cors = corsHeaders(request);
    const log = withContext({
      requestId,
      route: routeName,
      method: request.method,
    });

    let actor: Actor | null = null;
    let status = 500;
    let body: Json = {};
    let extraHeaders: Record<string, string> = {};
    let setCookie: string | undefined;
    let stream: ReadableStream<Uint8Array> | undefined;

    try {
      const resolved = await resolveActor(request, access);
      actor = resolved.actor;
      setCookie = resolved.setCookie;
      if (!actor) throw unauthorized();

      if (actor.apiKeyId) await enforceRateLimit(actor.apiKeyId);

      const result = await handler({ request, requestId, actor, log }, routeCtx);
      status = result.status ?? 200;
      body = result.body;
      extraHeaders = result.headers ?? {};
      stream = result.stream;
    } catch (error) {
      const apiError =
        error instanceof ApiError
          ? error
          : new ApiError("internal_error", "Something went wrong on our end.");

      status = apiError.status;
      body = apiError.toBody(requestId);
      extraHeaders = apiError.headers ?? {};

      if (apiError.status >= 500) {
        log.error("request failed", {
          error: error instanceof Error ? error.message : String(error),
          stack: error instanceof Error ? error.stack : undefined,
        });
      } else {
        log.warn("request rejected", { code: apiError.code, status });
      }
    }

    const durationMs = Date.now() - startedAt;
    log.info("request", { status, durationMs, via: actor?.via });

    // Bookkeeping after the response is on the wire. Usage is metering for the
    // public API (/v1/usage, the developers page, per-key rate limits), so only
    // /v1 routes are recorded; the studio's polling would otherwise write a row
    // a second per job, to a table it has no use for.
    const settled = actor;
    if (settled && routeName.startsWith("/v1")) {
      after(async () => {
        try {
          await record(settled, {
            route: routeName,
            method: request.method,
            status,
            durationMs,
            generationId: typeof (body as { id?: string })?.id === "string"
              ? (body as { id: string }).id
              : null,
          });
          if (settled.apiKeyId) await touchKey(settled.apiKeyId);
        } catch (error) {
          log.error("usage bookkeeping failed", {
            error: error instanceof Error ? error.message : String(error),
          });
        }
      });
    }

    const responseHeaders = {
      "x-request-id": requestId,
      ...cors,
      ...extraHeaders,
      // Sent even when the request then failed: the visitor exists now, and
      // a second shadow user per retry is exactly what the cookie prevents.
      ...(setCookie ? { "set-cookie": setCookie } : {}),
    };
    if (stream) {
      return new Response(stream, {
        status,
        headers: {
          ...responseHeaders,
          "content-type": "text/event-stream; charset=utf-8",
          "cache-control": "no-cache, no-transform",
          // Proxies must not buffer: a preview that arrives late is no preview.
          "x-accel-buffering": "no",
        },
      });
    }
    return Response.json(body, { status, headers: responseHeaders });
  };
}

/** For unauthenticated routes (`/health`). Same envelope, no actor. */
export function publicRoute(
  routeName: string,
  handler: (request: Request) => Promise<HandlerResult>,
) {
  return async (request: Request): Promise<Response> => {
    const requestId = newRequestId(request);
    const cors = corsHeaders(request);
    try {
      const result = await handler(request);
      return Response.json(result.body, {
        status: result.status ?? 200,
        headers: { "x-request-id": requestId, ...cors, ...(result.headers ?? {}) },
      });
    } catch (error) {
      const apiError =
        error instanceof ApiError
          ? error
          : new ApiError("internal_error", "Something went wrong on our end.");
      withContext({ requestId, route: routeName }).error("public route failed", {
        error: error instanceof Error ? error.message : String(error),
      });
      return Response.json(apiError.toBody(requestId), {
        status: apiError.status,
        headers: { "x-request-id": requestId, ...cors },
      });
    }
  };
}
