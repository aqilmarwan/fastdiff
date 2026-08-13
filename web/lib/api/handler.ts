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

export type HandlerResult = { body: Json; status?: number; headers?: Record<string, string> };

export function ok(body: Json, status = 200, headers?: Record<string, string>): HandlerResult {
  return { body, status, headers };
}

function newRequestId(request: Request): string {
  // Adopt an upstream id when there is one, so traces join up across hops.
  return request.headers.get("x-request-id")?.slice(0, 128) || crypto.randomUUID();
}

async function resolveActor(request: Request): Promise<Actor | null> {
  const token = bearerFrom(request.headers.get("authorization"));
  if (token) {
    const verified = await verifyKey(token);
    if (!verified) return null;
    return { userId: verified.userId, apiKeyId: verified.apiKeyId, via: "api_key" };
  }

  // Fall back to a console session so the dashboard can call its own API.
  const session = await auth();
  if (session?.user?.id) {
    return { userId: session.user.id, apiKeyId: null, via: "session" };
  }
  return null;
}

export function authenticated<C = unknown>(
  routeName: string,
  handler: (ctx: RequestContext, routeCtx: C) => Promise<HandlerResult>,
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

    try {
      actor = await resolveActor(request);
      if (!actor) throw unauthorized();

      if (actor.apiKeyId) await enforceRateLimit(actor.apiKeyId);

      const result = await handler({ request, requestId, actor, log }, routeCtx);
      status = result.status ?? 200;
      body = result.body;
      extraHeaders = result.headers ?? {};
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

    // Bookkeeping after the response is on the wire.
    const settled = actor;
    if (settled) {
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

    return Response.json(body, {
      status,
      headers: { "x-request-id": requestId, ...cors, ...extraHeaders },
    });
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
