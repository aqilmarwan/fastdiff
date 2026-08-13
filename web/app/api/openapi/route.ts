/**
 * GET /api/openapi -- the OpenAPI 3.1 document.
 *
 * Public and unauthenticated: it describes the contract, and a spec you need a
 * key to read is a spec nobody can use to decide whether to want a key.
 *
 * The server URL is derived from the request so the document is correct on
 * localhost, on previews, and in production without per-environment config.
 */

import { openApiDocument } from "@/lib/api/openapi";

export function GET(request: Request): Response {
  const origin = process.env.AUTH_URL ?? new URL(request.url).origin;

  return Response.json(openApiDocument(origin), {
    headers: {
      "Cache-Control": "public, max-age=300",
      "Access-Control-Allow-Origin": "*",
    },
  });
}
