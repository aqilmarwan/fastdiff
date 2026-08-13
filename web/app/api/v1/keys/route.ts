/**
 * GET  /v1/keys -- list your keys (never the secrets)
 * POST /v1/keys -- mint a key; the plaintext appears in this response only
 *
 * Creation is session-only. Letting one API key mint another would turn a single
 * leaked key into permanent, un-revokable access: rotating the compromised key
 * would leave its offspring working.
 */

import { authenticated, ok } from "@/lib/api/handler";
import { ApiError } from "@/lib/api/errors";
import { createKeyBody } from "@/lib/api/schemas";
import { serializeKey } from "@/lib/api/serialize";
import { parseBody } from "@/lib/api/validate";
import { preflight } from "@/lib/api/cors";
import { createKey, listKeys } from "@/lib/repo/keys";

export const OPTIONS = preflight;

export const GET = authenticated("/v1/keys", async ({ actor }) => {
  const keys = await listKeys(actor);
  return ok({ data: keys.map(serializeKey) });
});

export const POST = authenticated("/v1/keys", async ({ request, actor }) => {
  if (actor.via !== "session") {
    throw new ApiError(
      "forbidden",
      "API keys can only be created from a signed-in console session.",
    );
  }

  const { name } = await parseBody(request, createKeyBody);
  const { key, plaintext } = await createKey(actor, name);

  return ok({ ...serializeKey(key), key: plaintext }, 201);
});
