/**
 * DELETE /v1/keys/{id} -- revoke a key
 *
 * Revocation is a timestamp, not a delete: `verifyKey` rejects revoked rows
 * immediately, and keeping the row preserves the usage history it produced.
 */

import { authenticated, ok } from "@/lib/api/handler";
import { ApiError, conflict, notFound } from "@/lib/api/errors";
import { serializeKey } from "@/lib/api/serialize";
import { preflight } from "@/lib/api/cors";
import { getKey, revokeKey } from "@/lib/repo/keys";

type Params = { params: Promise<{ id: string }> };

export const OPTIONS = preflight;

export const DELETE = authenticated<Params>("/v1/keys/{id}", async ({ actor }, { params }) => {
  if (actor.via !== "session") {
    throw new ApiError(
      "forbidden",
      "API keys can only be revoked from a signed-in console session.",
    );
  }

  const { id } = await params;

  const revoked = await revokeKey(actor, id);
  if (revoked) return ok(serializeKey(revoked));

  const existing = await getKey(actor, id);
  if (!existing) throw notFound("API key");
  throw conflict("API key is already revoked.");
});
