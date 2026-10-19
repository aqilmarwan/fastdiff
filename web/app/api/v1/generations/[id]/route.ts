/**
 * GET    /v1/generations/{id}  -- fetch one, poll for completion
 * DELETE /v1/generations/{id}  -- cancel while queued or running
 *
 * Both are scoped by owner in the repository, so another user's id is
 * indistinguishable from one that does not exist. That is intentional: a
 * distinguishable 403 would confirm the row is real.
 */

import { authenticated, ok } from "@/lib/api/handler";
import { notFound, conflict } from "@/lib/api/errors";
import { serializeGeneration } from "@/lib/api/serialize";
import { withImageUrl } from "@/lib/storage/images";
import { preflight } from "@/lib/api/cors";
import { cancelGeneration, getGeneration } from "@/lib/repo/generations";

type Params = { params: Promise<{ id: string }> };

export const OPTIONS = preflight;

export const GET = authenticated<Params>(
  "/v1/generations/{id}",
  async ({ actor }, { params }) => {
    const { id } = await params;
    const row = await getGeneration(actor, id);
    // Clips are /v1/videos; this endpoint is images, as it always was.
    if (!row || row.kind !== "image") throw notFound("generation");
    return ok(serializeGeneration(await withImageUrl(row)));
  },
);

export const DELETE = authenticated<Params>(
  "/v1/generations/{id}",
  async ({ actor }, { params }) => {
    const { id } = await params;

    const canceled = await cancelGeneration(actor, id);
    if (canceled) return ok(serializeGeneration(canceled));

    // Nothing was updated. Distinguish "not yours / not real" from "already
    // finished", since only the second is a conflict rather than a 404.
    const existing = await getGeneration(actor, id);
    if (!existing || existing.kind !== "image") throw notFound("generation");
    throw conflict(`Generation is already ${existing.status} and cannot be canceled.`);
  },
);
