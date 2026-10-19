/**
 * GET /api/studio/generations/:id -- polling one studio job.
 *
 * Signed-in users and existing visitors; a request with no visitor cookie is
 * refused rather than minting one, since there is nothing it could own.
 * Another owner's id is a 404, never a 403, as everywhere else.
 */

import { notFound } from "@/lib/api/errors";
import { authenticated, ok } from "@/lib/api/handler";
import { serializeGeneration } from "@/lib/api/serialize";
import { withImageUrl } from "@/lib/storage/images";
import { getGeneration } from "@/lib/repo/generations";

type Params = { params: Promise<{ id: string }> };

export const GET = authenticated<Params>(
  "/api/studio/generations/:id",
  async ({ actor }, { params }) => {
    const { id } = await params;
    const job = await getGeneration(actor, id);
    if (!job) throw notFound("generation");
    return ok(serializeGeneration(await withImageUrl(job)));
  },
  { keys: false, anonymous: "read" },
);
