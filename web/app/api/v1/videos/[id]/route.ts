/**
 * GET    /v1/videos/{id} -- one clip: its state, then its media as signed URLs.
 *        A clip past its deadline is settled when asked about (lib/video/reconcile.ts).
 * DELETE /v1/videos/{id} -- cancel a clip still queued (refunded), or delete a
 *        finished one and its media. A clip already rendering returns 409.
 */

import { conflict, notFound } from "@/lib/api/errors";
import { authenticated, ok } from "@/lib/api/handler";
import { preflight } from "@/lib/api/cors";
import { serializeVideo } from "@/lib/api/serialize";
import { cancelVideo, deleteVideo, getVideo } from "@/lib/repo/videos";
import { settleIfOverdue } from "@/lib/video/reconcile";
import { removeVideoFiles, videoMedia } from "@/lib/video/urls";

type Params = { params: Promise<{ id: string }> };

export const OPTIONS = preflight;

export const GET = authenticated<Params>("/v1/videos/{id}", async ({ actor }, { params }) => {
  const { id } = await params;
  let row = await getVideo(actor, id);
  if (!row) throw notFound("video");
  if (await settleIfOverdue(row)) row = (await getVideo(actor, id))!;
  return ok(serializeVideo(row, await videoMedia(row)));
});

export const DELETE = authenticated<Params>("/v1/videos/{id}", async ({ actor }, { params }) => {
  const { id } = await params;
  const canceled = await cancelVideo(actor, id);
  if (canceled) return ok(serializeVideo(canceled, { video: null, poster: null }));
  const removed = await deleteVideo(actor, id);
  if (removed) {
    await removeVideoFiles(removed);
    return ok({ id: removed.id, deleted: true });
  }
  if (!(await getVideo(actor, id))) throw notFound("video");
  throw conflict("This clip is rendering and cannot be stopped now. It is refunded in full if it fails.");
});
