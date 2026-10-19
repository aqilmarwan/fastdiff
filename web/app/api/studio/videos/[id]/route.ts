/**
 * GET    /api/studio/videos/:id -- one clip: its state while it renders, then
 *        its media as signed URLs. Polled by the studio; a clip past its
 *        deadline is settled here and then (lib/video/reconcile.ts), so a lost
 *        callback is refunded within a poll, not within the cron's hour.
 * DELETE /api/studio/videos/:id -- cancel a clip still queued (refunded), or
 *        delete a finished one and its media.
 */

import { conflict, notFound } from "@/lib/api/errors";
import { authenticated, ok } from "@/lib/api/handler";
import { serializeVideo } from "@/lib/api/serialize";
import { cancelVideo, deleteVideo, getVideo } from "@/lib/repo/videos";
import { posterKey, clipKey, storage, userPrefix } from "@/lib/storage";
import { settleIfOverdue } from "@/lib/video/reconcile";
import { videoMedia } from "@/lib/video/urls";

type Params = { params: Promise<{ id: string }> };
const STUDIO = { keys: false, anonymous: "off" } as const;

export const GET = authenticated<Params>(
  "/api/studio/videos/{id}",
  async ({ actor }, { params }) => {
    const { id } = await params;
    let row = await getVideo(actor, id);
    if (!row) throw notFound("clip");
    if (await settleIfOverdue(row)) row = (await getVideo(actor, id))!;
    return ok(serializeVideo(row, await videoMedia(row)));
  },
  STUDIO,
);

export const DELETE = authenticated<Params>(
  "/api/studio/videos/{id}",
  async ({ actor }, { params }) => {
    const { id } = await params;
    const canceled = await cancelVideo(actor, id);
    if (canceled) return ok(serializeVideo(canceled, { video: null, poster: null }));

    const removed = await deleteVideo(actor, id);
    if (removed) {
      await Promise.all([
        storage().delete(clipKey(removed.ownerId, removed.id)),
        storage().delete(posterKey(removed.ownerId, removed.id)),
        storage().delete(`${userPrefix(removed.ownerId)}${removed.id}/start.png`),
      ]);
      return ok({ id: removed.id, deleted: true });
    }
    if (!(await getVideo(actor, id))) throw notFound("clip");
    throw conflict("This clip is rendering and cannot be stopped now. It is refunded in full if it fails.");
  },
  STUDIO,
);
