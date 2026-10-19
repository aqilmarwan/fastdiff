/**
 * POST /api/studio/videos -- the studio's "Make clip" button.
 * GET  /api/studio/videos -- the signed-in creator's clips, newest first.
 *
 * Signed in only: there is no free video for visitors (docs/video-launch-
 * prompt.md, decision 8). A clip is queued and paid for at once and rendered
 * on the GPU's own time; the studio polls GET /api/studio/videos/:id until it
 * lands (9.1). API keys are not accepted here; /v1/videos is what a key buys.
 */

import { authenticated, ok } from "@/lib/api/handler";
import { createVideoBody, listVideosQuery } from "@/lib/api/schemas";
import { paginate, serializeVideo } from "@/lib/api/serialize";
import { parseBody, parseQuery } from "@/lib/api/validate";
import { originOf } from "@/lib/billing/session";
import { balanceMicros } from "@/lib/repo/credits";
import { listVideos } from "@/lib/repo/videos";
import { createVideo } from "@/lib/video/create";
import { videoMedia } from "@/lib/video/urls";

const STUDIO = { keys: false, anonymous: "off" } as const;

export const POST = authenticated(
  "/api/studio/videos",
  async ({ request, actor, log }) => {
    const body = await parseBody(request, createVideoBody);
    const { job } = await createVideo(actor, body, { origin: originOf(request), log });
    return ok(
      { data: serializeVideo(job, { video: null, poster: null }), wallet: { kind: "account", balanceMicros: await balanceMicros(actor) } },
      202,
    );
  },
  STUDIO,
);

export const GET = authenticated(
  "/api/studio/videos",
  async ({ request, actor }) => {
    const query = parseQuery(request, listVideosQuery);
    const { items, total } = await listVideos(actor, query);
    const data = await Promise.all(items.map(async (row) => serializeVideo(row, await videoMedia(row))));
    return ok(paginate(data, total, query.limit, query.offset));
  },
  STUDIO,
);
