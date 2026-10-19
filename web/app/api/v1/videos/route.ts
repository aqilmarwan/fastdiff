/**
 * POST /v1/videos -- queue a clip (docs/video-launch-prompt.md, section 11)
 * GET  /v1/videos -- your clips, newest first
 *
 * Asynchronous like everything here: POST answers 202 with a `queued` job and
 * its price, already debited; poll GET /v1/videos/{id} until it settles. A
 * clip that fails or is withheld is refunded in full. Send an Idempotency-Key
 * to make a retried POST safe: the repeat returns the job already paid for.
 */

import { invalidRequest } from "@/lib/api/errors";
import { authenticated, ok } from "@/lib/api/handler";
import { preflight } from "@/lib/api/cors";
import { enforceGenerationQuota } from "@/lib/api/ratelimit";
import { createVideoBody, listVideosQuery } from "@/lib/api/schemas";
import { paginate, serializeVideo } from "@/lib/api/serialize";
import { parseBody, parseQuery } from "@/lib/api/validate";
import { originOf } from "@/lib/billing/session";
import { listVideos } from "@/lib/repo/videos";
import { createVideo } from "@/lib/video/create";
import { videoMedia } from "@/lib/video/urls";

export const OPTIONS = preflight;

/** A printable key of at most 255 characters, or none. */
function idempotencyKeyOf(request: Request): string | null {
  const key = request.headers.get("idempotency-key");
  if (key === null) return null;
  if (!/^[\x21-\x7e]{1,255}$/.test(key)) {
    throw invalidRequest("Idempotency-Key must be 1 to 255 printable ASCII characters.", [{ path: "Idempotency-Key", message: "Invalid." }]);
  }
  return key;
}

export const POST = authenticated("/v1/videos", async ({ request, actor, log }) => {
  const idempotencyKey = idempotencyKeyOf(request);
  const body = await parseBody(request, createVideoBody);
  await enforceGenerationQuota(actor);
  const { job, created } = await createVideo(actor, body, { origin: originOf(request), log, idempotencyKey });
  const video = serializeVideo(job, await videoMedia(job));
  return ok(video, created ? 202 : 200, { Location: `/v1/videos/${job.id}` });
});

export const GET = authenticated("/v1/videos", async ({ request, actor }) => {
  const query = parseQuery(request, listVideosQuery);
  const { items, total } = await listVideos(actor, query);
  const data = await Promise.all(items.map(async (row) => serializeVideo(row, await videoMedia(row))));
  return ok(paginate(data, total, query.limit, query.offset));
});
