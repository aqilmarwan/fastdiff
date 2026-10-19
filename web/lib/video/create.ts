/**
 * Making a clip, whichever door it comes through (the studio or /v1/videos):
 * the same checks, in the same order, and the same refusals.
 *
 *   1. who may: signed in, and inside the rollout;
 *   2. what may be sold: the mode, on a real engine only once measured;
 *   3. the day's spend breaker (decision 19);
 *   4. the prompt's content check, before anything is charged (lib/moderation);
 *   5. the start image, if any: the caller's own finished image or approved upload;
 *   6. pay and queue in one statement, subject to the plan's clips in flight
 *      and, on free credit, today's cap (lib/repo/videos.ts);
 *   7. dispatch, after the response.
 */

import type { z } from "zod";

import { ApiError, freeVideoLimitReached, insufficientCredit, invalidRequest, parallelLimitReached, videoPaused } from "@/lib/api/errors";
import type { Logger } from "@/lib/api/logger";
import type { createVideoBody } from "@/lib/api/schemas";
import { db } from "@/lib/db";
import { uploads, type Generation } from "@/lib/db/schema";
import { videoModeById } from "@/lib/pricing/video";
import type { Actor } from "@/lib/repo/actor";
import { assertPromptAllowed } from "@/lib/moderation";
import { getGeneration } from "@/lib/repo/generations";
import { createVideoJob, videoLimits, videoSpendTodayUsd } from "@/lib/repo/videos";
import { and, eq } from "drizzle-orm";

import { dispatchVideo } from "./dispatch";
import { composePrompt } from "./presets";
import { assertModeOnSale, videoAllowed } from "./service";

export type CreateVideoBody = z.infer<typeof createVideoBody>;

/** The daily spend breaker, in USD (decision 19). */
export function dailyBreakerUsd(): number {
  const value = Number(process.env.VIDEO_DAILY_BREAKER_USD);
  return Number.isFinite(value) && value > 0 ? value : 50;
}

export async function createVideo(
  actor: Actor,
  body: CreateVideoBody,
  { origin, log, idempotencyKey = null }: { origin: string; log: Logger; idempotencyKey?: string | null },
): Promise<{ job: Generation; created: boolean }> {
  if (!(await videoAllowed(actor))) throw new ApiError("forbidden", "Video is not available on your account yet.");
  const mode = videoModeById(body.mode)!;
  assertModeOnSale(mode);
  if ((await videoSpendTodayUsd()) >= dailyBreakerUsd()) {
    log.warn("video spend breaker tripped", { breakerUsd: dailyBreakerUsd() });
    throw videoPaused();
  }

  await assertPromptAllowed(actor.userId, body.prompt);

  let sourceId: string | null = null;
  let uploadId: string | null = null;
  if (body.image && "generationId" in body.image) {
    const source = await getGeneration(actor, body.image.generationId);
    if (!source || source.kind !== "image" || source.status !== "succeeded") {
      throw invalidRequest("The start image must be one of your finished images.", [{ path: "image.generationId", message: "Not a finished image of yours." }]);
    }
    sourceId = source.id;
  } else if (body.image && "uploadId" in body.image) {
    const [upload] = await db
      .select({ id: uploads.id, status: uploads.status })
      .from(uploads)
      .where(and(eq(uploads.id, body.image.uploadId), eq(uploads.ownerId, actor.userId)))
      .limit(1);
    if (!upload || upload.status !== "approved") {
      throw invalidRequest("The start image must be an upload of yours that has passed its checks.", [{ path: "image.uploadId", message: "Not an approved upload of yours." }]);
    }
    uploadId = upload.id;
  }
  if (body.crop && !sourceId && !uploadId) throw invalidRequest("A crop needs a start image.", [{ path: "crop", message: "No image to crop." }]);

  const created = await createVideoJob(
    actor,
    {
      mode,
      task: sourceId || uploadId ? "i2v" : "t2v",
      format: body.format,
      prompt: composePrompt(body.prompt, body.preset),
      presetId: body.preset,
      seed: body.seed,
      sourceId,
      uploadId,
      startCrop: body.crop ?? null,
      idempotencyKey,
    },
    await videoLimits(actor),
  );
  if ("reason" in created) {
    if (created.reason === "insufficient_credit") throw insufficientCredit(created.requiredMicros, created.balanceMicros);
    if (created.reason === "parallel_limit") throw parallelLimitReached(created.limit);
    throw freeVideoLimitReached(created.limit);
  }

  // A repeat of a request already paid for: the same job, not a second render.
  if (!created.created) return created;
  log.info("clip queued", { generationId: created.job.id, mode: mode.id, format: body.format, priceMicros: created.job.priceMicros });
  void dispatchVideo(created.job, { origin, log });
  return created;
}
