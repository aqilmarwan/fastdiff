/**
 * How a clip's outcome is recorded: the GPU app's signed callback
 * (docs/video-launch-prompt.md, 9.1, step 4).
 *
 * Verified, then settled exactly once. A clip is recorded as made only when
 * both files are really in storage, of the right type: the callback saying so
 * is not enough, because a lost upload would otherwise become a paid-for clip
 * that does not play. Anything else -- a failure, an output the content check
 * withheld, a clip that never arrived -- refunds in full and removes whatever
 * did arrive.
 */

import { log } from "@/lib/api/logger";
import { db } from "@/lib/db";
import { moderationEvents, type Generation } from "@/lib/db/schema";
import { markVideoFailed, markVideoSucceeded, videoForSystem } from "@/lib/repo/videos";
import { clipKey, posterKey, storage } from "@/lib/storage";

import type { VideoCallback } from "./backend";
import { notifyClipReady } from "./notify";
import { verifyCallback } from "./signature";

export type CallbackResult = { status: number; body: Record<string, unknown> };

async function removeOutputs(job: Generation): Promise<void> {
  await Promise.all([storage().delete(clipKey(job.ownerId, job.id)), storage().delete(posterKey(job.ownerId, job.id))]);
}

async function arrived(key: string, type: string): Promise<boolean> {
  const head = await storage().head(key);
  return Boolean(head && head.bytes > 0 && head.contentType === type);
}

export async function handleVideoCallback(jobId: string, rawBody: string, signature: string | null): Promise<CallbackResult> {
  if (!verifyCallback(rawBody, signature)) return { status: 401, body: { error: "bad signature" } };

  let callback: VideoCallback;
  try {
    callback = JSON.parse(rawBody) as VideoCallback;
  } catch {
    return { status: 400, body: { error: "not JSON" } };
  }
  if (callback.jobId !== jobId) return { status: 400, body: { error: "job id mismatch" } };

  const job = await videoForSystem(jobId);
  if (!job) return { status: 404, body: { error: "no such job" } };
  // A replay, or the reconciler got there first: already settled, nothing to do.
  if (job.status !== "queued" && job.status !== "running") return { status: 200, body: { settled: job.status } };
  if (job.providerCallId && callback.callId !== job.providerCallId) return { status: 409, body: { error: "call id mismatch" } };

  if (callback.moderation) {
    await db.insert(moderationEvents).values({
      ownerId: job.ownerId,
      subject: "output",
      verdict: callback.outcome === "withheld" ? "block" : "allow",
      classifier: callback.moderation.classifier,
      version: callback.moderation.version,
      scores: callback.moderation.scores,
      reason: callback.moderation.reason ?? null,
      generationId: job.id,
    });
  }

  if (callback.outcome === "succeeded") {
    const clip = clipKey(job.ownerId, job.id);
    const poster = posterKey(job.ownerId, job.id);
    if (!callback.metrics || !(await arrived(clip, "video/mp4")) || !(await arrived(poster, "image/webp"))) {
      await removeOutputs(job);
      await markVideoFailed(job.id, "The clip did not arrive. Your credit has been refunded.");
      log.error("video callback: clip missing", { generationId: job.id });
      return { status: 200, body: { settled: "failed" } };
    }
    if (await markVideoSucceeded(job.id, { mediaKey: clip, posterKey: poster, videoMetrics: callback.metrics })) {
      log.info("clip succeeded", { generationId: job.id, gpuSeconds: callback.metrics.gpuSeconds });
      await notifyClipReady(job).catch((error) => log.error("clip ready email failed", { generationId: job.id, error: String(error) }));
      return { status: 200, body: { settled: "succeeded" } };
    }
    // Settled meanwhile (canceled, reconciled): the files are not wanted.
    await removeOutputs(job);
    return { status: 200, body: { settled: "late" } };
  }

  await removeOutputs(job);
  if (callback.outcome === "withheld") {
    await markVideoFailed(job.id, "This clip was withheld by our content checks. Your credit has been refunded.", "Refund: clip withheld");
    log.warn("clip withheld", { generationId: job.id });
    return { status: 200, body: { settled: "withheld" } };
  }
  await markVideoFailed(job.id, callback.error ? `The clip could not be made: ${callback.error}` : "The clip could not be made.");
  log.error("clip failed", { generationId: job.id, error: callback.error });
  return { status: 200, body: { settled: "failed" } };
}
