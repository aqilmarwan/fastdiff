/**
 * Settle clips whose callback never came (docs/video-launch-prompt.md, 9.1,
 * step 5). No clip stays "rendering" for ever, and no credit is held by a lost
 * callback.
 *
 * A clip past its deadline is asked after: if its GPU app says it is still
 * running and it is not yet far past the deadline, it is left another round;
 * otherwise it is failed and refunded. Run by the cron and, for one clip, by
 * whoever is watching it (the studio's poll), so a lost callback is settled
 * within a poll rather than within the hour the cron allows on Hobby.
 */

import { log } from "@/lib/api/logger";
import type { Generation } from "@/lib/db/schema";
import { videoModeById } from "@/lib/pricing/video";
import { markVideoFailed, overdueVideos } from "@/lib/repo/videos";

import { videoBackendFor } from "./service";

/** How long past its deadline a clip its GPU app still calls running is given. */
const GRACE_MS = 10 * 60_000;

/** Settle one overdue clip if it should be. Returns whether it was settled. */
export async function settleIfOverdue(job: Generation, now = new Date()): Promise<boolean> {
  if ((job.status !== "queued" && job.status !== "running") || !job.deadlineAt || job.deadlineAt > now) return false;
  const mode = videoModeById(job.mode ?? "");
  let state = "unknown";
  if (job.providerCallId && mode) {
    try {
      state = (await videoBackendFor(mode).status(job.providerCallId)).state;
    } catch (error) {
      log.warn("clip status unavailable", { generationId: job.id, error: String(error) });
    }
  }
  if (state === "running" && now.getTime() - job.deadlineAt.getTime() < GRACE_MS) return false;
  const message = job.providerCallId
    ? "The clip did not finish in time. Your credit has been refunded."
    : "The clip never started. Your credit has been refunded.";
  return markVideoFailed(job.id, message, "Refund: clip timed out");
}

export async function reconcileVideos(now = new Date()): Promise<number> {
  let settled = 0;
  for (const job of await overdueVideos(now)) {
    if (await settleIfOverdue(job, now)) settled += 1;
  }
  if (settled) log.warn("reconciled overdue clips", { settled });
  return settled;
}
