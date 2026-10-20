/**
 * Send a queued clip to its GPU app (docs/video-launch-prompt.md, 9.1, step 2),
 * once the response is on its way.
 *
 * Everything the app needs, it is handed: the exact start frame for an
 * image-to-video job (cropped and sized here, so the GPU never guesses), and
 * presigned URLs to write the clip and its poster to, valid until well past
 * the job's deadline. The app answers with a call id at once; the outcome
 * comes later, by signed callback (callback.ts). If the app cannot take the
 * job, it is failed and refunded now.
 */

import { after } from "next/server";
import sharp from "sharp";

import type { Logger } from "@/lib/api/logger";
import { BRAND } from "@/lib/brand";
import { uploads, type Generation } from "@/lib/db/schema";
import { db } from "@/lib/db";
import { videoModeById, type VideoMode } from "@/lib/pricing/video";
import { sourceImage } from "@/lib/repo/generations";
import { markVideoFailed, markVideoRunning } from "@/lib/repo/videos";
import { clipKey, posterKey, storage, userPrefix } from "@/lib/storage";
import { imageBytes } from "@/lib/storage/images";
import { eq } from "drizzle-orm";

import { VideoRefused, refusalMessage } from "./backend";
import { DemoVideoBackend } from "./demo-backend";
import { videoBackendFor } from "./service";

/** A reason a clip cannot start that is the creator's to know, worded for them. */
class StartRefusal extends Error {}

const startKey = (job: Pick<Generation, "ownerId" | "id">) => `${userPrefix(job.ownerId)}${job.id}/start.png`;

/**
 * The start frame for an image-to-video job, at the clip's exact size, kept
 * beside the clip; null for a clip from a prompt alone. The crop, when the
 * image's shape differs from the clip's, is the part the creator chose.
 */
async function prepareStartFrame(job: Generation): Promise<string | null> {
  let original: Uint8Array | null = null;
  if (job.sourceId) {
    const source = await sourceImage(job.sourceId);
    original = source ? await imageBytes(source) : null;
  } else if (job.uploadId) {
    const [upload] = await db.select({ key: uploads.key, status: uploads.status }).from(uploads).where(eq(uploads.id, job.uploadId)).limit(1);
    if (upload?.status !== "approved") throw new StartRefusal("The start image has not passed its checks.");
    original = await storage().get(upload.key);
  } else {
    return null;
  }
  if (!original) throw new StartRefusal("The start image is no longer available.");

  let image = sharp(original);
  if (job.startCrop) {
    const { width = 0, height = 0 } = await image.metadata();
    const crop = job.startCrop;
    image = image.extract({
      left: Math.round(crop.x * width),
      top: Math.round(crop.y * height),
      width: Math.max(1, Math.round(crop.width * width)),
      height: Math.max(1, Math.round(crop.height * height)),
    });
  }
  // Cover: whatever is left over after the crop is trimmed from the centre, never stretched.
  const png = await image.resize(job.width, job.height, { fit: "cover" }).png().toBuffer();
  const key = startKey(job);
  await storage().put(key, new Uint8Array(png), "image/png");
  return key;
}

async function send(job: Generation, mode: VideoMode, origin: string, log: Logger): Promise<void> {
  const backend = videoBackendFor(mode);
  const valid = Math.max(600, Math.ceil(((job.deadlineAt?.getTime() ?? Date.now()) - Date.now()) / 1000) + 600);
  const [clip, poster, start] = await Promise.all([
    storage().presignPut(clipKey(job.ownerId, job.id), "video/mp4", valid),
    storage().presignPut(posterKey(job.ownerId, job.id), "image/webp", valid),
    prepareStartFrame(job),
  ]);
  const startImage = start ? await storage().presignGet(start, { expiresSeconds: valid, contentType: "image/png" }) : null;

  const { callId } = await backend.submit({
    jobId: job.id,
    variantId: job.variantId,
    task: start ? "i2v" : "t2v",
    prompt: job.prompt,
    seed: job.seed,
    width: job.width,
    height: job.height,
    frames: job.frames ?? mode.frames,
    fps: job.fps ?? mode.fps,
    steps: job.steps,
    startImageUrl: startImage?.url ?? null,
    outputs: { clip: clip.url, poster: poster.url },
    callbackUrl: `${origin}/api/internal/video-jobs/${job.id}`,
    provenance: { generator: BRAND.name, model: mode.model, mode: mode.label, createdAt: job.createdAt.toISOString() },
  });
  await markVideoRunning(job.id, callId);
  log.info("clip dispatched", { generationId: job.id, mode: mode.id, callId });
  // The demo renders in this process: keep the function alive until it is done.
  if (backend instanceof DemoVideoBackend) await Promise.allSettled([...backend.pending]);
}

/** Dispatch after the response, keeping the function alive; failures fail and refund the job. */
export function dispatchVideo(job: Generation, { origin, log }: { origin: string; log: Logger }): Promise<void> {
  const work = async () => {
    const mode = videoModeById(job.mode ?? "");
    try {
      if (!mode) throw new Error(`Unknown video mode ${job.mode}`);
      await send(job, mode, origin, log);
    } catch (error) {
      const message = error instanceof Error ? error.message : String(error);
      // Only a reason meant for the creator reaches them; storage and backend detail stays in the log.
      await markVideoFailed(
        job.id,
        error instanceof VideoRefused && mode
          ? refusalMessage(error.code, mode.label)
          : error instanceof StartRefusal
            ? `The clip could not be started: ${message}`
            : "The clip could not be started.",
      );
      log.error("clip dispatch failed", { generationId: job.id, error: message });
    }
  };
  const running = work();
  after(running);
  return running;
}
