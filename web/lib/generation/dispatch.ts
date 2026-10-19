/**
 * Send queued jobs to the GPU once the response is on its way.
 *
 * Shared by the public API and the studio, so a job behaves the same whichever
 * door it came through: queued, running, then succeeded with its image or
 * failed and refunded (markFailed refunds; see lib/repo/generations.ts).
 *
 * Kept alive with `after()`: the caller already has its 202 (or its stream). If
 * this function is killed mid-flight, the reconcile cron fails and refunds
 * whatever it left in flight.
 */

import { after } from "next/server";

import { runGeneration, runUpscale, type GenerationEvent } from "@/lib/api/inference";
import type { Logger } from "@/lib/api/logger";
import type { Generation } from "@/lib/db/schema";
import { markFailed, markRunning, markSucceeded, sourceImage } from "@/lib/repo/generations";
import { storage } from "@/lib/storage";
import { imageDataUrl, keepImage } from "@/lib/storage/images";

/** Run one job on the GPU: an Upscale 2x of its source image, or a generation from its prompt. */
async function run(job: Generation, onEvent?: (event: GenerationEvent) => void) {
  if (job.sourceId) {
    const source = await sourceImage(job.sourceId);
    const image = source ? await imageDataUrl(source) : null;
    if (!image) throw new Error("The image to upscale is no longer available.");
    return runUpscale({ image, variantId: job.variantId });
  }
  return runGeneration(
    {
      prompt: job.prompt,
      negativePrompt: job.negativePrompt,
      variantId: job.variantId,
      steps: job.steps,
      guidance: job.guidance,
      seed: job.seed,
      width: job.width,
      height: job.height,
    },
    onEvent,
  );
}

/** What a caller watching a batch hears: each job's live events, then that it settled. */
export type DispatchEvent = { id: string } & (GenerationEvent | { type: "settled"; ok: boolean });

/**
 * Run the jobs now and keep the function alive until they finish, even if the
 * client that is watching goes away: the image was paid for, so it is made.
 *
 * `watch` hears each job's events as they happen -- passing it asks the
 * backend for live previews -- and a `settled` event when the job has been
 * recorded as succeeded or failed (and refunded). Without `watch`, the jobs
 * start once the response is on its way and callers poll, as the public API's
 * clients do.
 */
export function dispatch(
  jobs: Generation[],
  log: Logger,
  watch?: (event: DispatchEvent) => void | Promise<void>,
): Promise<void> {
  const work = async () => {
    // Concurrently: the backend serializes on its GPU anyway, and queueing
    // there keeps a batch moving without this function waiting job by job.
    await Promise.all(
      jobs.map(async (job) => {
        try {
          await markRunning(job.id);
          const result = await run(job, watch ? (event) => void watch({ ...event, id: job.id }) : undefined);
          const kept = await keepImage(job, result.imageUrl);
          // Canceled while the GPU worked: nothing to record, and nothing to keep.
          if (!(await markSucceeded(job.id, { ...kept, metrics: result.metrics })) && kept.mediaKey) {
            await storage().delete(kept.mediaKey);
          }
          log.info("generation succeeded", { generationId: job.id });
          await watch?.({ id: job.id, type: "settled", ok: true });
        } catch (error) {
          const message = error instanceof Error ? error.message : String(error);
          await markFailed(job.id, message);
          log.error("generation failed", { generationId: job.id, error: message });
          await watch?.({ id: job.id, type: "settled", ok: false });
        }
      }),
    );
  };

  if (!watch) {
    after(work);
    return Promise.resolve();
  }
  const running = work();
  after(running);
  return running;
}
