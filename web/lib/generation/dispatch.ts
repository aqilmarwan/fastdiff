/**
 * Send queued jobs to the GPU once the response is on its way.
 *
 * Shared by the public API and the studio, so a job behaves the same whichever
 * door it came through: queued, running, then succeeded with its image or
 * failed and refunded (markFailed refunds; see lib/repo/generations.ts).
 *
 * Runs in `after()`: the caller already has its 202. If this function is killed
 * mid-flight, the reconcile cron fails and refunds whatever it left in flight.
 */

import { after } from "next/server";

import { runGeneration } from "@/lib/api/inference";
import type { Logger } from "@/lib/api/logger";
import type { Generation } from "@/lib/db/schema";
import { markFailed, markRunning, markSucceeded } from "@/lib/repo/generations";

export function dispatch(jobs: Generation[], log: Logger): void {
  after(async () => {
    // Concurrently: the backend serializes on its GPU anyway, and queueing
    // there keeps a batch moving without this function waiting job by job.
    await Promise.all(
      jobs.map(async (job) => {
        try {
          await markRunning(job.id);
          const result = await runGeneration({
            prompt: job.prompt,
            negativePrompt: job.negativePrompt,
            variantId: job.variantId,
            steps: job.steps,
            guidance: job.guidance,
            seed: job.seed,
            width: job.width,
            height: job.height,
          });
          await markSucceeded(job.id, result);
          log.info("generation succeeded", { generationId: job.id });
        } catch (error) {
          const message = error instanceof Error ? error.message : String(error);
          await markFailed(job.id, message);
          log.error("generation failed", { generationId: job.id, error: message });
        }
      }),
    );
  });
}
