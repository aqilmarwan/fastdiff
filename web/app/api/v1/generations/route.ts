/**
 * POST /v1/generations  -- enqueue a generation
 * GET  /v1/generations  -- list, paginated / filtered / sorted
 *
 * POST returns 202 with a `queued` job rather than blocking. One warm L40S
 * serializes generations at several seconds each, so a synchronous contract
 * would queue callers inside their own request and time them out under any real
 * concurrency.
 *
 * Dispatch runs in `after()`: the response is already sent, and the row is
 * updated when the backend answers. If this function is killed mid-flight, the
 * cron at /api/cron/reconcile fails the stranded row so it can't hang forever.
 */

import { after } from "next/server";

import { insufficientCredit, invalidRequest } from "@/lib/api/errors";
import { authenticated, ok } from "@/lib/api/handler";
import { runGeneration } from "@/lib/api/inference";
import { enforceGenerationQuota } from "@/lib/api/ratelimit";
import { assertSellable } from "@/lib/api/sellable";
import { quote } from "@/lib/pricing/price";
import { balanceMicros } from "@/lib/repo/credits";
import { createGenerationBody, listGenerationsQuery } from "@/lib/api/schemas";
import { paginate, serializeGeneration } from "@/lib/api/serialize";
import { parseBody, parseQuery } from "@/lib/api/validate";
import { preflight } from "@/lib/api/cors";
import {
  createGeneration,
  listGenerations,
  markFailed,
  markRunning,
  markSucceeded,
} from "@/lib/repo/generations";

export const OPTIONS = preflight;

export const POST = authenticated("/v1/generations", async ({ request, actor, log }) => {
  const input = await parseBody(request, createGenerationBody);
  // Before the cap and the charge: a refused variant is a bad request, not a
  // spent generation.
  await assertSellable(input.variantId);
  const price = quote(input.variantId, input.steps);
  if (!price) {
    throw invalidRequest(`Variant '${input.variantId}' is not on sale yet.`, [
      { path: "variantId", message: "No price is set for this engine yet. See GET /v1/variants." },
    ]);
  }
  await enforceGenerationQuota(actor);

  // Debit and queue in one statement; null means the balance did not cover it,
  // and nothing was written.
  const job = await createGeneration(actor, input, price);
  if (!job) throw insufficientCredit(price.priceMicros, await balanceMicros(actor));
  log.info("generation queued", {
    generationId: job.id,
    variantId: job.variantId,
    priceMicros: job.priceMicros,
  });

  after(async () => {
    try {
      await markRunning(job.id);
      const result = await runGeneration(input);
      await markSucceeded(job.id, result);
      log.info("generation succeeded", { generationId: job.id });
    } catch (error) {
      const message = error instanceof Error ? error.message : String(error);
      await markFailed(job.id, message);
      log.error("generation failed", { generationId: job.id, error: message });
    }
  });

  return ok(serializeGeneration(job), 202, { Location: `/v1/generations/${job.id}` });
});

export const GET = authenticated("/v1/generations", async ({ request, actor }) => {
  const query = parseQuery(request, listGenerationsQuery);
  const { items, total } = await listGenerations(actor, query);
  return ok(paginate(items.map(serializeGeneration), total, query.limit, query.offset));
});
