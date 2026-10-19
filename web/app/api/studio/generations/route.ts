/**
 * POST /api/studio/generations -- the studio's generate button.
 * GET  /api/studio/generations -- the signed-in creator's recent finished
 *      images, newest first: what the video composer offers to animate.
 *
 * Speaks the creator's language: a mode and a batch, not an engine and steps.
 * Two kinds of caller, one route:
 *
 *   * signed in: paid from the credit balance, the whole batch or nothing,
 *     exactly like POST /v1/generations;
 *   * a no-signup visitor: free, from today's allowance, by cookie. The first
 *     request mints the visitor, so this is the one route that may.
 *
 * Not part of /v1: the public API is what a key buys, and it never sees an
 * anonymous caller. API keys are not accepted here for the same reason.
 *
 * Asked for `text/event-stream`, the response is a stream instead of JSON: the
 * same `created` payload first, then each image's live previews as the GPU
 * makes them, then each finished job (docs/frontend-rebuild-prompt.md,
 * decision 22). The work does not depend on the stream: it runs to the end and
 * is recorded either way, so a closed tab loses nothing it paid for, and a
 * client whose stream breaks polls as before.
 */

import { freeLimitReached, insufficientCredit, invalidRequest } from "@/lib/api/errors";
import { fetchVariants } from "@/lib/api/inference";
import { aspectById, servedAspects, type AspectId } from "@/lib/aspects";
import { authenticated, ok, type HandlerResult } from "@/lib/api/handler";
import type { Logger } from "@/lib/api/logger";
import { studioGenerationBody } from "@/lib/api/schemas";
import { serializeGeneration } from "@/lib/api/serialize";
import { parseBody } from "@/lib/api/validate";
import { dispatch } from "@/lib/generation/dispatch";
import { FREE, modeById } from "@/lib/pricing/config";
import {
  PER_IP_DAILY,
  allowance,
  createFreeGenerations,
  hashIp,
  usedTodayFromIp,
} from "@/lib/repo/anonymous";
import { balanceMicros } from "@/lib/repo/credits";
import type { Actor } from "@/lib/repo/actor";
import type { Generation } from "@/lib/db/schema";
import { createGenerations, getGenerationsByIds, listGenerations } from "@/lib/repo/generations";
import { withImageUrl } from "@/lib/storage/images";

/**
 * The size for a requested aspect, if the mode's engine serves it. The backend
 * reports what each variant serves (GET /variants); if it cannot be asked,
 * only square is offered, as the engines always serve it.
 */
async function sizeFor(variantId: string, aspect: AspectId) {
  const { width, height } = aspectById(aspect);
  if (aspect === "1:1") return { width, height };
  const variant = (await fetchVariants().catch(() => [])).find((v) => v.id === variantId);
  if (!servedAspects(variant?.sizes).includes(aspect)) {
    throw invalidRequest(`The ${aspect} shape is not available for this mode yet.`);
  }
  return { width, height };
}

export const POST = authenticated(
  "/api/studio/generations",
  async ({ request, actor, log }) => {
    const body = await parseBody(request, studioGenerationBody);
    // The schema only admits real modes, so this always finds one.
    const mode = modeById(body.mode)!;
    const input = {
      prompt: body.prompt,
      // A prompt-only model ran without them; the record says so.
      negativePrompt: mode.promptOnly ? "" : body.negativePrompt,
      variantId: mode.variantId,
      steps: mode.steps,
      guidance: mode.promptOnly ? 0 : body.guidance,
      seed: body.seed,
      ...(await sizeFor(mode.variantId, body.aspect)),
    };

    if (actor.via === "anonymous") {
      const { remaining } = await allowance(actor);
      if (body.n > remaining) throw freeLimitReached(remaining);

      const ip = request.headers.get("x-forwarded-for")?.split(",")[0]?.trim() || "unknown";
      const fromIp = await usedTodayFromIp(hashIp(ip));
      if (fromIp + body.n > PER_IP_DAILY) throw freeLimitReached(0);

      // The allowance is spent in the same statement that creates the jobs;
      // null means a parallel request got there first.
      const ids = await createFreeGenerations(actor, input, body.n, mode.id);
      if (!ids) throw freeLimitReached((await allowance(actor)).remaining);

      const jobs = await getGenerationsByIds(actor, ids);
      log.info("free batch queued", { n: jobs.length, mode: mode.id });
      // The same shape as GET /api/studio/wallet: the studio replaces its
      // wallet with this, so a missing field shows up as "undefined" on screen.
      const wallet = {
        kind: "visitor",
        freeRemaining: (await allowance(actor)).remaining,
        freeDaily: FREE.anonymousDailyImages,
      };
      return start(request, actor, jobs, wallet, log);
    }

    const jobs = await createGenerations(actor, input, { priceMicros: mode.priceMicros, mode: mode.id }, body.n);
    if (!jobs) throw insufficientCredit(mode.priceMicros * body.n, await balanceMicros(actor));

    log.info("paid batch queued", { n: jobs.length, mode: mode.id, priceMicros: mode.priceMicros * body.n });
    return start(request, actor, jobs, { kind: "account", balanceMicros: await balanceMicros(actor) }, log);
  },
  { keys: false, anonymous: "create" },
);

/** Send the batch to the GPU and answer: JSON to poll, or a live stream when asked. */
function start(request: Request, actor: Actor, jobs: Generation[], wallet: Record<string, unknown>, log: Logger): HandlerResult {
  const created = { data: jobs.map(serializeGeneration), wallet };
  if (!request.headers.get("accept")?.includes("text/event-stream")) {
    void dispatch(jobs, log);
    return ok(created, 202);
  }

  const encoder = new TextEncoder();
  let open = true;
  let controller!: ReadableStreamDefaultController<Uint8Array>;
  const stream = new ReadableStream<Uint8Array>({
    start(c) {
      controller = c;
    },
    cancel() {
      // The visitor left. The work goes on; only the telling stops.
      open = false;
    },
  });
  const send = (event: Record<string, unknown>) => {
    if (!open) return;
    try {
      controller.enqueue(encoder.encode(`data: ${JSON.stringify(event)}\n\n`));
    } catch {
      open = false;
    }
  };
  const close = () => {
    if (!open) return;
    open = false;
    controller.close();
  };

  send({ type: "created", ...created });
  const pending = new Set(jobs.map((job) => job.id));
  void dispatch(jobs, log, async (event) => {
    if (event.type !== "settled") return send(event);
    // The job as the studio knows it, now recorded: image, receipt, or refund.
    const [job] = await getGenerationsByIds(actor, [event.id]);
    if (job) send({ type: "job", job: serializeGeneration(await withImageUrl(job)) });
    pending.delete(event.id);
    if (pending.size === 0) {
      send({ type: "end" });
      close();
    }
  });
  return { body: {}, status: 202, stream };
}

/** Recent finished images, as tiles: no image bytes, which the image route serves by id. */
export const GET = authenticated(
  "/api/studio/generations",
  async ({ actor }) => {
    const { items } = await listGenerations(actor, { limit: 24, offset: 0, status: "succeeded", sort: "created_at", order: "desc" });
    return ok({ data: items.map((row) => ({ id: row.id, prompt: row.prompt, width: row.width, height: row.height })) });
  },
  { keys: false, anonymous: "off" },
);

