/**
 * POST /api/studio/generations -- the studio's generate button.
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
 */

import { freeLimitReached, insufficientCredit } from "@/lib/api/errors";
import { authenticated, ok } from "@/lib/api/handler";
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
import { createGenerations, getGenerationsByIds } from "@/lib/repo/generations";

/** Every engine is built for one shape today; the studio offers only it. */
const SIZE = { width: 1024, height: 1024 };

export const POST = authenticated(
  "/api/studio/generations",
  async ({ request, actor, log }) => {
    const body = await parseBody(request, studioGenerationBody);
    // The schema only admits real modes, so this always finds one.
    const mode = modeById(body.mode)!;
    const input = {
      prompt: body.prompt,
      negativePrompt: body.negativePrompt,
      variantId: mode.variantId,
      steps: mode.steps,
      guidance: body.guidance,
      seed: body.seed,
      ...SIZE,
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
      dispatch(jobs, log);
      return ok(
        {
          data: jobs.map(serializeGeneration),
          // The same shape as GET /api/studio/wallet: the studio replaces its
          // wallet with this, so a missing field shows up as "undefined" on screen.
          wallet: {
            kind: "visitor",
            freeRemaining: (await allowance(actor)).remaining,
            freeDaily: FREE.anonymousDailyImages,
          },
        },
        202,
      );
    }

    const jobs = await createGenerations(actor, input, { priceMicros: mode.priceMicros, mode: mode.id }, body.n);
    if (!jobs) throw insufficientCredit(mode.priceMicros * body.n, await balanceMicros(actor));

    log.info("paid batch queued", { n: jobs.length, mode: mode.id, priceMicros: mode.priceMicros * body.n });
    dispatch(jobs, log);
    return ok(
      { data: jobs.map(serializeGeneration), wallet: { kind: "account", balanceMicros: await balanceMicros(actor) } },
      202,
    );
  },
  { keys: false, anonymous: "create" },
);
