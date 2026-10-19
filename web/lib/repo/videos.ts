/**
 * Video jobs (docs/video-launch-prompt.md, 9.1). Scoped to `actor.userId` like
 * every repository; the lifecycle writers below the line act on a job id that
 * a signed callback or the reconciler handed them, never one from a request.
 *
 * A clip is paid for exactly as an image is: queueing it debits its price in
 * the same statement that creates it, and every way it can end without a clip
 * -- failed, withheld, timed out, canceled -- refunds exactly what was taken,
 * once (lib/repo/generations.ts, settleWithRefund).
 *
 * The limits a clip is subject to are checked in that same statement, so a
 * burst of requests cannot slip past them: the plan's clips in flight at once,
 * and on free credit a daily count (decision 20).
 */

import { and, count, desc, eq, gte, inArray, sql } from "drizzle-orm";

import { db } from "@/lib/db";
import { creditLedger, generations, type CropBox, type Generation, type VideoMetrics } from "@/lib/db/schema";
import { PLANS } from "@/lib/pricing/config";
import { deadlineSeconds, gpuCostUsd, videoModeById, type VideoFormatId, type VideoMode, type VideoTask } from "@/lib/pricing/video";

import type { Actor } from "./actor";
import { currentSubscription } from "./billing";
import { balanceMicros, rowsOf } from "./credits";
import { settleWithRefund } from "./generations";

/** Clips a day on free credit (decision 20). Paid and plan credit are never capped. */
export const FREE_DAILY_CLIPS = 2;

export type VideoInput = {
  mode: VideoMode;
  task: VideoTask;
  format: VideoFormatId;
  /** What the engine is given: the preset's sentence and the creator's words (lib/video/presets.ts). */
  prompt: string;
  presetId: string | null;
  seed: number;
  /** A finished image from the library to start from, or an approved upload. */
  sourceId?: string | null;
  uploadId?: string | null;
  startCrop?: CropBox | null;
  /** The client's Idempotency-Key: a repeat finds the job already paid for. */
  idempotencyKey?: string | null;
};

export type VideoLimits = { parallel: number; freeDailyCap: number | null };

export type VideoRefusal =
  | { reason: "insufficient_credit"; requiredMicros: number; balanceMicros: number }
  | { reason: "parallel_limit"; limit: number }
  | { reason: "free_daily_cap"; limit: number };

const MAX_SEED = 2_147_483_647;

function randomSeed(): number {
  const [value] = crypto.getRandomValues(new Uint32Array(1));
  return (value % MAX_SEED) + 1;
}

const startOfUtcDay = (now = new Date()) => new Date(Date.UTC(now.getUTCFullYear(), now.getUTCMonth(), now.getUTCDate()));

/**
 * The limits that apply to this owner's next clip: their plan's parallel
 * count (1 without a plan), and the free-credit daily cap unless they have
 * ever paid -- a purchase or a live plan.
 */
export async function videoLimits(actor: Actor): Promise<VideoLimits> {
  const subscription = await currentSubscription(actor);
  const plan = PLANS.find((p) => p.id === subscription?.plan);
  const [purchase] = await db
    .select({ id: creditLedger.id })
    .from(creditLedger)
    .where(and(eq(creditLedger.ownerId, actor.userId), eq(creditLedger.kind, "purchase")))
    .limit(1);
  const paid = Boolean(subscription || purchase);
  return { parallel: plan?.parallel ?? 1, freeDailyCap: paid ? null : FREE_DAILY_CLIPS };
}

async function byIdempotencyKey(actor: Actor, key: string): Promise<Generation | null> {
  const [row] = await db
    .select()
    .from(generations)
    .where(and(eq(generations.ownerId, actor.userId), eq(generations.idempotencyKey, key), eq(generations.kind, "video")))
    .limit(1);
  return row ?? null;
}

const isUniqueViolation = (error: unknown) =>
  typeof error === "object" && error !== null && ((error as { code?: string }).code === "23505" || String((error as Error).message).includes("generations_owner_idempotency_idx"));

/**
 * Queue one clip and pay for it, or refuse and write nothing. One statement:
 * the conditional debit (balance, clips in flight, today's free clips), the
 * job row and its ledger line land together or not at all.
 *
 * With an idempotency key, a repeat returns the job the first request paid
 * for, `created: false`. Two identical requests racing both pass the check;
 * the second's insert breaks the unique index, which undoes its whole
 * statement -- debit included -- and it returns the first's job.
 */
export async function createVideoJob(
  actor: Actor,
  input: VideoInput,
  limits: VideoLimits,
): Promise<{ job: Generation; created: boolean } | VideoRefusal> {
  const key = input.idempotencyKey ?? null;
  if (key) {
    const existing = await byIdempotencyKey(actor, key);
    if (existing) return { job: existing, created: false };
  }
  const { mode, task, format } = input;
  const { width, height } = mode.sizes[format];
  const price = mode.priceMicros;
  const seed = input.seed === 0 ? randomSeed() : input.seed;
  const since = startOfUtcDay().toISOString();
  const capCheck =
    limits.freeDailyCap === null
      ? sql`TRUE`
      : sql`(SELECT count(*) FROM generations
               WHERE owner_id = ${actor.userId} AND kind = 'video' AND created_at >= ${since}
                 AND status NOT IN ('failed', 'canceled')) < ${limits.freeDailyCap}`;

  let result: unknown;
  try {
    result = await db.execute(sql`
    WITH spend AS (
      UPDATE credit_balances
        SET micros = micros - ${price}, updated_at = now()
        WHERE owner_id = ${actor.userId} AND micros >= ${price}
          AND (SELECT count(*) FROM generations
                 WHERE owner_id = ${actor.userId} AND kind = 'video' AND status IN ('queued', 'running')) < ${limits.parallel}
          AND ${capCheck}
        RETURNING owner_id
    ), job AS (
      INSERT INTO generations (
        id, owner_id, api_key_id, status, kind, variant_id, prompt, negative_prompt, steps, guidance, seed,
        width, height, mode, price_micros, format, frames, fps, preset_id, source_id, upload_id, start_crop, deadline_at,
        idempotency_key
      )
      SELECT gen_random_uuid()::text, owner_id, ${actor.apiKeyId}, 'queued', 'video', ${mode.variants[task]}, ${input.prompt},
             '', ${mode.steps}, 0, ${seed}, ${width}, ${height}, ${mode.id}, ${price}, ${format}, ${mode.frames}, ${mode.fps},
             ${input.presetId}, ${input.sourceId ?? null}, ${input.uploadId ?? null},
             ${input.startCrop ? JSON.stringify(input.startCrop) : null}::jsonb,
             now() + make_interval(secs => ${deadlineSeconds(mode)}), ${key}
      FROM spend
      RETURNING id, owner_id
    ), entry AS (
      INSERT INTO credit_ledger (id, owner_id, kind, amount_micros, reason, generation_id, idempotency_key)
      SELECT gen_random_uuid()::text, owner_id, 'debit', ${-price}, ${`${mode.label} clip`}, id, 'debit:' || id
      FROM job
      RETURNING id
    )
    SELECT id FROM job
  `);
  } catch (error) {
    if (key && isUniqueViolation(error)) {
      const existing = await byIdempotencyKey(actor, key);
      if (existing) return { job: existing, created: false };
    }
    throw error;
  }
  const [row] = rowsOf<{ id: string }>(result);
  if (row) return { job: (await getVideo(actor, row.id))!, created: true };

  // Nothing was written. A twin request with the same key may have won the
  // race and now count against the limits; then this is a repeat, not a refusal.
  if (key) {
    const existing = await byIdempotencyKey(actor, key);
    if (existing) return { job: existing, created: false };
  }
  // Otherwise say which limit it was, in the order a customer can act on.
  const balance = await balanceMicros(actor);
  if (balance < price) return { reason: "insufficient_credit", requiredMicros: price, balanceMicros: balance };
  if ((await inFlight(actor)) >= limits.parallel) return { reason: "parallel_limit", limit: limits.parallel };
  return { reason: "free_daily_cap", limit: limits.freeDailyCap ?? FREE_DAILY_CLIPS };
}

async function inFlight(actor: Actor): Promise<number> {
  const [row] = await db
    .select({ value: count() })
    .from(generations)
    .where(and(eq(generations.ownerId, actor.userId), eq(generations.kind, "video"), inArray(generations.status, ["queued", "running"])));
  return row?.value ?? 0;
}

export async function getVideo(actor: Actor, id: string): Promise<Generation | null> {
  const [row] = await db
    .select()
    .from(generations)
    .where(and(eq(generations.id, id), eq(generations.ownerId, actor.userId), eq(generations.kind, "video")))
    .limit(1);
  return row ?? null;
}

export async function listVideos(
  actor: Actor,
  { limit, offset, status }: { limit: number; offset: number; status?: Generation["status"] },
): Promise<{ items: Generation[]; total: number }> {
  const where = and(
    eq(generations.ownerId, actor.userId),
    eq(generations.kind, "video"),
    ...(status ? [eq(generations.status, status)] : []),
  );
  const [items, [totals]] = await Promise.all([
    db.select().from(generations).where(where).orderBy(desc(generations.createdAt), desc(generations.id)).limit(limit).offset(offset),
    db.select({ value: count() }).from(generations).where(where),
  ]);
  return { items, total: totals?.value ?? 0 };
}

/** Cancel a clip that has not started rendering, and refund it. Null if absent, not yours, or already started. */
export async function cancelVideo(actor: Actor, id: string): Promise<Generation | null> {
  const settled = await settleWithRefund(
    sql`id = ${id} AND owner_id = ${actor.userId} AND kind = 'video' AND status = 'queued'`,
    "canceled",
    null,
    "Refund: clip canceled",
  );
  return settled.length ? getVideo(actor, id) : null;
}

/** Remove a finished clip's row; the caller removes its media. Returns the row it removed. */
export async function deleteVideo(actor: Actor, id: string): Promise<Generation | null> {
  const [row] = await db
    .delete(generations)
    .where(
      and(
        eq(generations.id, id),
        eq(generations.ownerId, actor.userId),
        eq(generations.kind, "video"),
        inArray(generations.status, ["succeeded", "failed", "canceled"]),
      ),
    )
    .returning();
  return row ?? null;
}

/* ---------------------------------------------------- system writers -- */

/** A job by id, unscoped: for the signed callback and the reconciler only. */
export async function videoForSystem(id: string): Promise<Generation | null> {
  const [row] = await db
    .select()
    .from(generations)
    .where(and(eq(generations.id, id), eq(generations.kind, "video")))
    .limit(1);
  return row ?? null;
}

/** The GPU accepted the job: record its call, so the reconciler can ask after it. */
export async function markVideoRunning(id: string, providerCallId: string): Promise<void> {
  await db
    .update(generations)
    .set({ status: "running", startedAt: new Date(), providerCallId })
    .where(and(eq(generations.id, id), eq(generations.status, "queued")));
}

/** Record the clip. Only a job still in flight can succeed. Returns whether it was recorded. */
export async function markVideoSucceeded(
  id: string,
  result: { mediaKey: string; posterKey: string; videoMetrics: VideoMetrics },
): Promise<boolean> {
  const updated = await db
    .update(generations)
    .set({ status: "succeeded", ...result, completedAt: new Date() })
    .where(and(eq(generations.id, id), eq(generations.kind, "video"), inArray(generations.status, ["queued", "running"])))
    .returning({ id: generations.id });
  return updated.length > 0;
}

/** End a clip without one and refund it, once. `reason` is the ledger line the customer reads. */
export async function markVideoFailed(id: string, error: string, reason = "Refund: clip failed"): Promise<boolean> {
  const settled = await settleWithRefund(sql`id = ${id} AND kind = 'video'`, "failed", error, reason);
  return settled.length > 0;
}

/** Clips still in flight past their deadline, oldest first: for the reconciler. */
export async function overdueVideos(now = new Date(), limit = 100): Promise<Generation[]> {
  return db
    .select()
    .from(generations)
    .where(
      and(
        eq(generations.kind, "video"),
        inArray(generations.status, ["queued", "running"]),
        sql`${generations.deadlineAt} < ${now.toISOString()}`,
      ),
    )
    .orderBy(generations.deadlineAt)
    .limit(limit);
}

/**
 * What video has cost us today (UTC), for the spend breaker (decision 19):
 * metered GPU time of every clip that finished, plus a full render's worth for
 * every clip still in flight, so a burst cannot overshoot the line between
 * checks.
 */
export async function videoSpendTodayUsd(now = new Date()): Promise<number> {
  const rows = await db
    .select({ mode: generations.mode, status: generations.status, videoMetrics: generations.videoMetrics })
    .from(generations)
    .where(and(eq(generations.kind, "video"), gte(generations.createdAt, startOfUtcDay(now))));
  let usd = 0;
  for (const row of rows) {
    const mode = videoModeById(row.mode ?? "");
    if (!mode) continue;
    if (row.videoMetrics) usd += gpuCostUsd(mode, row.videoMetrics.gpuSeconds);
    else if (row.status === "queued" || row.status === "running") usd += gpuCostUsd(mode, mode.wakeSeconds + mode.renderSeconds);
  }
  return usd;
}
