/**
 * Generation persistence. Every query is scoped to `actor.userId`.
 *
 * The job lifecycle writers (markRunning, markSucceeded, markFailed) act on a
 * job id the caller just created, and the reconciler is a cron; those are the
 * unscoped writers, and none of them takes an id from a request.
 *
 * Money moves with the job. Queueing a paid job debits its price in the same
 * statement that creates it; every way a job can end without an image --
 * failed, canceled, reconciled -- refunds exactly what was debited, in the
 * same statement that settles it, keyed so it can never be refunded twice.
 */

import { and, asc, count, desc, eq, gte, inArray, sql, type SQL } from "drizzle-orm";

import { db } from "@/lib/db";
import { generations, type Generation, type GenerationMetrics } from "@/lib/db/schema";
import type { Actor } from "./actor";
import { rowsOf } from "./credits";

export type GenerationInput = {
  variantId: string;
  prompt: string;
  negativePrompt: string;
  steps: number;
  guidance: number;
  seed: number;
  width: number;
  height: number;
};

export type ListParams = {
  limit: number;
  offset: number;
  status?: Generation["status"];
  variantId?: string;
  sort: "created_at";
  order: "asc" | "desc";
};

export type Charge = { priceMicros: number; mode: string | null };

const FREE: Charge = { priceMicros: 0, mode: null };

/**
 * Queue a job, paying for it.
 *
 * Returns null when the balance does not cover the price, in which case
 * nothing at all was written. For a paid job the debit, the job row and the
 * ledger entry are one statement: the conditional UPDATE on the balance row is
 * what makes two concurrent requests unable to spend the same credit, and the
 * CHECK on that table is the backstop if anything ever tried.
 *
 * A free job (the anonymous allowance, or a fixture) moves no money and writes
 * no ledger row.
 */
export async function createGeneration(actor: Actor, input: GenerationInput): Promise<Generation>;
export async function createGeneration(
  actor: Actor,
  input: GenerationInput,
  charge: Charge,
): Promise<Generation | null>;
export async function createGeneration(
  actor: Actor,
  input: GenerationInput,
  charge: Charge = FREE,
): Promise<Generation | null> {
  if (charge.priceMicros === 0) {
    const [row] = await db
      .insert(generations)
      .values({ ...input, ownerId: actor.userId, apiKeyId: actor.apiKeyId, status: "queued", mode: charge.mode })
      .returning();
    return row;
  }

  const id = crypto.randomUUID();
  const reason = charge.mode ? `Image, ${charge.mode} mode` : `Image, ${input.variantId} at ${input.steps} steps`;
  const result = await db.execute(sql`
    WITH spend AS (
      UPDATE credit_balances
        SET micros = micros - ${charge.priceMicros}, updated_at = now()
        WHERE owner_id = ${actor.userId} AND micros >= ${charge.priceMicros}
        RETURNING owner_id
    ), job AS (
      INSERT INTO generations (
        id, owner_id, api_key_id, status, variant_id, prompt, negative_prompt,
        steps, guidance, seed, width, height, mode, price_micros
      )
      SELECT ${id}, owner_id, ${actor.apiKeyId}, 'queued', ${input.variantId}, ${input.prompt},
             ${input.negativePrompt}, ${input.steps}, ${input.guidance}, ${input.seed},
             ${input.width}, ${input.height}, ${charge.mode}, ${charge.priceMicros}
      FROM spend
      RETURNING id, owner_id
    ), entry AS (
      INSERT INTO credit_ledger (id, owner_id, kind, amount_micros, reason, generation_id, idempotency_key)
      SELECT ${crypto.randomUUID()}, owner_id, 'debit', ${-charge.priceMicros}, ${reason}, id, 'debit:' || id
      FROM job
      RETURNING id
    )
    SELECT id FROM job
  `);
  if (rowsOf(result).length === 0) return null;
  return getGeneration(actor, id);
}

export async function getGeneration(actor: Actor, id: string): Promise<Generation | null> {
  const [row] = await db
    .select()
    .from(generations)
    .where(and(eq(generations.id, id), eq(generations.ownerId, actor.userId)))
    .limit(1);

  return row ?? null;
}

export async function listGenerations(
  actor: Actor,
  params: ListParams,
): Promise<{ items: Generation[]; total: number }> {
  const filters: SQL[] = [eq(generations.ownerId, actor.userId)];
  if (params.status) filters.push(eq(generations.status, params.status));
  if (params.variantId) filters.push(eq(generations.variantId, params.variantId));
  const where = and(...filters);

  const direction = params.order === "asc" ? asc : desc;

  const [items, [totals]] = await Promise.all([
    db
      .select()
      .from(generations)
      .where(where)
      .orderBy(direction(generations.createdAt), direction(generations.id))
      .limit(params.limit)
      .offset(params.offset),
    db.select({ value: count() }).from(generations).where(where),
  ]);

  return { items, total: totals?.value ?? 0 };
}

/**
 * End in-flight jobs without an image, refunding what each one paid.
 *
 * One statement: settle the matching jobs, write a refund per paid job, credit
 * the balances. Only jobs still queued or running match, so a job that already
 * ended cannot be settled again, and the refund's idempotency key
 * ("refund:<id>") makes a second refund impossible even if it could.
 */
async function settleWithRefund(
  where: SQL,
  status: "failed" | "canceled",
  error: string | null,
  reason: string,
): Promise<string[]> {
  const result = await db.execute(sql`
    WITH settled AS (
      UPDATE generations
        SET status = ${status}, error = ${error}, completed_at = now()
        WHERE ${where} AND status IN ('queued', 'running')
        RETURNING id, owner_id, price_micros
    ), refund AS (
      INSERT INTO credit_ledger (id, owner_id, kind, amount_micros, reason, generation_id, idempotency_key)
      SELECT gen_random_uuid()::text, owner_id, 'refund', price_micros, ${reason}, id, 'refund:' || id
      FROM settled
      WHERE price_micros > 0
      ON CONFLICT (idempotency_key) DO NOTHING
      RETURNING owner_id, amount_micros
    ), credited AS (
      INSERT INTO credit_balances (owner_id, micros)
      SELECT owner_id, SUM(amount_micros) FROM refund GROUP BY owner_id
      ON CONFLICT (owner_id) DO UPDATE
        SET micros = credit_balances.micros + EXCLUDED.micros, updated_at = now()
      RETURNING owner_id
    )
    SELECT id FROM settled
  `);
  return rowsOf<{ id: string }>(result).map((row) => row.id);
}

/** Cancel a queued job and refund it. Returns null if absent, another user's, or already run. */
export async function cancelGeneration(
  actor: Actor,
  id: string,
): Promise<Generation | null> {
  const settled = await settleWithRefund(
    sql`id = ${id} AND owner_id = ${actor.userId}`,
    "canceled",
    null,
    "Refund: generation canceled",
  );
  return settled.length > 0 ? getGeneration(actor, id) : null;
}

export async function markRunning(id: string): Promise<void> {
  await db
    .update(generations)
    .set({ status: "running", startedAt: new Date() })
    .where(and(eq(generations.id, id), eq(generations.status, "queued")));
}

/**
 * Record the image. Only a job still in flight can succeed: one canceled (and
 * refunded) while the GPU was busy stays canceled, rather than becoming an
 * image the customer was given their money back for.
 */
export async function markSucceeded(
  id: string,
  result: { imageUrl: string; metrics: GenerationMetrics },
): Promise<void> {
  await db
    .update(generations)
    .set({
      status: "succeeded",
      imageUrl: result.imageUrl,
      metrics: result.metrics,
      completedAt: new Date(),
    })
    .where(and(eq(generations.id, id), inArray(generations.status, ["queued", "running"])));
}

/** The GPU could not make it: fail the job and refund it. */
export async function markFailed(id: string, error: string): Promise<void> {
  await settleWithRefund(sql`id = ${id}`, "failed", error, "Refund: generation failed");
}

/** Count a user's generations since a point in time. Backs the monthly quota. */
export async function countSince(actor: Actor, since: Date): Promise<number> {
  const [row] = await db
    .select({ value: count() })
    .from(generations)
    .where(and(eq(generations.ownerId, actor.userId), gte(generations.createdAt, since)));

  return row?.value ?? 0;
}

/**
 * Fail jobs left in flight past `staleBefore`.
 *
 * Cron-only, hence unscoped. A serverless function that dies mid-dispatch would
 * otherwise leave a row queued forever, which reads to the user as a hung job.
 */
export async function reconcileStranded(staleBefore: Date): Promise<number> {
  const settled = await settleWithRefund(
    sql`created_at < ${staleBefore.toISOString()}`,
    "failed",
    "Generation did not complete in time and was reconciled.",
    "Refund: generation timed out",
  );
  return settled.length;
}
