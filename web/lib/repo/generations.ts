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
import { UPSCALE_PRICE_MICROS, UPSCALE_VARIANT_ID, modeById } from "@/lib/pricing/config";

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

const MAX_SEED = 2_147_483_647;

/**
 * The seed for job `batch.i` of a batch, as SQL.
 *
 * Seed 0 means "pick one" (the public API's documented contract), and it is
 * picked here, a fresh random seed per job, and recorded. The backend takes a
 * seed literally -- it does not pick one for 0 -- so passing 0 through made
 * every image of a default batch the same picture, and every unseeded API
 * call the same image for the same prompt (found 2026-10-16). Picking it here
 * also makes every image reproducible from the seed on its receipt.
 *
 * A fixed seed would make four identical images too, so job i gets seed + i,
 * wrapped to stay a valid positive int.
 */
export function batchSeed(seed: number) {
  return sql`CASE WHEN ${seed} = 0 THEN (floor(random() * ${MAX_SEED}) + 1)::int
                  ELSE ((${seed} - 1 + batch.i) % ${MAX_SEED}) + 1 END`;
}

/** A random seed in 1..MAX_SEED, for rows built in TypeScript (same rule as batchSeed). */
function randomSeed(): number {
  const [value] = crypto.getRandomValues(new Uint32Array(1));
  return (value % MAX_SEED) + 1;
}

const FREE: Charge = { priceMicros: 0, mode: null };

/**
 * Queue a batch of `n` jobs from one request, paying for all of them.
 *
 * Returns null when the balance does not cover the whole batch, in which case
 * nothing at all was written: a batch is paid for in full or not created, never
 * half-charged. For a paid batch the debit, the job rows and one ledger entry
 * per job are a single statement: the conditional UPDATE on the balance row is
 * what makes two concurrent requests unable to spend the same credit, and the
 * CHECK on that table is the backstop if anything ever tried. One ledger row
 * per job keeps refunds one-to-one with jobs.
 *
 * A free batch (a fixture; visitors go through lib/repo/anonymous.ts) moves no
 * money and writes no ledger rows.
 */
export async function createGenerations(
  actor: Actor,
  input: GenerationInput,
  charge: Charge,
  n: number,
): Promise<Generation[] | null> {
  if (!Number.isInteger(n) || n < 1) throw new Error(`batch size must be a positive integer: ${n}`);

  if (charge.priceMicros === 0) {
    return db
      .insert(generations)
      .values(
        Array.from({ length: n }, (_, i) => ({
          ...input,
          // Same rule as batchSeed(), for the rows built here rather than in SQL.
          seed: input.seed === 0 ? randomSeed() : ((input.seed - 1 + i) % MAX_SEED) + 1,
          ownerId: actor.userId,
          apiKeyId: actor.apiKeyId,
          status: "queued" as const,
          mode: charge.mode,
        })),
      )
      .returning();
  }

  // Written for the customer's statement (the billing page), so the mode's
  // label, not its id: "Draft image", not "Image, draft mode".
  const label = charge.mode ? modeById(charge.mode)?.label : undefined;
  const reason = label ? `${label} image` : `Image, ${input.variantId} at ${input.steps} steps`;
  const result = await db.execute(sql`
    WITH spend AS (
      UPDATE credit_balances
        SET micros = micros - ${charge.priceMicros * n}, updated_at = now()
        WHERE owner_id = ${actor.userId} AND micros >= ${charge.priceMicros * n}
        RETURNING owner_id
    ), job AS (
      INSERT INTO generations (
        id, owner_id, api_key_id, status, variant_id, prompt, negative_prompt,
        steps, guidance, seed, width, height, mode, price_micros
      )
      SELECT gen_random_uuid()::text, owner_id, ${actor.apiKeyId}, 'queued', ${input.variantId}, ${input.prompt},
             ${input.negativePrompt}, ${input.steps}, ${input.guidance}, ${batchSeed(input.seed)},
             ${input.width}, ${input.height}, ${charge.mode}, ${charge.priceMicros}
      FROM spend, generate_series(0, ${n - 1}) AS batch(i)
      RETURNING id, owner_id
    ), entry AS (
      INSERT INTO credit_ledger (id, owner_id, kind, amount_micros, reason, generation_id, idempotency_key)
      SELECT gen_random_uuid()::text, owner_id, 'debit', ${-charge.priceMicros}, ${reason}, id, 'debit:' || id
      FROM job
      RETURNING id
    )
    SELECT id FROM job
  `);
  const ids = rowsOf<{ id: string }>(result).map((row) => row.id);
  if (ids.length === 0) return null;
  return getGenerationsByIds(actor, ids);
}

/**
 * Queue an Upscale 2x of one of the owner's finished images, paying for it.
 * Null when the balance does not cover it.
 *
 * The same one statement as a generation -- spend, job and ledger row land
 * together or not at all -- so an upscale is refunded by the same path if the
 * GPU fails it. The job keeps the source's prompt and seed, so its receipt and
 * "make it again" still say what the image is; steps and guidance are 0 because
 * no diffusion runs.
 */
export async function createUpscale(actor: Actor, source: Generation): Promise<Generation | null> {
  const result = await db.execute(sql`
    WITH spend AS (
      UPDATE credit_balances
        SET micros = micros - ${UPSCALE_PRICE_MICROS}, updated_at = now()
        WHERE owner_id = ${actor.userId} AND micros >= ${UPSCALE_PRICE_MICROS}
        RETURNING owner_id
    ), job AS (
      INSERT INTO generations (
        id, owner_id, api_key_id, status, variant_id, prompt, negative_prompt,
        steps, guidance, seed, width, height, mode, price_micros, source_id
      )
      SELECT gen_random_uuid()::text, owner_id, ${actor.apiKeyId}, 'queued', ${UPSCALE_VARIANT_ID}, ${source.prompt},
             ${source.negativePrompt}, 0, 0, ${source.seed}, ${source.width * 2}, ${source.height * 2}, NULL,
             ${UPSCALE_PRICE_MICROS}, ${source.id}
      FROM spend
      RETURNING id, owner_id
    ), entry AS (
      INSERT INTO credit_ledger (id, owner_id, kind, amount_micros, reason, generation_id, idempotency_key)
      SELECT gen_random_uuid()::text, owner_id, 'debit', ${-UPSCALE_PRICE_MICROS}, 'Upscale 2x', id, 'debit:' || id
      FROM job
      RETURNING id
    )
    SELECT id FROM job
  `);
  const [row] = rowsOf<{ id: string }>(result);
  if (!row) return null;
  return getGeneration(actor, row.id);
}

/** The finished image an upscale job was made from, or null if it is gone. */
export async function sourceImage(sourceId: string): Promise<Pick<Generation, "kind" | "imageUrl" | "mediaKey"> | null> {
  const [row] = await db
    .select({ kind: generations.kind, imageUrl: generations.imageUrl, mediaKey: generations.mediaKey })
    .from(generations)
    .where(and(eq(generations.id, sourceId), eq(generations.status, "succeeded")));
  return row ?? null;
}

/** Queue one job, paying for it. Null when the balance does not cover it. */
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
  const created = await createGenerations(actor, input, charge, 1);
  return created?.[0] ?? null;
}

/** Several of an owner's jobs by id, in the order asked for. Others' ids are skipped. */
export async function getGenerationsByIds(actor: Actor, ids: string[]): Promise<Generation[]> {
  if (ids.length === 0) return [];
  const rows = await db
    .select()
    .from(generations)
    .where(and(inArray(generations.id, ids), eq(generations.ownerId, actor.userId)));
  const byId = new Map(rows.map((row) => [row.id, row]));
  return ids.map((id) => byId.get(id)).filter((row): row is Generation => row !== undefined);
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
  // Images only: clips have their own list (lib/repo/videos.ts, /v1/videos).
  const filters: SQL[] = [eq(generations.ownerId, actor.userId), eq(generations.kind, "image")];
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
export async function settleWithRefund(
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
    sql`id = ${id} AND owner_id = ${actor.userId} AND kind = 'image'`,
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
 * Record the image: as a data URL, or as the key it was kept under in private
 * storage (lib/storage/images.ts). Only a job still in flight can succeed: one
 * canceled (and refunded) while the GPU was busy stays canceled, rather than
 * becoming an image the customer was given their money back for. Returns
 * whether it was recorded.
 */
export async function markSucceeded(
  id: string,
  result: { imageUrl: string | null; mediaKey?: string | null; metrics: GenerationMetrics },
): Promise<boolean> {
  const updated = await db
    .update(generations)
    .set({
      status: "succeeded",
      imageUrl: result.imageUrl,
      mediaKey: result.mediaKey ?? null,
      metrics: result.metrics,
      completedAt: new Date(),
    })
    .where(and(eq(generations.id, id), inArray(generations.status, ["queued", "running"])))
    .returning({ id: generations.id });
  return updated.length > 0;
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
 * Fail image jobs left in flight past `staleBefore`.
 *
 * Cron-only, hence unscoped. A serverless function that dies mid-dispatch would
 * otherwise leave a row queued forever, which reads to the user as a hung job.
 * Images only: a clip legitimately runs for minutes, and is settled by its own
 * deadline (lib/video/reconcile.ts).
 */
export async function reconcileStranded(staleBefore: Date): Promise<number> {
  const settled = await settleWithRefund(
    sql`kind = 'image' AND created_at < ${staleBefore.toISOString()}`,
    "failed",
    "Generation did not complete in time and was reconciled.",
    "Refund: generation timed out",
  );
  return settled.length;
}
