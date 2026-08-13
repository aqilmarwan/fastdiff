/**
 * Generation persistence. Every query is scoped to `actor.userId`.
 *
 * The reconciler at the bottom is the sole unscoped writer: it sweeps jobs
 * stranded by a function timeout, runs from a cron rather than a request, and
 * only ever transitions `queued`/`running` to `failed`.
 */

import { and, asc, count, desc, eq, gte, inArray, lt, type SQL } from "drizzle-orm";

import { db } from "@/lib/db";
import { generations, type Generation, type GenerationMetrics } from "@/lib/db/schema";
import type { Actor } from "./actor";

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

export async function createGeneration(
  actor: Actor,
  input: GenerationInput,
): Promise<Generation> {
  const [row] = await db
    .insert(generations)
    .values({ ...input, ownerId: actor.userId, apiKeyId: actor.apiKeyId, status: "queued" })
    .returning();

  return row;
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

/** Cancel a queued job. Returns null if absent, another user's, or already run. */
export async function cancelGeneration(
  actor: Actor,
  id: string,
): Promise<Generation | null> {
  const [row] = await db
    .update(generations)
    .set({ status: "canceled", completedAt: new Date() })
    .where(
      and(
        eq(generations.id, id),
        eq(generations.ownerId, actor.userId),
        inArray(generations.status, ["queued", "running"]),
      ),
    )
    .returning();

  return row ?? null;
}

export async function markRunning(id: string): Promise<void> {
  await db
    .update(generations)
    .set({ status: "running", startedAt: new Date() })
    .where(and(eq(generations.id, id), eq(generations.status, "queued")));
}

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
    .where(eq(generations.id, id));
}

export async function markFailed(id: string, error: string): Promise<void> {
  await db
    .update(generations)
    .set({ status: "failed", error, completedAt: new Date() })
    .where(eq(generations.id, id));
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
  const rows = await db
    .update(generations)
    .set({
      status: "failed",
      error: "Generation did not complete in time and was reconciled.",
      completedAt: new Date(),
    })
    .where(
      and(
        inArray(generations.status, ["queued", "running"]),
        lt(generations.createdAt, staleBefore),
      ),
    )
    .returning({ id: generations.id });

  return rows.length;
}
