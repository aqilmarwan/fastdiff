/**
 * Credits: the balance a customer spends and the ledger that explains it.
 *
 * Reads are scoped to `actor.userId` like every other repository. The writers
 * below the line are system writers -- a signup, a Stripe webhook -- that act on
 * an owner id they were handed by something already trusted, never on a route
 * parameter.
 *
 * Every write is one SQL statement. The driver (neon-http) has no interactive
 * transactions, so the ledger row and the balance it moves are written by one
 * data-modifying CTE: they land together or not at all. See creditBalances in
 * lib/db/schema.ts for why the balance row exists beside the ledger.
 */

import { desc, eq, sql } from "drizzle-orm";

import { db } from "@/lib/db";
import { creditBalances, creditLedger, type LedgerEntry } from "@/lib/db/schema";
import { FREE, grantMicros } from "@/lib/pricing/config";
import type { Actor } from "./actor";

/** Raw-SQL results come back as `{ rows }` from every driver this app uses. */
export function rowsOf<T>(result: unknown): T[] {
  return ((result as { rows?: T[] }).rows ?? []) as T[];
}

export async function balanceMicros(actor: Actor): Promise<number> {
  const [row] = await db
    .select({ micros: creditBalances.micros })
    .from(creditBalances)
    .where(eq(creditBalances.ownerId, actor.userId))
    .limit(1);
  return Number(row?.micros ?? 0);
}

export async function listLedger(
  actor: Actor,
  { limit, offset }: { limit: number; offset: number },
): Promise<LedgerEntry[]> {
  return db
    .select()
    .from(creditLedger)
    .where(eq(creditLedger.ownerId, actor.userId))
    .orderBy(desc(creditLedger.createdAt), desc(creditLedger.id))
    .limit(limit)
    .offset(offset);
}

/* ---------------------------------------------------- system writers -- */

/**
 * Add credit: a welcome bonus, a referral, a purchase.
 *
 * `idempotencyKey` is required, because every grant has a natural key -- the
 * user it welcomes, the Stripe event it records -- and a retried webhook must
 * not pay twice. Returns false when the key had already been used.
 */
export async function grantCredits({
  ownerId,
  micros,
  reason,
  idempotencyKey,
  kind = "grant",
}: {
  ownerId: string;
  micros: number;
  reason: string;
  idempotencyKey: string;
  kind?: "grant" | "purchase" | "adjustment";
}): Promise<boolean> {
  if (!Number.isInteger(micros) || micros <= 0) throw new Error(`a grant must be positive: ${micros}`);

  const result = await db.execute(sql`
    WITH entry AS (
      INSERT INTO credit_ledger (id, owner_id, kind, amount_micros, reason, idempotency_key)
      VALUES (${crypto.randomUUID()}, ${ownerId}, ${kind}, ${micros}, ${reason}, ${idempotencyKey})
      ON CONFLICT (idempotency_key) DO NOTHING
      RETURNING owner_id, amount_micros
    )
    INSERT INTO credit_balances (owner_id, micros)
    SELECT owner_id, amount_micros FROM entry
    ON CONFLICT (owner_id) DO UPDATE
      SET micros = credit_balances.micros + EXCLUDED.micros, updated_at = now()
    RETURNING owner_id
  `);
  return rowsOf(result).length > 0;
}

/**
 * The welcome bonus, once per user ever.
 *
 * Keyed on the user id with the same key the backfill migration used
 * (drizzle/0002), so an account that existed before credits is never paid a
 * second time when this path later runs for it.
 */
export async function grantWelcomeBonus(ownerId: string): Promise<boolean> {
  return grantCredits({
    ownerId,
    micros: grantMicros(FREE.signupImages),
    reason: `Welcome bonus: ${FREE.signupImages} free images`,
    idempotencyKey: `signup:${ownerId}`,
  });
}
