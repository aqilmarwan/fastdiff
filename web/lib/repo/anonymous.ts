/**
 * No-signup visitors: who they are, what they may take, and handing their work
 * over when they sign up.
 *
 * A visitor is a random token in a cookie, mapped (by hash) to a shadow user.
 * Acting as that shadow user, a visitor reads and writes through the same
 * owner-scoped repositories as everyone else; nothing below the route needs to
 * know it is anonymous.
 *
 * Two limits on free images, both per UTC day:
 *   * per visitor, exact: a counter on the session row, spent in the same
 *     statement that creates the jobs, so parallel requests cannot take it
 *     twice;
 *   * per IP address, approximate: a count across every visitor from that
 *     address, so clearing cookies does not reset the allowance. Checked before
 *     the insert rather than inside it, so a burst of parallel requests from
 *     one address can overshoot by a batch. It is an abuse brake, not a meter.
 */

import { createHash, createHmac, randomBytes } from "node:crypto";

import { and, count, eq, gte, isNull, sql } from "drizzle-orm";

import { db } from "@/lib/db";
import { anonymousSessions, generations } from "@/lib/db/schema";
import { FREE } from "@/lib/pricing/config";
import type { Actor } from "./actor";
import { batchSeed, type GenerationInput } from "./generations";
import { rowsOf } from "./credits";

export const ANON_COOKIE = "cs_visitor";

/** Several people can share one address (an office, a household, a carrier NAT). */
export const PER_IP_DAILY = FREE.anonymousDailyImages * 3;

export function newVisitorToken(): string {
  return randomBytes(32).toString("base64url");
}

const hashToken = (token: string) => createHash("sha256").update(token).digest("hex");

/** Keyed, so the stored value cannot be reversed to an address by brute force over IPv4. */
export function hashIp(ip: string): string {
  const secret = process.env.AUTH_SECRET;
  if (!secret) throw new Error("AUTH_SECRET is required to hash visitor addresses.");
  return createHmac("sha256", secret).update(ip).digest("hex");
}

/** The UTC day, as Postgres `date` text. */
export function utcDay(now = new Date()): string {
  return now.toISOString().slice(0, 10);
}

function actorFor(userId: string): Actor {
  return { userId, apiKeyId: null, via: "anonymous" };
}

/** The visitor behind a token, if it is live (never claimed). */
export async function findVisitor(token: string): Promise<Actor | null> {
  const [row] = await db
    .select({ userId: anonymousSessions.userId })
    .from(anonymousSessions)
    .where(and(eq(anonymousSessions.tokenHash, hashToken(token)), isNull(anonymousSessions.claimedAt)))
    .limit(1);
  return row ? actorFor(row.userId) : null;
}

/** A new visitor: a shadow user and the session that points at it, in one statement. */
export async function createVisitor(token: string, ipHash: string): Promise<Actor> {
  const userId = crypto.randomUUID();
  await db.execute(sql`
    WITH shadow AS (
      INSERT INTO "user" (id) VALUES (${userId}) RETURNING id
    )
    INSERT INTO anonymous_sessions (token_hash, user_id, ip_hash)
    SELECT ${hashToken(token)}, id, ${ipHash} FROM shadow
  `);
  return actorFor(userId);
}

export type Allowance = { usedToday: number; remaining: number };

/** What a visitor has left today. */
export async function allowance(actor: Actor, today = utcDay()): Promise<Allowance> {
  const [row] = await db
    .select({ day: anonymousSessions.allowanceDay, used: anonymousSessions.allowanceUsed })
    .from(anonymousSessions)
    .where(eq(anonymousSessions.userId, actor.userId))
    .limit(1);
  const usedToday = row && row.day === today ? row.used : 0;
  return { usedToday, remaining: Math.max(FREE.anonymousDailyImages - usedToday, 0) };
}

/** Free images taken today by every visitor from one address. */
export async function usedTodayFromIp(ipHash: string, now = new Date()): Promise<number> {
  const midnight = new Date(`${utcDay(now)}T00:00:00Z`);
  const [row] = await db
    .select({ value: count() })
    .from(generations)
    .innerJoin(anonymousSessions, eq(anonymousSessions.userId, generations.ownerId))
    .where(and(eq(anonymousSessions.ipHash, ipHash), gte(generations.createdAt, midnight)));
  return row?.value ?? 0;
}

/**
 * Queue `n` free jobs for a visitor, spending their allowance.
 *
 * One statement: the counter moves only if today's allowance covers all `n`,
 * and the jobs exist only if it moved. Returns the new job ids, or null when
 * the allowance does not cover the batch (nothing was written).
 */
export async function createFreeGenerations(
  actor: Actor,
  input: GenerationInput,
  n: number,
  mode: string | null,
  today = utcDay(),
): Promise<string[] | null> {
  const result = await db.execute(sql`
    WITH spend AS (
      UPDATE anonymous_sessions
        SET allowance_used = CASE WHEN allowance_day = ${today}::date THEN allowance_used + ${n} ELSE ${n} END,
            allowance_day = ${today}::date
        WHERE user_id = ${actor.userId}
          AND claimed_at IS NULL
          AND (allowance_day IS DISTINCT FROM ${today}::date OR allowance_used + ${n} <= ${FREE.anonymousDailyImages})
        RETURNING user_id
    )
    INSERT INTO generations (
      id, owner_id, status, variant_id, prompt, negative_prompt,
      steps, guidance, seed, width, height, mode, price_micros
    )
    SELECT gen_random_uuid()::text, user_id, 'queued', ${input.variantId}, ${input.prompt},
           ${input.negativePrompt}, ${input.steps}, ${input.guidance}, ${batchSeed(input.seed)},
           ${input.width}, ${input.height}, ${mode}, 0
    FROM spend, generate_series(0, ${n - 1}) AS batch(i)
    RETURNING id
  `);
  const ids = rowsOf<{ id: string }>(result).map((row) => row.id);
  return ids.length > 0 ? ids : null;
}

/**
 * Hand a visitor's work to the account they just signed into.
 *
 * Moves every generation the shadow user owns and retires the token, in one
 * statement, so the images appear in the library the moment sign-in lands. A
 * token already claimed (or unknown) does nothing. Returns how many moved.
 */
export async function claimVisitor(token: string, userId: string): Promise<number> {
  const result = await db.execute(sql`
    WITH session AS (
      UPDATE anonymous_sessions
        SET claimed_at = now(), claimed_by = ${userId}
        WHERE token_hash = ${hashToken(token)} AND claimed_at IS NULL AND user_id <> ${userId}
        RETURNING user_id
    )
    UPDATE generations SET owner_id = ${userId}
    FROM session
    WHERE generations.owner_id = session.user_id
    RETURNING generations.id
  `);
  return rowsOf(result).length;
}
