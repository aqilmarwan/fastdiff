/**
 * Usage log: one row per authenticated API request.
 *
 * Doubles as the rate limiter's window and the console's charts, which is why
 * there is no separate counter table. At this volume a windowed COUNT on an
 * indexed column is cheaper than operating Redis, and it has the nice property
 * that the limiter and the reported usage can never disagree.
 */

import { and, count, desc, eq, gte, like, sql } from "drizzle-orm";

import { db } from "@/lib/db";
import { usageEvents } from "@/lib/db/schema";
import type { Actor } from "./actor";

export type UsageRecord = {
  route: string;
  method: string;
  status: number;
  durationMs: number;
  generationId?: string | null;
};

export async function record(actor: Actor, event: UsageRecord): Promise<void> {
  await db.insert(usageEvents).values({
    ownerId: actor.userId,
    apiKeyId: actor.apiKeyId,
    route: event.route,
    method: event.method,
    status: event.status,
    durationMs: event.durationMs,
    generationId: event.generationId ?? null,
  });
}

/** Requests made by one key since `since`. The rate limiter's window query. */
export async function countForKey(apiKeyId: string, since: Date): Promise<number> {
  const [row] = await db
    .select({ value: count() })
    .from(usageEvents)
    .where(and(eq(usageEvents.apiKeyId, apiKeyId), gte(usageEvents.createdAt, since)));

  return row?.value ?? 0;
}

export type UsageSummary = {
  totalRequests: number;
  errorRequests: number;
  byDay: { day: string; requests: number; errors: number }[];
  recent: {
    route: string;
    method: string;
    status: number;
    durationMs: number;
    createdAt: Date;
  }[];
};

export async function summarize(actor: Actor, since: Date): Promise<UsageSummary> {
  // API usage: the /v1 routes a key (or a session) called. The studio's own
  // routes are not the API -- and its per-second polling once was recorded,
  // so those older rows are filtered here as well as no longer written.
  const scope = and(
    eq(usageEvents.ownerId, actor.userId),
    gte(usageEvents.createdAt, since),
    like(usageEvents.route, "/v1/%"),
  );
  const isError = sql<number>`count(*) filter (where ${usageEvents.status} >= 400)`;

  const [[totals], byDay, recent] = await Promise.all([
    db
      .select({ requests: count(), errors: isError })
      .from(usageEvents)
      .where(scope),
    db
      .select({
        day: sql<string>`to_char(date_trunc('day', ${usageEvents.createdAt}), 'YYYY-MM-DD')`,
        requests: count(),
        errors: isError,
      })
      .from(usageEvents)
      .where(scope)
      .groupBy(sql`date_trunc('day', ${usageEvents.createdAt})`)
      .orderBy(sql`date_trunc('day', ${usageEvents.createdAt})`),
    db
      .select({
        route: usageEvents.route,
        method: usageEvents.method,
        status: usageEvents.status,
        durationMs: usageEvents.durationMs,
        createdAt: usageEvents.createdAt,
      })
      .from(usageEvents)
      .where(scope)
      .orderBy(desc(usageEvents.createdAt))
      .limit(50),
  ]);

  return {
    totalRequests: totals?.requests ?? 0,
    errorRequests: Number(totals?.errors ?? 0),
    byDay: byDay.map((d) => ({ ...d, errors: Number(d.errors) })),
    recent,
  };
}
