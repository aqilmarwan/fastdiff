/**
 * What video is costing and earning, day by day (docs/video-launch-prompt.md,
 * V5): the spend dashboard's numbers and the alerts' evidence. Not scoped to
 * an actor -- these are the operator's totals, read only by admin views and
 * the cron.
 *
 * GPU cost is what the jobs reported (VideoMetrics.gpuSeconds) at the mode's
 * metered rate, the same arithmetic the spend breaker uses; a clip still in
 * flight is counted at its estimate, as the breaker counts it.
 */

import { and, eq, gte, inArray, lt, lte } from "drizzle-orm";

import { db } from "@/lib/db";
import { generations, moderationEvents, opsAlerts } from "@/lib/db/schema";
import { microsToUsd } from "@/lib/pricing/config";
import { VIDEO_MODES, gpuCostUsd, videoModeById, type VideoModeId } from "@/lib/pricing/video";

export const utcDay = (date: Date) => date.toISOString().slice(0, 10);
const startOfUtcDay = (date: Date) => new Date(Date.UTC(date.getUTCFullYear(), date.getUTCMonth(), date.getUTCDate()));

export type ModeDay = {
  mode: VideoModeId;
  /** Delivered: paid for, and kept. */
  made: number;
  /** Failed or never finished; refunded. */
  failed: number;
  /** Blocked by the output check; refunded. */
  withheld: number;
  canceled: number;
  inFlight: number;
  gpuSeconds: number;
  gpuUsd: number;
  /** What delivered clips earned. */
  revenueUsd: number;
  /** What was refunded: every clip not delivered. */
  refundedUsd: number;
};

export type SpendDay = {
  day: string;
  modes: ModeDay[];
  /** Moderation refusals and review flags that day, by what was checked. */
  blocks: Record<"prompt" | "upload" | "output", number>;
  reviews: number;
};

const emptyMode = (mode: VideoModeId): ModeDay => ({
  mode,
  made: 0,
  failed: 0,
  withheld: 0,
  canceled: 0,
  inFlight: 0,
  gpuSeconds: 0,
  gpuUsd: 0,
  revenueUsd: 0,
  refundedUsd: 0,
});

/** The last `days` UTC days, newest first, today included. */
export async function spendByDay(days: number, now = new Date()): Promise<SpendDay[]> {
  const since = new Date(startOfUtcDay(now).getTime() - (days - 1) * 86_400_000);
  const [clips, events] = await Promise.all([
    db
      .select({
        id: generations.id,
        mode: generations.mode,
        status: generations.status,
        priceMicros: generations.priceMicros,
        metrics: generations.videoMetrics,
        createdAt: generations.createdAt,
      })
      .from(generations)
      .where(and(eq(generations.kind, "video"), gte(generations.createdAt, since))),
    db
      .select({ subject: moderationEvents.subject, verdict: moderationEvents.verdict, generationId: moderationEvents.generationId, createdAt: moderationEvents.createdAt })
      .from(moderationEvents)
      .where(and(gte(moderationEvents.createdAt, since), inArray(moderationEvents.verdict, ["block", "review"]))),
  ]);
  const withheld = new Set(events.filter((event) => event.subject === "output" && event.verdict === "block").map((event) => event.generationId));

  const byDay = new Map<string, SpendDay>();
  for (let index = 0; index < days; index += 1) {
    const day = utcDay(new Date(startOfUtcDay(now).getTime() - index * 86_400_000));
    byDay.set(day, { day, modes: VIDEO_MODES.map((mode) => emptyMode(mode.id)), blocks: { prompt: 0, upload: 0, output: 0 }, reviews: 0 });
  }

  for (const clip of clips) {
    const mode = videoModeById(clip.mode ?? "");
    const entry = byDay.get(utcDay(clip.createdAt))?.modes.find((each) => each.mode === mode?.id);
    if (!mode || !entry) continue;
    const price = microsToUsd(clip.priceMicros);
    if (clip.metrics) {
      entry.gpuSeconds += clip.metrics.gpuSeconds;
      entry.gpuUsd += gpuCostUsd(mode, clip.metrics.gpuSeconds);
    } else if (clip.status === "queued" || clip.status === "running") {
      entry.gpuUsd += gpuCostUsd(mode, mode.wakeSeconds + mode.renderSeconds);
    }
    if (clip.status === "succeeded") {
      entry.made += 1;
      entry.revenueUsd += price;
    } else if (clip.status === "queued" || clip.status === "running") {
      entry.inFlight += 1;
    } else {
      if (clip.status === "canceled") entry.canceled += 1;
      else if (withheld.has(clip.id)) entry.withheld += 1;
      else entry.failed += 1;
      entry.refundedUsd += price;
    }
  }

  for (const event of events) {
    const entry = byDay.get(utcDay(event.createdAt));
    if (!entry) continue;
    if (event.verdict === "block") entry.blocks[event.subject] += 1;
    else entry.reviews += 1;
  }

  return [...byDay.values()];
}

/** Clips settled in a window, for the failure-rate alert: delivered against failed (not withheld, not canceled). */
export async function settledBetween(from: Date, to: Date): Promise<{ made: number; failed: number }> {
  const rows = await db
    .select({ id: generations.id, status: generations.status })
    .from(generations)
    .where(and(eq(generations.kind, "video"), gte(generations.completedAt, from), lt(generations.completedAt, to)));
  const failedIds = rows.filter((row) => row.status === "failed").map((row) => row.id);
  const withheld = failedIds.length
    ? new Set(
        (
          await db
            .select({ id: moderationEvents.generationId })
            .from(moderationEvents)
            .where(and(inArray(moderationEvents.generationId, failedIds), eq(moderationEvents.subject, "output"), eq(moderationEvents.verdict, "block")))
        ).map((row) => row.id),
      )
    : new Set<string | null>();
  return {
    made: rows.filter((row) => row.status === "succeeded").length,
    failed: failedIds.filter((id) => !withheld.has(id)).length,
  };
}

/** Record an alert for today; false when this kind was already sent today, so it is not sent twice. */
export async function claimAlert(kind: string, detail: Record<string, number | string>, now = new Date()): Promise<boolean> {
  const inserted = await db
    .insert(opsAlerts)
    .values({ kind, day: utcDay(now), detail, sentAt: now })
    .onConflictDoNothing({ target: [opsAlerts.kind, opsAlerts.day] })
    .returning({ id: opsAlerts.id });
  return inserted.length > 0;
}

/** Give back a claim whose email could not be sent, so the next check tries again. */
export async function releaseAlert(kind: string, now = new Date()): Promise<void> {
  await db.delete(opsAlerts).where(and(eq(opsAlerts.kind, kind), eq(opsAlerts.day, utcDay(now))));
}

/** The alerts sent in the last `days` days, newest first. */
export async function recentAlerts(days: number, now = new Date()) {
  const since = utcDay(new Date(startOfUtcDay(now).getTime() - (days - 1) * 86_400_000));
  const rows = await db
    .select()
    .from(opsAlerts)
    .where(and(gte(opsAlerts.day, since), lte(opsAlerts.day, utcDay(now))));
  return rows.sort((a, b) => b.day.localeCompare(a.day) || b.sentAt.getTime() - a.sentAt.getTime());
}
