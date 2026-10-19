/**
 * Reports and takedowns (docs/video-launch-prompt.md, 10.5), for the founder's
 * admin view only: these are system writers, and every caller checks
 * `isAdmin` first (lib/admin.ts).
 *
 * A takedown removes the content at once -- its files from storage, its image
 * from the row -- and keeps the row as the record of what was taken down and
 * why. It is not refunded: it was made, and it broke the rules.
 */

import { and, desc, eq, inArray, isNotNull } from "drizzle-orm";

import { db } from "@/lib/db";
import { generations, moderationEvents, reports, type ModerationEvent, type Report } from "@/lib/db/schema";
import { imageKey, storage } from "@/lib/storage";
import { removeVideoFiles } from "@/lib/video/urls";

export type ReportInput = {
  generationId: string | null;
  reason: Report["reason"];
  details: string;
  reporterEmail: string | null;
};

export async function createReport(input: ReportInput): Promise<Report> {
  const [row] = await db.insert(reports).values(input).returning();
  return row;
}

export async function openReports(limit = 100): Promise<Report[]> {
  return db.select().from(reports).where(eq(reports.status, "open")).orderBy(desc(reports.createdAt)).limit(limit);
}

/** What the checks refused or flagged, newest first. */
export async function flaggedEvents(limit = 100): Promise<ModerationEvent[]> {
  return db
    .select()
    .from(moderationEvents)
    .where(inArray(moderationEvents.verdict, ["block", "review"]))
    .orderBy(desc(moderationEvents.createdAt))
    .limit(limit);
}

/** Remove a clip or image now, keeping its row as the record. */
export async function takeDown(generationId: string, why: string): Promise<boolean> {
  const [row] = await db.select().from(generations).where(eq(generations.id, generationId)).limit(1);
  if (!row) return false;
  if (row.kind === "video") await removeVideoFiles(row);
  else if (row.mediaKey) await storage().delete(row.mediaKey);
  else await storage().delete(imageKey(row.ownerId, row.id));
  await db
    .update(generations)
    .set({ status: "canceled", imageUrl: null, mediaKey: null, posterKey: null, error: `Taken down: ${why}` })
    .where(eq(generations.id, generationId));
  return true;
}

export async function resolveReport(id: string, action: "takedown" | "dismiss", resolution: string): Promise<Report | null> {
  const [report] = await db.select().from(reports).where(and(eq(reports.id, id), eq(reports.status, "open"))).limit(1);
  if (!report) return null;
  if (action === "takedown" && report.generationId) await takeDown(report.generationId, resolution);
  const [resolved] = await db
    .update(reports)
    .set({ status: action === "takedown" ? "actioned" : "dismissed", resolution, resolvedAt: new Date() })
    .where(eq(reports.id, id))
    .returning();
  return resolved;
}

/** Reports already filed against a clip or image. */
export async function reportsFor(generationId: string): Promise<Report[]> {
  return db.select().from(reports).where(and(isNotNull(reports.generationId), eq(reports.generationId, generationId)));
}
