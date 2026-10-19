/**
 * Move finished images from Postgres into private storage (decision 11).
 *
 * Batch by batch, oldest first: put the PNG, read its size back from storage,
 * and only then swap the row from data URL to key -- in an UPDATE that
 * requires the row to still hold the data URL it was read with, so a row
 * changed meanwhile is left for the next run. Resumable and idempotent: a run
 * stopped anywhere leaves every row either untouched or fully moved, and
 * running again picks up what is left. Never deletes a data URL it has not
 * verified a copy of.
 */

import { and, asc, eq, isNull, like, sql } from "drizzle-orm";

import { db } from "@/lib/db";
import { generations } from "@/lib/db/schema";

import { imageKey, storage } from "./index";
import { pngFromDataUrl } from "./images";

export type BackfillReport = { moved: number; skipped: number; failed: { id: string; error: string }[]; remaining: number };

export async function backfillImages({ batch = 50, dryRun = false, maxBatches = Infinity } = {}): Promise<BackfillReport> {
  const report: BackfillReport = { moved: 0, skipped: 0, failed: [], remaining: 0 };
  const pending = and(eq(generations.kind, "image"), isNull(generations.mediaKey), like(generations.imageUrl, "data:image/png;base64,%"));
  const failedIds = new Set<string>();

  for (let round = 0; round < maxBatches; round += 1) {
    const rows = await db
      .select({ id: generations.id, ownerId: generations.ownerId, imageUrl: generations.imageUrl })
      .from(generations)
      .where(failedIds.size ? and(pending, sql`${generations.id} NOT IN ${[...failedIds]}`) : pending)
      .orderBy(asc(generations.createdAt), asc(generations.id))
      .limit(batch);
    if (rows.length === 0) break;
    if (dryRun) {
      report.skipped += rows.length;
      break;
    }

    for (const row of rows) {
      try {
        const png = pngFromDataUrl(row.imageUrl);
        if (!png) throw new Error("not a PNG data URL");
        const key = imageKey(row.ownerId, row.id);
        await storage().put(key, png, "image/png");
        const kept = await storage().head(key);
        if (!kept || kept.bytes !== png.byteLength) throw new Error(`stored copy is ${kept?.bytes ?? "missing"} bytes, not ${png.byteLength}`);
        const swapped = await db
          .update(generations)
          .set({ mediaKey: key, imageUrl: null })
          .where(and(eq(generations.id, row.id), eq(generations.imageUrl, row.imageUrl!), isNull(generations.mediaKey)))
          .returning({ id: generations.id });
        if (swapped.length) report.moved += 1;
        else report.skipped += 1;
      } catch (error) {
        failedIds.add(row.id);
        report.failed.push({ id: row.id, error: error instanceof Error ? error.message : String(error) });
      }
    }
  }

  const [left] = await db.select({ value: sql<number>`count(*)::int` }).from(generations).where(pending);
  report.remaining = left?.value ?? 0;
  return report;
}
