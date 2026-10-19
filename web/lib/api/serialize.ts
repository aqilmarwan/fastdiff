/**
 * Database rows to wire shapes.
 *
 * Exists so route handlers never spread a row straight into a response. Columns
 * get added, and a handler that spreads would publish them silently -- which is
 * how internal fields leak. Listing every field here makes that a deliberate act.
 */

import type { Generation } from "@/lib/db/schema";
import { clipSeconds, videoModeById } from "@/lib/pricing/video";
import type { SignedUrl } from "@/lib/storage";
import type { PublicKey } from "@/lib/repo/keys";

const iso = (value: Date | null) => (value ? value.toISOString() : null);

export function serializeGeneration(row: Generation) {
  return {
    id: row.id,
    status: row.status,
    variantId: row.variantId,
    prompt: row.prompt,
    negativePrompt: row.negativePrompt,
    steps: row.steps,
    guidance: row.guidance,
    seed: row.seed,
    width: row.width,
    height: row.height,
    mode: row.mode,
    priceMicros: row.priceMicros,
    sourceId: row.sourceId,
    imageUrl: row.imageUrl,
    metrics: row.metrics ?? null,
    error: row.error,
    createdAt: row.createdAt.toISOString(),
    startedAt: iso(row.startedAt),
    completedAt: iso(row.completedAt),
  };
}

/**
 * A clip, with its media as signed URLs minted for this response
 * (lib/video/urls.ts): they expire, so a client fetches the job again for
 * fresh ones rather than storing them.
 */
export function serializeVideo(row: Generation, media: { video: SignedUrl | null; poster: SignedUrl | null }) {
  const mode = videoModeById(row.mode ?? "");
  const signed = (url: SignedUrl | null) => (url ? { url: url.url, expiresAt: url.expiresAt.toISOString() } : null);
  return {
    id: row.id,
    status: row.status,
    mode: row.mode,
    model: mode?.model ?? null,
    task: row.sourceId || row.uploadId ? "i2v" : "t2v",
    format: row.format,
    width: row.width,
    height: row.height,
    frames: row.frames,
    fps: row.fps,
    seconds: mode ? clipSeconds(mode) : null,
    prompt: row.prompt,
    preset: row.presetId,
    seed: row.seed,
    priceMicros: row.priceMicros,
    sourceId: row.sourceId,
    uploadId: row.uploadId,
    crop: row.startCrop ?? null,
    video: signed(media.video),
    poster: signed(media.poster),
    metrics: row.videoMetrics ?? null,
    error: row.error,
    estimate: mode ? { renderSeconds: mode.renderSeconds, coldStartSeconds: mode.wakeSeconds } : null,
    createdAt: row.createdAt.toISOString(),
    startedAt: iso(row.startedAt),
    completedAt: iso(row.completedAt),
  };
}

export function serializeKey(row: PublicKey) {
  return {
    id: row.id,
    name: row.name,
    prefix: row.prefix,
    createdAt: row.createdAt.toISOString(),
    lastUsedAt: iso(row.lastUsedAt),
    revokedAt: iso(row.revokedAt),
  };
}

export function paginate<T>(items: T[], total: number, limit: number, offset: number) {
  return {
    data: items,
    pagination: { total, limit, offset, hasMore: offset + items.length < total },
  };
}
