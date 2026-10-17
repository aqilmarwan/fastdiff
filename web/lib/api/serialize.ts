/**
 * Database rows to wire shapes.
 *
 * Exists so route handlers never spread a row straight into a response. Columns
 * get added, and a handler that spreads would publish them silently -- which is
 * how internal fields leak. Listing every field here makes that a deliberate act.
 */

import type { Generation } from "@/lib/db/schema";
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
