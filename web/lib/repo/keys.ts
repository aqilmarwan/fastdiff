/**
 * API key persistence. Every read and write is scoped to the acting user.
 *
 * `verifyKey` is the one exception to the actor rule, and necessarily so: it is
 * what *establishes* identity, so it cannot already have one. It is the only
 * function here that queries by something other than an owner.
 */

import { and, desc, eq, isNull } from "drizzle-orm";

import { db } from "@/lib/db";
import { apiKeys } from "@/lib/db/schema";
import { hashKey, mintKey } from "@/lib/api/keys";
import type { Actor } from "./actor";

export type PublicKey = {
  id: string;
  name: string;
  prefix: string;
  createdAt: Date;
  lastUsedAt: Date | null;
  revokedAt: Date | null;
};

const publicColumns = {
  id: apiKeys.id,
  name: apiKeys.name,
  prefix: apiKeys.prefix,
  createdAt: apiKeys.createdAt,
  lastUsedAt: apiKeys.lastUsedAt,
  revokedAt: apiKeys.revokedAt,
};

export async function listKeys(actor: Actor): Promise<PublicKey[]> {
  return db
    .select(publicColumns)
    .from(apiKeys)
    .where(eq(apiKeys.ownerId, actor.userId))
    .orderBy(desc(apiKeys.createdAt));
}

/** Creates a key and returns the plaintext. This is the only time it exists. */
export async function createKey(
  actor: Actor,
  name: string,
): Promise<{ key: PublicKey; plaintext: string }> {
  const minted = mintKey();
  const [row] = await db
    .insert(apiKeys)
    .values({
      ownerId: actor.userId,
      name,
      hash: minted.hash,
      prefix: minted.prefix,
    })
    .returning(publicColumns);

  return { key: row, plaintext: minted.plaintext };
}

/**
 * Revoke by id, scoped to the owner.
 *
 * Returns null when the key does not exist *or* belongs to someone else -- the
 * caller cannot distinguish the two, so this can't be used to probe for the
 * existence of other users' keys.
 */
export async function revokeKey(actor: Actor, id: string): Promise<PublicKey | null> {
  const [row] = await db
    .update(apiKeys)
    .set({ revokedAt: new Date() })
    .where(
      and(
        eq(apiKeys.id, id),
        eq(apiKeys.ownerId, actor.userId),
        isNull(apiKeys.revokedAt),
      ),
    )
    .returning(publicColumns);

  return row ?? null;
}

export async function getKey(actor: Actor, id: string): Promise<PublicKey | null> {
  const [row] = await db
    .select(publicColumns)
    .from(apiKeys)
    .where(and(eq(apiKeys.id, id), eq(apiKeys.ownerId, actor.userId)))
    .limit(1);

  return row ?? null;
}

/**
 * Resolve a plaintext key to its owner. Identity-establishing, so unscoped.
 * Revoked keys resolve to null.
 */
export async function verifyKey(
  plaintext: string,
): Promise<{ userId: string; apiKeyId: string } | null> {
  const [row] = await db
    .select({ id: apiKeys.id, ownerId: apiKeys.ownerId })
    .from(apiKeys)
    .where(and(eq(apiKeys.hash, hashKey(plaintext)), isNull(apiKeys.revokedAt)))
    .limit(1);

  return row ? { userId: row.ownerId, apiKeyId: row.id } : null;
}

/** Best-effort "last used" stamp. Callers run this after responding. */
export async function touchKey(id: string): Promise<void> {
  await db.update(apiKeys).set({ lastUsedAt: new Date() }).where(eq(apiKeys.id, id));
}
