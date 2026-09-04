/**
 * Linked OAuth accounts. Scoped to the acting user, like every other repository.
 *
 * Note for any future unlink: the `account` primary key is
 * (provider, providerAccountId), so a delete keyed on those alone would be a
 * cross-user write. The predicate must include `ownerId` even though the PK does
 * not -- that asymmetry is exactly what this layer exists to prevent someone
 * getting wrong. Refusing to remove the last connection matters too, or the user
 * is locked out and a fresh sign-in creates a different account.
 */

import { eq } from "drizzle-orm";

import { db } from "@/lib/db";
import { accounts } from "@/lib/db/schema";
import type { Actor } from "./actor";

export type Connection = { provider: string };

export async function listConnections(actor: Actor): Promise<Connection[]> {
  return db
    .select({ provider: accounts.provider })
    .from(accounts)
    .where(eq(accounts.userId, actor.userId));
}
