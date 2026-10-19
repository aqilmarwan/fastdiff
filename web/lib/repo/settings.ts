/**
 * A user's preferences (user_settings), scoped to `actor.userId`.
 */

import { eq } from "drizzle-orm";

import { db } from "@/lib/db";
import { userSettings } from "@/lib/db/schema";

import type { Actor } from "./actor";

export async function clipEmailsOn(actor: Actor): Promise<boolean> {
  const [row] = await db.select({ on: userSettings.notifyVideoEmail }).from(userSettings).where(eq(userSettings.ownerId, actor.userId)).limit(1);
  return row?.on ?? false;
}

export async function setClipEmails(actor: Actor, on: boolean): Promise<void> {
  await db
    .insert(userSettings)
    .values({ ownerId: actor.userId, notifyVideoEmail: on })
    .onConflictDoUpdate({ target: userSettings.ownerId, set: { notifyVideoEmail: on, updatedAt: new Date() } });
}
