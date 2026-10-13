/**
 * Server-side helper for console pages.
 *
 * Console pages read through the repository layer directly rather than fetching
 * their own HTTP API: they run in the same process, so a self-request would add
 * a network hop and a second round of auth to reach the same rows. The actor
 * they build here is the same one the API pipeline builds, so both paths land on
 * the identical owner scoping.
 *
 * Mutations still go through `/v1/*` from the client, which keeps the public API
 * on the critical path rather than letting it rot behind a private one.
 */

import { redirect } from "next/navigation";

import { auth } from "@/lib/auth";
import type { Actor } from "@/lib/repo/actor";

/** The signed-in user, or off to sign in -- and back to `returnTo` afterwards. */
export async function requireActor(returnTo?: string): Promise<Actor> {
  const session = await auth();
  if (!session?.user?.id) redirect(returnTo ? `/signin?callbackUrl=${encodeURIComponent(returnTo)}` : "/signin");
  return { userId: session.user.id, apiKeyId: null, via: "session" };
}
