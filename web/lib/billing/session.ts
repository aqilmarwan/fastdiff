/**
 * Shared by the billing routes: who is paying, and where Stripe sends them
 * back to.
 */

import { withContext } from "@/lib/api/logger";
import { auth } from "@/lib/auth";
import type { Actor } from "@/lib/repo/actor";

export async function payingUser(): Promise<{ actor: Actor; email: string | null } | null> {
  const session = await auth();
  if (!session?.user?.id) return null;
  return {
    actor: { userId: session.user.id, apiKeyId: null, via: "session" },
    email: session.user.email ?? null,
  };
}

/** The public origin, for Stripe's return URLs: AUTH_URL when set, else this request's. */
export function originOf(request: Request): string {
  return (process.env.AUTH_URL ?? new URL(request.url).origin).replace(/\/$/, "");
}

export const redirectTo = (url: string) => Response.redirect(url, 303);

/**
 * Run a Stripe call that ends in a redirect, and if Stripe refuses (a bad key,
 * an outage), land the customer back on billing with a message instead of a
 * bare 500 page. The error is logged with the route, for whoever is on call.
 */
export async function orBackToBilling(origin: string, route: string, run: () => Promise<string>): Promise<Response> {
  try {
    return redirectTo(await run());
  } catch (error) {
    withContext({ route }).error("stripe call failed", { error: error instanceof Error ? error.message : String(error) });
    return redirectTo(`${origin}/billing?checkout=error`);
  }
}
