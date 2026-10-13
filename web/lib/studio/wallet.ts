/**
 * What the current viewer can spend, read on the server for the first paint.
 *
 * The app bar and the studio both show it, and reading it here means neither
 * flashes a placeholder while a client fetch runs. After that, the studio keeps
 * it current from each generation's response.
 */

import { cookies } from "next/headers";

import { auth } from "@/lib/auth";
import { FREE } from "@/lib/pricing/config";
import { ANON_COOKIE, allowance, findVisitor } from "@/lib/repo/anonymous";
import { balanceMicros } from "@/lib/repo/credits";

export type Wallet =
  | { kind: "account"; balanceMicros: number }
  | { kind: "visitor"; freeRemaining: number; freeDaily: number };

export type Viewer = {
  wallet: Wallet;
  user: { name?: string | null; email?: string | null; image?: string | null } | null;
};

export async function currentViewer(): Promise<Viewer> {
  const session = await auth();
  if (session?.user?.id) {
    const actor = { userId: session.user.id, apiKeyId: null, via: "session" as const };
    return { wallet: { kind: "account", balanceMicros: await balanceMicros(actor) }, user: session.user };
  }

  const token = (await cookies()).get(ANON_COOKIE)?.value;
  const visitor = token ? await findVisitor(token) : null;
  const freeRemaining = visitor ? (await allowance(visitor)).remaining : FREE.anonymousDailyImages;
  return { wallet: { kind: "visitor", freeRemaining, freeDaily: FREE.anonymousDailyImages }, user: null };
}
