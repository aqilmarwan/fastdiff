/** POST /billing/portal -- cards, invoices and cancelling, in Stripe's portal. */

import { portalUrl } from "@/lib/billing/checkout";
import { orBackToBilling, originOf, payingUser, redirectTo } from "@/lib/billing/session";
import { paymentsEnabled } from "@/lib/billing/stripe";

export async function POST(request: Request): Promise<Response> {
  const origin = originOf(request);
  const payer = await payingUser();
  if (!payer) return redirectTo(`${origin}/signin?callbackUrl=${encodeURIComponent("/billing")}`);
  if (!paymentsEnabled()) return redirectTo(`${origin}/billing`);
  return orBackToBilling(origin, "/billing/portal", async () => (await portalUrl(payer.actor, origin)) ?? `${origin}/billing`);
}
