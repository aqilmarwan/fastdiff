/**
 * GET /billing/checkout?plan=plus&period=year -- the pricing page's plan button.
 *
 * Signed out: sign in first, then back to pricing. Payments off: back to
 * pricing, which says plans open soon. Already on a plan: the portal, where
 * changing plans happens -- a second checkout would start a second
 * subscription and bill twice.
 */

import { planById, planCheckoutUrl, portalUrl, type Period } from "@/lib/billing/checkout";
import { orBackToBilling, originOf, payingUser, redirectTo } from "@/lib/billing/session";
import { paymentsEnabled } from "@/lib/billing/stripe";
import { currentSubscription } from "@/lib/repo/billing";

export async function GET(request: Request): Promise<Response> {
  const origin = originOf(request);
  const url = new URL(request.url);
  const plan = planById(url.searchParams.get("plan"));
  const period: Period = url.searchParams.get("period") === "month" ? "month" : "year";

  if (!paymentsEnabled() || !plan) return redirectTo(`${origin}/pricing`);

  const payer = await payingUser();
  if (!payer) {
    const back = `/billing/checkout?plan=${plan.id}&period=${period}`;
    return redirectTo(`${origin}/signin?callbackUrl=${encodeURIComponent(back)}`);
  }

  return orBackToBilling(origin, "/billing/checkout", async () =>
    (await currentSubscription(payer.actor))
      ? ((await portalUrl(payer.actor, origin)) ?? `${origin}/billing`)
      : planCheckoutUrl(payer.actor, payer.email, plan, period, origin),
  );
}
