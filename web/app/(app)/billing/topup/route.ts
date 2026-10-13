/** POST /billing/topup (form: usd) -- buy credit, pay as you go. */

import { TOP_UPS_USD, topUpCheckoutUrl } from "@/lib/billing/checkout";
import { orBackToBilling, originOf, payingUser, redirectTo } from "@/lib/billing/session";
import { paymentsEnabled } from "@/lib/billing/stripe";

export async function POST(request: Request): Promise<Response> {
  const origin = originOf(request);
  const payer = await payingUser();
  if (!payer) return redirectTo(`${origin}/signin?callbackUrl=${encodeURIComponent("/billing")}`);
  if (!paymentsEnabled()) return redirectTo(`${origin}/billing`);

  const usd = Number((await request.formData()).get("usd"));
  // Only the amounts offered: a form field is user input like any other.
  if (!(TOP_UPS_USD as readonly number[]).includes(usd)) return redirectTo(`${origin}/billing`);
  return orBackToBilling(origin, "/billing/topup", () => topUpCheckoutUrl(payer.actor, payer.email, usd, origin));
}
