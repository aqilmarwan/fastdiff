/**
 * POST /api/stripe/webhook -- Stripe telling us money moved.
 *
 * Trusted only after the signature checks out against STRIPE_WEBHOOK_SECRET,
 * over the raw body exactly as sent: a parsed-and-reserialised body would not
 * verify. What each event does is lib/billing/webhook.ts; this is the door.
 *
 * Failures answer 500 so Stripe retries (it does, for days); every grant is
 * idempotent, so a retry after a partial success cannot pay twice.
 */

import { handleStripeEvent } from "@/lib/billing/webhook";
import { paymentsEnabled, stripe } from "@/lib/billing/stripe";
import { withContext } from "@/lib/api/logger";

export async function POST(request: Request): Promise<Response> {
  const log = withContext({ route: "/api/stripe/webhook" });
  if (!paymentsEnabled()) return Response.json({ error: "payments are off" }, { status: 503 });

  const signature = request.headers.get("stripe-signature");
  if (!signature) return Response.json({ error: "missing signature" }, { status: 400 });

  const body = await request.text();
  let event;
  try {
    event = await stripe().webhooks.constructEventAsync(body, signature, process.env.STRIPE_WEBHOOK_SECRET!);
  } catch (error) {
    log.warn("rejected a webhook with a bad signature", {
      error: error instanceof Error ? error.message : String(error),
    });
    return Response.json({ error: "bad signature" }, { status: 400 });
  }

  try {
    const outcome = await handleStripeEvent(event);
    log.info("stripe event", { id: event.id, type: event.type, outcome });
    return Response.json({ received: true, outcome });
  } catch (error) {
    log.error("stripe event failed", {
      id: event.id,
      type: event.type,
      error: error instanceof Error ? error.message : String(error),
    });
    return Response.json({ error: "handler failed" }, { status: 500 });
  }
}
