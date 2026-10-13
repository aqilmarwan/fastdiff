/**
 * What a verified Stripe event does to an account.
 *
 * The only code path that adds paid credit. Each grant is keyed on the Stripe
 * object it records -- a checkout session, an invoice -- so the retries Stripe
 * makes by design land once. Events this does not handle are acknowledged and
 * ignored, which is what Stripe expects.
 *
 * Plans grant credit when their invoice is paid, not when checkout completes:
 * the invoice is what recurs, so renewals and first payments share one path. A
 * yearly plan grants the year's credit up front, because the year was paid up
 * front. Credit does not expire.
 */

import type Stripe from "stripe";

import { PLANS } from "@/lib/pricing/config";
import { formatUsd } from "@/lib/pricing/format";
import { upsertSubscription } from "@/lib/repo/billing";
import { grantCredits } from "@/lib/repo/credits";

import { centsToMicros } from "./stripe";

export type Outcome = "granted" | "duplicate" | "recorded" | "ignored";

export async function handleStripeEvent(event: Stripe.Event): Promise<Outcome> {
  switch (event.type) {
    case "checkout.session.completed":
    case "checkout.session.async_payment_succeeded": {
      const session = event.data.object;
      // Plan checkouts are credited by their invoice; only top-ups pay here.
      if (session.mode !== "payment" || session.metadata?.kind !== "topup") return "ignored";
      // An async method (a bank debit) completes the session before the money
      // arrives; its async_payment_succeeded event credits it then.
      if (session.payment_status !== "paid") return "ignored";
      const ownerId = session.client_reference_id ?? session.metadata?.userId;
      if (!ownerId || !session.amount_total) return "ignored";

      const granted = await grantCredits({
        ownerId,
        micros: centsToMicros(session.amount_total),
        kind: "purchase",
        reason: `Top-up, ${formatUsd(session.amount_total / 100)}`,
        idempotencyKey: `stripe:checkout:${session.id}`,
      });
      return granted ? "granted" : "duplicate";
    }

    case "invoice.paid": {
      const invoice = event.data.object;
      const meta = invoice.parent?.subscription_details?.metadata;
      const plan = PLANS.find((p) => p.id === meta?.plan);
      if (!meta?.userId || !plan) return "ignored";
      const yearly = meta.period === "year";

      const granted = await grantCredits({
        ownerId: meta.userId,
        micros: plan.creditMicros * (yearly ? 12 : 1),
        kind: "purchase",
        reason: `${plan.label} plan: ${yearly ? "a year" : "a month"} of credit`,
        idempotencyKey: `stripe:invoice:${invoice.id}`,
      });
      return granted ? "granted" : "duplicate";
    }

    case "customer.subscription.created":
    case "customer.subscription.updated":
    case "customer.subscription.deleted": {
      const subscription = event.data.object;
      const meta = subscription.metadata;
      if (!meta?.userId || !meta.plan) return "ignored";
      const periodEnd = subscription.items.data[0]?.current_period_end;
      await upsertSubscription({
        stripeSubscriptionId: subscription.id,
        ownerId: meta.userId,
        plan: meta.plan,
        period: meta.period ?? "month",
        status: subscription.status,
        currentPeriodEnd: periodEnd ? new Date(periodEnd * 1000) : null,
        cancelAtPeriodEnd: subscription.cancel_at_period_end,
      });
      return "recorded";
    }

    default:
      return "ignored";
  }
}
