/**
 * Starting a payment: plan checkouts, credit top-ups, and the customer portal.
 *
 * Prices are sent inline (price_data) from lib/pricing/config.ts rather than
 * configured as Stripe products, so the price list has one home and a Stripe
 * account needs no setup beyond its keys. Every checkout carries the account id
 * as client_reference_id and in metadata: that, from a signed webhook, is the
 * only thing that ever decides whose balance a payment credits.
 */

import { BRAND } from "@/lib/brand";
import { API, PLANS, annualUsd, type Plan } from "@/lib/pricing/config";
import type { Actor } from "@/lib/repo/actor";
import { rememberStripeCustomer, stripeCustomerFor } from "@/lib/repo/billing";

import { stripe } from "./stripe";

export type Period = "month" | "year";

/** Top-up amounts offered, in dollars. The smallest is the API minimum. */
export const TOP_UPS_USD = [API.minTopUpUsd, 10, 25, 50] as const;

export function planById(id: string | null | undefined): Plan | undefined {
  return PLANS.find((plan) => plan.id === id);
}

/** What a plan costs per billing period, in cents. */
export function planCents(plan: Plan, period: Period): number {
  return (period === "year" ? annualUsd(plan) : plan.monthlyUsd) * 100;
}

async function customerFor(actor: Actor, email: string | null | undefined): Promise<string> {
  const known = await stripeCustomerFor(actor);
  if (known) return known;
  const created = await stripe().customers.create({
    ...(email ? { email } : {}),
    metadata: { userId: actor.userId },
  });
  return rememberStripeCustomer(actor, created.id);
}

export async function planCheckoutUrl(
  actor: Actor,
  email: string | null | undefined,
  plan: Plan,
  period: Period,
  origin: string,
): Promise<string> {
  const metadata = { userId: actor.userId, kind: "plan", plan: plan.id, period };
  const session = await stripe().checkout.sessions.create({
    mode: "subscription",
    customer: await customerFor(actor, email),
    client_reference_id: actor.userId,
    line_items: [
      {
        quantity: 1,
        price_data: {
          currency: "usd",
          unit_amount: planCents(plan, period),
          recurring: { interval: period },
          product_data: { name: `${BRAND.name} ${plan.label}` },
        },
      },
    ],
    // The invoice webhook reads these to know which plan's credit to grant.
    subscription_data: { metadata },
    metadata,
    allow_promotion_codes: true,
    success_url: `${origin}/billing?checkout=success`,
    cancel_url: `${origin}/pricing?checkout=canceled`,
  });
  if (!session.url) throw new Error("Stripe returned a checkout session without a URL.");
  return session.url;
}

export async function topUpCheckoutUrl(
  actor: Actor,
  email: string | null | undefined,
  usd: number,
  origin: string,
): Promise<string> {
  const metadata = { userId: actor.userId, kind: "topup" };
  const session = await stripe().checkout.sessions.create({
    mode: "payment",
    customer: await customerFor(actor, email),
    client_reference_id: actor.userId,
    line_items: [
      {
        quantity: 1,
        price_data: {
          currency: "usd",
          unit_amount: usd * 100,
          product_data: { name: `${BRAND.name} credit` },
        },
      },
    ],
    metadata,
    payment_intent_data: { metadata },
    success_url: `${origin}/billing?checkout=success`,
    cancel_url: `${origin}/billing?checkout=canceled`,
  });
  if (!session.url) throw new Error("Stripe returned a checkout session without a URL.");
  return session.url;
}

/** Cards, invoices and cancelling: Stripe's portal, one click from billing. */
export async function portalUrl(actor: Actor, origin: string): Promise<string | null> {
  const customer = await stripeCustomerFor(actor);
  if (!customer) return null;
  const session = await stripe().billingPortal.sessions.create({ customer, return_url: `${origin}/billing` });
  return session.url;
}
