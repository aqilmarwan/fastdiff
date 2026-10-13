/**
 * Stripe, and whether it is switched on.
 *
 * Payments are on when both keys are set: the secret key to create checkouts,
 * and the webhook secret to trust the events that grant credit. Half a setup
 * is off -- a checkout whose payment could never be credited would take money
 * for nothing -- so every surface asks paymentsEnabled() and shows plans as
 * opening soon until it says yes.
 */

import Stripe from "stripe";

let client: Stripe | null = null;

export function paymentsEnabled(): boolean {
  return Boolean(process.env.STRIPE_SECRET_KEY && process.env.STRIPE_WEBHOOK_SECRET);
}

/** The API version is the SDK's own pin (package.json pins the SDK exactly). */
export function stripe(): Stripe {
  if (client) return client;
  const key = process.env.STRIPE_SECRET_KEY;
  if (!key) throw new Error("STRIPE_SECRET_KEY is not set; payments are off.");
  client = new Stripe(key, { appInfo: { name: "web" } });
  return client;
}

/** Test seam: swap the client, or reset it. */
export function setStripe(next: Stripe | null): void {
  client = next;
}

/** Stripe counts US dollars in cents; the ledger counts micro-dollars. */
export const centsToMicros = (cents: number): number => cents * 10_000;
