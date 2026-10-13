/**
 * Billing state mirrored from Stripe: who each account is there, and what plan
 * it is on. Reads are owner-scoped; the writers take ids from verified Stripe
 * events or from the signed-in actor, never from a request parameter.
 */

import { and, desc, eq, inArray, sql } from "drizzle-orm";

import { db } from "@/lib/db";
import { billingCustomers, subscriptions, type Subscription } from "@/lib/db/schema";
import type { Actor } from "./actor";

export async function stripeCustomerFor(actor: Actor): Promise<string | null> {
  const [row] = await db
    .select({ id: billingCustomers.stripeCustomerId })
    .from(billingCustomers)
    .where(eq(billingCustomers.ownerId, actor.userId))
    .limit(1);
  return row?.id ?? null;
}

/**
 * Remember an account's Stripe customer. If two checkouts raced to create
 * one, the first stored wins and is returned, so an account maps to one
 * customer for good.
 */
export async function rememberStripeCustomer(actor: Actor, stripeCustomerId: string): Promise<string> {
  await db
    .insert(billingCustomers)
    .values({ ownerId: actor.userId, stripeCustomerId })
    .onConflictDoNothing({ target: billingCustomers.ownerId });
  return (await stripeCustomerFor(actor))!;
}

/** The plan that counts: the newest subscription Stripe still treats as live. */
export async function currentSubscription(actor: Actor): Promise<Subscription | null> {
  const [row] = await db
    .select()
    .from(subscriptions)
    .where(
      and(eq(subscriptions.ownerId, actor.userId), inArray(subscriptions.status, ["active", "trialing", "past_due"])),
    )
    .orderBy(desc(subscriptions.updatedAt))
    .limit(1);
  return row ?? null;
}

/* ---------------------------------------------------- system writers -- */

export async function upsertSubscription(row: {
  stripeSubscriptionId: string;
  ownerId: string;
  plan: string;
  period: string;
  status: string;
  currentPeriodEnd: Date | null;
  cancelAtPeriodEnd: boolean;
}): Promise<void> {
  const values = { ...row, cancelAtPeriodEnd: row.cancelAtPeriodEnd ? 1 : 0, updatedAt: new Date() };
  await db
    .insert(subscriptions)
    .values(values)
    .onConflictDoUpdate({
      target: subscriptions.stripeSubscriptionId,
      set: {
        plan: values.plan,
        period: values.period,
        status: values.status,
        currentPeriodEnd: values.currentPeriodEnd,
        cancelAtPeriodEnd: values.cancelAtPeriodEnd,
        updatedAt: sql`now()`,
      },
    });
}
