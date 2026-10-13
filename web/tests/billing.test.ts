/**
 * Billing: money in only through a verified Stripe event, exactly once, to the
 * right account; and checkouts that cannot bill anyone twice.
 */

import Stripe from "stripe";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";

import { GET as checkoutRoute } from "@/app/(app)/billing/checkout/route";
import { POST as topUpRoute } from "@/app/(app)/billing/topup/route";
import { POST as webhookRoute } from "@/app/api/stripe/webhook/route";
import { auth } from "@/lib/auth";
import { planCents } from "@/lib/billing/checkout";
import { setStripe } from "@/lib/billing/stripe";
import { PLANS } from "@/lib/pricing/config";
import { currentSubscription, upsertSubscription } from "@/lib/repo/billing";
import { balanceMicros } from "@/lib/repo/credits";
import { makeUser } from "./helpers";

vi.mock("@/lib/auth", () => ({ auth: vi.fn(async () => null) }));
const signedInAs = (userId: string) =>
  vi.mocked(auth as unknown as () => Promise<unknown>).mockResolvedValue({ user: { id: userId, email: `${userId}@x.test` } });

const SECRET = "whsec_test_secret";
const real = new Stripe("sk_test_dummy");
const plus = PLANS.find((plan) => plan.id === "plus")!;

beforeEach(() => {
  vi.stubEnv("STRIPE_SECRET_KEY", "sk_test_dummy");
  vi.stubEnv("STRIPE_WEBHOOK_SECRET", SECRET);
  setStripe(real);
});

afterEach(() => {
  vi.unstubAllEnvs();
  vi.mocked(auth as unknown as () => Promise<unknown>).mockResolvedValue(null);
  setStripe(null);
});

let eventCounter = 0;
function webhook(type: string, object: Record<string, unknown>, { secret = SECRET } = {}) {
  const payload = JSON.stringify({ id: `evt_${++eventCounter}`, object: "event", type, data: { object } });
  const header = real.webhooks.generateTestHeaderString({ payload, secret });
  return webhookRoute(
    new Request("http://test.local/api/stripe/webhook", {
      method: "POST",
      headers: { "stripe-signature": header, "content-type": "application/json" },
      body: payload,
    }),
  );
}

const topUp = (userId: string, cents: number, overrides: Record<string, unknown> = {}) => ({
  id: `cs_${userId}_${cents}`,
  object: "checkout.session",
  mode: "payment",
  payment_status: "paid",
  amount_total: cents,
  client_reference_id: userId,
  metadata: { userId, kind: "topup" },
  ...overrides,
});

const paidInvoice = (id: string, userId: string, plan: string, period: "month" | "year") => ({
  id,
  object: "invoice",
  parent: { type: "subscription_details", subscription_details: { metadata: { userId, plan, period } } },
});

describe("top-ups", () => {
  it("credit exactly what was paid, once, however often Stripe retries", async () => {
    const user = await makeUser("topup", { credit: false });
    const session = topUp(user.id, 1000);

    expect((await webhook("checkout.session.completed", session)).status).toBe(200);
    expect(await balanceMicros(user.actor)).toBe(10_000_000);

    const retried = await webhook("checkout.session.completed", session);
    expect(await retried.json()).toMatchObject({ outcome: "duplicate" });
    expect(await balanceMicros(user.actor)).toBe(10_000_000);
  });

  it("waits for a delayed payment method to actually pay", async () => {
    const user = await makeUser("async-pay", { credit: false });
    const pending = topUp(user.id, 500, { payment_status: "unpaid" });
    await webhook("checkout.session.completed", pending);
    expect(await balanceMicros(user.actor)).toBe(0);

    await webhook("checkout.session.async_payment_succeeded", { ...pending, payment_status: "paid" });
    expect(await balanceMicros(user.actor)).toBe(5_000_000);
  });

  it("ignores a forged event", async () => {
    const user = await makeUser("forged", { credit: false });
    const response = await webhook("checkout.session.completed", topUp(user.id, 5000), { secret: "whsec_wrong" });
    expect(response.status).toBe(400);
    expect(await balanceMicros(user.actor)).toBe(0);
  });

  it("refuses everything while payments are switched off", async () => {
    vi.stubEnv("STRIPE_WEBHOOK_SECRET", "");
    const user = await makeUser("off", { credit: false });
    const response = await webhook("checkout.session.completed", topUp(user.id, 5000));
    expect(response.status).toBe(503);
    expect(await balanceMicros(user.actor)).toBe(0);
  });
});

describe("plans", () => {
  it("grant the plan's monthly credit when an invoice is paid, once", async () => {
    const user = await makeUser("monthly", { credit: false });
    const invoice = paidInvoice("in_monthly_1", user.id, "plus", "month");
    await webhook("invoice.paid", invoice);
    await webhook("invoice.paid", invoice);
    expect(await balanceMicros(user.actor)).toBe(plus.creditMicros);

    await webhook("invoice.paid", paidInvoice("in_monthly_2", user.id, "plus", "month"));
    expect(await balanceMicros(user.actor)).toBe(plus.creditMicros * 2);
  });

  it("grant a year of credit for a year paid up front", async () => {
    const user = await makeUser("yearly", { credit: false });
    await webhook("invoice.paid", paidInvoice("in_yearly", user.id, "plus", "year"));
    expect(await balanceMicros(user.actor)).toBe(plus.creditMicros * 12);
  });

  it("ignore an invoice for no plan of ours", async () => {
    const user = await makeUser("stranger", { credit: false });
    const response = await webhook("invoice.paid", paidInvoice("in_odd", user.id, "enterprise-gold", "month"));
    expect(await response.json()).toMatchObject({ outcome: "ignored" });
    expect(await balanceMicros(user.actor)).toBe(0);
  });

  it("mirror the subscription's state, until it is canceled", async () => {
    const user = await makeUser("mirror", { credit: false });
    const subscription = {
      id: "sub_mirror",
      object: "subscription",
      status: "active",
      cancel_at_period_end: false,
      metadata: { userId: user.id, plan: "plus", period: "month" },
      items: { object: "list", data: [{ current_period_end: 1_900_000_000 }] },
    };
    await webhook("customer.subscription.created", subscription);
    expect((await currentSubscription(user.actor))?.plan).toBe("plus");

    await webhook("customer.subscription.deleted", { ...subscription, status: "canceled" });
    expect(await currentSubscription(user.actor)).toBeNull();
  });
});

describe("checkout", () => {
  function fakeStripe() {
    const create = vi.fn(async (params: Stripe.Checkout.SessionCreateParams) => ({
      url: `https://checkout.stripe.test/${params.mode}`,
    }));
    setStripe({
      customers: { create: vi.fn(async () => ({ id: `cus_${Math.random().toString(36).slice(2)}` })) },
      checkout: { sessions: { create } },
      billingPortal: { sessions: { create: vi.fn(async () => ({ url: "https://billing.stripe.test/portal" })) } },
    } as unknown as Stripe);
    return create;
  }
  const go = (query: string) => checkoutRoute(new Request(`http://test.local/billing/checkout?${query}`));

  it("sends a signed-out visitor to sign in, and back", async () => {
    fakeStripe();
    const response = await go("plan=plus&period=year");
    expect(response.status).toBe(303);
    expect(decodeURIComponent(response.headers.get("location")!)).toContain("/signin?callbackUrl=/billing/checkout?plan=plus");
  });

  it("charges what the price list says, for the chosen period", async () => {
    const create = fakeStripe();
    const user = await makeUser("buyer");
    signedInAs(user.id);

    const response = await go("plan=plus&period=year");
    expect(response.headers.get("location")).toBe("https://checkout.stripe.test/subscription");
    const params = create.mock.calls[0][0];
    expect(params.client_reference_id).toBe(user.id);
    expect(params.line_items?.[0].price_data?.unit_amount).toBe(planCents(plus, "year"));
    expect(params.line_items?.[0].price_data?.recurring?.interval).toBe("year");
    expect(params.subscription_data?.metadata).toEqual({ userId: user.id, kind: "plan", plan: "plus", period: "year" });
  });

  it("sends someone already on a plan to the portal instead of a second subscription", async () => {
    const create = fakeStripe();
    const user = await makeUser("subscribed");
    signedInAs(user.id);
    await upsertSubscription({
      stripeSubscriptionId: `sub_${user.id}`,
      ownerId: user.id,
      plan: "starter",
      period: "month",
      status: "active",
      currentPeriodEnd: null,
      cancelAtPeriodEnd: false,
    });
    // The portal needs a Stripe customer on file.
    const { rememberStripeCustomer } = await import("@/lib/repo/billing");
    await rememberStripeCustomer(user.actor, `cus_${user.id}`);

    const response = await go("plan=plus&period=month");
    expect(response.headers.get("location")).toBe("https://billing.stripe.test/portal");
    expect(create).not.toHaveBeenCalled();
  });

  it("only offers top-ups from the list", async () => {
    const create = fakeStripe();
    const user = await makeUser("topper");
    signedInAs(user.id);
    const post = (usd: string) =>
      topUpRoute(new Request("http://test.local/billing/topup", { method: "POST", body: new URLSearchParams({ usd }) }));

    expect((await post("7")).headers.get("location")).toBe("http://test.local/billing");
    expect(create).not.toHaveBeenCalled();
    expect((await post("10")).headers.get("location")).toBe("https://checkout.stripe.test/payment");
    expect(create.mock.calls[0][0].line_items?.[0].price_data?.unit_amount).toBe(1000);
  });
});

describe("when Stripe refuses", () => {
  it("lands the customer back on billing with nothing charged, not on an error page", async () => {
    setStripe({
      customers: { create: vi.fn(async () => { throw new Error("Invalid API Key provided"); }) },
    } as unknown as Stripe);
    const user = await makeUser("refused");
    signedInAs(user.id);
    const response = await checkoutRoute(new Request("http://test.local/billing/checkout?plan=plus&period=month"));
    expect(response.status).toBe(303);
    expect(response.headers.get("location")).toBe("http://test.local/billing?checkout=error");
  });
});
