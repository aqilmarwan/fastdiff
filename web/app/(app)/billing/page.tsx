import type { Metadata } from "next";
import Link from "next/link";
import { redirect } from "next/navigation";

import { Alert, FOCUS_RING, LinkButton, Price } from "@/components/ui";
import { auth } from "@/lib/auth";
import { TOP_UPS_USD, planById } from "@/lib/billing/checkout";
import { paymentsEnabled } from "@/lib/billing/stripe";
import { DEFAULT_MODE, modeById, usdToMicros } from "@/lib/pricing/config";
import { formatBalance, formatUsd } from "@/lib/pricing/format";
import type { Actor } from "@/lib/repo/actor";
import { currentSubscription } from "@/lib/repo/billing";
import { balanceMicros, listLedger } from "@/lib/repo/credits";

export const metadata: Metadata = { title: "Billing" };

const HISTORY = 50;

const dateTime = (date: Date) =>
  date.toLocaleString("en-GB", { day: "numeric", month: "short", hour: "2-digit", minute: "2-digit", timeZone: "UTC" });

/**
 * Credit, plan and every movement of money, as a statement.
 *
 * The history is the ledger itself, newest first: each debit links to the
 * image it paid for, and each refund says why. Nothing here is computed for
 * display that the ledger does not already record.
 */
export default async function BillingPage({ searchParams }: { searchParams: Promise<{ checkout?: string }> }) {
  const session = await auth();
  if (!session?.user?.id) redirect("/signin?callbackUrl=/billing");
  const actor: Actor = { userId: session.user.id, apiKeyId: null, via: "session" };

  const [{ checkout }, balance, plan, ledger] = await Promise.all([
    searchParams,
    balanceMicros(actor),
    currentSubscription(actor),
    listLedger(actor, { limit: HISTORY, offset: 0 }),
  ]);
  const fast = modeById(DEFAULT_MODE)!;
  const enabled = paymentsEnabled();
  const planInfo = plan ? planById(plan.plan) : undefined;

  return (
    <div className="mx-auto max-w-5xl px-5 py-12">
      <h1 className="display text-5xl sm:text-6xl">Billing</h1>

      {checkout === "success" ? (
        // The webhook credits the account, not this redirect, so it can trail
        // by a moment. Say so rather than show a balance that looks wrong.
        <Alert tone="good" className="mt-6">
          Payment received. Credit lands in your balance within a few seconds; refresh if it is not here yet.
        </Alert>
      ) : checkout === "error" ? (
        <Alert tone="bad" className="mt-6">
          We could not reach the payment provider, so nothing was charged. Try again in a moment.
        </Alert>
      ) : checkout === "canceled" ? (
        <Alert tone="info" className="mt-6">
          Checkout canceled. Nothing was charged.
        </Alert>
      ) : null}

      <div className="mt-10 grid gap-4 md:grid-cols-2">
        <section aria-labelledby="credit" className="bg-price p-6 text-on-price">
          <h2 id="credit" className="text-xs font-semibold uppercase tracking-[0.14em]">
            Credit
          </h2>
          <p className="display mt-3 text-6xl tabular-nums">{formatBalance(balance)}</p>
          <p className="mt-2 text-sm">
            About {Math.floor(balance / fast.priceMicros).toLocaleString("en-US")} {fast.label} images. Credit does not expire.
          </p>
        </section>

        <section aria-labelledby="plan" className="border border-line p-6">
          <h2 id="plan" className="text-xs font-medium uppercase tracking-[0.14em] text-faint">
            Plan
          </h2>
          {plan && planInfo ? (
            <>
              <p className="display mt-3 text-4xl">{planInfo.label}</p>
              <p className="mt-2 text-sm text-muted">
                Billed {plan.period === "year" ? "yearly" : "monthly"}
                {plan.currentPeriodEnd
                  ? `, ${plan.cancelAtPeriodEnd ? "ends" : "renews"} ${plan.currentPeriodEnd.toLocaleDateString("en-GB", {
                      day: "numeric",
                      month: "short",
                      year: "numeric",
                      timeZone: "UTC",
                    })}`
                  : ""}
                {plan.status === "past_due" ? ". Payment is past due." : "."}
              </p>
              {enabled ? (
                <form action="/billing/portal" method="post" className="mt-6">
                  <button
                    type="submit"
                    className={`border border-line px-4 py-2 text-sm text-fg hover:border-line-strong hover:bg-panel-2 ${FOCUS_RING}`}
                  >
                    Manage plan, cards and invoices
                  </button>
                </form>
              ) : null}
            </>
          ) : (
            <>
              <p className="display mt-3 text-4xl">Pay as you go</p>
              <p className="mt-2 text-sm text-muted">A plan buys more credit than it costs, every month.</p>
              <LinkButton href="/pricing" variant="secondary" className="mt-6">
                See plans
              </LinkButton>
            </>
          )}
        </section>
      </div>

      <section aria-labelledby="topup" className="mt-12">
        <h2 id="topup" className="text-xs font-medium uppercase tracking-[0.14em] text-faint">
          Top up
        </h2>
        {enabled ? (
          <div className="mt-4 grid grid-cols-2 gap-3 sm:grid-cols-4">
            {TOP_UPS_USD.map((usd) => (
              <form key={usd} action="/billing/topup" method="post">
                <input type="hidden" name="usd" value={usd} />
                <button
                  type="submit"
                  className={`w-full border border-line p-4 text-left transition hover:border-primary hover:bg-primary/10 ${FOCUS_RING}`}
                >
                  <span className="display block text-3xl tabular-nums">${usd}</span>
                  <span className="mt-1 block text-xs text-muted">
                    About {Math.floor(usdToMicros(usd) / fast.priceMicros).toLocaleString("en-US")} {fast.label} images
                  </span>
                </button>
              </form>
            ))}
          </div>
        ) : (
          <p className="mt-4 text-sm text-muted">
            Payments open soon. Until then, your welcome credit and the{" "}
            <Link href="/studio" className={`text-link underline underline-offset-4 ${FOCUS_RING}`}>
              studio
            </Link>{" "}
            are yours to use.
          </p>
        )}
      </section>

      <section aria-labelledby="history" className="mt-12">
        <h2 id="history" className="text-xs font-medium uppercase tracking-[0.14em] text-faint">
          History
        </h2>
        {ledger.length === 0 ? (
          <p className="mt-4 text-sm text-muted">Nothing yet.</p>
        ) : (
          <div className="mt-4 overflow-x-auto">
            <table className="w-full min-w-[32rem] border-collapse text-left text-sm">
              <thead>
                <tr className="border-b border-line text-xs uppercase tracking-[0.12em] text-faint">
                  <th scope="col" className="py-2.5 font-medium">When (UTC)</th>
                  <th scope="col" className="py-2.5 font-medium">What</th>
                  <th scope="col" className="py-2.5 text-right font-medium">Amount</th>
                </tr>
              </thead>
              <tbody>
                {ledger.map((entry) => (
                  <tr key={entry.id} className="border-b border-line">
                    <td className="py-2.5 pr-4 whitespace-nowrap text-muted tabular-nums">{dateTime(entry.createdAt)}</td>
                    <td className="py-2.5 pr-4 text-fg">
                      {entry.generationId ? (
                        <Link
                          href={`/console/generations/${entry.generationId}`}
                          className={`underline-offset-4 hover:underline ${FOCUS_RING}`}
                        >
                          {entry.reason}
                        </Link>
                      ) : (
                        entry.reason
                      )}
                    </td>
                    <td className="py-2.5 text-right tabular-nums">
                      {entry.amountMicros >= 0 ? (
                        <Price usd={entry.amountMicros / 1_000_000} className="font-medium" />
                      ) : (
                        <span className="text-muted">-{formatUsd(-entry.amountMicros / 1_000_000)}</span>
                      )}
                    </td>
                  </tr>
                ))}
              </tbody>
            </table>
            {ledger.length === HISTORY ? <p className="mt-3 text-xs text-faint">The latest {HISTORY} entries.</p> : null}
          </div>
        )}
      </section>
    </div>
  );
}
