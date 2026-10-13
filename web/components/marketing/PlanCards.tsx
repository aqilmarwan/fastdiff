"use client";

import { Check } from "lucide-react";
import { useState } from "react";

import { FOCUS_RING, LinkButton, Price } from "@/components/ui";
import {
  ANNUAL_DISCOUNT,
  DEFAULT_MODE,
  PLANS,
  annualUsd,
  effectivePriceMicros,
  imagesPerMonth,
  microsToUsd,
  modeById,
  type QueuePriority,
} from "@/lib/pricing/config";
import { formatPercent } from "@/lib/pricing/format";

const QUEUE: Record<QueuePriority, string> = {
  standard: "Standard queue",
  priority: "Priority queue",
  top: "Front of the queue",
};

/**
 * The plans, with annual on by default and its saving computed rather than
 * typed: the number on the toggle is ANNUAL_DISCOUNT, and the yearly price is
 * annualUsd(), so neither can drift from what is charged.
 *
 * Until payments are switched on (lib/billing/stripe.ts), the buy buttons say so
 * and point at the free studio instead of a checkout that does not exist.
 */
export function PlanCards({ paymentsEnabled }: { paymentsEnabled: boolean }) {
  const [annual, setAnnual] = useState(true);
  const fast = modeById(DEFAULT_MODE)!;

  return (
    <div>
      <div role="radiogroup" aria-label="Billing period" className="mb-8 inline-flex border border-line">
        {[
          { value: true, label: `Yearly · save ${formatPercent(ANNUAL_DISCOUNT)}` },
          { value: false, label: "Monthly" },
        ].map((option) => (
          <button
            key={option.label}
            type="button"
            role="radio"
            aria-checked={annual === option.value}
            onClick={() => setAnnual(option.value)}
            className={`px-4 py-2 text-sm ${FOCUS_RING} ${
              annual === option.value ? "bg-fg text-ink" : "text-muted hover:text-fg"
            }`}
          >
            {option.label}
          </button>
        ))}
      </div>

      <div className="grid gap-4 lg:grid-cols-3">
        {PLANS.map((plan) => {
          const yearly = annualUsd(plan);
          const perMonth = annual ? yearly / 12 : plan.monthlyUsd;
          const images = imagesPerMonth(plan, fast);
          return (
            <article
              key={plan.id}
              aria-labelledby={`plan-${plan.id}`}
              className={`flex flex-col border p-6 ${plan.recommended ? "border-primary bg-primary/10" : "border-line"}`}
            >
              <div className="flex items-center justify-between">
                <h3 id={`plan-${plan.id}`} className="display text-3xl">
                  {plan.label}
                </h3>
                {plan.recommended ? (
                  <span className="bg-primary px-2 py-0.5 text-xs font-semibold text-on-primary">Recommended</span>
                ) : null}
              </div>

              <p className="mt-6 flex items-baseline gap-1.5">
                <span className="display text-6xl tabular-nums">
                  ${perMonth % 1 === 0 ? perMonth : perMonth.toFixed(2)}
                </span>
                <span className="text-muted">/ month</span>
              </p>
              <p className="mt-1 h-5 text-sm text-faint">
                {annual ? `$${yearly} billed yearly, instead of $${plan.monthlyUsd * 12}` : "Billed monthly, cancel anytime"}
              </p>

              <ul className="mt-6 space-y-2.5 text-sm">
                {[
                  <>
                    <span className="tabular-nums">{images.toLocaleString("en-US")}</span> {fast.label} images every month
                  </>,
                  <>
                    <Price usd={microsToUsd(effectivePriceMicros(plan, fast))} /> an image, against{" "}
                    <Price usd={microsToUsd(fast.priceMicros)} /> pay as you go
                  </>,
                  <>{QUEUE[plan.queue]}</>,
                  <>
                    {plan.parallel} {plan.parallel === 1 ? "generation" : "generations"} at a time
                  </>,
                ].map((line, index) => (
                  <li key={index} className="flex gap-2.5 text-fg">
                    <Check size={16} className="mt-0.5 shrink-0 text-link" aria-hidden />
                    <span>{line}</span>
                  </li>
                ))}
              </ul>

              <div className="mt-auto pt-8">
                {paymentsEnabled ? (
                  <LinkButton
                    href={`/billing/checkout?plan=${plan.id}&period=${annual ? "year" : "month"}`}
                    variant={plan.recommended ? "primary" : "secondary"}
                    size="lg"
                    block
                  >
                    Choose {plan.label}
                  </LinkButton>
                ) : (
                  <>
                    <p className="mb-3 text-center text-xs text-muted">Plans open soon.</p>
                    <LinkButton href="/studio" variant={plan.recommended ? "primary" : "secondary"} size="lg" block>
                      Start free meanwhile
                    </LinkButton>
                  </>
                )}
              </div>
            </article>
          );
        })}
      </div>
    </div>
  );
}
