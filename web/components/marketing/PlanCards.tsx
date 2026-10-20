"use client";

import { Check } from "lucide-react";
import { useState } from "react";

import { Counter } from "@/components/media";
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
import { videoModeById } from "@/lib/pricing/video";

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
/** How many images one square of a plan's wall stands for. */
const PER_SQUARE = 250;

/**
 * What a plan buys, as a quantity you can see (docs/frontend-rebuild-prompt.md,
 * 8.6): one square per 250 images, each coloured by a real output's swatch
 * (MediaItem.swatch) -- the outputs' colours without loading the outputs.
 */
function PlanWall({ images, swatches }: { images: number; swatches: string[] }) {
  if (swatches.length === 0) return null;
  const squares = Math.ceil(images / PER_SQUARE);
  return (
    <figure className="mt-6">
      {/* One height for every plan, filled from the bottom, so the lists below
          line up across the cards; it fits the largest plan's wall even at the
          narrowest card. */}
      <div aria-hidden className="flex h-16 flex-wrap content-end gap-0.5 overflow-hidden">
        {Array.from({ length: squares }, (_, i) => (
          <span key={i} className="size-1.5" style={{ backgroundColor: swatches[(i * 7) % swatches.length] }} />
        ))}
      </div>
      <figcaption className="mt-2 text-xs text-faint">Each square is {PER_SQUARE} images.</figcaption>
    </figure>
  );
}

export function PlanCards({
  paymentsEnabled,
  swatches = [],
  clips = false,
}: {
  paymentsEnabled: boolean;
  swatches?: string[];
  /** Whether clips are sold: each plan then says what its credit makes in Cinema clips too. */
  clips?: boolean;
}) {
  const [annual, setAnnual] = useState(true);
  const fast = modeById(DEFAULT_MODE)!;
  const cinema = videoModeById("cinema")!;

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

              <PlanWall images={images} swatches={swatches} />

              <ul className="mt-6 space-y-2.5 text-sm">
                {[
                  <>
                    <Counter value={images} format="integer" /> {fast.label} images every month
                  </>,
                  <>
                    <Price usd={microsToUsd(effectivePriceMicros(plan, fast))} /> an image, against{" "}
                    <Price usd={microsToUsd(fast.priceMicros)} /> pay as you go
                  </>,
                  ...(clips
                    ? [
                        <>
                          Or {Math.floor(plan.creditMicros / cinema.priceMicros).toLocaleString("en-US")} {cinema.label} clips, from the
                          same credit
                        </>,
                      ]
                    : []),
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
