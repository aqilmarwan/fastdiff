/**
 * Money: the price tag, the inline price and the receipt.
 *
 * Mint (`--color-price`) is reserved for money and nothing else wears it, so
 * every figure a customer pays or saves reads as money at a glance. The receipt
 * is the brand's signature: proof of "cheapest" on every image, rather than a
 * claim on the homepage.
 *
 * Every number shown here is passed in by the caller from the ledger, the
 * measured metrics or lib/pricing/market.ts. None is computed or estimated
 * here, and a saving is shown only when the caller has one -- see
 * savingAgainstMarket, which returns null rather than an estimate.
 */

import type { ReactNode } from "react";

import { formatDay, formatPercent, formatSeconds, formatUsd } from "@/lib/pricing/format";
import type { Saving } from "@/lib/pricing/market";

/** A price as a tag: on image tiles, plan cards, anywhere money is the point. */
export function PriceTag({ usd, className = "" }: { usd: number; className?: string }) {
  return (
    <span
      className={`inline-flex items-center bg-price px-1.5 py-0.5 text-xs font-semibold tabular-nums text-on-price ${className}`}
    >
      {formatUsd(usd)}
    </span>
  );
}

/** A price inside a sentence or a row: mint text, tabular figures. */
export function Price({ usd, className = "" }: { usd: number; className?: string }) {
  return <span className={`tabular-nums text-price ${className}`}>{formatUsd(usd)}</span>;
}

/** The compact receipt for a grid tile or a list row: time and price. */
export function ReceiptChip({ usd, seconds }: { usd: number; seconds: number }) {
  return (
    <span className="inline-flex items-center gap-2 border border-line-strong bg-ink/80 px-2 py-0.5 text-xs tabular-nums text-fg">
      {formatSeconds(seconds)}
      <Price usd={usd} />
    </span>
  );
}

export type ReceiptLine = { label: string; value: ReactNode };

/**
 * The full receipt: one enormous number, the fine print beneath.
 *
 * The headline is the saving when there is an honest one, and what was paid
 * when there is not. A receipt without a fresh market reference does not get a
 * guessed saving: it says why it shows none.
 */
export function Receipt({
  paidUsd,
  seconds,
  images,
  lines = [],
  saving,
  note,
}: {
  paidUsd: number;
  seconds: number;
  images: number;
  /** Extra rows, e.g. model and mode. Paid, time and images are always shown. */
  lines?: ReceiptLine[];
  saving: Saving | null;
  /** Replaces the footnote, e.g. on a free image, where the useful line is what it would have cost. */
  note?: ReactNode;
}) {
  const rows: ReceiptLine[] = [
    ...lines,
    { label: "Images", value: images.toLocaleString("en-US") },
    { label: "Time", value: formatSeconds(seconds) },
    // When the headline is already what was paid, a "Paid" row only repeats it.
    ...(saving ? [{ label: "Paid", value: formatUsd(paidUsd) }] : []),
  ];

  return (
    <section aria-label="Receipt" className="bg-price p-6 text-on-price">
      <p className="text-xs font-semibold uppercase tracking-[0.12em]">{saving ? "You saved" : "You paid"}</p>
      {/* A percentage is two or three glyphs; a price like $0.0009 is seven, and at
          the percentage's size it runs out of the panel. */}
      <p className={`display mt-2 tabular-nums ${saving || paidUsd === 0 ? "text-7xl" : "text-5xl"}`}>
        {saving ? formatPercent(saving.fraction) : formatUsd(paidUsd)}
      </p>

      <dl className="mt-6 grid grid-cols-[repeat(auto-fit,minmax(4rem,1fr))] gap-x-3 gap-y-4 border-t border-current pt-4 text-sm">
        {rows.map(({ label, value }) => (
          <div key={label}>
            <dt className="opacity-80">{label}</dt>
            <dd className="font-semibold tabular-nums">{value}</dd>
          </div>
        ))}
      </dl>

      <p className="mt-4 text-xs leading-relaxed opacity-80">
        {note ? (
          note
        ) : saving ? (
          <>
            {formatUsd(saving.usd)} less per image than {saving.reference.price.competitor} at{" "}
            {formatUsd(saving.reference.usd)}, the cheapest comparable price we found (checked{" "}
            {formatDay(saving.reference.price.verifiedOn)}).
          </>
        ) : (
          "No current market price to compare against, so no saving is claimed."
        )}
      </p>
    </section>
  );
}
