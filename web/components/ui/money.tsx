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

import { formatClipUsd, formatDay, formatPercent, formatSeconds, formatUsd } from "@/lib/pricing/format";
import type { Saving } from "@/lib/pricing/market";

/** What a price is for: images keep four places so they line up; clips are in cents. */
type Unit = "image" | "clip";
const money = (usd: number, unit: Unit) => (unit === "clip" ? formatClipUsd(usd) : formatUsd(usd));

/** A price as a tag: on image tiles, plan cards, anywhere money is the point. */
export function PriceTag({ usd, unit = "image", className = "" }: { usd: number; unit?: Unit; className?: string }) {
  return (
    <span
      className={`inline-flex items-center bg-price px-1.5 py-0.5 text-xs font-semibold tabular-nums text-on-price ${className}`}
    >
      {money(usd, unit)}
    </span>
  );
}

/** A price inside a sentence or a row: mint text, tabular figures. */
export function Price({ usd, unit = "image", className = "" }: { usd: number; unit?: Unit; className?: string }) {
  return <span className={`tabular-nums text-price ${className}`}>{money(usd, unit)}</span>;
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

/** A saving on an image or on a clip: the same shape, against its own market reference. */
type ReceiptSaving = Pick<Saving, "usd" | "fraction"> & {
  reference: { usd: number; price: Pick<Saving["reference"]["price"], "competitor" | "verifiedOn"> };
};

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
  unit = "image",
  lines = [],
  saving,
  note,
}: {
  paidUsd: number;
  seconds: number;
  images: number;
  /** What was made: images, or a clip. */
  unit?: Unit;
  /** Extra rows, e.g. model and mode. Paid, time and images are always shown. */
  lines?: ReceiptLine[];
  saving: ReceiptSaving | null;
  /** Replaces the footnote, e.g. on a free image, where the useful line is what it would have cost. */
  note?: ReactNode;
}) {
  const rows: ReceiptLine[] = [
    ...lines,
    { label: unit === "clip" ? "Clips" : "Images", value: images.toLocaleString("en-US") },
    { label: "Time", value: formatSeconds(seconds) },
    // When the headline is already what was paid, a "Paid" row only repeats it.
    ...(saving ? [{ label: "Paid", value: money(paidUsd, unit) }] : []),
  ];

  return (
    <section aria-label="Receipt" className="bg-price p-6 text-on-price">
      <p className="text-xs font-semibold uppercase tracking-[0.12em]">{saving ? "You saved" : "You paid"}</p>
      {/* A percentage is two or three glyphs; a price like $0.0009 is seven, and at
          the percentage's size it runs out of the panel. */}
      <p className={`display mt-2 tabular-nums ${saving || paidUsd === 0 ? "text-7xl" : "text-5xl"}`}>
        {saving ? formatPercent(saving.fraction) : money(paidUsd, unit)}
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
            {money(saving.usd, unit)} less per {unit} than {saving.reference.price.competitor} at{" "}
            {money(saving.reference.usd, unit)}, the cheapest comparable price we found (checked{" "}
            {formatDay(saving.reference.price.verifiedOn)}).
          </>
        ) : (
          "No current market price to compare against, so no saving is claimed."
        )}
      </p>
    </section>
  );
}
