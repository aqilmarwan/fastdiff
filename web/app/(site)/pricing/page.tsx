import type { Metadata } from "next";

import { ClipPrices } from "@/components/marketing/ClipPrices";
import { PlanCards } from "@/components/marketing/PlanCards";
import { allMedia } from "@/lib/media";
import { Container } from "@/components/site/Container";
import { FOCUS_RING, LinkButton, Price } from "@/components/ui";
import { BRAND } from "@/lib/brand";
import { paymentsEnabled } from "@/lib/billing/stripe";
import { compareModes } from "@/lib/pricing/compare";
import { API, FREE, UPSCALE_PRICE_MICROS, microsToUsd } from "@/lib/pricing/config";
import { formatDay, formatPercent, formatUsd } from "@/lib/pricing/format";
import { modeCards } from "@/lib/studio/modes";
import { videoMarketed } from "@/lib/video/service";

export const metadata: Metadata = {
  title: "Pricing",
  description: `Fractions of a cent an image, with a receipt for every one. Pay as you go, or save with a plan.`,
};

export const revalidate = 3600;

/** Clips, once they are sold (docs/video-launch-prompt.md, 5.1): never "free video". */
const CLIP_FAQ: { q: string; a: React.ReactNode }[] = [
  {
    q: "What does a clip cost?",
    a: "The price of its mode, per five-second clip, on the button before you press it and on the receipt after. Clips come from the same credit as images.",
  },
  {
    q: "Are clips free to try?",
    a: "Clips are for signed-in accounts and paid from credit. The welcome credit covers your first ones, up to two a day until you top up.",
  },
];

const FAQ: { q: string; a: React.ReactNode }[] = [
  {
    q: "What does an image cost?",
    a: "The price of its mode, shown on the button before you press it and on the receipt after. Plans buy credit at a discount; the price per image does not change.",
  },
  {
    q: "Do failed images cost anything?",
    a: "No. A generation that fails or is canceled is refunded in full, automatically, and the refund shows on your receipt history.",
  },
  {
    q: "Can I use the images commercially?",
    a: "Yes. We only sell models whose licences allow it, and every model page names its licence.",
  },
  {
    q: "How is it this cheap?",
    a: "The same open models, compiled into faster engines and run on workhorse GPUs, with prices set from what an image actually costs us. The comparisons on this page name every competitor and the date we checked their price.",
  },
  {
    q: "Is the API priced differently?",
    a: `No. The same per-image prices, from the same credit. Top up from $${API.minTopUpUsd}.`,
  },
];

/** Upscale 2x is bought per image, like a mode, though it makes nothing new (decision 23). */
const UPSCALE_PITCH = "Any image you made, at twice the size, sharpened by a super-resolution model.";

export default function PricingPage() {
  const video = videoMarketed();
  const faq = video ? [FAQ[0], ...CLIP_FAQ, ...FAQ.slice(1)] : FAQ;
  const comparisons = compareModes();
  const cards = modeCards();
  const checked = comparisons.flatMap((c) => c.market).map((row) => row.price.verifiedOn).sort()[0];

  return (
    <Container>
      <div className="pt-20 pb-16 sm:pt-28">
        <h1 className="display max-w-5xl text-5xl sm:text-7xl lg:text-8xl">Fractions of a cent. Every image.</h1>
        <p className="mt-8 max-w-2xl text-lg text-muted">
          {video
            ? "Pay as you go, or save with a plan. Images are priced per 1024 × 1024 image and clips per five-second clip, each with a receipt."
            : "Pay as you go, or save with a plan. Every price is per 1024 × 1024 image, and every image comes with a receipt."}
        </p>
      </div>

      {/* ------------------------------------------------------- per image */}
      <section aria-labelledby="per-image">
        <h2 id="per-image" className="mb-6 text-xs font-medium uppercase tracking-[0.14em] text-faint">
          Per image
        </h2>
        {/* Phones: one mode per row, its price beside its name. A four-column table
            there scrolled sideways and hid the prices behind the fold. */}
        <ul className="border-t border-line sm:hidden">
          {comparisons.map(({ mode, saving }) => (
            <li key={mode.id} className="border-b border-line py-5">
              <div className="flex items-baseline justify-between gap-4">
                <span className="display text-2xl">{mode.label}</span>
                <Price usd={microsToUsd(mode.priceMicros)} className="text-xl font-semibold" />
              </div>
              <p className="mt-1 text-sm text-muted">{cards.find((c) => c.id === mode.id)?.pitch}</p>
              <p className="mt-2 text-xs text-faint">
                {saving ? (
                  <>
                    Cheapest elsewhere <span className="tabular-nums text-fg">{formatUsd(saving.reference.usd)}</span> (
                    {saving.reference.price.competitor}) · you save{" "}
                    <span className="tabular-nums text-price">{formatPercent(saving.fraction)}</span>
                  </>
                ) : (
                  "No current market price to compare against."
                )}
              </p>
            </li>
          ))}
          <li className="border-b border-line py-5">
            <div className="flex items-baseline justify-between gap-4">
              <span className="display text-2xl">Upscale 2x</span>
              <Price usd={microsToUsd(UPSCALE_PRICE_MICROS)} className="text-xl font-semibold" />
            </div>
            <p className="mt-1 text-sm text-muted">{UPSCALE_PITCH}</p>
          </li>
        </ul>
        <div className="hidden sm:block">
          <table className="w-full border-collapse text-left">
            <thead>
              <tr className="border-b border-line text-xs uppercase tracking-[0.12em] text-faint">
                <th scope="col" className="py-3 font-medium">Mode</th>
                <th scope="col" className="py-3 text-right font-medium">Price</th>
                <th scope="col" className="py-3 text-right font-medium">Cheapest elsewhere</th>
                <th scope="col" className="py-3 text-right font-medium">You save</th>
              </tr>
            </thead>
            <tbody>
              {comparisons.map(({ mode, saving }) => {
                const modeCard = cards.find((c) => c.id === mode.id);
                return (
                  <tr key={mode.id} className="border-b border-line align-top">
                    <th scope="row" className="py-5 pr-6 font-normal">
                      <span className="display text-2xl">{mode.label}</span>
                      <span className="mt-1 block text-sm text-muted">{modeCard?.pitch}</span>
                    </th>
                    <td className="py-5 text-right">
                      <Price usd={microsToUsd(mode.priceMicros)} className="text-xl font-semibold" />
                    </td>
                    <td className="py-5 text-right text-sm text-muted">
                      {saving ? (
                        <>
                          <span className="tabular-nums text-fg">{formatUsd(saving.reference.usd)}</span>
                          <span className="block text-xs">{saving.reference.price.competitor}</span>
                        </>
                      ) : (
                        "n/a"
                      )}
                    </td>
                    <td className="py-5 text-right text-lg tabular-nums text-price">
                      {saving ? formatPercent(saving.fraction) : "n/a"}
                    </td>
                  </tr>
                );
              })}
              <tr className="border-b border-line align-top">
                <th scope="row" className="py-5 pr-6 font-normal">
                  <span className="display text-2xl">Upscale 2x</span>
                  <span className="mt-1 block text-sm text-muted">{UPSCALE_PITCH}</span>
                </th>
                <td className="py-5 text-right">
                  <Price usd={microsToUsd(UPSCALE_PRICE_MICROS)} className="text-xl font-semibold" />
                </td>
                <td className="py-5 text-right text-sm text-muted">n/a</td>
                <td className="py-5 text-right text-lg text-muted">n/a</td>
              </tr>
            </tbody>
          </table>
        </div>
        {checked ? (
          <p className="mt-4 text-xs leading-relaxed text-faint">
            Competitor prices from their public pricing pages, checked {formatDay(checked)} and normalised to the same
            image. Sources:{" "}
            {[...new Map(comparisons.flatMap((c) => c.market).map((row) => [row.price.source, row.price])).values()].map(
              (price, index, all) => (
                <span key={price.source}>
                  <a href={price.source} target="_blank" rel="noreferrer" className={`underline underline-offset-2 hover:text-muted ${FOCUS_RING}`}>
                    {price.competitor}
                  </a>
                  {index < all.length - 1 ? ", " : "."}
                </span>
              ),
            )}
          </p>
        ) : null}
      </section>

      {/* -------------------------------------------------------- per clip */}
      {video ? (
        <section aria-labelledby="per-clip" className="pt-section">
          <h2 id="per-clip" className="mb-6 text-xs font-medium uppercase tracking-[0.14em] text-faint">
            Per clip
          </h2>
          <ClipPrices />
        </section>
      ) : null}

      {/* ----------------------------------------------------------- plans */}
      <section aria-labelledby="plans" className="pt-section">
        <h2 id="plans" className="display mb-3 text-5xl">
          Plans
        </h2>
        <p className="mb-8 max-w-2xl text-muted">
          A plan buys more credit than it costs, and puts you further up the queue when the GPUs are busy.
        </p>
        <PlanCards paymentsEnabled={paymentsEnabled()} clips={video} swatches={allMedia().flatMap((item) => (item.swatch ? [item.swatch] : []))} />
      </section>

      {/* ------------------------------------------------- free and the API */}
      <section className="pt-section grid gap-4 md:grid-cols-2">
        <div className="border border-line p-6">
          <h2 className="display text-3xl">Free</h2>
          <ul className="mt-5 space-y-2 text-muted">
            <li>
              <span className="text-fg">{FREE.anonymousDailyImages} images a day</span> with no account.
            </li>
            <li>
              <span className="text-fg">{FREE.signupImages} images</span> when you sign up, and the ones you already made
              come with you.
            </li>
          </ul>
          <LinkButton href="/studio" variant="primary" size="lg" className="mt-6">
            Open the studio
          </LinkButton>
        </div>
        <div className="border border-line p-6">
          <h2 className="display text-3xl">Pay as you go</h2>
          <ul className="mt-5 space-y-2 text-muted">
            <li>
              The same per-image prices, for the studio and the {BRAND.name} API alike, from one balance.
            </li>
            <li>
              Top up from <span className="text-fg">${API.minTopUpUsd}</span>. Failed images are refunded automatically.
            </li>
          </ul>
          <LinkButton href="/docs/getting-started" variant="secondary" size="lg" className="mt-6">
            Read the API quickstart
          </LinkButton>
        </div>
      </section>

      {/* ------------------------------------------------------------- faq */}
      <section aria-labelledby="faq" className="pt-section">
        <h2 id="faq" className="display mb-8 text-5xl">
          Questions
        </h2>
        <dl className="max-w-3xl divide-y divide-line border-y border-line">
          {faq.map((item) => (
            <div key={item.q} className="py-5">
              <dt className="text-lg text-fg">{item.q}</dt>
              <dd className="mt-2 text-muted">{item.a}</dd>
            </div>
          ))}
        </dl>
      </section>
    </Container>
  );
}
