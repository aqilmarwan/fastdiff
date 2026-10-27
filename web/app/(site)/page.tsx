import type { Metadata } from "next";
import Link from "next/link";

import { CodeBlock } from "@/components/docs/CodeBlock";
import { DollarRiver } from "@/components/marketing/DollarRiver";
import { HowItsCheaper } from "@/components/marketing/HowItsCheaper";
import { PromptBox } from "@/components/marketing/PromptBox";
import { Reimagined } from "@/components/marketing/Reimagined";
import { Stage } from "@/components/marketing/Stage";
import { Feed, MotionMedia, Poster } from "@/components/media";
import { Container } from "@/components/site/Container";
import { FOCUS_RING, LinkButton, Price, PriceTag } from "@/components/ui";
import { BRAND } from "@/lib/brand";
import { compareModes, savingForImage } from "@/lib/pricing/compare";
import { DEFAULT_MODE, FREE, PLANS, effectivePriceMicros, imagesPerMonth, microsToUsd, modeById } from "@/lib/pricing/config";
import { formatClipUsd, formatDay, formatPercent, formatSeconds, formatUsd } from "@/lib/pricing/format";
import { CATEGORIES, allMedia, byCategory, clipsForShots, generationMicros, mediaById, originalOf, stageShots, type MediaItem } from "@/lib/media";
import { VIDEO_MODES } from "@/lib/pricing/video";
import { modeCards } from "@/lib/studio/modes";
import { presetById } from "@/lib/video/presets";
import { videoMarketed } from "@/lib/video/service";

export const metadata: Metadata = videoMarketed()
  ? {
      title: { absolute: `${BRAND.name} - images and video, priced in cents` },
      description: `Images for a fraction of a cent and five-second clips for cents, each with a receipt. Your first ${FREE.anonymousDailyImages} images are free, no account needed.`,
    }
  : {
      title: { absolute: `${BRAND.name} - the cheapest image you'll make today` },
      description: `Make images for a fraction of a cent each, with a receipt for every one. Your first ${FREE.anonymousDailyImages} are free, no account needed.`,
    };

/** Prices and the market move on redeploy and re-verification, not per request. */
export const revalidate = 3600;

/**
 * Reimagined gags (docs/frontend-rebuild-prompt.md, 18.14), each one SDXL
 * draws in the default mode (docs/media/reimagined/lab.md), so a starter
 * lands as its tile does.
 */
const STARTERS = [
  { label: "Napoleon on an e-scooter", prompt: "Napoleon Bonaparte in his black bicorne hat and dark military coat, riding an electric kick scooter down an empty Paris street at blue hour, cobalt-blue headlight, wet cobblestones, 35mm, deep black shadows, muted palette, 35mm film grain" },
  { label: "The Thinker doing laundry", prompt: "Rodin's bronze statue The Thinker, chin resting on his hand, seated on a bench in an empty laundromat at night, watching one washing machine spin, cold fluorescent light, one mint green machine door, centered, 35mm, deep black shadows, muted palette, 35mm film grain" },
  { label: "Beethoven on the decks", prompt: "Ludwig van Beethoven with wild swept grey hair, stern frown, dark coat and white cravat, DJing in a nightclub booth, hands on the mixer, cobalt-blue stage light through haze, crowd silhouettes, 35mm, deep black shadows, muted palette, 35mm film grain" },
];

const studioLink = (prompt: string) => `/studio?${new URLSearchParams({ prompt, go: "1" })}`;

function SectionHead({ kicker, title, children }: { kicker: string; title: string; children?: React.ReactNode }) {
  return (
    <div className="mb-10 max-w-3xl">
      <p className="text-xs font-medium uppercase tracking-[0.14em] text-faint">{kicker}</p>
      <h2 className="display mt-3 text-4xl sm:text-5xl">{title}</h2>
      {children ? <p className="mt-4 text-lg text-muted">{children}</p> : null}
    </div>
  );
}

/** The four moves the home page shows (docs/video-launch-prompt.md, 7.1); /video has all of them. */
const HOME_PRESETS = ["push-in", "orbit", "crane-up", "locked"] as const;

/** The Reimagined strip (18.15): the strongest likenesses, beside their originals. */
const REIMAGINED = ["e13", "e18", "e6", "e16"];

/** "Four ways to make it": the section counts the modes there are, not the ones there were. */
const COUNT_WORDS: Record<number, string> = { 2: "Two", 3: "Three", 4: "Four", 5: "Five", 6: "Six" };

export default function HomePage() {
  // Clips, once everyone signed in can make them (lib/video/service.ts): until then the page is as it was.
  const video = videoMarketed();
  const cheapestClip = Math.min(...VIDEO_MODES.map((mode) => mode.priceMicros));
  const fast = modeById(DEFAULT_MODE)!;
  const comparisons = compareModes();
  const fastComparison = comparisons.find((c) => c.mode.id === fast.id)!;
  const cards = modeCards();
  const cheapestPlan = PLANS[0];
  // The living feed: every rendered item of each kind, motion first where there is any.
  const motion = allMedia().filter((item) => item.kind === "seed-loop" || item.kind === "concept-morph");
  const clipFeed = video ? clipsForShots(["VD1", "VD2", "VD3", "VD4", "VD5", "VD6", "VD7", "VD8", "VD9"]) : [];
  const feed = [
    // Video first among the tabs once there are clips to show (7.1).
    { id: "video", label: "Video", items: clipFeed },
    ...CATEGORIES.map((category) => ({ id: category.id, label: category.label, items: byCategory(category.id, 24) })),
    { id: "motion", label: "Motion", items: motion },
  ].filter((tab) => tab.items.length > 0);
  const river = [...byCategory("photoreal", 9), ...byCategory("product", 9)];
  // The scroll story's evidence, as it is rendered (section 18.5 A and B); stills until then.
  const stageResolve = allMedia().find((item) => item.kind === "resolve" && item.filmstrip?.length) ?? null;
  const fastPair = allMedia().filter((item) => item.category === "compare");
  const comparePair = fastPair.length >= 2 ? ([fastPair[0], fastPair[1]] as [MediaItem, MediaItem]) : null;
  const storyStill = mediaById("e10") ?? byCategory("photoreal", 1)[0] ?? null;
  const reimagined = REIMAGINED.flatMap((id) => {
    const item = mediaById(id);
    const original = item && originalOf(item);
    return item && original ? [{ item, original }] : [];
  });

  // "Make it move": a still and the clip it became, and four camera moves, each its loop once rendered.
  const animated = video
    ? clipsForShots(["VC1", "VC3"]).flatMap((clip) => {
        const still = clip.shot?.source ? mediaById(clip.shot.source) : undefined;
        return still ? [{ clip, still }] : [];
      })[0] ?? null
    : null;
  const presetLoops = new Map(clipsForShots(HOME_PRESETS.map((id) => `VB-${id}`)).map((item) => [item.shot?.preset, item]));
  const headline = video ? <>Images and video, priced in cents.</> : <>The cheapest image you&apos;ll make today.</>;
  const lede = video
    ? `Same open models on smarter engines and cheaper GPUs. Images for a fraction of a cent, five-second clips from ${formatClipUsd(microsToUsd(cheapestClip))}, every one with a receipt.`
    : null;

  const stage = stageShots();
  const stageSaving = stage.length
    ? savingForImage(stage[0].wide.mode, stage[0].wide.steps, generationMicros(stage[0].wide))
    : null;
  const starters = (
    <>
      Or try{" "}
      {STARTERS.map((starter, index) => (
        <span key={starter.label}>
          <Link href={studioLink(starter.prompt)} className={`text-fg underline underline-offset-4 hover:text-link ${FOCUS_RING}`}>
            {starter.label}
          </Link>
          {index < STARTERS.length - 2 ? ", " : index === STARTERS.length - 2 ? " or " : "."}
        </span>
      ))}
    </>
  );

  return (
    <>
      {stage.length > 0 ? (
        // The signature moment, full bleed (8.1, 17.4), once the stage is rendered.
        <Stage
          shots={stage}
          modeLabel={modeById(stage[0].wide.mode)?.label ?? ""}
          saving={
            stageSaving
              ? `${formatPercent(stageSaving.fraction)} under the cheapest price we found elsewhere (${stageSaving.reference.price.competitor}).`
              : null
          }
          headline={headline}
          lede={lede ?? `Same open models on smarter engines and cheaper GPUs. Every image comes with a receipt, and your first ${FREE.anonymousDailyImages} are free.`}
          cta={`Generate ${FREE.anonymousDailyImages} free`}
          starters={starters}
          video={video}
        />
      ) : null}
      {/* -------------------------------------------------------------- hero */}
      {stage.length === 0 ? (
        <section className="border-b border-line">
          <Container>
            <div className="pt-16 pb-20 sm:pt-24">
              {/* Headline, form and demo side by side, so all three are in the
                  first screen on a laptop; on phones they stack in that order.
                  Sized down on phones, where 8xl expanded type is wider than the
                  screen. */}
              <div className="grid gap-12 lg:grid-cols-[1.15fr_1fr] lg:items-center">
                <div>
                  <h1 className="display text-5xl sm:text-7xl">{headline}</h1>
                  <p className="mt-8 max-w-xl text-lg text-muted">
                    {lede ??
                      `Same open models on smarter engines and cheaper GPUs. Every image comes with a receipt, and your first ${FREE.anonymousDailyImages} are free. No account needed.`}
                  </p>

                  {/* A plain form: works before any JavaScript arrives, and lands in
                      the studio already generating. */}
                  <div className="max-w-2xl">
                    <PromptBox
                      cta={`Generate ${FREE.anonymousDailyImages} free`}
                      video={video}
                      placeholder="Describe an image…"
                      inputClassName="h-14 w-full border border-control bg-ink-2 px-4 text-lg text-fg placeholder:text-faint focus:border-fg focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-link"
                    />
                  </div>
                  <p className="mt-4 text-sm text-muted">{starters}</p>
                </div>

                {/* Where the media is not hosted: the price, as big as the promise. */}
                <div className="bg-price p-8 text-on-price">
                  <p className="text-xs font-semibold uppercase tracking-[0.14em]">One {fast.label} image</p>
                  <p className="display mt-3 text-6xl tabular-nums sm:text-8xl">{formatUsd(microsToUsd(fast.priceMicros))}</p>
                  {fastComparison.saving ? (
                    <p className="mt-5 text-sm leading-relaxed">
                      {formatPercent(fastComparison.saving.fraction)} under the cheapest price we found elsewhere (
                      {fastComparison.saving.reference.price.competitor},{" "}
                      {formatUsd(fastComparison.saving.reference.usd)}).
                    </p>
                  ) : null}
                </div>
              </div>
            </div>
          </Container>
        </section>
      ) : null}

      <Container>
        {/* ----------------------------------------------------- reimagined */}
        {reimagined.length > 0 ? (
          <section className="pt-section">
            <SectionHead kicker="Reimagined" title="Famous faces, wrong places.">
              Each one rebuilt in words from a public-domain original, then made by our models from the prompt alone. Drag
              to compare, or make your own.
            </SectionHead>
            <Reimagined pairs={reimagined} />
          </section>
        ) : null}

        {/* ------------------------------------------------------ the proof */}
        {fastComparison.market.length > 0 ? (
          <section className="pt-section">
            <SectionHead kicker="The receipt" title="Same image, elsewhere.">
              {/* One string: a line break after an {expression} makes the JSX
                  compiler drop the space that follows it ("30steps"). */}
              {`A 1024 × 1024 SDXL image at ${fast.steps} steps, priced by each provider's own published rates.`}
            </SectionHead>
            <table className="w-full max-w-3xl border-collapse text-left">
              <thead>
                <tr className="border-b border-line text-xs uppercase tracking-[0.12em] text-faint">
                  <th scope="col" className="py-3 font-medium">Provider</th>
                  <th scope="col" className="py-3 text-right font-medium">Per image</th>
                </tr>
              </thead>
              <tbody>
                <tr className="border-b border-line">
                  <th scope="row" className="py-4 font-semibold text-fg">
                    {BRAND.name} {fast.label}
                  </th>
                  <td className="py-4 text-right">
                    <PriceTag usd={microsToUsd(fast.priceMicros)} className="text-sm" />
                  </td>
                </tr>
                {fastComparison.market.map((row) => (
                  <tr key={row.price.competitor} className="border-b border-line">
                    <th scope="row" className="py-4 font-normal text-muted">
                      <a href={row.price.source} target="_blank" rel="noreferrer" className={`underline-offset-4 hover:underline ${FOCUS_RING}`}>
                        {row.price.competitor}
                      </a>{" "}
                      <span className="text-xs text-faint">{row.price.product}</span>
                    </th>
                    <td className="py-4 text-right tabular-nums text-fg">{formatUsd(row.usd)}</td>
                  </tr>
                ))}
              </tbody>
            </table>
            <p className="mt-4 max-w-3xl text-xs leading-relaxed text-faint">
              Prices from each provider&apos;s public pricing page, checked{" "}
              {formatDay(fastComparison.market[0].price.verifiedOn)}, normalised to one 1024 × 1024 image the way each
              one bills it. We drop any figure we have not re-checked in 30 days rather than show a stale one.
            </p>
          </section>
        ) : null}

        {/* --------------------------------------------------- make it move */}
        {video ? (
          <section className="pt-section">
            <SectionHead kicker="Make it move" title="Any image, one click from a clip.">
              {`Five seconds from a prompt or from any image you make, from ${formatClipUsd(microsToUsd(cheapestClip))} a clip, with the camera moves by name.`}
            </SectionHead>
            <div className={`grid gap-8 ${animated ? "lg:grid-cols-2" : ""}`}>
              {animated ? (
                <div className="grid grid-cols-2 gap-3">
                  <figure>
                    <div className="overflow-hidden bg-panel" style={{ aspectRatio: animated.still.aspect.replace(":", " / ") }}>
                      <Poster item={animated.still} sizes="(min-width: 1024px) 25vw, 50vw" alt={animated.still.prompts[0]} className="size-full" />
                    </div>
                    <figcaption className="mt-2 text-xs text-faint">The still · {formatUsd(microsToUsd(animated.still.priceMicros))}</figcaption>
                  </figure>
                  <figure>
                    <div className="overflow-hidden bg-panel" style={{ aspectRatio: animated.clip.aspect.replace(":", " / ") }}>
                      <MotionMedia item={animated.clip} sizes="(min-width: 1024px) 25vw, 50vw" alt={animated.clip.prompts[0]} className="size-full" />
                    </div>
                    <figcaption className="mt-2 text-xs text-faint">The clip it became · {formatClipUsd(microsToUsd(animated.clip.priceMicros))}</figcaption>
                  </figure>
                </div>
              ) : null}
              <div>
                <ul className={`grid gap-3 ${animated ? "grid-cols-2" : "grid-cols-2 lg:grid-cols-4"}`}>
                  {HOME_PRESETS.map((id) => {
                    const preset = presetById(id)!;
                    const loop = presetLoops.get(id);
                    return (
                      <li key={id}>
                        <Link
                          href={`/studio?${new URLSearchParams({ tab: "video", preset: id })}`}
                          className={`group block border border-line transition hover:border-line-strong ${FOCUS_RING}`}
                        >
                          {loop ? (
                            <div className="overflow-hidden bg-panel" style={{ aspectRatio: loop.aspect.replace(":", " / ") }}>
                              <MotionMedia item={loop} sizes="(min-width: 1024px) 25vw, 50vw" alt="" className="size-full" />
                            </div>
                          ) : null}
                          <span className="block p-4">
                            <span className="display block text-2xl">{preset.name}</span>
                            <span className="mt-1 block text-sm text-muted group-hover:text-fg">{preset.line}</span>
                          </span>
                        </Link>
                      </li>
                    );
                  })}
                </ul>
                <div className="mt-6 flex flex-wrap gap-3">
                  <LinkButton href="/studio?tab=video" variant="primary" size="lg">
                    Make a clip
                  </LinkButton>
                  <LinkButton href="/video#presets" variant="secondary" size="lg">
                    All camera moves
                  </LinkButton>
                </div>
              </div>
            </div>
          </section>
        ) : null}

        {/* ----------------------------------------------------------- feed */}
        {feed.length > 0 ? (
          <section className="pt-section">
            <SectionHead kicker="Made here" title="Every one of these has a receipt.">
              Real images from the models we sell, each with what it cost to make. Pick one to make your own.
            </SectionHead>
            <Feed tabs={feed} />
          </section>
        ) : null}

        {/* ------------------------------------------------ what $1 makes */}
        {river.length > 0 ? (
          <section className="pt-section">
            <DollarRiver items={river} perDollar={Math.floor(1_000_000 / fast.priceMicros)} modeLabel={fast.label} />
          </section>
        ) : null}

        {/* ---------------------------------------------------------- modes */}
        <section className="pt-section">
          <SectionHead
            kicker={`${COUNT_WORDS[cards.length + (video ? VIDEO_MODES.length : 0)] ?? cards.length} ways to make it`}
            title="Pick the mode. See the price first."
          >
            {video
              ? "Every image and every clip shows what it costs before you make it, and what it cost after."
              : "Every image shows what it costs before you make it, and what it cost after."}
          </SectionHead>
          {/* Two by two on tablets, one row on desktops: no mode left alone on a line. */}
          <div className="grid gap-4 sm:grid-cols-2 lg:grid-cols-4">
            {cards.map((card) => (
              <div key={card.id} className="flex flex-col border border-line p-6">
                <div className="flex items-baseline justify-between">
                  <h3 className="display text-3xl">{card.label}</h3>
                  <Price usd={microsToUsd(card.priceMicros)} className="text-lg font-semibold" />
                </div>
                <p className="mt-4 text-muted">{card.pitch}</p>
                {card.seconds ? <p className="mt-2 text-sm text-faint">About {formatSeconds(card.seconds)} an image</p> : null}
              </div>
            ))}
          </div>
          {/* Video below images, one row each (7.1): two clip modes, half the width of four. */}
          {video ? (
            <div className="mt-4 grid gap-4 sm:grid-cols-2">
              {VIDEO_MODES.map((mode) => (
                <div key={mode.id} className="flex flex-col border border-line p-6">
                  <div className="flex items-baseline justify-between">
                    <h3 className="display text-3xl">{mode.label}</h3>
                    <Price usd={microsToUsd(mode.priceMicros)} unit="clip" className="text-lg font-semibold" />
                  </div>
                  <p className="mt-4 text-muted">{mode.pitch}</p>
                  <p className="mt-2 text-sm text-faint">
                    {mode.model} · about {formatSeconds(mode.renderSeconds)} a five-second clip
                  </p>
                </div>
              ))}
            </div>
          ) : null}
        </section>

        {/* -------------------------------------------- how it's this cheap */}
        {/* Its chapters show media, so it waits for a still: where nothing is
            hosted (lib/media/origin.ts), there is none. */}
        {storyStill ? (
          <section className="pt-section">
            <SectionHead kicker="How it is this cheap" title="No magic. Better engineering." />
            <HowItsCheaper
              resolve={stageResolve}
              pair={comparePair}
              still={storyStill}
              models={[{ name: "SDXL 1.0", licence: "CreativeML OpenRAIL++-M" }]}
              costs={[
                { label: `${BRAND.name} ${fast.label}`, usd: microsToUsd(fast.priceMicros) * 1000, ours: true },
                ...fastComparison.market.map((row) => ({
                  label: row.price.competitor,
                  usd: row.usd * 1000,
                  ours: false,
                  source: row.price.source,
                })),
              ]}
            />
          </section>
        ) : null}

        {/* ---------------------------------------------------------- plans */}
        <section className="pt-section">
          <SectionHead kicker="Plans" title={`From $${cheapestPlan.monthlyUsd} a month.`}>
            Or pay as you go. A plan buys more credit than it costs, so images get cheaper the more you make.
          </SectionHead>
          <div className="grid gap-4 md:grid-cols-3">
            {PLANS.map((plan) => (
              <div
                key={plan.id}
                className={`border p-6 ${plan.recommended ? "border-primary bg-primary/10" : "border-line"}`}
              >
                <div className="flex items-baseline justify-between">
                  <h3 className="text-lg text-fg">{plan.label}</h3>
                  <p className="tabular-nums text-fg">${plan.monthlyUsd}/mo</p>
                </div>
                <p className="mt-4 text-sm text-muted">
                  {imagesPerMonth(plan, fast).toLocaleString("en-US")} {fast.label} images a month
                </p>
                <p className="mt-1 text-sm">
                  <Price usd={microsToUsd(effectivePriceMicros(plan, fast))} /> an image
                </p>
              </div>
            ))}
          </div>
          <LinkButton href="/pricing" variant="secondary" size="lg" className="mt-8">
            See pricing
          </LinkButton>
        </section>

        {/* ------------------------------------------------------ developers */}
        <section className="pt-section">
          <div className="grid gap-10 lg:grid-cols-2 lg:items-center">
            <div>
              <SectionHead kicker="For developers" title="Same images, over an API.">
                One request, the same prices, and the measured latency on every response. Credit is shared with the studio.
              </SectionHead>
              <LinkButton href="/docs/getting-started" variant="secondary" size="lg">
                Read the quickstart
              </LinkButton>
            </div>
            <CodeBlock
              label="POST /v1/generations"
              code={`curl -X POST ${BRAND.origin}/v1/generations \\
  -H "Authorization: Bearer $${BRAND.apiKeyEnv}" \\
  -d '{ "prompt": "a lighthouse at dusk", "variantId": "${fast.variantId}" }'`}
            />
          </div>
        </section>
      </Container>
    </>
  );
}
