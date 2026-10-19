/**
 * What competitors charge, so "cheapest" and "you saved" are claims we can back.
 *
 * Both are comparative advertising, which means each one needs a source a reader
 * could check. So every price here carries the URL it was read from and the day
 * it was read, and the rules below are built to understate our advantage rather
 * than overstate it:
 *
 *   * the reference is the *cheapest* fresh comparable price on the market, not
 *     an average and never the most expensive;
 *   * where a competitor's billing is ambiguous, the entry assumes the reading
 *     that makes them cheaper (Together's per-megapixel rounding, for one);
 *   * a price older than MAX_AGE_DAYS stops counting, and when nothing fresh is
 *     left there is no claim at all -- null, never an estimate.
 *
 * Re-verify by opening each source and updating `verifiedOn`. Adding a model or a
 * competitor is adding an entry; nothing else needs to change.
 */

/** The model families we sell, keyed the way comparisons need them. */
export type ComparableModel = "sdxl" | "flux1-schnell" | "qwen-image";

export type MarketBilling =
  | { kind: "per_image"; usd: number }
  | { kind: "per_megapixel"; usd: number; rounding: "ceil" | "exact" }
  /** Tiers ascending by `maxSteps`; the last tier may be open-ended (Infinity). */
  | { kind: "per_image_by_steps"; tiers: { maxSteps: number; usd: number }[] };

export type MarketPrice = {
  competitor: string;
  model: ComparableModel;
  /** The competitor's own name for the product, as their page shows it. */
  product: string;
  billing: MarketBilling;
  source: string;
  /** ISO date the price was read off `source`. */
  verifiedOn: string;
  /** Anything a reader needs to judge the comparison. */
  note?: string;
};

/** Past this, a price is assumed stale and drops out of every public claim. */
export const MAX_AGE_DAYS = 30;

export const MARKET_PRICES: MarketPrice[] = [
  {
    competitor: "Together AI",
    model: "sdxl",
    product: "SD XL",
    billing: { kind: "per_megapixel", usd: 0.0019, rounding: "exact" },
    source: "https://www.together.ai/pricing",
    verifiedOn: "2026-10-13",
    note:
      "Priced per megapixel at default steps, which the page does not state for SD XL. " +
      "Rounding is not stated either, so exact is assumed: the cheaper reading.",
  },
  {
    competitor: "Prodia",
    model: "sdxl",
    product: "SDXL (inference.sdxl.txt2img.v1)",
    billing: {
      kind: "per_image_by_steps",
      tiers: [
        { maxSteps: 25, usd: 0.002 },
        { maxSteps: 50, usd: 0.0025 },
        { maxSteps: Infinity, usd: 0.01 },
      ],
    },
    source: "https://docs.prodia.com/reference/pricing/#sdxl",
    verifiedOn: "2026-10-13",
    note: "Resolution does not change the price between 512 and 1536 per side.",
  },
  {
    competitor: "Replicate",
    model: "flux1-schnell",
    product: "black-forest-labs/flux-schnell",
    billing: { kind: "per_image", usd: 0.003 },
    source: "https://replicate.com/pricing",
    verifiedOn: "2026-10-13",
    note:
      "$3.00 per thousand output images. Replicate serves it FP8-quantised by default " +
      "(the go_fast option), so this is a quantised-to-quantised comparison.",
  },
  {
    competitor: "fal",
    model: "flux1-schnell",
    product: "fal-ai/flux/schnell",
    billing: { kind: "per_megapixel", usd: 0.003, rounding: "ceil" },
    source: "https://fal.ai/models/fal-ai/flux/schnell",
    verifiedOn: "2026-10-13",
    note:
      "Billed by rounding up to the nearest megapixel, so a 1024x1024 image " +
      "(1.05 MP) bills as 2 MP.",
  },
  {
    competitor: "Together AI",
    model: "qwen-image",
    product: "Qwen Image",
    billing: { kind: "per_megapixel", usd: 0.0058, rounding: "exact" },
    source: "https://www.together.ai/pricing",
    verifiedOn: "2026-10-13",
    note:
      "Listed separately from Qwen Image 2.0, so taken to be the 1.0 line we serve. " +
      "Rounding not stated; exact assumed.",
  },
];

export type ImageSpec = { width: number; height: number; steps: number };

/** One image's price under a competitor's billing, in USD. */
export function priceFor(billing: MarketBilling, image: ImageSpec): number {
  switch (billing.kind) {
    case "per_image":
      return billing.usd;
    case "per_megapixel": {
      const megapixels = (image.width * image.height) / 1_000_000;
      const billed = billing.rounding === "ceil" ? Math.ceil(megapixels) : megapixels;
      return billing.usd * billed;
    }
    case "per_image_by_steps": {
      const tier = billing.tiers.find((t) => image.steps <= t.maxSteps);
      if (!tier) throw new Error(`no price tier covers ${image.steps} steps`);
      return tier.usd;
    }
  }
}

function ageInDays(isoDate: string, now: Date): number {
  return (now.getTime() - new Date(`${isoDate}T00:00:00Z`).getTime()) / 86_400_000;
}

export function isFresh(price: { verifiedOn: string }, now: Date = new Date()): boolean {
  return ageInDays(price.verifiedOn, now) <= MAX_AGE_DAYS;
}

export type MarketReference = { price: MarketPrice; usd: number };

/**
 * The cheapest fresh price for a comparable image, or null when nothing fresh
 * is on file. This is the number every savings claim is measured against.
 */
export function marketReference(
  model: ComparableModel,
  image: ImageSpec,
  now: Date = new Date(),
): MarketReference | null {
  const candidates = MARKET_PRICES.filter((p) => p.model === model && isFresh(p, now))
    .map((price) => ({ price, usd: priceFor(price.billing, image) }))
    .sort((a, b) => a.usd - b.usd);
  return candidates[0] ?? null;
}

export type Saving = { usd: number; fraction: number; reference: MarketReference };

/**
 * What a customer saved against the cheapest comparable market price.
 *
 * Null whenever there is nothing honest to say: no fresh reference, or we are
 * not actually cheaper. A receipt shows nothing rather than a saving of zero or
 * a negative one -- and a null here for a model we sell is the signal that the
 * headline "cheapest" claim does not hold for it.
 */
export function savingAgainstMarket(
  model: ComparableModel,
  image: ImageSpec,
  ourUsd: number,
  now: Date = new Date(),
): Saving | null {
  const reference = marketReference(model, image, now);
  if (!reference || ourUsd >= reference.usd) return null;
  const usd = reference.usd - ourUsd;
  return { usd, fraction: usd / reference.usd, reference };
}

/* ---------------------------------------------------------------- video -- */

/**
 * Video is compared the same way, under the same rules: the cheapest fresh
 * price for the same model at the same resolution and length, sourced and
 * dated, and no claim at all when nothing fresh is on file. A seller's
 * distilled "fast" product counts as comparable to ours, because ours is
 * distilled too: like for like, not our distilled clip against their 40-step
 * one.
 */
export type VideoComparable = "wan2.2-a14b-t2v" | "wan2.2-a14b-i2v" | "wan2.2-5b";

export type VideoResolution = "480p" | "720p";

export type VideoBilling =
  | { kind: "per_video"; usd: Partial<Record<VideoResolution, number>> }
  /** Per second of output, where the seller counts seconds at a fixed frame rate. */
  | { kind: "per_second"; usd: Partial<Record<VideoResolution, number>>; countedFps: number };

export type VideoMarketPrice = Omit<MarketPrice, "model" | "billing"> & {
  model: VideoComparable;
  billing: VideoBilling;
};

export const VIDEO_MARKET_PRICES: VideoMarketPrice[] = [
  {
    competitor: "Replicate",
    model: "wan2.2-a14b-t2v",
    product: "wan-video/wan-2.2-t2v-fast",
    billing: { kind: "per_video", usd: { "480p": 0.05, "720p": 0.1 } },
    source: "https://replicate.com/wan-video/wan-2.2-t2v-fast",
    verifiedOn: "2026-10-19",
    note: "Read off the model page's pricing table (rendered client-side). A distilled, fast build of Wan 2.2 A14B.",
  },
  {
    competitor: "fal",
    model: "wan2.2-a14b-t2v",
    product: "fal-ai/wan/v2.2-a14b/text-to-video",
    billing: { kind: "per_second", usd: { "480p": 0.04, "720p": 0.08 }, countedFps: 16 },
    source: "https://fal.ai/models/fal-ai/wan/v2.2-a14b/text-to-video",
    verifiedOn: "2026-10-19",
    note: "Seconds are counted at 16 frames per second, so 81 frames bill as 5.06 s.",
  },
  {
    competitor: "Replicate",
    model: "wan2.2-a14b-i2v",
    product: "wan-video/wan-2.2-i2v-fast",
    billing: { kind: "per_video", usd: { "480p": 0.05, "720p": 0.11 } },
    source: "https://replicate.com/wan-video/wan-2.2-i2v-fast",
    verifiedOn: "2026-10-19",
    note:
      "The base variant. The page also lists an interpolated variant ($0.065 at 480p, $0.145 at 720p); " +
      "the cheaper base price is the reference.",
  },
  {
    competitor: "Replicate",
    model: "wan2.2-5b",
    product: "wan-video/wan-2.2-5b-fast",
    billing: { kind: "per_video", usd: { "480p": 0.0125, "720p": 0.025 } },
    source: "https://replicate.com/wan-video/wan-2.2-5b-fast",
    verifiedOn: "2026-10-19",
  },
  {
    competitor: "fal",
    model: "wan2.2-5b",
    product: "fal-ai/wan/v2.2-5b/text-to-video",
    billing: { kind: "per_video", usd: { "720p": 0.15 } },
    source: "https://fal.ai/models/fal-ai/wan/v2.2-5b/text-to-video",
    verifiedOn: "2026-10-19",
    note: "One price per video; the page states no resolution tiers.",
  },
];

export type ClipSpec = { resolution: VideoResolution; frames: number };

/** One clip's price under a seller's billing, in USD; null when they do not sell that resolution. */
export function clipPriceFor(billing: VideoBilling, clip: ClipSpec): number | null {
  const rate = billing.usd[clip.resolution];
  if (rate === undefined) return null;
  return billing.kind === "per_video" ? rate : rate * (clip.frames / billing.countedFps);
}

export type VideoMarketReference = { price: VideoMarketPrice; usd: number };

/** The cheapest fresh price for a comparable clip, or null when nothing fresh is on file. */
export function videoMarketReference(
  model: VideoComparable,
  clip: ClipSpec,
  now: Date = new Date(),
): VideoMarketReference | null {
  const candidates = VIDEO_MARKET_PRICES.filter((p) => p.model === model && isFresh(p, now))
    .flatMap((price) => {
      const usd = clipPriceFor(price.billing, clip);
      return usd === null ? [] : [{ price, usd }];
    })
    .sort((a, b) => a.usd - b.usd);
  return candidates[0] ?? null;
}

