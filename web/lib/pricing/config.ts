/**
 * What things cost: modes, plans and free grants, in one file.
 *
 * DRAFT, pending founder approval (docs/pricing-draft.md has the cost basis and
 * the margin table). Every price on the site, every ledger debit and every
 * receipt reads from here, so approving a change is an edit to this file and
 * nothing else. tests/pricing-config.test.ts holds the draft to its promises:
 * every mode undercuts its cheapest market reference, every plan beats pay-as-
 * you-go, and annual really saves what it says.
 *
 * Money is integer micro-dollars (1 USD = 1,000,000). A ledger that sums
 * $0.0014 a million times in floating point drifts; integers do not.
 */

import type { ComparableModel } from "./market";

export const MICROS_PER_USD = 1_000_000;

/**
 * How long the SDXL service takes to wake from zero: 126 s from a cold request
 * to its image through the inference client (2026-10-17) -- container, the
 * engine read from its volume, warm-up. It scales to zero while traffic is low,
 * as Sharp's does; Draft, Fast, Max and Upscale all run on it.
 */
export const SDXL_WAKE_SECONDS = 130;

export const usdToMicros = (usd: number): number => Math.round(usd * MICROS_PER_USD);
export const microsToUsd = (micros: number): number => micros / MICROS_PER_USD;

export const MODE_IDS = ["draft", "fast", "max", "sharp"] as const;
export type ModeId = (typeof MODE_IDS)[number];

export type Mode = {
  id: ModeId;
  label: string;
  /** One line a creator understands, no precision jargon (translate, then reveal). */
  pitch: string;
  /** The engine behind it, revealed in the details view. */
  variantId: string;
  steps: number;
  /** Which market prices this competes with (lib/pricing/market.ts). */
  comparable: ComparableModel;
  /** Price per image in micro-dollars. */
  priceMicros: number;
  /**
   * The model takes the prompt alone: no negative prompt and no prompt
   * strength. FLUX.1-schnell is guidance-distilled, so both would be ignored;
   * the job records what actually ran (guidance 0, no negative prompt).
   */
  promptOnly?: true;
  /**
   * The GPU behind this mode sleeps when nobody is using it, and waking it
   * takes about this many seconds (measured). The studio says so on a request
   * that waits, instead of a silent minute.
   */
  wakeSeconds?: number;
};

/**
 * The creator-facing modes. Draft and Fast run the INT8 engine, Max the FP16
 * reference -- the reference earns its keep here as the quality anchor even
 * though the gallery does not advertise it as a product. Sharp is a different
 * model, FLUX.1-schnell, for lettering and crisp detail; square only for now
 * (decision 21), priced at Max's price (approved at gate 1, 2026-10-17).
 */
export const MODES: Mode[] = [
  {
    id: "draft",
    label: "Draft",
    pitch: "Fastest and cheapest. For exploring ideas.",
    variantId: "int8-base",
    steps: 20,
    comparable: "sdxl",
    priceMicros: 900,
    wakeSeconds: SDXL_WAKE_SECONDS,
  },
  {
    id: "fast",
    label: "Fast",
    pitch: "Full detail at a fraction of the price. The default.",
    variantId: "int8-base",
    steps: 30,
    comparable: "sdxl",
    priceMicros: 1_400,
    wakeSeconds: SDXL_WAKE_SECONDS,
  },
  {
    id: "max",
    label: "Max",
    pitch: "Reference quality, for the keepers.",
    variantId: "fp16-base",
    steps: 30,
    comparable: "sdxl",
    priceMicros: 1_900,
    wakeSeconds: SDXL_WAKE_SECONDS,
  },
  {
    id: "sharp",
    label: "Sharp",
    pitch: "Text that reads right: signs, posters, labels.",
    variantId: "bf16-schnell",
    steps: 4,
    comparable: "flux1-schnell",
    priceMicros: 1_900,
    promptOnly: true,
    // Scales to zero while traffic is low (gate 2, 2026-10-17): a warm Sharp is
    // a second L40S at about $47 a day. A cold request measured 102.5 s end to
    // end through the inference client (container, engine load, warm-up, image).
    wakeSeconds: 105,
  },
];

export const DEFAULT_MODE: ModeId = "fast";

/**
 * Upscale 2x (decision 23): one price per image, whatever its size. Super-
 * resolution holds the GPU about 1.4 s for a 2048 x 2048 result, image coding
 * included -- $0.00076 at full use -- and it sells at Draft's price (gate 2,
 * 2026-10-17; docs/media/review/round-1/README.md).
 */
export const UPSCALE_PRICE_MICROS = 900;

/**
 * Where an upscale is sent: the SDXL service, which serves the super-resolution
 * engine (inference/esrgan.py) whatever model made the source image. Its own
 * id addresses the service; no SDXL model runs.
 */
export const UPSCALE_VARIANT_ID = "int8-base";

export function modeById(id: string): Mode | undefined {
  return MODES.find((mode) => mode.id === id);
}

export type QueuePriority = "standard" | "priority" | "top";

export type Plan = {
  id: "starter" | "plus" | "studio";
  label: string;
  monthlyUsd: number;
  /** Credit granted each month, in micro-dollars. More than the price: the plan bonus. */
  creditMicros: number;
  queue: QueuePriority;
  /** Generations that may run at once. */
  parallel: number;
  recommended?: boolean;
};

export const PLANS: Plan[] = [
  { id: "starter", label: "Starter", monthlyUsd: 8, creditMicros: usdToMicros(9), queue: "standard", parallel: 1 },
  {
    id: "plus",
    label: "Plus",
    monthlyUsd: 20,
    creditMicros: usdToMicros(25),
    queue: "priority",
    parallel: 2,
    recommended: true,
  },
  { id: "studio", label: "Studio", monthlyUsd: 60, creditMicros: usdToMicros(80), queue: "top", parallel: 4 },
];

/** Annual billing discount. The saving shown is computed from this, never typed. */
export const ANNUAL_DISCOUNT = 0.2;

export function annualUsd(plan: Plan): number {
  return Math.round(plan.monthlyUsd * 12 * (1 - ANNUAL_DISCOUNT));
}

/** How many images a plan's monthly credit buys in a mode. */
export function imagesPerMonth(plan: Plan, mode: Mode): number {
  return Math.floor(plan.creditMicros / mode.priceMicros);
}

/** What a plan's images effectively cost in a mode, in micro-dollars. */
export function effectivePriceMicros(plan: Plan, mode: Mode): number {
  return (plan.monthlyUsd * MICROS_PER_USD) / imagesPerMonth(plan, mode);
}

export const FREE = {
  /** No-signup playground: images per visitor per UTC day. One batch. */
  anonymousDailyImages: 4,
  /** Granted on signup, as Fast images' worth of credit. */
  signupImages: 100,
  /** Granted to each side once the referred friend makes a first image. */
  referralImages: 100,
} as const;

/** Credit for a grant counted in images, valued at the default mode's price. */
export function grantMicros(images: number): number {
  return images * modeById(DEFAULT_MODE)!.priceMicros;
}

export const API = {
  /** Smallest prepaid top-up. Card fees make anything smaller uneconomic. */
  minTopUpUsd: 5,
} as const;
