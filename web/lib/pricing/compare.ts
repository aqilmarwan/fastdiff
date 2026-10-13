/**
 * Our prices beside the market's, for the pages that make the "cheapest"
 * claim out loud (home, pricing).
 *
 * Only fresh, sourced prices appear, for the same image our mode makes
 * (1024x1024 at the mode's steps). When nothing fresh is on file the list is
 * empty and the pages show no comparison at all, rather than a stale one.
 */

import { MODES, type Mode, microsToUsd } from "./config";
import { MARKET_PRICES, isFresh, priceFor, savingAgainstMarket, type MarketPrice, type Saving } from "./market";

export type MarketRow = { price: MarketPrice; usd: number };

export function marketRowsFor(mode: Mode, now = new Date()): MarketRow[] {
  const image = { width: 1024, height: 1024, steps: mode.steps };
  return MARKET_PRICES.filter((p) => p.model === mode.comparable && isFresh(p, now))
    .map((price) => ({ price, usd: priceFor(price.billing, image) }))
    .sort((a, b) => a.usd - b.usd);
}

export type ModeComparison = { mode: Mode; saving: Saving | null; market: MarketRow[] };

export function compareModes(now = new Date()): ModeComparison[] {
  return MODES.map((mode) => ({
    mode,
    saving: savingAgainstMarket(
      mode.comparable,
      { width: 1024, height: 1024, steps: mode.steps },
      microsToUsd(mode.priceMicros),
      now,
    ),
    market: marketRowsFor(mode, now),
  }));
}

/** Whether Stripe is configured, so plans can actually be bought. */
export function paymentsEnabled(): boolean {
  return Boolean(process.env.STRIPE_SECRET_KEY);
}
