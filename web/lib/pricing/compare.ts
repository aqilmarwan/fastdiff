/**
 * Our prices beside the market's, for the pages that make the "cheapest"
 * claim out loud (home, pricing).
 *
 * Only fresh, sourced prices appear, for the same image our mode makes
 * (1024x1024 at the mode's steps). When nothing fresh is on file the list is
 * empty and the pages show no comparison at all, rather than a stale one.
 */

import { MODES, type Mode, type ModeId, microsToUsd, modeById } from "./config";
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

/**
 * What one image saved against the cheapest fresh market price, or null when
 * nothing true can be said: a free image, a request priced by steps beyond
 * every mode, or no fresh reference. Used by every receipt.
 */
export function savingForImage(mode: ModeId | string | null, steps: number, priceMicros: number) {
  const comparable = mode ? modeById(mode)?.comparable : undefined;
  if (!comparable || priceMicros <= 0) return null;
  return savingAgainstMarket(comparable, { width: 1024, height: 1024, steps }, microsToUsd(priceMicros));
}

