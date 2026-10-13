/**
 * What a generation request costs.
 *
 * The API takes an engine and a step count; the studio takes a mode. Both are
 * priced off the same modes in lib/pricing/config.ts, so the same image costs
 * the same whichever door it came through.
 */

import { MODES, type Mode, type ModeId } from "./config";

export type Quote = { priceMicros: number; mode: ModeId | null };

/**
 * The price of `steps` on `variantId`, or null when that engine has no price.
 *
 * A request is charged as the cheapest mode on its engine that covers its step
 * count: 20 steps on int8-base is a Draft, 25 is a Fast. Past the largest mode,
 * the price scales with steps, rounded up -- a 60-step image does twice the
 * work of a 30-step one and costs twice as much, never less.
 *
 * Null is "not on sale", not "free": an engine nobody has priced yet cannot be
 * bought (docs/pricing-draft.md lists what is waiting on a benchmark).
 */
export function quote(variantId: string, steps: number): Quote | null {
  const modes = MODES.filter((mode) => mode.variantId === variantId).sort((a, b) => a.steps - b.steps);
  if (modes.length === 0) return null;

  const covering = modes.find((mode) => steps <= mode.steps);
  if (covering) return { priceMicros: covering.priceMicros, mode: covering.id };

  const largest: Mode = modes[modes.length - 1];
  return { priceMicros: Math.ceil((largest.priceMicros * steps) / largest.steps), mode: null };
}

/** Whether an engine can be bought at all. */
export function isPriced(variantId: string): boolean {
  return MODES.some((mode) => mode.variantId === variantId);
}
