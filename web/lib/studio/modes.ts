/**
 * The studio's mode cards: what each mode costs, how long it takes, and what
 * actually runs underneath -- the last only for the details view (translate,
 * then reveal).
 *
 * Seconds come from the catalog's `registry` figures, which the build flow
 * measures on the serving GPU; they are typical, not promised, and the card
 * says so. A mode whose engine has no measurement shows no time rather than a
 * guessed one.
 */

import { servedAspects, type AspectId } from "@/lib/aspects";
import { FALLBACK_VARIANTS } from "@/lib/catalog";
import { licenceOf } from "@/lib/licensing";
import { MODES, type ModeId } from "@/lib/pricing/config";

export type ModeCard = {
  id: ModeId;
  label: string;
  pitch: string;
  priceMicros: number;
  /** Typical seconds per image on the serving GPU, or null if never measured. */
  seconds: number | null;
  steps: number;
  variantId: string;
  precision: string;
  /** The model it runs, for the details view ("SDXL 1.0", "FLUX.1 [schnell]"). */
  base: string;
  /** Takes the prompt alone: no negative prompt or prompt strength (lib/pricing/config.ts). */
  promptOnly: boolean;
  licence: { name: string; url: string } | null;
  /** The shapes its engine serves right now (decision 21); square when unknown. */
  aspects: AspectId[];
};

/** `sizes`: what the backend reports each variant serves (GET /variants), when reachable. */
export function modeCards(sizes: Map<string, number[][]> = new Map()): ModeCard[] {
  return MODES.map((mode) => {
    const variant = FALLBACK_VARIANTS.find((v) => v.id === mode.variantId);
    const licence = licenceOf(variant?.licence);
    return {
      id: mode.id,
      label: mode.label,
      pitch: mode.pitch,
      priceMicros: mode.priceMicros,
      seconds: variant && variant.stepsPerSec > 0 ? mode.steps / variant.stepsPerSec : null,
      steps: mode.steps,
      variantId: mode.variantId,
      precision: variant?.precision ?? "unknown",
      base: variant?.base ?? "unknown",
      promptOnly: mode.promptOnly ?? false,
      licence: licence ? { name: licence.name, url: licence.url } : null,
      aspects: servedAspects(sizes.get(mode.variantId)),
    };
  });
}
