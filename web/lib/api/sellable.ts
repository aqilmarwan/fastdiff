/**
 * The catalog as something we sell, rather than everything the GPUs can run.
 *
 * `fetchVariants()` reports every engine the inference service serves, which
 * includes models we may run but not sell -- FLUX.2-dev, whose licence is
 * non-commercial, stays on the GPU for internal benchmarking. Everything
 * customer-facing reads through here instead, so a non-commercial engine can
 * neither be listed nor generated with. See lib/licensing.ts for the rule.
 */

import { FALLBACK_VARIANTS } from "@/lib/catalog";
import { isSellable } from "@/lib/licensing";

import { invalidRequest } from "./errors";
import { fetchVariants, type InferenceVariant } from "./inference";

/** The live catalog, minus anything we may not sell. */
export async function fetchSellableVariants(): Promise<InferenceVariant[]> {
  return (await fetchVariants()).filter(isSellable);
}

/**
 * Refuse a generation on a variant that is not for sale.
 *
 * Checked before the job is queued, so a refused request costs no quota and
 * leaves no failed row behind. The live catalog decides; the static snapshot
 * covers the moment every backend is asleep, so a known non-commercial engine
 * stays refused even then. An id neither knows passes through untouched: the
 * backend rejects unknown variants with its own, more specific message.
 */
export async function assertSellable(variantId: string): Promise<void> {
  let live: InferenceVariant[] = [];
  try {
    live = await fetchVariants();
  } catch {
    // Every backend unreachable. The snapshot below still answers.
  }

  const variant =
    live.find((v) => v.id === variantId) ??
    FALLBACK_VARIANTS.find((v) => v.id === variantId);
  if (variant && !isSellable(variant)) {
    throw invalidRequest(`Variant '${variantId}' is not available for generation.`, [
      { path: "variantId", message: "This model's licence does not allow commercial use." },
    ]);
  }
}
