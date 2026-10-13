/**
 * GET /v1/variants -- the precision x style catalog you can generate with.
 *
 * Proxied from the inference service rather than mirrored into Postgres: the
 * engines actually loaded on the GPU are the source of truth, and a copy here
 * would go stale the first time a variant is redeployed.
 *
 * Only what we may sell is listed: an engine whose licence forbids commercial
 * use (FLUX.2-dev) stays on the GPU but never reaches a customer. See
 * lib/api/sellable.ts.
 */

import { authenticated, ok } from "@/lib/api/handler";
import { fetchSellableVariants } from "@/lib/api/sellable";
import { preflight } from "@/lib/api/cors";

export const OPTIONS = preflight;

export const GET = authenticated("/v1/variants", async () => {
  const variants = await fetchSellableVariants();
  return ok({ data: variants });
});
