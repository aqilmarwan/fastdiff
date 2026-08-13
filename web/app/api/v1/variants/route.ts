/**
 * GET /v1/variants -- the precision x style catalog you can generate with.
 *
 * Proxied from the inference service rather than mirrored into Postgres: the
 * engines actually loaded on the GPU are the source of truth, and a copy here
 * would go stale the first time a variant is redeployed.
 */

import { authenticated, ok } from "@/lib/api/handler";
import { fetchVariants } from "@/lib/api/inference";
import { preflight } from "@/lib/api/cors";

export const OPTIONS = preflight;

export const GET = authenticated("/v1/variants", async () => {
  const variants = await fetchVariants();
  return ok({ data: variants });
});
