/**
 * POST /api/studio/generations/:id/upscale -- Upscale 2x one of your images
 * (decision 23, priced at gate 2).
 *
 * Signed-in accounts only: an upscale is paid from credit, and a visitor has
 * none, so the studio offers visitors a sign-up instead. The source must be
 * the caller's own finished image; another owner's id is a 404, as everywhere.
 * An upscale of an upscale is refused: the super-resolution engine takes up to
 * 1536 px a side, and a 2x image is already past what it was built for.
 *
 * Answers like a batch of one -- the job and the wallet -- and the studio polls
 * the job as it polls any other, so a closed tab loses nothing it paid for.
 */

import { insufficientCredit, invalidRequest, notFound } from "@/lib/api/errors";
import { authenticated, ok } from "@/lib/api/handler";
import { serializeGeneration } from "@/lib/api/serialize";
import { dispatch } from "@/lib/generation/dispatch";
import { UPSCALE_PRICE_MICROS } from "@/lib/pricing/config";
import { balanceMicros } from "@/lib/repo/credits";
import { createUpscale, getGeneration } from "@/lib/repo/generations";

type Params = { params: Promise<{ id: string }> };

/** The longest side the super-resolution engine accepts (inference/upscale.py). */
const MAX_SOURCE_SIDE = 1536;

export const POST = authenticated<Params>(
  "/api/studio/generations/:id/upscale",
  async ({ actor, log }, { params }) => {
    const { id } = await params;
    const source = await getGeneration(actor, id);
    if (!source) throw notFound("generation");
    if (source.status !== "succeeded" || source.kind !== "image" || !(source.imageUrl || source.mediaKey)) {
      throw invalidRequest("Only a finished image can be upscaled.");
    }
    if (source.sourceId || Math.max(source.width, source.height) > MAX_SOURCE_SIDE) {
      throw invalidRequest("This image is already upscaled.");
    }

    const job = await createUpscale(actor, source);
    if (!job) throw insufficientCredit(UPSCALE_PRICE_MICROS, await balanceMicros(actor));
    log.info("upscale queued", { generationId: job.id, sourceId: source.id, priceMicros: UPSCALE_PRICE_MICROS });
    void dispatch([job], log);
    return ok(
      { data: [serializeGeneration(job)], wallet: { kind: "account", balanceMicros: await balanceMicros(actor) } },
      202,
    );
  },
  { keys: false, anonymous: "off" },
);
