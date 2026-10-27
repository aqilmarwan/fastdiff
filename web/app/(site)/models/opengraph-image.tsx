import { mediaById } from "@/lib/media";
import { ogCard, OG_SIZE } from "@/lib/og/card";
import { MODES, microsToUsd } from "@/lib/pricing/config";
import { formatUsd } from "@/lib/pricing/format";

export const alt = "The models: SDXL and FLUX.1 schnell on measured engines, with real images and their prices";
export const size = OG_SIZE;
export const contentType = "image/png";

/**
 * The models' card: both families' outputs side by side -- Sharp's lettering
 * first, then SDXL -- and the cheapest image on any of them. An item whose
 * poster cannot be read where the card is built is skipped for the next.
 */
export default async function Image() {
  const cheapest = Math.min(...MODES.map((mode) => mode.priceMicros));
  const items = ["d1", "e6", "d3", "e4", "e10", "e3"]
    .map(mediaById)
    .filter((item) => item !== undefined);
  return ogCard({
    kicker: "SDXL 1.0 and FLUX.1 schnell",
    title: "The models, measured.",
    line: `From ${formatUsd(microsToUsd(cheapest))} an image`,
    items,
  });
}
