import { mediaById } from "@/lib/media";
import { ogCard, OG_SIZE } from "@/lib/og/card";
import { DEFAULT_MODE, modeById, microsToUsd } from "@/lib/pricing/config";
import { formatUsd } from "@/lib/pricing/format";

export const alt = "The cheapest image you'll make today, with real images and their prices";
export const size = OG_SIZE;
export const contentType = "image/png";

/** The site's card: the headline, four real outputs with their prices, and the price of one. */
export default async function Image() {
  const fast = modeById(DEFAULT_MODE)!;
  const items = ["product-001", "photoreal-024", "product-005", "photoreal-034"].map(mediaById).filter((item) => item !== undefined);
  return ogCard({
    kicker: "Images with a receipt",
    title: "The cheapest image you'll make today.",
    line: `${formatUsd(microsToUsd(fast.priceMicros))} an image · first 4 free`,
    items,
  });
}
