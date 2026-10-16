import { BRAND } from "@/lib/brand";
import { mediaById } from "@/lib/media";
import { ogCard, OG_SIZE } from "@/lib/og/card";
import { MODES, microsToUsd } from "@/lib/pricing/config";
import { formatUsd } from "@/lib/pricing/format";

export const alt = `${BRAND.name} pricing: fractions of a cent an image`;
export const size = OG_SIZE;
export const contentType = "image/png";

export default async function Image() {
  const cheapest = Math.min(...MODES.map((mode) => mode.priceMicros));
  const items = ["photoreal-003", "product-012", "photoreal-021", "product-006"].map(mediaById).filter((item) => item !== undefined);
  return ogCard({
    kicker: "Pricing",
    title: "Fractions of a cent an image.",
    line: `From ${formatUsd(microsToUsd(cheapest))} an image, with a receipt`,
    items,
  });
}
