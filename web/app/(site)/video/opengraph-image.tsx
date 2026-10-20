import { notFound } from "next/navigation";

import { clipsForShots, mediaById } from "@/lib/media";
import { ogCard, OG_SIZE } from "@/lib/og/card";
import { microsToUsd } from "@/lib/pricing/config";
import { formatClipUsd } from "@/lib/pricing/format";
import { VIDEO_MODES } from "@/lib/pricing/video";
import { videoRollout } from "@/lib/video/service";

export const alt = "Make it move: five-second clips from a prompt or an image, on Wan 2.2, priced in cents";
export const size = OG_SIZE;
export const contentType = "image/png";

/**
 * The video page's card: the clips' first frames once snippets are rendered,
 * and until then the stills the image-to-video shots animate -- each a real
 * output, with no frame drawn that a model did not make.
 */
export default async function Image() {
  if (videoRollout() === "off") notFound();
  const cheapest = Math.min(...VIDEO_MODES.map((mode) => mode.priceMicros));
  const clips = clipsForShots(["VA1-wide", "VD1", "VD3", "VD4"]);
  const stills = ["b3-max", "e7", "b2-max", "e6"].map(mediaById).filter((item) => item !== undefined);
  return ogCard({
    kicker: "Wan 2.2 · text and image to video",
    title: "Make it move.",
    line: `Five-second clips from ${formatClipUsd(microsToUsd(cheapest))}`,
    items: [...clips, ...stills],
  });
}
