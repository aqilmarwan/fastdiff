/**
 * Byte budgets for media files (docs/frontend-rebuild-prompt.md, 17.8). A
 * test holds every rendition in the manifest to these, so a heavy encode
 * fails the build instead of slowing the site.
 */

import type { MediaItem, Rendition } from "./types";

const KB = 1024;
const MB = 1024 * KB;
const WEBP_FACTOR = 1.6;

/** The most a rendition of this item may weigh, or null when no budget applies. */
export function budgetFor(item: MediaItem, rendition: Rendition): number | null {
  if (rendition.format !== "mp4") {
    // Posters: the stage's LCP poster at 1920w, feed posters at 640w and
    // below. Larger posters (2880w for 4K stages) are fetched only by wide
    // screens on fast connections, and are budgeted in proportion. The spec's
    // figures are for AVIF; WebP spends about 1.6x the bytes for the same
    // picture, and is what a browser without AVIF falls back to.
    const avif = rendition.width <= 640 ? 45 * KB : rendition.width <= 1080 ? 90 * KB : rendition.width <= 1920 ? 140 * KB : 300 * KB;
    return rendition.format === "avif" ? avif : Math.round(avif * WEBP_FACTOR);
  }
  const stage = item.category === "stage";
  if (rendition.height <= 720 || rendition.width <= 720) return stage ? 900 * KB : 350 * KB;
  return stage ? 2.5 * MB : 700 * KB;
}
