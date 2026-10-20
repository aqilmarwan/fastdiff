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
  // Social cuts are posted to the platforms, never served on a page: no page budget applies.
  if (item.kind === "social-cut") return null;
  if (rendition.format !== "mp4") {
    // Posters: the stage's LCP poster at 1920w, feed posters at 640w and
    // below. Larger posters (2880w for 4K stages) are fetched only by wide
    // screens on fast connections, and are budgeted in proportion. The spec's
    // figures are for AVIF; WebP spends about 1.6x the bytes for the same
    // picture, and is what a browser without AVIF falls back to.
    const avif = rendition.width <= 640 ? 45 * KB : rendition.width <= 1080 ? 90 * KB : rendition.width <= 1920 ? 140 * KB : 300 * KB;
    return rendition.format === "avif" ? avif : Math.round(avif * WEBP_FACTOR);
  }
  // Video model clips (docs/video-launch-prompt.md, 12.5), five seconds of real motion:
  // the stage's wide cut 2.5 MB and its tall cut 1.5 MB, a preset preview (480 px, a
  // 4 s loop) 350 KB, and a feed, before/after or comparison clip at 720p 1.2 MB.
  if (item.kind === "clip") {
    if (item.category === "stage") return item.aspect === "9:16" ? 1.5 * MB : 2.5 * MB;
    if (item.category === "presets") return 350 * KB;
    return 1.2 * MB;
  }
  // A Resolve is one generation shown from pure noise, which barely compresses.
  // The stage's wide cut plays on desktops (the spec's 1440p clip, 2.5 MB), its
  // tall cut on phones (720p, 900 KB); the studio's Resolves are budgeted as the
  // phone's, the largest size they show at.
  if (item.kind === "resolve") return item.category === "stage" && item.aspect !== "9:16" ? 2.5 * MB : 900 * KB;
  // Loops and morphs: 350 KB for a 4 s 720p feed loop, twice that above 720p.
  if (rendition.height <= 720 || rendition.width <= 720) return 350 * KB;
  return 700 * KB;
}
