/**
 * The showcase: real images, rendered by scripts/showcase/render.mts, read
 * from its manifest. Empty until a render has run, and every page that shows
 * it falls back gracefully rather than showing placeholders as if they were
 * outputs.
 */

import manifest from "./manifest.json";
import type { ShowcaseImage } from "./types";

export type { ShowcaseImage } from "./types";

const IMAGES = manifest as ShowcaseImage[];

export const CATEGORIES = [
  { id: "product", label: "Products & ads" },
  { id: "photoreal", label: "Photoreal" },
  { id: "social", label: "Thumbnails & social" },
] as const;

/** The hero's batch of four, in order, or null if it has not been rendered. */
export function heroBatch(): ShowcaseImage[] | null {
  const batch = IMAGES.filter((image) => image.category === "hero").sort((a, b) => a.id.localeCompare(b.id));
  return batch.length === 4 ? batch : null;
}

export function byCategory(category: string, limit?: number): ShowcaseImage[] {
  const images = IMAGES.filter((image) => image.category === category);
  return limit ? images.slice(0, limit) : images;
}

export function showcaseSrc(image: ShowcaseImage, size: "full" | "thumb" = "full"): string {
  return size === "thumb" ? `/showcase/${image.id}-384.webp` : `/showcase/${image.id}.webp`;
}

/** The studio, opened on this image's prompt and mode, ready to make it again. */
export function makeThisHref(image: ShowcaseImage): string {
  return `/studio?${new URLSearchParams({ prompt: image.prompt })}`;
}
