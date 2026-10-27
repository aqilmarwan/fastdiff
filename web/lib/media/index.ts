/**
 * The site's media: real outputs, read from the manifest the production
 * scripts write (docs/frontend-rebuild-prompt.md, 18.9). Pages that show media
 * fall back gracefully when what they want has not been rendered yet, rather
 * than showing placeholders as if they were outputs.
 */

import { promptWords } from "@/lib/video/presets";

import manifest from "./manifest.json";
import originals from "./originals.json";
import { MEDIA_HOSTED, mediaUrl, onMediaHost } from "./origin";
import type { MediaItem, Original, Rendition } from "./types";

export type { Aspect, MediaItem, MediaKind, Original, PostStep, Rendition } from "./types";
export { mediaUrl } from "./origin";

const RECORDED = manifest as MediaItem[];
const ORIGINALS = originals as Original[];

/** Every file an item is made of. */
function filesOf(item: MediaItem): Rendition[] {
  return [...item.posters, ...(item.videos ?? []), ...(item.filmstrip ?? []), ...(item.depthMap ? [item.depthMap] : [])];
}

/** The items this deployment can actually serve (origin.ts, MEDIA_HOSTED). */
const ITEMS = RECORDED.filter((item) => MEDIA_HOSTED || !filesOf(item).some((file) => onMediaHost(file.path)));

/** Every record in the manifest, served here or not: what the tests hold to the rules. */
export function recordedMedia(): MediaItem[] {
  return RECORDED;
}

/** Every icon's original, served here or not: what the tests hold to the rules. */
export function recordedOriginals(): Original[] {
  return ORIGINALS;
}

/**
 * The original an item reimagines (18.15), when it reimagines one and this
 * deployment can serve it: the real source image, never ours, always labelled.
 */
export function originalOf(item: MediaItem): Original | undefined {
  const original = ORIGINALS.find((each) => each.icon === item.icon);
  return original && (MEDIA_HOSTED || !original.posters.some((poster) => onMediaHost(poster.path))) ? original : undefined;
}

export const CATEGORIES = [
  { id: "product", label: "Products & ads" },
  { id: "photoreal", label: "Photoreal" },
  { id: "social", label: "Thumbnails & social" },
] as const;

export function allMedia(): MediaItem[] {
  return ITEMS;
}

export function mediaById(id: string): MediaItem | undefined {
  return ITEMS.find((item) => item.id === id);
}

export function byCategory(category: string, limit?: number): MediaItem[] {
  const items = ITEMS.filter((item) => item.category === category);
  return limit ? items.slice(0, limit) : items;
}

/** What an item's post steps cost (Upscale 2x): its own line on the receipt (18.8). */
export function postMicros(item: MediaItem): number {
  return item.post.reduce((sum, step) => sum + ("priceMicros" in step ? step.priceMicros : 0), 0);
}

/** What the generation itself cost: the item's price less its post steps. */
export function generationMicros(item: MediaItem): number {
  return item.priceMicros - postMicros(item);
}

/** The smallest poster at least `width` pixels wide, else the largest there is. */
export function posterFor(item: MediaItem, width: number): Rendition {
  const sorted = [...item.posters].sort((a, b) => a.width - b.width);
  return sorted.find((poster) => poster.width >= width) ?? sorted[sorted.length - 1];
}

export function posterUrl(item: MediaItem, width: number): string {
  return mediaUrl(posterFor(item, width).path);
}

/** The studio, opened on this item's prompt, ready to make it again: a clip on the Video tab, with its camera move. */
export function makeThisHref(item: MediaItem): string {
  if (item.kind === "clip") {
    const preset = item.shot?.preset;
    return `/studio?${new URLSearchParams({ tab: "video", prompt: promptWords(item.prompts[0], preset), ...(preset ? { preset } : {}) })}`;
  }
  return `/studio?${new URLSearchParams({ prompt: item.prompts[0] })}`;
}

/**
 * The home stage's shots (section 18.5 A): Resolve clips in the "stage"
 * category, paired by shot -- "A1-wide" with "A1-vert" -- so wide screens play
 * the 21:9 cut and phones the 9:16 one. Empty until the stage is rendered.
 */
export function stageShots(): { id: string; wide: MediaItem; tall: MediaItem | null }[] {
  const resolves = ITEMS.filter((item) => item.category === "stage" && item.kind === "resolve");
  const wides = resolves.filter((item) => item.aspect === "21:9" || item.aspect === "16:9");
  return wides.map((wide) => {
    const shot = wide.id.replace(/-wide$/, "");
    return { id: shot, wide, tall: resolves.find((item) => item.id === `${shot}-vert`) ?? null };
  });
}

/**
 * One mode's work, for its row on /models: square stills of that mode only, so
 * a row is even, taken in turn from each feed category (products, photoreal,
 * social), so it shows the range of what the mode is for. Not the comparison
 * pairs or the per-mode set, which exist to compare, not to show.
 */
export function modeStills(items: MediaItem[], model: MediaItem["model"], mode: MediaItem["mode"], count = 4): MediaItem[] {
  const pool = items.filter((item) => item.model === model && item.mode === mode && item.kind === "still" && item.aspect === "1:1");
  const byCategory = CATEGORIES.map((category) => pool.filter((item) => item.category === category.id));
  const picked: MediaItem[] = [];
  for (let round = 0; picked.length < count && byCategory.some((list) => list.length > round); round++) {
    for (const list of byCategory) if (list[round] && picked.length < count) picked.push(list[round]);
  }
  return picked;
}

/** Video model clips (kind "clip"), by their shot in scripts/media/video-shots.json. Empty until snippets are rendered. */
export function clipsForShots(ids: readonly string[]): MediaItem[] {
  return ids.flatMap((id) => ITEMS.filter((item) => item.kind === "clip" && item.shot?.id === id));
}
