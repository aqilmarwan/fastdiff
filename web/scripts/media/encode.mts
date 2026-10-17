/**
 * Shared by the media production scripts (stills, resolve, loop): posters
 * within budget, the swatch, and content-addressed placement under public/m
 * (R2's, 17.9). One way to do each, so every item on the site is encoded alike.
 */

import { createHash } from "node:crypto";
import { mkdirSync, readFileSync, renameSync, statSync } from "node:fs";
import { join } from "node:path";

import sharp from "sharp";

import { budgetFor } from "../../lib/media/budget";
import type { MediaItem, Rendition } from "../../lib/media/types";

export const WEB = join(import.meta.dirname, "..", "..");

/** The widths a poster is cut at (18.12), capped at what the source has. */
export const POSTER_WIDTHS = [640, 1080, 1920, 2880];

/**
 * AVIF and WebP posters of `source` at each width it can fill, each within its
 * byte budget (lib/media/budget.ts): quality steps down until it fits, and a
 * poster that cannot fit at a quality still worth showing fails the run.
 */
export async function encodePosters(
  source: string,
  item: Pick<MediaItem, "category" | "kind">,
  staging: string,
  widths: number[] = POSTER_WIDTHS,
): Promise<Rendition[]> {
  const { width: sourceWidth = 0, height: sourceHeight = 0 } = await sharp(source).metadata();
  // Every standard width the source can fill, then the source's own width when
  // it falls between two (a 1024 square gets 640 and 1024, not just 640).
  const usable = widths.filter((width) => width <= sourceWidth);
  if (!usable.includes(sourceWidth) && widths.some((width) => width > sourceWidth)) usable.push(sourceWidth);
  const out: Rendition[] = [];
  for (const width of usable) {
    const height = Math.round((width * sourceHeight) / sourceWidth);
    for (const format of ["avif", "webp"] as const) {
      const file = join(staging, `poster-${width}.${format}`);
      const floor = format === "avif" ? 35 : 55;
      for (let quality = format === "avif" ? 55 : 78; ; quality -= 5) {
        const image = sharp(source).resize(width, height, { kernel: "lanczos3" });
        await (format === "avif" ? image.avif({ quality, effort: 6 }) : image.webp({ quality })).toFile(file);
        const rendition: Rendition = { path: file, format, width, height, bytes: statSync(file).size };
        const budget = budgetFor(item as MediaItem, rendition);
        if (budget === null || rendition.bytes <= budget) {
          out.push(rendition);
          break;
        }
        if (quality - 5 < floor) throw new Error(`${file}: ${rendition.bytes} bytes is over its ${budget}-byte budget even at quality ${quality}`);
      }
    }
  }
  return out.sort((a, b) => b.width - a.width);
}

/** The most vivid cell of a 6x6 reduction: what the image looks like at a glance (pricing's plan walls). */
export async function swatchOf(source: string): Promise<string> {
  const { data } = await sharp(source).resize(6, 6, { fit: "fill" }).removeAlpha().raw().toBuffer({ resolveWithObject: true });
  let best = [0, 0, 0];
  let score = -1;
  for (let i = 0; i < data.length; i += 3) {
    const [r, g, b] = [data[i], data[i + 1], data[i + 2]];
    const max = Math.max(r, g, b);
    const min = Math.min(r, g, b);
    const vivid = (max === 0 ? 0 : (max - min) / max) * (max / 255);
    if (vivid > score) [score, best] = [vivid, [r, g, b]];
  }
  return `#${best.map((v) => v.toString(16).padStart(2, "0")).join("")}`;
}

/**
 * Move staged files to public/m/<id>/<sha8>/, the hash taken over all of them,
 * so a changed encode is a new URL and the old one can be cached forever.
 * Returns a function that maps each staged rendition to its placed one.
 */
export function placer(id: string, staged: Rendition[]): <R extends Rendition>(rendition: R) => R {
  const hash = createHash("sha256");
  for (const rendition of staged) hash.update(readFileSync(rendition.path));
  const sha8 = hash.digest("hex").slice(0, 8);
  const destination = join(WEB, "public", "m", id, sha8);
  mkdirSync(destination, { recursive: true });
  return (rendition) => {
    const name = rendition.path.split("/").pop()!;
    renameSync(rendition.path, join(destination, name));
    return { ...rendition, path: `/m/${id}/${sha8}/${name}` };
  };
}

/** A depth map as a rendition (pipelines/media_depth.py writes 8-bit greyscale PNGs). */
export async function depthRendition(file: string): Promise<Rendition> {
  const { width = 0, height = 0 } = await sharp(file).metadata();
  return { path: file, format: "png", width, height, bytes: statSync(file).size };
}
