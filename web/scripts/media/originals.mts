/**
 * Encode each icon's original (docs/frontend-rebuild-prompt.md, 18.12 and
 * 18.15): the public-domain or CC0 source image a Reimagined shot was rebuilt
 * from, shown beside ours and always labelled as not ours.
 *
 *   python pipelines/media_review.py originals   # fetch them from Commons
 *   pnpm media:originals
 *
 * Reads scripts/media/icons.json and .media-work/originals/<icon>.jpg, writes
 * AVIF and WebP posters fitted inside 640 and 1080 square boxes (an original
 * is letterboxed into the frame it sits beside; never upscaled, never
 * cropped) under public/m/original-<icon>/<sha8>/, and records each in
 * lib/media/originals.json with its credit and licence.
 */

import { mkdirSync, readFileSync, rmSync, writeFileSync } from "node:fs";
import { join } from "node:path";

import sharp from "sharp";

import type { Original } from "../../lib/media/types";
import { WEB, encodePosters, placer } from "./encode.mjs";

type Icon = { id: string; name: string; kind: "artwork" | "person"; work: string; source: { page: string; license: Original["license"]; credit: string } };
const { icons } = JSON.parse(readFileSync(join(import.meta.dirname, "icons.json"), "utf8")) as { icons: Icon[] };

const out: Original[] = [];
for (const icon of icons) {
  const source = join(WEB, ".media-work", "originals", `${icon.id}.jpg`);
  const { width = 0, height = 0 } = await sharp(source).metadata();
  const staging = join(WEB, ".media-work", "_encode", `original-${icon.id}`);
  rmSync(staging, { recursive: true, force: true });
  mkdirSync(staging, { recursive: true });
  // A portrait original fits its box by height, so its widths shrink with its aspect (rounded down, so it never overflows).
  const widths = [640, 1080].map((box) => Math.floor(box * Math.min(1, width / height)));
  const posters = await encodePosters(source, { category: "original", kind: "still" }, staging, widths);
  const place = placer(`original-${icon.id}`, posters);
  out.push({
    icon: icon.id,
    name: icon.name,
    kind: icon.kind,
    work: icon.work,
    credit: icon.source.credit,
    license: icon.source.license,
    sourcePage: icon.source.page,
    width,
    height,
    posters: posters.map(place),
  });
  console.log(`${icon.id}: ${posters.map((p) => `${p.width}w ${p.format} ${(p.bytes / 1024).toFixed(0)} KB`).join(", ")}`);
}
writeFileSync(join(WEB, "lib", "media", "originals.json"), JSON.stringify(out, null, 2) + "\n");
console.log(`${out.length} originals recorded in lib/media/originals.json`);
