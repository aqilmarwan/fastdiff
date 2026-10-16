/**
 * Give every manifest item a swatch (MediaItem.swatch): the most vivid colour
 * of its smallest poster. The pricing page draws each plan's images as a wall of
 * these: one square per real output's colour, without loading the outputs.
 *
 *   pnpm media:swatches
 */

import { existsSync, readFileSync, writeFileSync } from "node:fs";
import { join } from "node:path";

import sharp from "sharp";

import type { MediaItem } from "../../lib/media/types";

const WEB = join(import.meta.dirname, "..", "..");
const MANIFEST = join(WEB, "lib", "media", "manifest.json");
const items = JSON.parse(readFileSync(MANIFEST, "utf8")) as MediaItem[];

let updated = 0;
for (const item of items) {
  const poster = [...item.posters].sort((a, b) => a.width - b.width)[0];
  const file = join(WEB, "public", poster.path);
  if (!existsSync(file)) continue;
  // The most vivid cell of a 6x6 reduction: what the image looks like at a
  // glance. sharp's 'dominant' bins coarsely and turns dark photographs into
  // near-identical greys.
  const { data } = await sharp(file).resize(6, 6, { fit: "fill" }).removeAlpha().raw().toBuffer({ resolveWithObject: true });
  let best = [0, 0, 0];
  let score = -1;
  for (let i = 0; i < data.length; i += 3) {
    const [r, g, b] = [data[i], data[i + 1], data[i + 2]];
    const max = Math.max(r, g, b);
    const min = Math.min(r, g, b);
    const vivid = (max === 0 ? 0 : (max - min) / max) * (max / 255);
    if (vivid > score) [score, best] = [vivid, [r, g, b]];
  }
  const hex = `#${best.map((v) => v.toString(16).padStart(2, "0")).join("")}`;
  if (item.swatch !== hex) {
    item.swatch = hex;
    updated += 1;
  }
}
writeFileSync(MANIFEST, JSON.stringify(items, null, 2) + "\n");
console.log(`${updated} swatches written`);
