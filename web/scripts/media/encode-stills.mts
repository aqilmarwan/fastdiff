/**
 * Encode the approved stills (docs/media/review/<round>/picks.json) into the
 * manifest (docs/frontend-rebuild-prompt.md, 18.9 and 18.10).
 *
 *   pnpm media:encode-stills [--round 1]
 *
 * Each pick's full-size PNG and the record stills.mts wrote beside it
 * (.media-work/<shot>/<mode>-<seed>.{png,json}) become posters within budget,
 * placed under public/m/<id>/<sha8>/ (R2's), with a depth map where
 * pipelines/media_depth.py made one, and a manifest record saying exactly how
 * the image was made and what it cost. Stills land at the front of their feed
 * tab, so the new, mixed-aspect ones lead it. Re-running replaces their records.
 */

import { copyFileSync, existsSync, mkdirSync, readFileSync, rmSync, writeFileSync } from "node:fs";
import { join } from "node:path";
import { parseArgs } from "node:util";

import { modeById, type ModeId } from "../../lib/pricing/config";
import type { Aspect, MediaItem, Rendition } from "../../lib/media/types";
import { WEB, depthRendition, encodePosters, placer, swatchOf } from "./encode.mjs";

const { values } = parseArgs({ options: { round: { type: "string", default: "1" } } });
const ROOT = join(WEB, "..");
const WORK = join(WEB, ".media-work");
const MANIFEST = join(WEB, "lib", "media", "manifest.json");

type Shot = { id: string; group: string; aspect: Aspect; width: number; height: number; prompt: string };
type Pick = { pick: string | string[] | null; reason: string };
const { shots, negativePrompt } = JSON.parse(readFileSync(join(WEB, "scripts", "media", "shots.json"), "utf8")) as {
  shots: Shot[];
  negativePrompt: string;
};
const picks = JSON.parse(readFileSync(join(ROOT, "docs", "media", "review", `round-${values.round}`, "picks.json"), "utf8")) as Record<string, Pick>;

/**
 * Where each approved still goes (gate 2): the Fast/Max pairs to the comparison
 * ("compare"), the modes to "modes", and everything else to a feed tab. A2's tall
 * pick left the stage for the feed.
 */
const CATEGORY: Record<string, string> = {
  "A2-vert": "product",
  D1: "social", D2: "photoreal", D3: "product", D4: "social",
  E1: "social", E2: "product", E3: "photoreal", E4: "photoreal", E5: "product", E6: "photoreal",
  E7: "photoreal", E8: "photoreal", E9: "product", E10: "photoreal", E11: "photoreal", E12: "product",
};
const categoryOf = (shot: Shot) => (shot.group === "B" ? "compare" : shot.group === "C" ? "modes" : CATEGORY[shot.id]);

const made: MediaItem[] = [];
for (const shot of shots) {
  const pick = picks[shot.id];
  const category = categoryOf(shot);
  if (!pick?.pick || !category || shot.group === "F") continue;
  for (const chosen of Array.isArray(pick.pick) ? pick.pick : [pick.pick]) {
    const stem = chosen.includes("-") ? chosen : `${shot.group === "D" || shot.id === "E4" || shot.id === "E10" ? "sharp" : "fast"}-${chosen}`;
    const png = join(WORK, shot.id, `${stem}.png`);
    const meta = JSON.parse(readFileSync(png.replace(/\.png$/, ".json"), "utf8")) as {
      mode: ModeId;
      seed: number;
      prompt: string;
      metrics: { latencyMs: { total: number } };
    };
    const mode = modeById(meta.mode)!;
    const id = ["B", "C"].includes(shot.group) ? `${shot.id}-${meta.mode}`.toLowerCase() : shot.id.toLowerCase();

    const staging = join(WORK, "_encode", id);
    rmSync(staging, { recursive: true, force: true });
    mkdirSync(staging, { recursive: true });
    const posters = await encodePosters(png, { category, kind: "still" }, staging);
    const depthFile = join(WORK, "depth", `${shot.id}.png`);
    let depth: Rendition | undefined;
    if (existsSync(depthFile)) {
      copyFileSync(depthFile, join(staging, "depth.png"));
      depth = await depthRendition(join(staging, "depth.png"));
    }
    const place = placer(id, [...posters, ...(depth ? [depth] : [])]);
    made.push({
      id,
      kind: "still",
      category,
      aspect: shot.aspect,
      width: shot.width,
      height: shot.height,
      model: mode.variantId.includes("schnell") ? "flux-schnell" : "sdxl",
      mode: mode.id,
      variantId: mode.variantId,
      steps: mode.steps,
      guidance: mode.promptOnly ? 0 : 6.5,
      seeds: [meta.seed],
      prompts: [meta.prompt],
      ...(mode.promptOnly ? {} : { negativePrompt }),
      priceMicros: mode.priceMicros,
      gpuSeconds: Math.round(meta.metrics.latencyMs.total) / 1000,
      post: [],
      posters: posters.map(place),
      ...(depth ? { depthMap: place(depth) } : {}),
      swatch: await swatchOf(png),
      createdAt: new Date().toISOString().slice(0, 10),
    });
    console.log(`${id} (${category}): ${posters.map((p) => `${p.width}w ${p.format} ${(p.bytes / 1024).toFixed(0)} KB`).join(", ")}${depth ? ", depth" : ""}`);
  }
}

const ids = new Set(made.map((item) => item.id));
const existing = (JSON.parse(readFileSync(MANIFEST, "utf8")) as MediaItem[]).filter((item) => !ids.has(item.id));
writeFileSync(MANIFEST, JSON.stringify([...made, ...existing], null, 2) + "\n");
console.log(`${made.length} stills recorded in lib/media/manifest.json`);
