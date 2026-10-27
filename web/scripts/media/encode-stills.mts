/**
 * Encode the approved stills (docs/media/review/<round>/picks.json) into the
 * manifest (docs/frontend-rebuild-prompt.md, 18.9 and 18.10).
 *
 *   pnpm media:encode-stills [--round reimagined-1]
 *
 * Each pick's full-size PNG and the record the renderer wrote beside it
 * (.media-work/<shot>/<mode>-<seed>.{png,json}, from stills.mts or
 * modal_media.py::stills) become posters within budget, placed under
 * public/m/<id>/<sha8>/ (R2's), with a depth map where pipelines/media_depth.py
 * made one, and a manifest record saying exactly how the image was made, what
 * it cost, and which icon it reimagines. A pick whose prompt is not the
 * approved one in shots.json fails the run: a superseded candidate never ships.
 * Stills land at the front of their feed tab, in shot-list order. Re-running
 * replaces their records.
 */

import { copyFileSync, existsSync, mkdirSync, readFileSync, rmSync, writeFileSync } from "node:fs";
import { join } from "node:path";
import { parseArgs } from "node:util";

import { modeById, type ModeId } from "../../lib/pricing/config";
import type { Aspect, MediaItem, Rendition } from "../../lib/media/types";
import { WEB, depthRendition, encodePosters, placer, swatchOf } from "./encode.mjs";

const { values } = parseArgs({ options: { round: { type: "string", default: "reimagined-1" } } });
const ROOT = join(WEB, "..");
const WORK = join(WEB, ".media-work");
const MANIFEST = join(WEB, "lib", "media", "manifest.json");

type Shot = { id: string; group: string; aspect: Aspect; width: number; height: number; mode: string; prompt: string; icon?: string; category?: string };
type Pick = { pick: string | string[] | null; reason: string };
/** What the renderer recorded: modal_media.py::stills measures GPU time itself; stills.mts kept the API's latency. */
type Rendered = { mode: ModeId; seed: number; prompt: string; gpuSeconds?: number; metrics?: { latencyMs: { total: number } } };

const { shots, negativePrompt } = JSON.parse(readFileSync(join(WEB, "scripts", "media", "shots.json"), "utf8")) as {
  shots: Shot[];
  negativePrompt: string;
};
const picks = JSON.parse(readFileSync(join(ROOT, "docs", "media", "review", `round-${values.round}`, "picks.json"), "utf8")) as Record<string, Pick>;

/** The Fast/Max pairs go to the comparison, the modes to their own set, everything else to its feed tab. */
const categoryOf = (shot: Shot) => (shot.group === "B" ? "compare" : shot.group === "C" ? "modes" : shot.category);

const made: MediaItem[] = [];
for (const shot of shots.filter((each) => ["B", "C", "D", "E"].includes(each.group))) {
  const pick = picks[shot.id];
  if (!pick?.pick) continue;
  const category = categoryOf(shot);
  if (!category) throw new Error(`${shot.id}: no category in shots.json`);
  for (const chosen of Array.isArray(pick.pick) ? pick.pick : [pick.pick]) {
    // A pick names a file ("max-1485721591"), or just a seed when the shot has one mode.
    const stem = chosen.includes("-") ? chosen : `${shot.mode}-${chosen}`;
    const png = join(WORK, shot.id, `${stem}.png`);
    const rendered = JSON.parse(readFileSync(png.replace(/\.png$/, ".json"), "utf8")) as Rendered;
    if (rendered.prompt !== shot.prompt) throw new Error(`${shot.id} ${stem}: rendered from another prompt than the approved one`);
    const mode = modeById(rendered.mode)!;
    const id = ["B", "C"].includes(shot.group) ? `${shot.id}-${rendered.mode}`.toLowerCase() : shot.id.toLowerCase();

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
      seeds: [rendered.seed],
      prompts: [rendered.prompt],
      ...(mode.promptOnly ? {} : { negativePrompt }),
      priceMicros: mode.priceMicros,
      gpuSeconds: rendered.gpuSeconds ?? Math.round(rendered.metrics!.latencyMs.total) / 1000,
      post: [],
      posters: posters.map(place),
      ...(depth ? { depthMap: place(depth) } : {}),
      swatch: await swatchOf(png),
      ...(shot.icon ? { icon: shot.icon } : {}),
      createdAt: new Date().toISOString().slice(0, 10),
    });
    console.log(`${id} (${category}): ${posters.map((p) => `${p.width}w ${p.format} ${(p.bytes / 1024).toFixed(0)} KB`).join(", ")}${depth ? ", depth" : ""}`);
  }
}

const ids = new Set(made.map((item) => item.id));
const existing = (JSON.parse(readFileSync(MANIFEST, "utf8")) as MediaItem[]).filter((item) => !ids.has(item.id));
writeFileSync(MANIFEST, JSON.stringify([...made, ...existing], null, 2) + "\n");
console.log(`${made.length} stills recorded in lib/media/manifest.json`);
