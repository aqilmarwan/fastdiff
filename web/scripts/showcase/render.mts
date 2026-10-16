/**
 * Render the showcase: the real images the marketing site shows.
 *
 *   INFERENCE_URLS=https://<sdxl-app> pnpm showcase:render
 *   (add INFERENCE_TOKEN if the backend has one. DRY_RUN=1 renders 3 only, and
 *   SHOWCASE_OUT=<dir> writes there instead of into the site -- for trying the
 *   pipeline against the demo plane without its placeholder images.)
 *
 * Every image on the site is a real output of a model we sell, rendered by the
 * same inference client the product uses, with a fixed seed so anyone can make
 * it again through /v1 -- the copy-as-code on the site is exact. Each carries
 * the price a customer would pay for its mode (lib/pricing/config.ts) and the
 * time the GPU reported, which is what the site's receipts show.
 *
 * Outputs WebP at 768px and a 384px thumbnail into public/showcase/, and
 * lib/media/manifest.json for the pages to read. Resumable: an id already
 * in the manifest with its files on disk is skipped.
 */

import { existsSync, mkdirSync, readFileSync, statSync, writeFileSync } from "node:fs";
import { join } from "node:path";

import sharp from "sharp";

import { runGeneration } from "../../lib/api/inference";
import { modeById, type ModeId } from "../../lib/pricing/config";
import type { MediaItem } from "../../lib/media/types";

type Spec = { id: string; category?: string; prompt: string; mode: ModeId; seed: number; n?: number };
type Prompts = { negativePrompt: string; hero: Spec; items: Spec[] };

const ROOT = process.env.SHOWCASE_OUT ?? join(import.meta.dirname, "..", "..");
const OUT_DIR = join(ROOT, "public", "showcase");
const MANIFEST = join(ROOT, "lib", "media", "manifest.json");
const GUIDANCE = 6.5;

const prompts = JSON.parse(readFileSync(join(import.meta.dirname, "prompts.json"), "utf8")) as Prompts;
const manifest: MediaItem[] = existsSync(MANIFEST) ? JSON.parse(readFileSync(MANIFEST, "utf8")) : [];
const done = new Set(manifest.map((image) => image.id));

/** The hero is one batch of four: seeds follow the studio's batch rule (seed, seed+1, ...). */
const jobs: (Spec & { category: string })[] = [
  ...Array.from({ length: prompts.hero.n ?? 4 }, (_, i) => ({
    ...prompts.hero,
    id: `hero-${i + 1}`,
    category: "hero",
    seed: prompts.hero.seed + i,
  })),
  ...prompts.items.map((item) => ({ ...item, category: item.category ?? "other" })),
].slice(0, process.env.DRY_RUN ? 3 : undefined);

mkdirSync(OUT_DIR, { recursive: true });
mkdirSync(join(ROOT, "lib", "media"), { recursive: true });
let spentMicros = 0;

for (const job of jobs) {
  const files = [`${job.id}.webp`, `${job.id}-384.webp`].map((f) => join(OUT_DIR, f));
  if (done.has(job.id) && files.every(existsSync)) continue;

  const mode = modeById(job.mode);
  if (!mode) throw new Error(`${job.id}: unknown mode ${job.mode}`);

  const started = Date.now();
  const result = await runGeneration({
    prompt: job.prompt,
    negativePrompt: prompts.negativePrompt,
    variantId: mode.variantId,
    steps: mode.steps,
    guidance: GUIDANCE,
    seed: job.seed,
    width: 1024,
    height: 1024,
  });
  const png = Buffer.from(result.imageUrl.replace(/^data:image\/png;base64,/, ""), "base64");
  await sharp(png).resize(768).webp({ quality: 84 }).toFile(files[0]);
  await sharp(png).resize(384).webp({ quality: 80 }).toFile(files[1]);

  const poster = (file: string, width: number) => ({
    path: `/showcase/${file.split("/").pop()}`,
    format: "webp" as const,
    width,
    height: width,
    bytes: statSync(file).size,
  });
  const entry: MediaItem = {
    id: job.id,
    kind: "still",
    category: job.category,
    aspect: "1:1",
    width: 1024,
    height: 1024,
    model: "sdxl",
    mode: mode.id,
    variantId: mode.variantId,
    steps: mode.steps,
    guidance: GUIDANCE,
    seeds: [job.seed],
    prompts: [job.prompt],
    negativePrompt: prompts.negativePrompt,
    priceMicros: mode.priceMicros,
    // Warm time: a cold start's one-off engine load is not what making this
    // image costs, and the first image of a run would otherwise wear it.
    gpuSeconds: Math.round(result.metrics.latencyMs.total - (result.metrics.cold ? result.metrics.latencyMs.coldLoad : 0)) / 1000,
    post: [],
    posters: [poster(files[0], 768), poster(files[1], 384)],
    createdAt: new Date().toISOString().slice(0, 10),
  };
  const at = manifest.findIndex((image) => image.id === job.id);
  if (at >= 0) manifest[at] = entry;
  else manifest.push(entry);
  // Written after every image, so an interrupted run resumes where it stopped.
  writeFileSync(MANIFEST, JSON.stringify(manifest, null, 2) + "\n");

  spentMicros += mode.priceMicros;
  console.log(`${job.id}  ${mode.label}  ${entry.gpuSeconds}s on the GPU  ${((Date.now() - started) / 1000).toFixed(1)}s wall`);
}

console.log(`\n${manifest.length} images in the manifest; this run made ${jobs.length} worth $${(spentMicros / 1e6).toFixed(4)} at list price.`);
