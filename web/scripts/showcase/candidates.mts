/**
 * Curate the showcase: render alternate seeds for prompts whose image missed,
 * so a person can pick the one that shows what its caption says.
 *
 *   INFERENCE_URLS=https://<sdxl-app> pnpm showcase:candidates product-001 product-010
 *   (CANDIDATES=8 seeds each by default; CANDIDATES_OUT=<dir>, default
 *   .showcase-candidates/. MODE=max tries another mode than the prompt's.)
 *
 * Writes one contact sheet per id, each tile labelled with its seed. Picking
 * one is an edit to scripts/showcase/prompts.json -- its seed, and its mode if
 * the pick came from another -- followed by deleting that id's manifest entry
 * and running showcase:render again, so the site's image is exactly what the
 * prompt, mode and seed make through /v1.
 */

import { mkdirSync, readFileSync } from "node:fs";
import { join } from "node:path";

import sharp from "sharp";

import { runGeneration } from "../../lib/api/inference";
import { modeById, type ModeId } from "../../lib/pricing/config";

type Spec = { id: string; prompt: string; mode: ModeId; seed: number };
type Prompts = { negativePrompt: string; hero: Spec; items: Spec[] };

const GUIDANCE = 6.5;
const TILE = 320;
const COUNT = Number(process.env.CANDIDATES ?? 8);
const OUT_DIR = process.env.CANDIDATES_OUT ?? join(import.meta.dirname, "..", "..", ".showcase-candidates");

const prompts = JSON.parse(readFileSync(join(import.meta.dirname, "prompts.json"), "utf8")) as Prompts;
const ids = process.argv.slice(2);
if (ids.length === 0) throw new Error("name the prompt ids to find candidates for");

mkdirSync(OUT_DIR, { recursive: true });

for (const id of ids) {
  const item = prompts.items.find((candidate) => candidate.id === id);
  if (!item) throw new Error(`${id}: not in prompts.json`);
  const mode = modeById((process.env.MODE as ModeId | undefined) ?? item.mode);
  if (!mode) throw new Error(`${id}: unknown mode`);

  // The prompt's own seed first, then the ones after it.
  const seeds = Array.from({ length: COUNT }, (_, i) => item.seed + i);
  const tiles = await Promise.all(
    seeds.map(async (seed) => {
      const result = await runGeneration({
        prompt: item.prompt,
        negativePrompt: prompts.negativePrompt,
        variantId: mode.variantId,
        steps: mode.steps,
        guidance: GUIDANCE,
        seed,
        width: 1024,
        height: 1024,
      });
      const png = Buffer.from(result.imageUrl.replace(/^data:image\/png;base64,/, ""), "base64");
      const label = Buffer.from(
        `<svg width="${TILE}" height="28"><rect width="100%" height="100%" fill="#0f0f0f"/>` +
          `<text x="8" y="19" font-family="monospace" font-size="15" fill="#f5f5f5">${seed}</text></svg>`,
      );
      return sharp(png)
        .resize(TILE)
        .extend({ bottom: 28, background: "#0f0f0f" })
        .composite([{ input: label, top: TILE, left: 0 }])
        .png()
        .toBuffer();
    }),
  );

  const columns = 4;
  const rows = Math.ceil(tiles.length / columns);
  const file = join(OUT_DIR, `${id}-${mode.id}.png`);
  await sharp({ create: { width: columns * TILE, height: rows * (TILE + 28), channels: 3, background: "#0f0f0f" } })
    .composite(tiles.map((input, i) => ({ input, left: (i % columns) * TILE, top: Math.floor(i / columns) * (TILE + 28) })))
    .png()
    .toFile(file);
  console.log(`${id}  ${mode.label}  ${file}`);
}
