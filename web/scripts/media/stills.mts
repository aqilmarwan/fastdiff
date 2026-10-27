/**
 * Render candidates for shots in scripts/media/shots.json
 * (docs/frontend-rebuild-prompt.md, 18.5, 18.6 and 18.10).
 *
 *   INFERENCE_URLS=<sdxl>,<flux> pnpm media:stills A1-wide D1 E7 [--candidates 2] [--sheet lab] [--shots <file>]
 *
 * Candidates already in .media-work are not rendered again, so a batch made on
 * Modal (serverless/modal_media.py::stills) is sheeted with no URLs at all.
 *
 * Every candidate goes through the same inference client the product uses, at
 * the shot's real size, with a seed derived from the shot id -- so a pick is
 * reproducible through /v1 exactly as rendered. Full-size PNGs land in
 * .media-work/<shot>/<mode>-<seed>.png (out of git), with a contact sheet per run in
 * .media-work/sheets/, each tile labelled with its shot and seed.
 */

import { existsSync, mkdirSync, readFileSync, writeFileSync } from "node:fs";
import { join } from "node:path";
import { parseArgs } from "node:util";

import sharp from "sharp";

import { runGeneration } from "../../lib/api/inference";
import { modeById, type ModeId } from "../../lib/pricing/config";

type Shot = { id: string; mode: string; width: number; height: number; candidates: number; prompt: string };

const WEB = join(import.meta.dirname, "..", "..");
const WORK = join(WEB, ".media-work");
const { positionals, values } = parseArgs({
  allowPositionals: true,
  options: {
    candidates: { type: "string" },
    sheet: { type: "string", default: "candidates" },
    mode: { type: "string" },
    // Another list of shots in the same shape, e.g. scripts/media/lab.json.
    shots: { type: "string", default: join(import.meta.dirname, "shots.json") },
  },
});

const { shots, negativePrompt } = JSON.parse(readFileSync(values.shots, "utf8")) as {
  shots: Shot[];
  negativePrompt: string;
};

/** A seed per shot and candidate: crc32 of "<id>:<n>", never 0 (0 would ask for a random one). */
export function seedFor(id: string, n: number): number {
  let crc = 0xffffffff;
  for (const byte of new TextEncoder().encode(`${id}:${n}`)) {
    crc ^= byte;
    for (let k = 0; k < 8; k++) crc = (crc >>> 1) ^ (0xedb88320 & -(crc & 1));
  }
  return ((crc ^ 0xffffffff) >>> 0) % 2_147_483_646 + 1;
}

const chosen = positionals.length ? positionals.map((id) => shots.find((shot) => shot.id === id) ?? fail(`no shot ${id} in shots.json`)) : shots;
function fail(message: string): never {
  throw new Error(message);
}

const tiles: { file: string; label: string }[] = [];
for (const shot of chosen) {
  const modes = (values.mode ?? shot.mode).split("+");
  const count = Number(values.candidates ?? shot.candidates);
  for (const modeName of modes) {
    const mode = modeById(modeName as ModeId) ?? fail(`no mode ${modeName} in lib/pricing/config.ts`);
    // A prompt-only mode (Sharp) runs as the studio runs it: no guidance, no negative prompt.
    const guidance = mode.promptOnly ? 0 : 6.5;
    for (let n = 0; n < count; n++) {
      const seed = seedFor(shot.id, n);
      const folder = join(WORK, shot.id);
      mkdirSync(folder, { recursive: true });
      const file = join(folder, `${modeName}-${seed}.png`);
      if (!existsSync(file)) {
        const started = Date.now();
        const result = await runGeneration({
          prompt: shot.prompt,
          negativePrompt: mode.promptOnly ? "" : negativePrompt,
          variantId: mode.variantId,
          steps: mode.steps,
          guidance,
          seed,
          width: shot.width,
          height: shot.height,
        });
        writeFileSync(file, Buffer.from(result.imageUrl.split(",", 2)[1], "base64"));
        writeFileSync(
          file.replace(/\.png$/, ".json"),
          JSON.stringify({ shot: shot.id, mode: modeName, seed, prompt: shot.prompt, metrics: result.metrics }, null, 2),
        );
        console.log(`${shot.id} ${modeName} seed ${seed}: ${((Date.now() - started) / 1000).toFixed(1)}s`);
      }
      tiles.push({ file, label: `${shot.id} · ${modeName} · ${seed}` });
    }
  }
}

// One sheet, rows of four, every tile at a common height, labelled.
const HEIGHT = 300;
const rendered = await Promise.all(
  tiles.map(async ({ file, label }) => {
    const image = sharp(file).resize({ height: HEIGHT });
    const { width = HEIGHT } = await image.clone().toBuffer({ resolveWithObject: true }).then((r) => r.info);
    const caption = Buffer.from(
      `<svg width="${width}" height="26"><rect width="100%" height="100%" fill="#0f0f0f"/><text x="6" y="18" font-family="monospace" font-size="13" fill="#f5f5f5">${label}</text></svg>`,
    );
    const buffer = await image.extend({ bottom: 26, background: "#0f0f0f" }).composite([{ input: caption, top: HEIGHT, left: 0 }]).png().toBuffer();
    return { buffer, width };
  }),
);
const rows: (typeof rendered)[] = [];
for (let i = 0; i < rendered.length; i += 4) rows.push(rendered.slice(i, i + 4));
const sheetWidth = Math.max(...rows.map((row) => row.reduce((sum, tile) => sum + tile.width + 8, 0)));
const composites = rows.flatMap((row, r) => {
  let x = 0;
  return row.map((tile) => {
    const placed = { input: tile.buffer, left: x, top: r * (HEIGHT + 34) };
    x += tile.width + 8;
    return placed;
  });
});
mkdirSync(join(WORK, "sheets"), { recursive: true });
const sheet = join(WORK, "sheets", `${values.sheet}.jpg`);
await sharp({ create: { width: sheetWidth, height: rows.length * (HEIGHT + 34), channels: 3, background: "#0f0f0f" } })
  .composite(composites)
  .jpeg({ quality: 88 })
  .toFile(sheet);
console.log(`sheet: ${sheet}`);
