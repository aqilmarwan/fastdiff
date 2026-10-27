/**
 * Encode a seed loop or concept morph from its rendered frames
 * (docs/frontend-rebuild-prompt.md, 18.4.2, 18.4.3 and 18.12), and record it.
 *
 *   modal run serverless/modal_media.py::loop --shots F1 --candidates 2 --out web/.media-work
 *   pnpm media:loop F1 --candidate 1 [--category motion] [--manifest lib/media/manifest.json]
 *
 * Every frame is its own generation, so the clip plays as a frame sequence at
 * 24 fps -- morph keyframes held for half a second -- and its receipt charges
 * every rendered frame at its mode's price. Fails a clip that flashes (WCAG
 * 2.3.1), and a seed loop whose last frame does not lead smoothly back into
 * its first (the seam).
 */

import { execFileSync } from "node:child_process";
import { createHash } from "node:crypto";
import { existsSync, mkdirSync, readFileSync, renameSync, rmSync, statSync, writeFileSync } from "node:fs";
import { join } from "node:path";
import { parseArgs } from "node:util";

import sharp from "sharp";

import { modeById, type ModeId } from "../../lib/pricing/config";
import { budgetFor } from "../../lib/media/budget";
import type { MediaItem, Rendition } from "../../lib/media/types";

const WEB = join(import.meta.dirname, "..", "..");
const FPS = 24;
const KEY_HOLD = 12; // frames: half a second on each morph keyframe

const { positionals, values } = parseArgs({
  allowPositionals: true,
  options: {
    category: { type: "string", default: "motion" },
    manifest: { type: "string", default: "public/m/_lab/manifest.json" },
    work: { type: "string", default: ".media-work" },
    widths: { type: "string", default: "720" },
    /** The selected candidate: frames live in <work>/<shot>/c<n>/ (serverless/modal_media.py::loop). */
    candidate: { type: "string", default: "0" },
    /** The public-domain icon it reimagines (scripts/media/icons.json), whose original is shown beside it. */
    icon: { type: "string" },
  },
});
const id = positionals[0];
if (!id) throw new Error("usage: loop.mts <shot> [--candidate n] [--category motion] [--manifest ...]");

type Meta = {
  kind: "seed-loop" | "concept-morph";
  prompts: string[];
  seeds: number[];
  negativePrompt: string;
  variantId: string;
  mode: ModeId;
  steps: number;
  guidance: number;
  width: number;
  height: number;
  frames: number;
  /** Every generation made, kept or not (serverless/modal_media.py); older captures lack it. */
  renders?: number;
  keys: number[];
  gpuSeconds: number;
};
const work = join(WEB, values.work!, id, `c${values.candidate}`);
const meta = JSON.parse(readFileSync(join(work, "meta.json"), "utf8")) as Meta;
const mode = modeById(meta.mode);
if (!mode) throw new Error(`unknown mode ${meta.mode}`);
const frame = (k: number) => join(work, "frames", `f_${String(k).padStart(4, "0")}.jpg`);

// --- the sequence: every frame once, keyframes held ---------------------------
const sequence: number[] = [];
for (let k = 0; k < meta.frames; k++) {
  const holds = meta.kind === "concept-morph" && meta.keys.includes(k) ? KEY_HOLD : 1;
  for (let h = 0; h < holds; h++) sequence.push(k);
}
const list = join(work, "loop.concat");
writeFileSync(list, sequence.map((k) => `file '${frame(k)}'\nduration ${(1 / FPS).toFixed(6)}`).join("\n") + `\nfile '${frame(sequence.at(-1)!)}'\n`);
const seconds = sequence.length / FPS;

// --- checks: flashes, and the seam ----------------------------------------------
const luminance = await Promise.all(
  Array.from({ length: meta.frames }, async (_, k) => (await sharp(frame(k)).resize(341, 256, { fit: "fill" }).greyscale().stats()).channels[0].mean / 255),
);
const swings = sequence.slice(1).map((k, i) => (Math.abs(luminance[k] - luminance[sequence[i]]) > 0.1 ? i / FPS : null)).filter((t): t is number => t !== null);
for (const at of swings) {
  const inWindow = swings.filter((other) => other >= at && other < at + 1).length;
  if (inWindow > 3) throw new Error(`${id}: ${inWindow} luminance swings within one second at ${at.toFixed(2)}s (flash check)`);
}
async function difference(a: string, b: string): Promise<number> {
  const [x, y] = await Promise.all([a, b].map((f) => sharp(f).resize(256, 256, { fit: "fill" }).raw().toBuffer()));
  let total = 0;
  for (let i = 0; i < x.length; i++) total += Math.abs(x[i] - y[i]);
  return total / x.length;
}
if (meta.kind === "seed-loop") {
  // The seam should look like any other step of the loop, not a cut.
  const steps = await Promise.all([1, Math.floor(meta.frames / 2)].map((k) => difference(frame(k - 1), frame(k))));
  const seam = await difference(frame(meta.frames - 1), frame(0));
  if (seam > 2 * Math.max(...steps)) throw new Error(`${id}: the loop's seam (${seam.toFixed(1)}) is a cut, not a step (${steps.map((s) => s.toFixed(1))})`);
}

// --- encode ----------------------------------------------------------------------
const staging = join(work, "out");
rmSync(staging, { recursive: true, force: true });
mkdirSync(staging, { recursive: true });
const ffmpeg = (args: string[]) =>
  execFileSync("ffmpeg", ["-hide_banner", "-loglevel", "error", "-y", ...args], { stdio: ["ignore", "ignore", "inherit"] });
const videos: Rendition[] = [];
for (const width of values.widths!.split(",").map(Number)) {
  const height = Math.round((width * meta.height) / meta.width / 2) * 2;
  const input = ["-f", "concat", "-safe", "0", "-i", list, "-vf", `fps=${FPS},scale=${width}:${height}:flags=lanczos`, "-an", "-t", seconds.toFixed(3)];
  // Each codec starts at its quality CRF and steps up until the file fits its
  // budget (lib/media/budget.ts). Every frame of a loop is its own generation,
  // so detail changes constantly and the right CRF differs per loop. Past the
  // floor the picture smears, and the run fails rather than ship that.
  const encode = (codec: "av1" | "h264", start: number, floor: number): Rendition => {
    const file = join(staging, `${width}.${codec}.mp4`);
    for (let crf = start; ; crf += 2) {
      const args =
        codec === "av1"
          ? ["-c:v", "libsvtav1", "-preset", "5", "-crf", String(crf), "-pix_fmt", "yuv420p", "-g", String(sequence.length), "-svtav1-params", "log-level=1"]
          : ["-c:v", "libx264", "-preset", "slow", "-crf", String(crf), "-profile:v", "high", "-pix_fmt", "yuv420p"];
      ffmpeg([...input, ...args, "-movflags", "+faststart", file]);
      const rendition: Rendition = { path: file, format: "mp4", codec, width, height, bytes: statSync(file).size };
      const budget = budgetFor({ kind: meta.kind, category: values.category! } as MediaItem, rendition);
      if (budget === null || rendition.bytes <= budget) return rendition;
      if (crf + 2 > floor) throw new Error(`${file}: ${rendition.bytes} bytes is over its ${budget}-byte budget even at CRF ${crf}`);
    }
  };
  videos.push(encode("av1", 36, 48), encode("h264", 24, 32));
}
const posters: Rendition[] = [];
for (const width of [384, 640]) {
  const height = Math.round((width * meta.height) / meta.width);
  for (const format of ["avif", "webp"] as const) {
    const file = join(staging, `poster-${width}.${format}`);
    const image = sharp(frame(0)).resize(width, height);
    await (format === "avif" ? image.avif({ quality: 55, effort: 6 }) : image.webp({ quality: 78 })).toFile(file);
    posters.push({ path: file, format, width, height, bytes: statSync(file).size });
  }
}

// --- content-addressed placement and the record ------------------------------------
const hash = createHash("sha256");
for (const rendition of [...videos, ...posters]) hash.update(readFileSync(rendition.path));
const sha8 = hash.digest("hex").slice(0, 8);
const destination = join(WEB, "public", "m", id, sha8);
mkdirSync(destination, { recursive: true });
const place = (rendition: Rendition): Rendition => {
  const name = rendition.path.split("/").pop()!;
  renameSync(rendition.path, join(destination, name));
  return { ...rendition, path: `/m/${id}/${sha8}/${name}` };
};

const item: MediaItem = {
  id,
  kind: meta.kind,
  category: values.category!,
  aspect: meta.width === meta.height ? "1:1" : meta.width > meta.height ? (meta.width / meta.height > 2 ? "21:9" : "16:9") : "9:16",
  width: meta.width,
  height: meta.height,
  model: meta.variantId.includes("schnell") ? "flux-schnell" : "sdxl",
  mode: mode.id,
  variantId: meta.variantId,
  steps: meta.steps,
  guidance: meta.guidance,
  seeds: meta.seeds,
  prompts: meta.prompts,
  negativePrompt: meta.negativePrompt,
  frames: meta.frames,
  ...(meta.renders && meta.renders > meta.frames ? { renders: meta.renders } : {}),
  fps: FPS,
  timing: "frame-sequence",
  // Every generation made is charged as one, kept or not.
  priceMicros: (meta.renders ?? meta.frames) * mode.priceMicros,
  gpuSeconds: meta.gpuSeconds,
  post: [],
  posters: posters.map(place).sort((a, b) => b.width - a.width),
  videos: videos.map(place),
  ...(values.icon ? { icon: values.icon } : {}),
  createdAt: new Date().toISOString().slice(0, 10),
};
const manifestPath = join(WEB, values.manifest!);
mkdirSync(join(manifestPath, ".."), { recursive: true });
const manifest: MediaItem[] = existsSync(manifestPath) ? JSON.parse(readFileSync(manifestPath, "utf8")) : [];
const at = manifest.findIndex((entry) => entry.id === id);
if (at >= 0) manifest[at] = item;
else manifest.push(item);
writeFileSync(manifestPath, JSON.stringify(manifest, null, 2) + "\n");
console.log(`${id} (${meta.kind}): ${meta.frames} frames, ${seconds.toFixed(2)}s at ${FPS} fps, ${swings.length} luminance swings`);
for (const video of item.videos!) console.log(`  ${video.path}  ${(video.bytes / 1024).toFixed(0)} KB`);
