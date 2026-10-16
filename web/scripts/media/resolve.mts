/**
 * Encode a Resolve clip from its captured frames (docs/frontend-rebuild-prompt.md,
 * 17.4 and 18.4.1), and record it in a manifest.
 *
 *   modal run serverless/modal_media.py::resolve --id hero-1 ... --out web/.media-work
 *   pnpm media:resolve hero-1 --look noise --category lab [--manifest public/m/_lab/manifest.json]
 *
 * The timeline is the generation's real one: a 0.6s hold on the first frame,
 * then each denoise step for its measured share of the denoise time, the VAE
 * decode on the last step's frame, and a 3s hold on the finished image -- so
 * the page's ticker, driven by the manifest's timeline, lands with the image.
 *
 * Writes content-addressed files to public/m/<id>/<sha8>/ (out of git; R2 in
 * production), AV1 first and H.264 for every browser, posters of the finished
 * frame in AVIF and WebP, and fails on a clip that flashes (WCAG 2.3.1).
 */

import { execFileSync } from "node:child_process";
import { createHash } from "node:crypto";
import { existsSync, mkdirSync, readFileSync, renameSync, rmSync, statSync, writeFileSync } from "node:fs";
import { join } from "node:path";
import { parseArgs } from "node:util";

import sharp from "sharp";

import { modeById, type ModeId } from "../../lib/pricing/config";
import type { MediaItem, Rendition } from "../../lib/media/types";

const WEB = join(import.meta.dirname, "..", "..");
const LEAD_IN = 0.6;
const HOLD = 3;
const FPS = 60;

const { positionals, values } = parseArgs({
  allowPositionals: true,
  options: {
    look: { type: "string", default: "noise" },
    /** Record it under another id (e.g. one per look); defaults to the capture id. */
    as: { type: "string" },
    category: { type: "string", default: "lab" },
    manifest: { type: "string", default: "public/m/_lab/manifest.json" },
    work: { type: "string", default: ".media-work" },
    widths: { type: "string", default: "720,1024" },
    crf: { type: "string" },
    "crf-h264": { type: "string" },
  },
});
const capture = positionals[0];
if (!capture) throw new Error("usage: resolve.mts <id> [--look noise|forming] [--category ...] [--manifest ...]");

type Meta = {
  prompt: string;
  negativePrompt: string;
  seed: number;
  variantId: string;
  mode: ModeId;
  steps: number;
  guidance: number;
  width: number;
  height: number;
  denoiseMs: number;
  vaeMs: number;
};
const work = join(WEB, values.work!, capture);
const id = values.as ?? capture;
const meta = JSON.parse(readFileSync(join(work, "meta.json"), "utf8")) as Meta;
const frames = join(work, values.look!);
const mode = modeById(meta.mode);
if (!mode) throw new Error(`unknown mode ${meta.mode}`);

// --- the real timeline -------------------------------------------------------
const denoise = meta.denoiseMs / 1000;
const vae = meta.vaeMs / 1000;
const perStep = denoise / meta.steps;
const durations = Array.from({ length: meta.steps + 1 }, (_, k) => {
  if (k === 0) return LEAD_IN + perStep;
  if (k < meta.steps - 1) return perStep;
  if (k === meta.steps - 1) return perStep + vae; // the last step's frame shows while the VAE decodes
  return HOLD; // the finished image
});
const concat = durations
  .map((seconds, k) => `file '${join(frames, `f_${String(k).padStart(3, "0")}.jpg`)}'\nduration ${seconds.toFixed(6)}`)
  .join("\n");
const list = join(work, `${values.look}.concat`);
// The concat demuxer shows the last entry for one frame unless the file is
// repeated, and the repeat then holds for its own duration too; cutting the
// output (-t) to the timeline's exact length makes the hold exactly HOLD.
writeFileSync(list, `${concat}\nfile '${join(frames, `f_${String(meta.steps).padStart(3, "0")}.jpg`)}'\nduration 1\n`);
const clipSeconds = durations.reduce((sum, seconds) => sum + seconds, 0);

// --- flash check (WCAG 2.3.1): no more than 3 large luminance swings a second --
const luminance = await Promise.all(
  durations.map(async (_, k) => {
    const stats = await sharp(join(frames, `f_${String(k).padStart(3, "0")}.jpg`)).resize(341, 256, { fit: "fill" }).greyscale().stats();
    return stats.channels[0].mean / 255;
  }),
);
let t = 0;
const swings: number[] = [];
for (let k = 1; k < luminance.length; k++) {
  t += durations[k - 1];
  if (Math.abs(luminance[k] - luminance[k - 1]) > 0.1) swings.push(t);
}
for (const at of swings) {
  const inWindow = swings.filter((other) => other >= at && other < at + 1).length;
  if (inWindow > 3) throw new Error(`${id}: ${inWindow} luminance swings within one second at ${at.toFixed(2)}s (flash check)`);
}

// --- encode ------------------------------------------------------------------
const staging = join(work, "out");
rmSync(staging, { recursive: true, force: true });
mkdirSync(staging, { recursive: true });
const widths = values.widths!.split(",").map(Number);
// Static is close to incompressible, and every bit spent reproducing it exactly
// is wasted: at AV1 CRF 50 the noise frames look the same as at 38 and the held
// final frame still measures 42 dB PSNR against the source (2026-10-16). The
// "forming" look is all smooth image and keeps a conservative CRF.
const CRF = { noise: { av1: "46", h264: "28" }, forming: { av1: "34", h264: "23" } }[values.look as "noise" | "forming"];
const av1Crf = values.crf ?? CRF.av1;
const h264Crf = values["crf-h264"] ?? CRF.h264;
const ffmpeg = (args: string[]) =>
  execFileSync("ffmpeg", ["-hide_banner", "-loglevel", "error", "-y", ...args, ], { stdio: ["ignore", "ignore", "inherit"] });

const videos: Rendition[] = [];
for (const width of widths) {
  const height = Math.round((width * meta.height) / meta.width / 2) * 2;
  const input = ["-f", "concat", "-safe", "0", "-i", list, "-vf", `fps=${FPS},scale=${width}:${height}:flags=lanczos`, "-an", "-t", clipSeconds.toFixed(3)];
  const av1 = join(staging, `${width}.av1.mp4`);
  ffmpeg([...input, "-c:v", "libsvtav1", "-preset", "5", "-crf", av1Crf, "-pix_fmt", "yuv420p", "-g", "240", "-svtav1-params", "log-level=1", "-movflags", "+faststart", av1]);
  const h264 = join(staging, `${width}.h264.mp4`);
  ffmpeg([...input, "-c:v", "libx264", "-preset", "slow", "-crf", h264Crf, "-profile:v", "high", "-pix_fmt", "yuv420p", "-movflags", "+faststart", h264]);
  videos.push(
    { path: av1, format: "mp4", codec: "av1", width, height, bytes: statSync(av1).size },
    { path: h264, format: "mp4", codec: "h264", width, height, bytes: statSync(h264).size },
  );
}

const posters: Rendition[] = [];
for (const width of [640, ...widths.filter((w) => w > 640)]) {
  const height = Math.round((width * meta.height) / meta.width);
  for (const format of ["avif", "webp"] as const) {
    const file = join(staging, `poster-${width}.${format}`);
    const image = sharp(join(work, "final.png")).resize(width, height);
    await (format === "avif" ? image.avif({ quality: 55, effort: 6 }) : image.webp({ quality: 78 })).toFile(file);
    posters.push({ path: file, format, width, height, bytes: statSync(file).size });
  }
}

// Filmstrip: seven real steps, noise to image, for the scroll story (8.1, chapter 2).
const filmstrip: (Rendition & { step: number })[] = [];
for (const step of [0, 5, 10, 15, 20, 25, meta.steps]) {
  const file = join(staging, `step-${String(step).padStart(2, "0")}.webp`);
  const width = 384;
  const height = Math.round((width * meta.height) / meta.width);
  await sharp(join(frames, `f_${String(step).padStart(3, "0")}.jpg`)).resize(width, height).webp({ quality: 74 }).toFile(file);
  filmstrip.push({ path: file, format: "webp", width, height, bytes: statSync(file).size, step });
}

// --- content-addressed placement ---------------------------------------------
const hash = createHash("sha256");
for (const rendition of [...videos, ...posters, ...filmstrip]) hash.update(readFileSync(rendition.path));
const sha8 = hash.digest("hex").slice(0, 8);
const destination = join(WEB, "public", "m", id, sha8);
mkdirSync(destination, { recursive: true });
const place = (rendition: Rendition): Rendition => {
  const name = rendition.path.split("/").pop()!;
  renameSync(rendition.path, join(destination, name));
  return { ...rendition, path: `/m/${id}/${sha8}/${name}` };
};

const run = Math.round((meta.denoiseMs + meta.vaeMs)) / 1000;
const item: MediaItem = {
  id,
  kind: "resolve",
  category: values.category!,
  aspect: meta.width === meta.height ? "1:1" : meta.width > meta.height ? (meta.width / meta.height > 2 ? "21:9" : "16:9") : "9:16",
  width: meta.width,
  height: meta.height,
  model: "sdxl",
  mode: mode.id,
  variantId: meta.variantId,
  steps: meta.steps,
  guidance: meta.guidance,
  seeds: [meta.seed],
  prompts: [meta.prompt],
  negativePrompt: meta.negativePrompt,
  // One generation, shown step by step: the receipt is one image.
  frames: 1,
  fps: FPS,
  timing: "real-speed",
  timeline: { leadIn: LEAD_IN, run, hold: HOLD },
  priceMicros: mode.priceMicros,
  gpuSeconds: run,
  post: [],
  posters: posters.map(place).sort((a, b) => b.width - a.width),
  videos: videos.map(place),
  filmstrip: filmstrip.map((frame) => ({ ...place(frame), step: frame.step })),
  createdAt: new Date().toISOString().slice(0, 10),
};

const manifestPath = join(WEB, values.manifest!);
mkdirSync(join(manifestPath, ".."), { recursive: true });
const manifest: MediaItem[] = existsSync(manifestPath) ? JSON.parse(readFileSync(manifestPath, "utf8")) : [];
const at = manifest.findIndex((entry) => entry.id === id);
if (at >= 0) manifest[at] = item;
else manifest.push(item);
writeFileSync(manifestPath, JSON.stringify(manifest, null, 2) + "\n");

console.log(`${id} (${values.look}): ${clipSeconds.toFixed(2)}s clip, run ${run}s, ${swings.length} luminance swings`);
for (const video of item.videos!) console.log(`  ${video.path}  ${(video.bytes / 1024).toFixed(0)} KB`);
for (const poster of item.posters) console.log(`  ${poster.path}  ${(poster.bytes / 1024).toFixed(0)} KB`);
