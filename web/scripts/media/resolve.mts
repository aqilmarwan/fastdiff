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
import { copyFileSync, existsSync, mkdirSync, readFileSync, rmSync, statSync, writeFileSync } from "node:fs";
import { join } from "node:path";
import { parseArgs } from "node:util";

import sharp from "sharp";

import { UPSCALE_PRICE_MICROS, modeById, type ModeId } from "../../lib/pricing/config";
import type { MediaItem, PostStep, Rendition } from "../../lib/media/types";
import { budgetFor } from "../../lib/media/budget";
import { depthRendition, encodePosters, placer, swatchOf } from "./encode.mjs";

const WEB = join(import.meta.dirname, "..", "..");
const LEAD_IN = 0.6;
const HOLD = 3;
const FPS = 60;

const { positionals, values } = parseArgs({
  allowPositionals: true,
  options: {
    look: { type: "string", default: "noise" },
    /** The look the scroll story's filmstrip is cut from; defaults to the clip's. */
    "filmstrip-look": { type: "string" },
    /** The filmstrip's frame width, and the shape it is cropped to ("7:4"); defaults to 384 and the clip's own. */
    "filmstrip-width": { type: "string", default: "384" },
    "filmstrip-aspect": { type: "string" },
    /** Record it under another id (e.g. one per look); defaults to the capture id. */
    as: { type: "string" },
    category: { type: "string", default: "lab" },
    manifest: { type: "string", default: "public/m/_lab/manifest.json" },
    work: { type: "string", default: ".media-work" },
    widths: { type: "string", default: "720,1024" },
    crf: { type: "string" },
    "crf-h264": { type: "string" },
    /** The finished image Upscale 2x made of this capture (modal_media.py::upscale): posters are cut from it, and the receipt adds the step and its price. */
    upscaled: { type: "string" },
    /** Its depth map (pipelines/media_depth.py), for parallax. */
    depth: { type: "string" },
    /** The public-domain icon it reimagines (scripts/media/icons.json), whose original is shown beside it. */
    icon: { type: "string" },
  },
});
const capture = positionals[0];
if (!capture) throw new Error("usage: resolve.mts <id> [--look noise|forming] [--filmstrip-look noise|forming] [--category ...] [--manifest ...]");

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
const aspectOf = ({ width, height }: { width: number; height: number }) =>
  width === height ? "1:1" : width > height ? (width / height > 2 ? "21:9" : "16:9") : "9:16";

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
// final frame still measures 42 dB PSNR against the source (2026-10-16). At 46
// the AV1 file came out larger than H.264 at 28, so the browsers that prefer it
// paid more; 54 is smaller than H.264 and keeps the final frame at 42.7 dB
// (A1-wide, 2026-10-17). The "forming" look is all smooth image: AV1 at 40
// is indistinguishable from 34 on it and no longer larger than H.264 at 23
// (the stage, 2026-10-18).
const CRF = { noise: { av1: 54, h264: 28 }, forming: { av1: 40, h264: 23 } }[values.look as "noise" | "forming"];
const av1Crf = values.crf ? Number(values.crf) : CRF.av1;
const h264Crf = values["crf-h264"] ? Number(values["crf-h264"]) : CRF.h264;
const ffmpeg = (args: string[]) =>
  execFileSync("ffmpeg", ["-hide_banner", "-loglevel", "error", "-y", ...args, ], { stdio: ["ignore", "ignore", "inherit"] });

const videos: Rendition[] = [];
for (const width of widths) {
  const height = Math.round((width * meta.height) / meta.width / 2) * 2;
  const input = ["-f", "concat", "-safe", "0", "-i", list, "-vf", `fps=${FPS},scale=${width}:${height}:flags=lanczos`, "-an", "-t", clipSeconds.toFixed(3)];
  // Each codec starts at its look's CRF and steps up until the file fits its
  // budget (lib/media/budget.ts), as loops do: how much a clip costs depends on
  // its picture, and a phone's 900 KB is tighter than a desktop's 2.5 MB. Eight
  // steps past the start the picture smears, and the run fails rather than ship that.
  const encode = (codec: "av1" | "h264", start: number): Rendition => {
    const file = join(staging, `${width}.${codec}.mp4`);
    for (let crf = start; ; crf += 2) {
      const args =
        codec === "av1"
          ? ["-c:v", "libsvtav1", "-preset", "5", "-crf", String(crf), "-pix_fmt", "yuv420p", "-g", "240", "-svtav1-params", "log-level=1"]
          : ["-c:v", "libx264", "-preset", "slow", "-crf", String(crf), "-profile:v", "high", "-pix_fmt", "yuv420p"];
      ffmpeg([...input, ...args, "-movflags", "+faststart", file]);
      const rendition: Rendition = { path: file, format: "mp4", codec, width, height, bytes: statSync(file).size };
      const budget = budgetFor({ kind: "resolve", category: values.category!, aspect: aspectOf(meta) } as MediaItem, rendition);
      if (budget === null || rendition.bytes <= budget) return rendition;
      if (crf + 2 > start + 8) throw new Error(`${file}: ${rendition.bytes} bytes is over its ${budget}-byte budget even at CRF ${crf}`);
    }
  };
  videos.push(encode("av1", av1Crf), encode("h264", h264Crf));
}

const posterSource = values.upscaled ?? join(work, "final.png");
const posters = await encodePosters(posterSource, { category: values.category!, kind: "resolve" }, staging);
const post: PostStep[] = values.upscaled ? [{ op: "upscale-2x", priceMicros: UPSCALE_PRICE_MICROS, tool: "Real-ESRGAN x2plus" }] : [];
let depth: Rendition | undefined;
if (values.depth) {
  copyFileSync(values.depth, join(staging, "depth.png"));
  depth = await depthRendition(join(staging, "depth.png"));
}

// Filmstrip: real steps, noise to image, for the scroll story (8.1, chapter 2).
const filmstripFrames = join(work, values["filmstrip-look"] ?? values.look!);
// Cropped to the story's frame when it asks for a shape: one crop for every
// frame, taken from the finished image's most salient region, so the strip
// never shifts from step to step.
const [aspectW, aspectH] = (values["filmstrip-aspect"] ?? `${meta.width}:${meta.height}`).split(":").map(Number);
const crop =
  aspectW * meta.height < aspectH * meta.width
    ? { width: Math.round((meta.height * aspectW) / aspectH), height: meta.height }
    : { width: meta.width, height: Math.round((meta.width * aspectH) / aspectW) };
const { info: salient } = await sharp(join(work, "final.png"))
  .resize({ ...crop, fit: "cover", position: sharp.strategy.attention })
  .toBuffer({ resolveWithObject: true });
const region = { left: Math.abs(salient.cropOffsetLeft ?? 0), top: Math.abs(salient.cropOffsetTop ?? 0), ...crop };
const filmstrip: (Rendition & { step: number })[] = [];
// Seven evenly spaced steps (0, 5, ... 30 for SDXL's thirty), fewer when the model takes fewer (FLUX's four).
const filmstripSteps = [...new Set(Array.from({ length: 7 }, (_, k) => Math.round((k * meta.steps) / 6)))];
for (const step of filmstripSteps) {
  const file = join(staging, `step-${String(step).padStart(2, "0")}.webp`);
  const width = Number(values["filmstrip-width"]);
  const height = Math.round((width * crop.height) / crop.width);
  await sharp(join(filmstripFrames, `f_${String(step).padStart(3, "0")}.jpg`))
    .extract(region)
    .resize(width, height)
    .webp({ quality: 74 })
    .toFile(file);
  filmstrip.push({ path: file, format: "webp", width, height, bytes: statSync(file).size, step });
}

// --- content-addressed placement ---------------------------------------------
const place = placer(id, [...videos, ...posters, ...filmstrip, ...(depth ? [depth] : [])]);

const run = Math.round((meta.denoiseMs + meta.vaeMs)) / 1000;
const item: MediaItem = {
  id,
  kind: "resolve",
  category: values.category!,
  aspect: aspectOf(meta),
  width: meta.width,
  height: meta.height,
  model: meta.variantId.includes("schnell") ? "flux-schnell" : "sdxl",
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
  priceMicros: mode.priceMicros + post.reduce((sum, step) => sum + ("priceMicros" in step ? step.priceMicros : 0), 0),
  gpuSeconds: run,
  post,
  posters: posters.map(place),
  ...(depth ? { depthMap: place(depth) } : {}),
  swatch: await swatchOf(join(work, "final.png")),
  videos: videos.map(place),
  ...(values.icon ? { icon: values.icon } : {}),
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
