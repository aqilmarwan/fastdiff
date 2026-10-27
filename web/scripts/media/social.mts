/**
 * Social cuts (docs/frontend-rebuild-prompt.md, 18.5 K): 6 to 8 second H.264
 * clips at 1080 x 1920 and 1080 x 1080, made from the approved media, with the
 * receipt and the wordmark burned in as an end card.
 *
 *   pnpm media:social [cut ids...]
 *
 * Three stage Resolves (9:16), two morph loops (F3 square, F4 letterboxed in
 * 9:16), the typography reveal (D1's own four FLUX steps, square and
 * letterboxed), and a before-and-after per stage icon: the original, labelled
 * as not ours and letterboxed (never cropped), wipes to the image we made
 * (18.5 K, 18.15). A Resolve cut keeps its real timeline and draws its ticker
 * from ffmpeg's own clock, so the seconds and the price count exactly as the
 * site's do. Text is set in the brand's faces (app/_og, OFL), inside the
 * platforms' safe areas: nothing in the top 12% or the bottom 20%.
 *
 * Each cut is recorded in the manifest as kind "social-cut", category
 * "social-cuts", with an "overlay" post step: the receipt says the text was
 * added. Files go under public/m/<id>/<sha8>/ like every other item.
 */

import { execFileSync } from "node:child_process";
import { mkdirSync, readFileSync, rmSync, statSync, writeFileSync } from "node:fs";
import { join } from "node:path";
import { parseArgs } from "node:util";

import sharp from "sharp";

import { microsToUsd, modeById } from "../../lib/pricing/config";
import { formatUsd } from "../../lib/pricing/format";
import type { MediaItem, Original, Rendition } from "../../lib/media/types";
import { WEB, encodePosters, placer } from "./encode.mjs";

const WORK = join(WEB, ".media-work");
const MANIFEST = join(WEB, "lib", "media", "manifest.json");
const FONT = {
  display: join(WEB, "app", "_og", "ArchivoExpanded-ExtraBold.ttf"),
  body: join(WEB, "app", "_og", "Archivo-Medium.ttf"),
  mono: join(WEB, "app", "_og", "GeistMono-Medium.ttf"),
};
const COLOR = { ink: "0x0f0f0f", fg: "0xf6f1e7", muted: "0xb3ac9f", price: "0x7df0a0", onPrice: "0x06200f" };
const FPS = 30;
const LEAD_IN = 0.6;
const HOLD = 3;
const END_CARD = 2.2;

type Source =
  | { kind: "resolve"; capture: string; look: "noise" | "forming"; item: string }
  | { kind: "loop"; shot: string; candidate: string; item: string }
  /** The item's icon's original, wiping to the capture's finished image. */
  | { kind: "reveal"; capture: string; item: string };
type Cut = { id: string; aspect: "9:16" | "1:1"; fit: "cover" | "letterbox"; source: Source };

const CUTS: Cut[] = [
  { id: "social-a1", aspect: "9:16", fit: "cover", source: { kind: "resolve", capture: "A1-vert", look: "noise", item: "A1-vert" } },
  { id: "social-a2", aspect: "9:16", fit: "cover", source: { kind: "resolve", capture: "A2-vert", look: "noise", item: "A2-vert" } },
  { id: "social-a3", aspect: "9:16", fit: "cover", source: { kind: "resolve", capture: "A3-vert", look: "noise", item: "A3-vert" } },
  { id: "social-f3", aspect: "1:1", fit: "cover", source: { kind: "loop", shot: "F3", candidate: "c1", item: "F3" } },
  { id: "social-f4", aspect: "9:16", fit: "letterbox", source: { kind: "loop", shot: "F4", candidate: "c1", item: "F4" } },
  { id: "social-d1-square", aspect: "1:1", fit: "cover", source: { kind: "resolve", capture: "D1", look: "noise", item: "d1" } },
  { id: "social-d1", aspect: "9:16", fit: "letterbox", source: { kind: "resolve", capture: "D1", look: "noise", item: "d1" } },
  { id: "social-reveal-a1", aspect: "9:16", fit: "cover", source: { kind: "reveal", capture: "A1-vert", item: "A1-vert" } },
  { id: "social-reveal-a2", aspect: "9:16", fit: "cover", source: { kind: "reveal", capture: "A2-vert", item: "A2-vert" } },
  { id: "social-reveal-a3", aspect: "9:16", fit: "cover", source: { kind: "reveal", capture: "A3-vert", item: "A3-vert" } },
];
/** A before-and-after: the original held, the wipe, then ours held. */
const REVEAL = { original: 2.2, wipe: 0.8, ours: 2.5 };
const originals = new Map((JSON.parse(readFileSync(join(WEB, "lib", "media", "originals.json"), "utf8")) as Original[]).map((each) => [each.icon, each]));

const { positionals } = parseArgs({ allowPositionals: true });
const chosen = positionals.length ? CUTS.filter((cut) => positionals.includes(cut.id)) : CUTS;
const manifest = JSON.parse(readFileSync(MANIFEST, "utf8")) as MediaItem[];
const byId = new Map(manifest.map((item) => [item.id, item]));

/** Text for drawtext: its own escaping, then the filtergraph's. */
const text = (value: string) => value.replace(/\\/g, "\\\\\\\\").replace(/'/g, "\u2019").replace(/:/g, "\\:").replace(/%/g, "\\%");
const usd = (micros: number) => formatUsd(microsToUsd(micros));
/** "Centshot" in Archivo Expanded ExtraBold is 5.725 em wide (its own advance widths): what centres the lockup. */
const WORDMARK_EM = 5.725;
/** Geist Mono advances every glyph 0.6 em, so a line's width is known before it is drawn. */
const MONO_EM = 0.6;

const made: MediaItem[] = [];
for (const cut of chosen) {
  const item = byId.get(cut.source.item);
  if (!item) throw new Error(`${cut.id}: no manifest item ${cut.source.item}`);
  const mode = modeById(item.mode)!;
  const [W, H] = cut.aspect === "9:16" ? [1080, 1920] : [1080, 1080];
  const staging = join(WORK, "_social", cut.id);
  rmSync(staging, { recursive: true, force: true });
  mkdirSync(staging, { recursive: true });

  // --- the clip: real frames on their real timeline ------------------------------
  const list: string[] = [];
  let clipSeconds = 0;
  let run = 0;
  let receipt: string;
  let finalFrame: string;
  if (cut.source.kind === "resolve") {
    const work = join(WORK, "resolve", cut.source.capture);
    const meta = JSON.parse(readFileSync(join(work, "meta.json"), "utf8")) as { steps: number; denoiseMs: number; vaeMs: number };
    const perStep = meta.denoiseMs / 1000 / meta.steps;
    run = Math.round(meta.denoiseMs + meta.vaeMs) / 1000;
    const durations = Array.from({ length: meta.steps + 1 }, (_, k) =>
      k === 0 ? LEAD_IN + perStep : k < meta.steps - 1 ? perStep : k === meta.steps - 1 ? perStep + meta.vaeMs / 1000 : HOLD,
    );
    // FLUX's four steps: its first step's frame stands in for frame 0's lead-in.
    if (meta.steps < 2) throw new Error(`${cut.id}: too few steps`);
    const look = cut.source.look;
    durations.forEach((seconds, k) => list.push(`file '${join(work, look, `f_${String(k).padStart(3, "0")}.jpg`)}'`, `duration ${seconds.toFixed(6)}`));
    finalFrame = join(work, look, `f_${String(meta.steps).padStart(3, "0")}.jpg`);
    list.push(`file '${finalFrame}'`, "duration 1");
    clipSeconds = durations.reduce((a, b) => a + b, 0);
    receipt = `1 ${mode.label} image · ${usd(mode.priceMicros)} · ${run.toFixed(2)}s`;
  } else if (cut.source.kind === "reveal") {
    const work = join(WORK, "resolve", cut.source.capture);
    const meta = JSON.parse(readFileSync(join(work, "meta.json"), "utf8")) as { denoiseMs: number; vaeMs: number };
    run = Math.round(meta.denoiseMs + meta.vaeMs) / 1000;
    finalFrame = join(work, "final.png");
    clipSeconds = REVEAL.original + REVEAL.wipe + REVEAL.ours;
    receipt = `1 ${mode.label} image · ${usd(mode.priceMicros)} · ${run.toFixed(2)}s`;
  } else {
    const work = join(WORK, cut.source.shot, cut.source.candidate);
    const meta = JSON.parse(readFileSync(join(work, "meta.json"), "utf8")) as { frames: number; keys: number[]; kind: string; renders?: number };
    const holds = new Set(meta.kind === "concept-morph" ? meta.keys : []);
    for (let k = 0; k < meta.frames; k++) {
      const file = join(work, "frames", `f_${String(k).padStart(4, "0")}.jpg`);
      const seconds = (holds.has(k) ? 12 : 1) / 24;
      list.push(`file '${file}'`, `duration ${seconds.toFixed(6)}`);
      clipSeconds += seconds;
    }
    finalFrame = join(work, "frames", "f_0000.jpg");
    list.push(`file '${finalFrame}'`, "duration 1");
    const made = meta.renders && meta.renders > meta.frames ? ` from ${meta.renders} generations` : "";
    receipt = `${meta.frames} frames${made} · ${mode.label} · ${usd(item.priceMicros)}`;
  }
  if (list.length) writeFileSync(join(staging, "clip.concat"), list.join("\n") + "\n");

  // --- the picture on the canvas ------------------------------------------------------
  const fit =
    cut.fit === "cover"
      ? `scale=${W}:${H}:force_original_aspect_ratio=increase:flags=lanczos,crop=${W}:${H}`
      : `scale=${W}:${H}:force_original_aspect_ratio=decrease:flags=lanczos,pad=${W}:${H}:(ow-iw)/2:(oh-ih)/2:color=${COLOR.ink}`;
  const letterbox = `scale=${W}:${H}:force_original_aspect_ratio=decrease:flags=lanczos,pad=${W}:${H}:(ow-iw)/2:(oh-ih)/2:color=${COLOR.ink}`;
  const safeBottom = Math.round(H * 0.8);
  const safeTop = Math.round(H * 0.12);
  // The clip's inputs, then the end card's two after them.
  let inputs: string[];
  const filters: string[] = [];
  if (cut.source.kind === "reveal") {
    const original = originals.get(item.icon ?? "");
    if (!original) throw new Error(`${cut.id}: ${item.id} reimagines no icon with an original`);
    const source = join(WORK, "originals", `${original.icon}.jpg`);
    inputs = [
      "-loop", "1", "-t", (REVEAL.original + REVEAL.wipe).toFixed(3), "-i", source,
      "-loop", "1", "-t", (REVEAL.wipe + REVEAL.ours).toFixed(3), "-i", finalFrame,
    ];
    // Each picture says what it is, below the platforms' top 12%: the original as not ours.
    // A kicker, then short lines, each well inside the width: drawtext does not wrap.
    const label = (kicker: string, lines: string[]) =>
      [
        `drawtext=fontfile=${FONT.mono}:text='${text(kicker)}':fontsize=${Math.round(W * 0.03)}:fontcolor=${COLOR.onPrice}:box=1:boxcolor=${COLOR.price}:boxborderw=14:x=${Math.round(W * 0.06)}:y=${safeTop + Math.round(W * 0.03)}`,
        ...lines.map(
          (line, k) =>
            `drawtext=fontfile=${FONT.body}:text='${text(line)}':fontsize=${Math.round(W * 0.036)}:fontcolor=${COLOR.fg}:box=1:boxcolor=${COLOR.ink}@0.8:boxborderw=14:x=${Math.round(W * 0.06)}:y=${safeTop + Math.round(W * (0.11 + 0.065 * k))}`,
        ),
      ].join(",");
    filters.push(
      // Both in colour before they meet: a greyscale original (Lincoln's photograph) would otherwise turn the whole cut grey.
      `[0:v]fps=${FPS},format=yuv420p,${letterbox},setsar=1,${label("ORIGINAL", [original.name, `${original.license}, via Wikimedia Commons`])}[before]`,
      `[1:v]fps=${FPS},format=yuv420p,${fit},setsar=1,${label("REIMAGINED", [receipt, "From a prompt alone"])}[after]`,
      `[before][after]xfade=transition=wiperight:duration=${REVEAL.wipe}:offset=${REVEAL.original},trim=duration=${clipSeconds.toFixed(3)}[clip]`,
    );
  } else {
    inputs = ["-f", "concat", "-safe", "0", "-i", join(staging, "clip.concat")];
    filters.push(`[0:v]fps=${FPS},${fit},setsar=1,trim=duration=${clipSeconds.toFixed(3)}`);
  }
  const color = cut.source.kind === "reveal" ? 2 : 1;
  if (cut.source.kind === "resolve") {
    // The ticker: seconds and price counting with the generation, as on the site.
    // In 9:16 it sits above the bottom 20% the platforms cover; a square has no
    // platform chrome, so it takes the lower edge, clear of the picture's middle.
    const tickerY = cut.aspect === "9:16" ? `${safeBottom}-th-${Math.round(W * 0.05)}` : `h-th-${Math.round(W * 0.035)}`;
    const elapsed = `min(max(t-${LEAD_IN}\\,0)\\,${run})`;
    const tenThousandths = Math.round(mode.priceMicros / 100);
    const ticker =
      `%{eif\\:floor(${elapsed})\\:d}.%{eif\\:mod(floor(${elapsed}*100)\\,100)\\:d\\:2}s   ` +
      `\\$0.00%{eif\\:floor(${tenThousandths}*${elapsed}/${run})\\:d\\:2}`;
    filters[0] +=
      `,drawtext=fontfile=${FONT.mono}:text='${ticker}':fontsize=${Math.round(W * 0.042)}:fontcolor=${COLOR.fg}` +
      `:box=1:boxcolor=${COLOR.ink}@0.8:boxborderw=18:x=w-tw-${Math.round(W * 0.06)}:y=${tickerY}`;
  }
  if (cut.source.kind !== "reveal") filters[0] += "[clip]";

  // --- the end card: the lockup, the receipt, the address ---------------------------------
  const markSize = Math.round(W * 0.1);
  const wordSize = Math.round(W * 0.09);
  const gap = Math.round(wordSize * 0.3);
  const lockupLeft = Math.round((W - (markSize + gap + WORDMARK_EM * wordSize)) / 2);
  const lockupMiddle = Math.round(H / 2 - W * 0.16);
  const mark = join(staging, "mark.png");
  await sharp(join(WEB, "public", "favicon.svg"), { density: 72 * (markSize / 64) }).resize(markSize, markSize).png().toFile(mark);
  // The receipt shrinks to fit 86% of the width: a loop's line is long.
  const receiptSize = Math.min(Math.round(W * 0.034), Math.floor((W * 0.86) / (receipt.length * MONO_EM)));
  const words = [
    `[${color}:v]drawtext=fontfile=${FONT.display}:text='Centshot':fontsize=${wordSize}:fontcolor=${COLOR.fg}:x=${lockupLeft + markSize + gap}:y=${lockupMiddle}-th/2`,
    `drawtext=fontfile=${FONT.mono}:text='${text(receipt)}':fontsize=${receiptSize}:fontcolor=${COLOR.onPrice}:box=1:boxcolor=${COLOR.price}:boxborderw=${Math.round(W * 0.022)}:x=(w-tw)/2:y=(h/2)+${Math.round(W * 0.02)}-th/2`,
    `drawtext=fontfile=${FONT.body}:text='centshot.ai':fontsize=${Math.round(W * 0.04)}:fontcolor=${COLOR.muted}:x=(w-tw)/2:y=(h/2)+${Math.round(W * 0.15)}-th/2`,
  ].join(",");
  const card = `${words}[words];[words][${color + 1}:v]overlay=x=${lockupLeft}:y=${lockupMiddle - Math.round(markSize / 2)},fade=t=in:st=0:d=0.3[card]`;
  const graph = `${filters.join(";")};${card};[clip][card]concat=n=2:v=1:a=0[out]`;

  const video = join(staging, `${W}x${H}.h264.mp4`);
  execFileSync(
    "ffmpeg",
    [
      "-hide_banner", "-loglevel", "error", "-y",
      ...inputs,
      "-f", "lavfi", "-i", `color=c=${COLOR.ink}:s=${W}x${H}:r=${FPS}:d=${END_CARD}`,
      "-i", mark,
      "-filter_complex", graph, "-map", "[out]",
      "-c:v", "libx264", "-preset", "slow", "-crf", "20", "-profile:v", "high", "-pix_fmt", "yuv420p", "-movflags", "+faststart",
      video,
    ],
    { stdio: ["ignore", "ignore", "inherit"] },
  );
  const seconds = Number(execFileSync("ffprobe", ["-v", "error", "-show_entries", "format=duration", "-of", "csv=p=0", video]).toString());
  if (seconds < 6 || seconds > 8.5) throw new Error(`${cut.id}: ${seconds.toFixed(2)}s is outside the 6-8 s a social cut runs`);

  // The poster: the finished picture on the canvas, as the clip lands.
  const posterSource = join(staging, "poster.png");
  execFileSync("ffmpeg", ["-hide_banner", "-loglevel", "error", "-y", "-i", finalFrame, "-vf", fit, posterSource]);
  const posters = await encodePosters(posterSource, { category: "social-cuts", kind: "social-cut" }, staging, [640, 1080]);
  const rendition: Rendition = { path: video, format: "mp4", codec: "h264", width: W, height: H, bytes: statSync(video).size };
  const place = placer(cut.id, [rendition, ...posters]);

  made.push({
    ...item,
    id: cut.id,
    kind: "social-cut",
    category: "social-cuts",
    aspect: cut.aspect,
    width: W,
    height: H,
    fps: FPS,
    timing: cut.source.kind === "resolve" ? "real-speed" : cut.source.kind === "reveal" ? "stills" : "frame-sequence",
    ...(cut.source.kind === "resolve" ? { frames: 1, timeline: { leadIn: LEAD_IN, run, hold: HOLD } } : {}),
    ...(cut.source.kind === "reveal" ? { frames: 1, timeline: undefined } : {}),
    // Its own price is the source's generation: the end card's text costs nothing.
    priceMicros: cut.source.kind === "loop" ? item.priceMicros : mode.priceMicros,
    post: [
      {
        op: "overlay",
        tool:
          cut.source.kind === "reveal"
            ? "ffmpeg: the icon's original (public domain, Wikimedia Commons) wiping to ours, labels, wordmark and receipt, in Archivo and Geist Mono"
            : "ffmpeg drawtext: ticker, wordmark and receipt, in Archivo and Geist Mono",
      },
    ],
    posters: posters.map(place),
    videos: [place(rendition)],
    depthMap: undefined,
    filmstrip: undefined,
    swatch: item.swatch,
    createdAt: new Date().toISOString().slice(0, 10),
  });
  console.log(`${cut.id}: ${W}x${H}, ${seconds.toFixed(2)}s, ${(rendition.bytes / 1024).toFixed(0)} KB`);
}

const ids = new Set(made.map((item) => item.id));
writeFileSync(MANIFEST, JSON.stringify([...manifest.filter((item) => !ids.has(item.id)), ...made], null, 2) + "\n");
console.log(`${made.length} social cuts recorded in lib/media/manifest.json`);
