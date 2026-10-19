/**
 * The video modes (docs/video-launch-prompt.md, decisions 3 to 6): what a
 * creator picks, what runs, what it costs.
 *
 * Quick and Cinema are sold like the image modes -- a plain name, the model
 * named underneath, a price per clip -- and every clip is five silent seconds
 * in 16:9 or 9:16.
 *
 * Prices are set from what a clip costs us, measured on the served engine, and
 * must sit below the cheapest comparable seller (decision 4). Until the engine
 * gate (section 13) measures them, a mode is `provisional`: its price is the
 * target the engine has to make possible, its wake time an estimate, and
 * nothing may sell it on a real engine (lib/video/access.ts).
 */

import { microsToUsd } from "./config";
import { videoMarketReference, type VideoComparable, type VideoMarketReference, type VideoResolution } from "./market";

export const VIDEO_MODE_IDS = ["quick", "cinema"] as const;
export type VideoModeId = (typeof VIDEO_MODE_IDS)[number];

export const VIDEO_TASKS = ["t2v", "i2v"] as const;
/** From a prompt alone, or from a start image and a prompt describing the motion. */
export type VideoTask = (typeof VIDEO_TASKS)[number];

export const VIDEO_FORMAT_IDS = ["16:9", "9:16"] as const;
export type VideoFormatId = (typeof VIDEO_FORMAT_IDS)[number];

export type VideoMode = {
  id: VideoModeId;
  label: string;
  /** One line a creator understands. */
  pitch: string;
  /** The model, named as its makers name it, shown under the mode. */
  model: string;
  licence: string;
  /** The catalog variant that serves each task. */
  variants: Record<VideoTask, string>;
  /** The frame sizes each format renders at, natively: nothing is cropped from another shape. */
  sizes: Record<VideoFormatId, { width: number; height: number }>;
  /** The resolution class the market prices it in. */
  resolution: VideoResolution;
  frames: number;
  fps: number;
  steps: number;
  /**
   * Runs without classifier-free guidance (distilled), so a negative prompt
   * would do nothing: the composer hides it and the job records none.
   */
  promptOnly: boolean;
  comparable: Record<VideoTask, VideoComparable>;
  /** Price per clip, in micro-dollars. */
  priceMicros: number;
  /** Seconds the GPU takes to wake from zero; shown while a job waits. */
  wakeSeconds: number;
  /** About how long a warm clip takes, end to end, in seconds. */
  renderSeconds: number;
  /** The GPU it runs on and what an hour of it costs: what the daily spend breaker meters. */
  gpu: { name: string; usdPerHour: number };
  /**
   * True until the engine gate measures the engine: the price is a target and
   * the timings estimates. Cleared, with the measurement cited, when it lands.
   */
  provisional: boolean;
};

export const VIDEO_MODES: VideoMode[] = [
  {
    id: "quick",
    label: "Quick",
    pitch: "The fastest, cheapest clip. For trying ideas.",
    model: "Wan 2.2 TI2V-5B",
    licence: "Apache-2.0",
    variants: { t2v: "wan22-ti2v-5b", i2v: "wan22-ti2v-5b" },
    // TI2V-5B's native sizes: its VAE compresses 16x spatially, so 704, not 720.
    sizes: { "16:9": { width: 1280, height: 704 }, "9:16": { width: 704, height: 1280 } },
    resolution: "720p",
    frames: 121,
    fps: 24,
    steps: 4,
    promptOnly: true,
    comparable: { t2v: "wan2.2-5b", i2v: "wan2.2-5b" },
    // Target: under Replicate's Wan 2.2 5B Fast at $0.025 a 720p clip (2026-10-19).
    // That is about 22 GPU-seconds in all at $4 an H200-hour, and A14B's VAE decode
    // alone takes 11.7 s: TI2V-5B's decode, unmeasured, decides whether Quick can
    // launch at all, and is the first thing its Phase 0 times.
    priceMicros: 20_000,
    wakeSeconds: 90,
    renderSeconds: 20,
    // Not yet chosen; metered as an H200 until the engine gate says otherwise, so the
    // breaker errs toward stopping early.
    gpu: { name: "H200", usdPerHour: 4 },
    provisional: true,
  },
  {
    id: "cinema",
    label: "Cinema",
    pitch: "The best motion and detail. For the keepers.",
    model: "Wan 2.2 A14B",
    licence: "Apache-2.0",
    variants: { t2v: "wan22-a14b-t2v-lightning", i2v: "wan22-a14b-i2v-lightning" },
    sizes: { "16:9": { width: 1280, height: 720 }, "9:16": { width: 720, height: 1280 } },
    resolution: "720p",
    frames: 81,
    fps: 16,
    // Lightning: four steps, no CFG (docs/video-launch-prompt.md, 1.3).
    steps: 4,
    promptOnly: true,
    comparable: { t2v: "wan2.2-a14b-t2v", i2v: "wan2.2-a14b-i2v" },
    // Target: under Replicate's Wan 2.2 Fast at $0.10 (T2V) and $0.11 (I2V) a 720p clip.
    // The engine track projects 62 s and $0.068 of H200 time at 4 steps without CFG
    // (scaled from a measured 984 s at 40 steps with CFG; 8 steps would be $0.122,
    // over the line), so the price stands or falls with Lightning's 4-step quality.
    priceMicros: 90_000,
    // The engine track measured 102 s to load the A14B weights from a Modal cache
    // volume (642 s on a cold first pull, which the volume exists to prevent), inside
    // a running container; scheduling, image pull and CUDA init add about 30-40 s.
    // To be measured end to end from spawn at the engine gate.
    wakeSeconds: 140,
    renderSeconds: 62,
    gpu: { name: "H200", usdPerHour: 4 },
    provisional: true,
  },
];

export const DEFAULT_VIDEO_MODE: VideoModeId = "cinema";

export function videoModeById(id: string): VideoMode | undefined {
  return VIDEO_MODES.find((mode) => mode.id === id);
}

/** A clip's length in seconds, as the receipt and the market count it. */
export function clipSeconds(mode: VideoMode): number {
  return mode.frames / mode.fps;
}

export type VideoSaving = { usd: number; fraction: number; reference: VideoMarketReference };

/**
 * What a clip saves against the cheapest comparable seller, or null when there
 * is nothing honest to say: no fresh reference, or we are not cheaper.
 */
export function videoSaving(mode: VideoMode, task: VideoTask, now: Date = new Date()): VideoSaving | null {
  const reference = videoMarketReference(mode.comparable[task], { resolution: mode.resolution, frames: mode.frames }, now);
  const ours = microsToUsd(mode.priceMicros);
  if (!reference || ours >= reference.usd) return null;
  const usd = reference.usd - ours;
  return { usd, fraction: usd / reference.usd, reference };
}

/**
 * How long a job may stay in flight before it is asked after and settled: a
 * cold start and a render, each with generous room, and five minutes on top.
 */
export function deadlineSeconds(mode: VideoMode): number {
  return mode.wakeSeconds * 2 + mode.renderSeconds * 3 + 300;
}

/** What a clip that held the GPU this long cost us, in USD. */
export function gpuCostUsd(mode: VideoMode, gpuSeconds: number): number {
  return (gpuSeconds * mode.gpu.usdPerHour) / 3600;
}

