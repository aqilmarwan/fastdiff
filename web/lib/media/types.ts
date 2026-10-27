/**
 * A piece of marketing media: a real output of a model we sell, with its
 * receipt. Written by the production scripts (scripts/media),
 * never typed in by hand. Spec: docs/frontend-rebuild-prompt.md, 18.9.
 *
 * One record covers a still and a clip alike, because a clip is many stills:
 * its prompts, seeds and frames say how it was made, and its price is every
 * frame's price, so the receipt counts all of them.
 */

import type { ModeId } from "@/lib/pricing/config";
import type { VideoModeId } from "@/lib/pricing/video";

/** "clip": one generation by a video model (docs/video-launch-prompt.md, 12), from a shot in scripts/media/video-shots.json. */
export type MediaKind = "still" | "resolve" | "seed-loop" | "concept-morph" | "social-cut" | "clip";

export type Aspect = "1:1" | "16:9" | "21:9" | "9:16";

/** One file. `path` is relative to the media origin (lib/media/origin.ts). */
export type Rendition = {
  path: string;
  format: "webp" | "avif" | "png" | "mp4";
  /** For mp4: which codec, so the <source> type is exact. */
  codec?: "av1" | "h264";
  width: number;
  height: number;
  bytes: number;
};

/** Something done to the model's output after it was made. Disclosed on the receipt (18.8). */
export type PostStep =
  | { op: "upscale-2x"; priceMicros: number; tool: string }
  | { op: "camera-move"; tool: string }
  | { op: "overlay"; tool: string }
  /** Frames added between the model's own, for smoother motion on the site (RIFE; docs/video-launch-prompt.md, 12.6). */
  | { op: "interpolate"; tool: string; fps: number };

export type MediaItem = {
  id: string;
  kind: MediaKind;
  /** The feed tab or stage it belongs to: "product", "photoreal", "social", "motion", "stage", ... */
  category: string;
  aspect: Aspect;
  /** The model's output size, before any post step. */
  width: number;
  height: number;
  model: "sdxl" | "flux-schnell" | "wan2.2-a14b" | "wan2.2-ti2v-5b";
  mode: ModeId | VideoModeId;
  /**
   * Video model clips only: the shot it was made from (video-shots.json), and
   * how. `category` is the shot's slot (stage, presets, animate, feed,
   * compare); `frames` and `fps` are as the clip plays, after any interpolation.
   */
  shot?: { id: string; task: "t2v" | "i2v"; preset?: string; source?: string };
  variantId: string;
  steps: number;
  guidance: number;
  /** Fixed, so the same request makes the same image. A loop lists the seeds it travels between. */
  seeds: number[];
  /** One prompt for a still; a morph lists its keyframe prompts in order. */
  prompts: string[];
  negativePrompt?: string;
  /** Clips only: how many generations made it, and how it plays. */
  frames?: number;
  /**
   * Clips only, when more generations were made than kept: a concept morph
   * renders densely where the picture jumps and keeps frames at equal visual
   * distance (inference/morph.py). The price counts every one of these.
   */
  renders?: number;
  fps?: number;
  /**
   * How it plays. "real-speed": a recording of one generation at the speed it
   * ran (Resolve). "frame-sequence": every frame its own generation, played at
   * `fps` (loops and morphs). "retimed:<factor>": a recording sped up or slowed.
   * "stills": still images held on screen (a before-and-after social cut).
   */
  timing?: "real-speed" | "frame-sequence" | "stills" | `retimed:${number}`;
  /**
   * Resolve clips only: the clip's timeline in seconds -- a hold on pure noise
   * (`leadIn`), the generation itself at real speed (`run`, the measured GPU
   * time), then a hold on the finished image (`hold`). The ticker and price on
   * the page are driven from these, so they match the frames exactly (17.4).
   */
  timeline?: { leadIn: number; run: number; hold: number };
  /** What a customer would pay for every frame, at the price list in force when rendered, plus post steps. */
  priceMicros: number;
  /** Server-measured GPU time across every frame. */
  gpuSeconds: number;
  post: PostStep[];
  /** Largest first. Always present: the still state of every item (17.1). */
  posters: Rendition[];
  /** Clips only, AV1 renditions before H.264. */
  videos?: Rendition[];
  depthMap?: Rendition;
  /** The image's most vivid colour (#rrggbb), for places that show many outputs small (pricing). */
  swatch?: string;
  /**
   * Resolve clips only: stills of the generation at evenly spaced real steps,
   * first (pure noise) to last (the image), for the scroll story's filmstrip.
   */
  filmstrip?: (Rendition & { step: number })[];
  /**
   * The public-domain icon this item reimagines (scripts/media/icons.json), when
   * it does one: its original is in lib/media/originals.json, shown beside the
   * item and always labelled as not ours (18.15).
   */
  icon?: string;
  createdAt: string;
};

/**
 * An icon's original: the real source image a Reimagined shot was rebuilt from
 * in words (docs/frontend-rebuild-prompt.md, 18.13 and 18.15). Not made by us:
 * it carries a credit and a licence, never a receipt, a mode or "Make this".
 */
export type Original = {
  icon: string;
  name: string;
  kind: "artwork" | "person";
  /** The work as credited: creator, title, date. */
  work: string;
  credit: string;
  license: "Public domain" | "CC0";
  /** Its file page on Wikimedia Commons. */
  sourcePage: string;
  /** The source's own size; posters are never cropped or upscaled. */
  width: number;
  height: number;
  /** Largest first. */
  posters: Rendition[];
};
