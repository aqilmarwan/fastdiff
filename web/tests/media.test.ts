/**
 * The site's media is real and reproducible: every prompt can be made again
 * from its seed, every person in it is fictional, every receipt adds up, and
 * every file is where the manifest says and within its budget.
 * Spec: docs/frontend-rebuild-prompt.md, 18.8 and 18.9.
 */

import { readFileSync } from "node:fs";
import { join } from "node:path";
import { describe, expect, it } from "vitest";

import { receiptLabel } from "@/components/media/Feed";
import { makeThisHref, modeStills, recordedMedia } from "@/lib/media";
import type { MediaItem } from "@/lib/media/types";
import { budgetFor } from "@/lib/media/budget";
import { MODES, modeById } from "@/lib/pricing/config";
import { clipSeconds, videoModeById } from "@/lib/pricing/video";
import { composePrompt } from "@/lib/video/presets";

const ROOT = new URL("..", import.meta.url).pathname;
const prompts = JSON.parse(readFileSync(join(ROOT, "scripts/showcase/prompts.json"), "utf8")) as {
  items: { id: string; category: string; prompt: string; mode: string; seed: number }[];
};
const items = recordedMedia();
const stills = items.filter((item) => item.kind !== "clip");
const clips = items.filter((item) => item.kind === "clip");
const shots = new Map(
  (JSON.parse(readFileSync(join(ROOT, "scripts/media/video-shots.json"), "utf8")) as {
    shots: { id: string; slot: string; mode: string; task: string; format: string; prompt: string; preset?: string; source?: string }[];
  }).shots.map((shot) => [shot.id, shot]),
);

// Words that put a person in frame. A prompt that uses one must say
// "fictional": the founder's rule, and a guard against ever prompting for a
// real person's likeness.
const PERSON =
  /\b(woman|women|man|men|girl|boy|kid|person|people|creator|chef|couple|friends|runner|barista|gamer|student|coach|traveller|surfer|climber|dancer|fisherman|grandmother|skateboarder|potter)\b/i;
const sayFictional = (prompt: string) =>
  !PERSON.test(prompt) || /silhouette/.test(prompt) || /\bfictional\b/.test(prompt);

describe("the still prompt set", () => {
  const all = prompts.items;

  it("has unique ids and a fixed, non-zero seed for each", () => {
    const ids = all.map((item) => item.id);
    expect(new Set(ids).size).toBe(ids.length);
    // Seed 0 asks the backend to pick one, which it does not report back: the
    // image could not be made again, and the site's copy-as-code would lie.
    for (const item of all) expect(item.seed, item.id).toBeGreaterThan(0);
  });

  it("uses only modes that exist", () => {
    for (const item of all) expect(modeById(item.mode), item.id).toBeDefined();
  });

  it("only ever depicts fictional people, and says so", () => {
    for (const item of all) expect(sayFictional(item.prompt), item.id).toBe(true);
  });
});

describe("the media manifest", () => {
  it("has unique ids", () => {
    expect(new Set(items.map((item) => item.id)).size).toBe(items.length);
  });

  it.each(stills.map((item) => [item.id, item] as const))("%s adds up, and says how it was made", (_, item) => {
    const mode = modeById(item.mode);
    expect(mode, "a mode we sell").toBeDefined();
    expect(item.variantId).toBe(mode!.variantId);
    expect(item.steps).toBe(mode!.steps);
    for (const seed of item.seeds) expect(seed).toBeGreaterThan(0);
    for (const prompt of item.prompts) expect(sayFictional(prompt), prompt).toBe(true);

    // Every frame is a generation at the mode's price, plus whatever post
    // steps were bought: the receipt counts all of it (18.8).
    const frames = item.kind === "still" ? 1 : (item.renders ?? item.frames ?? 0);
    expect(frames, "frames").toBeGreaterThan(0);
    const post = item.post.reduce((sum, step) => sum + ("priceMicros" in step ? step.priceMicros : 0), 0);
    expect(item.priceMicros).toBe(frames * mode!.priceMicros + post);

    if (item.kind === "still") {
      expect(item.prompts).toHaveLength(1);
      expect(item.videos ?? []).toEqual([]);
    } else {
      expect(item.fps, "clips have a frame rate").toBeGreaterThan(0);
      expect(item.timing, "clips say how they play").toBeDefined();
      expect(item.videos?.length, "clips have video").toBeGreaterThan(0);
      // AV1 first, H.264 as the fallback every browser can play (17.7).
      expect(item.videos!.some((video) => video.codec === "h264")).toBe(true);
    }
    expect(item.posters.length, "every item has its still state").toBeGreaterThan(0);
  });

  // A clip is one generation by a video model, from a shot on the list (docs/video-launch-prompt.md, 12).
  it.each(clips.map((item) => [item.id, item] as const))("%s is the shot it says, made the way customers' clips are", (_, item) => {
    const shot = shots.get(item.shot?.id ?? "");
    expect(shot, "a shot on the list").toBeDefined();
    const mode = videoModeById(item.mode);
    expect(mode, "a video mode we sell").toBeDefined();
    expect([shot!.mode, shot!.task, shot!.format, shot!.slot]).toEqual([item.mode, item.shot!.task, item.aspect, item.category]);
    expect(item.shot!.preset).toBe(shot!.preset);
    expect(item.shot!.source).toBe(shot!.source);
    expect(item.variantId).toBe(mode!.variants[item.shot!.task]);
    expect(item.steps).toBe(mode!.steps);
    expect(item.prompts).toEqual([composePrompt(shot!.prompt, shot!.preset)]);
    for (const seed of item.seeds) expect(seed).toBeGreaterThan(0);

    // As it plays: the mode's five seconds, at its own rate unless interpolated, which is disclosed.
    const smoothed = item.post.find((step) => step.op === "interpolate");
    expect(item.fps).toBe(smoothed && "fps" in smoothed ? smoothed.fps : mode!.fps);
    expect(Math.abs((item.frames ?? 0) / item.fps! - clipSeconds(mode!))).toBeLessThan(0.1);

    // One clip at the mode's price, plus any priced post step.
    const post = item.post.reduce((sum, step) => sum + ("priceMicros" in step ? step.priceMicros : 0), 0);
    expect(item.priceMicros).toBe(mode!.priceMicros + post);
    expect(item.gpuSeconds).toBeGreaterThan(0);
    expect(item.videos?.some((video) => video.codec === "h264")).toBe(true);
    expect(item.posters.length).toBeGreaterThan(0);
  });

  it.each(items.map((item) => [item.id, item] as const))("%s stays within budget", (_, item) => {
    for (const rendition of [...item.posters, ...(item.videos ?? [])]) {
      const budget = budgetFor(item, rendition);
      if (budget !== null) expect(rendition.bytes, rendition.path).toBeLessThanOrEqual(budget);
    }
  });

  it("every file is content-addressed on the media origin", () => {
    // Media lives on R2, not in git (17.9), at paths whose bytes never change;
    // pnpm media:upload checks each one is served there.
    for (const item of items) {
      for (const rendition of [...item.posters, ...(item.videos ?? []), ...(item.filmstrip ?? []), ...(item.depthMap ? [item.depthMap] : [])]) {
        expect(rendition.path, "media origin paths are content-addressed").toMatch(/^\/m\/[\w-]+\/[0-9a-f]{8}\//);
      }
    }
  });
});

describe("the models page", () => {
  it.each(MODES.map((mode) => [mode.id, mode] as const))("has a full row of %s's own work: four squares across the feed's kinds", (id) => {
    const model = recordedMedia().find((item) => item.mode === id)?.model;
    expect(model, `media made in ${id}`).toBeDefined();
    const row = modeStills(recordedMedia(), model!, id);
    expect(row).toHaveLength(4);
    for (const item of row) expect([item.mode, item.kind, item.aspect]).toEqual([id, "still", "1:1"]);
    // Spread across products, photoreal and social where the mode has them, not four of one kind.
    expect(new Set(row.map((item) => item.category)).size).toBeGreaterThan(1);
  });
});

describe("a video model clip", () => {
  const clip = {
    kind: "clip",
    category: "feed",
    aspect: "16:9",
    frames: 81,
    fps: 16,
    priceMicros: 90_000,
    post: [],
  } as unknown as MediaItem;
  const mp4 = (width: number, height: number) => ({ path: "", format: "mp4" as const, width, height, bytes: 0 });

  it("is one clip on its receipt, and says when the site smoothed it", () => {
    expect(receiptLabel(clip)).toEqual({ usd: 0.09, note: "5 s clip" });
    expect(receiptLabel({ ...clip, frames: 161, fps: 32, post: [{ op: "interpolate", tool: "RIFE 4.25", fps: 32 }] }).note).toBe(
      "5 s clip, interpolated to 32 fps",
    );
  });

  it("is held to the budget of the place it plays", () => {
    expect(budgetFor({ ...clip, category: "stage" }, mp4(1280, 720))).toBe(2.5 * 1024 * 1024);
    expect(budgetFor({ ...clip, category: "stage", aspect: "9:16" }, mp4(720, 1280))).toBe(1.5 * 1024 * 1024);
    expect(budgetFor({ ...clip, category: "presets" }, mp4(480, 270))).toBe(350 * 1024);
    expect(budgetFor({ ...clip, category: "animate" }, mp4(1280, 720))).toBe(1.2 * 1024 * 1024);
  });

  it("is made again on the Video tab, with its own words and camera move", () => {
    const made = makeThisHref({
      ...clip,
      prompts: [composePrompt("waves rolling onto a black sand beach, one continuous shot", "orbit")],
      shot: { id: "VD1", task: "t2v", preset: "orbit" },
    });
    expect(Object.fromEntries(new URL(made, "http://x").searchParams)).toEqual({
      tab: "video",
      prompt: "waves rolling onto a black sand beach, one continuous shot",
      preset: "orbit",
    });
  });
});

describe("a clip's receipt", () => {
  const morph = { kind: "concept-morph", frames: 96, priceMicros: 180 * 1_400 } as MediaItem;

  it("counts the frames it shows", () => {
    expect(receiptLabel({ ...morph, priceMicros: 96 * 1_400 }).note).toBe("96 frames");
  });

  it("says so when it made more generations than it kept", () => {
    expect(receiptLabel({ ...morph, renders: 180 })).toEqual({ usd: 0.252, note: "96 frames from 180 generations" });
  });
});

describe("media hosting", () => {
  it("leaves out items made of media-origin files when nothing hosts them", async () => {
    // The test environment sets neither NEXT_PUBLIC_MEDIA_ORIGIN nor _LOCAL,
    // and every file is on the media origin, so nothing is served here.
    const { allMedia, stageShots } = await import("@/lib/media");
    expect(recordedMedia().length).toBeGreaterThan(0);
    expect(allMedia()).toEqual([]);
    expect(stageShots()).toEqual([]);
  });
});

describe("an item's price", () => {
  it("splits into the generation and its post steps", async () => {
    const { generationMicros, postMicros } = await import("@/lib/media");
    const upscaled = { priceMicros: 2_300, post: [{ op: "upscale-2x", priceMicros: 900, tool: "Real-ESRGAN x2plus" }] } as MediaItem;
    expect(generationMicros(upscaled)).toBe(1_400);
    expect(postMicros(upscaled)).toBe(900);
    expect(generationMicros({ priceMicros: 1_400, post: [] } as unknown as MediaItem)).toBe(1_400);
  });
});
