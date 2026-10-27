/**
 * The site's media is real and reproducible: every prompt can be made again
 * from its seed, every person in it is fictional or the cleared icon it
 * reimagines, every receipt adds up, every original is credited and labelled
 * as not ours, and every file is where the manifest says and within its budget.
 * Spec: docs/frontend-rebuild-prompt.md, 18.8, 18.9 and 18.15.
 */

import { readFileSync } from "node:fs";
import { join } from "node:path";
import { describe, expect, it } from "vitest";

import { receiptLabel } from "@/components/media/Feed";
import { makeThisHref, modeStills, recordedMedia, recordedOriginals } from "@/lib/media";
import type { MediaItem } from "@/lib/media/types";
import { budgetFor } from "@/lib/media/budget";
import { MODES, modeById } from "@/lib/pricing/config";
import { clipSeconds, videoModeById } from "@/lib/pricing/video";
import { composePrompt } from "@/lib/video/presets";

import { ICONS, peopleCleared } from "./people";

const ROOT = new URL("..", import.meta.url).pathname;
const items = recordedMedia();
const stills = items.filter((item) => item.kind !== "clip");
const clips = items.filter((item) => item.kind === "clip");
const shots = new Map(
  (JSON.parse(readFileSync(join(ROOT, "scripts/media/video-shots.json"), "utf8")) as {
    shots: { id: string; slot: string; mode: string; task: string; format: string; prompt: string; preset?: string; source?: string }[];
  }).shots.map((shot) => [shot.id, shot]),
);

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
    for (const prompt of item.prompts) expect(peopleCleared(prompt, item.icon), prompt).toBe(true);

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

describe("the originals", () => {
  const originals = recordedOriginals();

  it("are one for every icon in the cast, credited and free to show", () => {
    expect(originals.map((original) => original.icon).sort()).toEqual(ICONS.map((icon) => icon.id).sort());
    for (const original of originals) {
      const icon = ICONS.find((each) => each.id === original.icon)!;
      expect([original.name, original.credit, original.license, original.sourcePage]).toEqual([
        icon.name,
        icon.source.credit,
        icon.source.license,
        icon.source.page,
      ]);
      expect(["Public domain", "CC0"]).toContain(original.license);
    }
  });

  it.each(originals.map((original) => [original.icon, original] as const))("%s is never upscaled or cropped, and is on the media origin", (_, original) => {
    expect(original.posters.length).toBeGreaterThan(0);
    for (const poster of original.posters) {
      expect(poster.width, "never upscaled").toBeLessThanOrEqual(original.width);
      // The source's own shape, to the pixel's rounding: letterboxed where it is shown, never cropped.
      expect(Math.abs(poster.width / poster.height - original.width / original.height)).toBeLessThan(0.01);
      expect(poster.path).toMatch(/^\/m\/original-[\w-]+\/[0-9a-f]{8}\//);
      expect(Math.max(poster.width, poster.height), "fits its box").toBeLessThanOrEqual(1080);
    }
  });

  it("are found for every item that reimagines an icon", () => {
    for (const item of items.filter((each) => each.icon)) expect(originals.some((original) => original.icon === item.icon), item.id).toBe(true);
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
