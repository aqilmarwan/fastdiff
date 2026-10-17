/**
 * The site's media is real and reproducible: every prompt can be made again
 * from its seed, every person in it is fictional, every receipt adds up, and
 * every file is where the manifest says and within its budget.
 * Spec: docs/frontend-rebuild-prompt.md, 18.8 and 18.9.
 */

import { existsSync, readFileSync } from "node:fs";
import { join } from "node:path";
import { describe, expect, it } from "vitest";

import { receiptLabel } from "@/components/media/Feed";
import { heroBatch, recordedMedia } from "@/lib/media";
import type { MediaItem } from "@/lib/media/types";
import { budgetFor } from "@/lib/media/budget";
import { modeById } from "@/lib/pricing/config";

const ROOT = new URL("..", import.meta.url).pathname;
const prompts = JSON.parse(readFileSync(join(ROOT, "scripts/showcase/prompts.json"), "utf8")) as {
  hero: { id: string; prompt: string; mode: string; seed: number; n: number };
  items: { id: string; category: string; prompt: string; mode: string; seed: number }[];
};
const items = recordedMedia();

// Words that put a person in frame. A prompt that uses one must say
// "fictional": the founder's rule, and a guard against ever prompting for a
// real person's likeness.
const PERSON =
  /\b(woman|women|man|men|girl|boy|kid|person|people|creator|chef|couple|friends|runner|barista|gamer|student|coach|traveller|surfer|climber|dancer|fisherman|grandmother|skateboarder|potter)\b/i;
const sayFictional = (prompt: string) =>
  !PERSON.test(prompt) || /silhouette/.test(prompt) || /\bfictional\b/.test(prompt);

describe("the still prompt set", () => {
  const all = [prompts.hero, ...prompts.items];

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

  it.each(items.map((item) => [item.id, item] as const))("%s adds up, and says how it was made", (_, item) => {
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

  it.each(items.map((item) => [item.id, item] as const))("%s stays within budget", (_, item) => {
    for (const rendition of [...item.posters, ...(item.videos ?? [])]) {
      const budget = budgetFor(item, rendition);
      if (budget !== null) expect(rendition.bytes, rendition.path).toBeLessThanOrEqual(budget);
    }
  });

  it("files served from the site itself exist in public/", () => {
    // Paths under /showcase/ are the legacy files still in git until they
    // move to R2 (17.9); /m/ paths live on the media origin and are checked by
    // the smoke script against it.
    for (const item of items) {
      for (const rendition of [...item.posters, ...(item.videos ?? [])]) {
        if (rendition.path.startsWith("/showcase/")) {
          expect(existsSync(join(ROOT, "public", rendition.path)), rendition.path).toBe(true);
        } else {
          expect(rendition.path, "media origin paths are content-addressed").toMatch(/^\/m\/[\w-]+\/[0-9a-f]{8}\//);
        }
      }
    }
  });

  it("has either no hero batch or all four", () => {
    const hero = items.filter((item) => item.category === "hero");
    expect([0, 4]).toContain(hero.length);
    if (hero.length) expect(heroBatch()).toHaveLength(4);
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
    // The test environment sets neither NEXT_PUBLIC_MEDIA_ORIGIN nor _LOCAL.
    const { allMedia } = await import("@/lib/media");
    for (const item of allMedia()) {
      for (const file of [...item.posters, ...(item.videos ?? [])]) expect(file.path).not.toMatch(/^\/m\//);
    }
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
