/**
 * The showcase is real and reproducible: every prompt can be made again from
 * its seed, every person in it is fictional, and every image the site shows
 * exists and is priced as its mode is.
 */

import { existsSync, readFileSync } from "node:fs";
import { join } from "node:path";
import { describe, expect, it } from "vitest";

import manifest from "@/lib/showcase/manifest.json";
import type { ShowcaseImage } from "@/lib/showcase/types";
import { modeById } from "@/lib/pricing/config";

const ROOT = new URL("..", import.meta.url).pathname;
const prompts = JSON.parse(readFileSync(join(ROOT, "scripts/showcase/prompts.json"), "utf8")) as {
  hero: { id: string; prompt: string; mode: string; seed: number; n: number };
  items: { id: string; category: string; prompt: string; mode: string; seed: number }[];
};
const all = [prompts.hero, ...prompts.items];

describe("the prompt set", () => {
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
    // Words that put a person in frame. A prompt that uses one must say
    // "fictional": the founder's rule, and a guard against ever prompting for
    // a real person's likeness.
    const PERSON = /\b(woman|women|man|men|girl|boy|kid|person|people|creator|chef|couple|friends|runner|barista|gamer|student|coach|traveller|surfer|climber|dancer|fisherman|grandmother|skateboarder)\b/i;
    for (const item of all) {
      if (PERSON.test(item.prompt) && !/silhouette/.test(item.prompt)) {
        expect(item.prompt, item.id).toMatch(/\bfictional\b/);
      }
    }
  });
});

describe("the rendered showcase", () => {
  const images = manifest as ShowcaseImage[];

  it.each(images.map((image) => [image.id, image] as const))("%s exists on disk and is priced as its mode", (_, image) => {
    for (const file of [`${image.id}.webp`, `${image.id}-384.webp`]) {
      expect(existsSync(join(ROOT, "public/showcase", file)), file).toBe(true);
    }
    expect(image.priceMicros).toBe(modeById(image.mode)?.priceMicros);
    expect(image.seed).toBeGreaterThan(0);
  });

  it("is either empty or has the hero's whole batch", () => {
    const hero = images.filter((image) => image.category === "hero");
    expect([0, prompts.hero.n]).toContain(hero.length);
  });
});
