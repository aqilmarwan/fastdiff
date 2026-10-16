/**
 * The shot list (scripts/media/shots.json; docs/frontend-rebuild-prompt.md,
 * 18.5) is renderable as written: unique ids, sizes the engines serve, modes
 * that exist (or Sharp, pending its price), people who are fictional, and a
 * generated document that matches the data.
 */

import { readFileSync } from "node:fs";
import { join } from "node:path";
import { describe, expect, it } from "vitest";

import { modeById } from "@/lib/pricing/config";

const WEB = new URL("..", import.meta.url).pathname;
const { shots } = JSON.parse(readFileSync(join(WEB, "scripts/media/shots.json"), "utf8")) as {
  shots: { id: string; mode: string; width: number; height: number; prompt: string; keys?: string[] }[];
};

// pipelines/build_engines.py SDXL_SIZES; FLUX serves square only (decision 21).
const SDXL_SIZES = new Set(["1024x1024", "1344x768", "768x1344", "1536x640"]);
const PERSON =
  /\b(woman|women|man|men|girl|boy|kid|person|people|creator|chef|couple|friends|runner|barista|gamer|student|coach|traveller|surfer|climber|dancer|fisherman|grandmother|skateboarder|potter)\b/i;

describe("the shot list", () => {
  it("has unique ids", () => {
    expect(new Set(shots.map((shot) => shot.id)).size).toBe(shots.length);
  });

  it.each(shots.map((shot) => [shot.id, shot] as const))("%s can be rendered as written", (_, shot) => {
    const size = `${shot.width}x${shot.height}`;
    for (const mode of shot.mode.split("+")) {
      if (mode === "sharp") expect(size, "FLUX serves square only").toBe("1024x1024");
      else expect(modeById(mode as never), mode).toBeDefined();
    }
    expect(SDXL_SIZES.has(size), size).toBe(true);
    for (const prompt of shot.keys ?? [shot.prompt]) {
      if (PERSON.test(prompt) && !/silhouette/.test(prompt)) expect(prompt, shot.id).toMatch(/\bfictional\b/);
    }
  });

  it("is what docs/media/shot-list.md says", () => {
    const doc = readFileSync(join(WEB, "..", "docs/media/shot-list.md"), "utf8");
    for (const shot of shots) expect(doc, `${shot.id} missing from the document; run pnpm media:shot-list`).toContain(`### ${shot.id}`);
    for (const shot of shots) {
      for (const prompt of shot.keys ?? [shot.prompt]) expect(doc, shot.id).toContain(prompt);
    }
  });
});
