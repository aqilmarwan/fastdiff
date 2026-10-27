/**
 * The shot list (scripts/media/shots.json; docs/frontend-rebuild-prompt.md,
 * 18.5) is renderable as written: unique ids, sizes the engines serve, modes
 * that exist, people who are fictional or a cleared public-domain icon, enough
 * square stills for every mode's model row, and a generated document that
 * matches the data. The cast (scripts/media/icons.json, 18.2) is cleared:
 * public-domain or CC0 sources, and nobody the guardrails exclude.
 */

import { readFileSync } from "node:fs";
import { join } from "node:path";
import { describe, expect, it } from "vitest";

import { CATEGORIES } from "@/lib/media";
import { REAL_PEOPLE } from "@/lib/moderation/real-people";
import { MODES, modeById } from "@/lib/pricing/config";

import { clipTokens } from "./clip-tokens";

const WEB = new URL("..", import.meta.url).pathname;
type Shot = { id: string; group: string; mode: string; width: number; height: number; prompt: string; keys?: string[]; icon?: string; category?: string };
type Icon = { id: string; name: string; kind: string; work: string; cues: string; source: { file: string; page: string; license: string; credit: string } };
const { shots } = JSON.parse(readFileSync(join(WEB, "scripts/media/shots.json"), "utf8")) as { shots: Shot[] };
const { icons } = JSON.parse(readFileSync(join(WEB, "scripts/media/icons.json"), "utf8")) as { icons: Icon[] };

// pipelines/build_engines.py SDXL_SIZES; FLUX serves square only (decision 21).
const SDXL_SIZES = new Set(["1024x1024", "1344x768", "768x1344", "1536x640"]);
const PERSON =
  /\b(woman|women|man|men|girl|boy|kid|person|people|creator|chef|couple|friends|runner|barista|gamer|student|coach|traveller|surfer|climber|dancer|fisherman|grandmother|skateboarder|potter|king|queen|farmer|wife)\b/i;

// The guardrails (18.2) as names: religious figures, tyrants and conquerors,
// likenesses an estate still licenses, and works Italy's Cultural Heritage
// Code reserves. Not exhaustive; the rule is in the document, this catches
// the obvious slips.
const EXCLUDED =
  /\b(jesus|christ|muhammad|mohammed|buddha|moses|mary|saint|hitler|stalin|mao|pol pot|genghis|einstein|marilyn|monroe|elvis|presley|frida|kahlo|chaplin|david by michelangelo|michelangelo's david|birth of venus|botticelli)\b/i;

const iconById = new Map(icons.map((icon) => [icon.id, icon]));
/** The icon's name as a prompt says it: "The Great Wave off Kanagawa" may be "Great Wave off Kanagawa". */
const named = (prompt: string, icon: Icon) => prompt.toLowerCase().includes(icon.name.replace(/^The /, "").toLowerCase());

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
    const icon = shot.icon ? iconById.get(shot.icon) : undefined;
    if (shot.icon) expect(icon, `${shot.icon} is not in icons.json`).toBeDefined();
    for (const prompt of shot.keys ?? [shot.prompt]) {
      // A person in frame is fictional, or the cleared icon the shot reimagines, named.
      if (PERSON.test(prompt) && !/silhouette/.test(prompt) && !/\bfictional\b/.test(prompt)) {
        expect(icon && named(prompt, icon), `${shot.id}: a person who is neither fictional nor a named icon`).toBe(true);
      }
      if (icon) expect(named(prompt, icon), `${shot.id} does not name ${icon.name}`).toBe(true);
      expect(prompt, shot.id).not.toMatch(EXCLUDED);
      // SDXL reads 77 positions, 75 of them the prompt's, and drops the rest silently (18.3).
      if (shot.mode.split("+").some((mode) => mode !== "sharp")) expect(clipTokens(prompt), `${shot.id} CLIP tokens`).toBeLessThanOrEqual(77);
    }
  });

  it("counts CLIP tokens as the real tokenizer does", () => {
    // Counts from transformers' CLIPTokenizer (openai/clip-vit-large-patch14), start and end tokens included.
    expect(clipTokens("a lone lighthouse at blue hour")).toBe(8);
    expect(clipTokens("Café crème, naïve résumé!! 1,000 x 3.5 -- it's we'll can't")).toBe(30);
    expect(clipTokens("emoji 🙂 and 日本語")).toBe(9);
    expect(
      clipTokens(
        "Napoleon Bonaparte in his black bicorne hat and dark military coat with gold epaulettes, riding an electric kick scooter down an empty Paris street at blue hour, cobalt-blue headlight, wet cobblestones, Napoleon on the right third, dark empty street on the left, anamorphic wide shot, deep black shadows, muted palette, 35mm film grain",
      ),
    ).toBe(80);
  });

  it("has four square feed stills for every mode's model row, from two categories or more", () => {
    // lib/media modeStills: four 1:1 stills per mode, round-robin over the categories.
    for (const mode of MODES) {
      const squares = shots.filter((shot) => shot.group === "E" && shot.mode === mode.id && shot.width === shot.height);
      expect(squares.length, mode.id).toBeGreaterThanOrEqual(4);
      expect(new Set(squares.map((shot) => shot.category)).size, mode.id).toBeGreaterThan(1);
    }
    const categories = new Set<string>(CATEGORIES.map((category) => category.id));
    for (const shot of shots.filter((each) => each.category)) expect(categories.has(shot.category!), shot.id).toBe(true);
  });

  it("is what docs/media/shot-list.md says", () => {
    const doc = readFileSync(join(WEB, "..", "docs/media/shot-list.md"), "utf8");
    for (const shot of shots) expect(doc, `${shot.id} missing from the document; run pnpm media:shot-list`).toContain(`### ${shot.id}`);
    for (const shot of shots) {
      for (const prompt of shot.keys ?? [shot.prompt]) expect(doc, shot.id).toContain(prompt);
    }
  });
});

describe("the cast", () => {
  it("has unique ids, and every icon is in a shot", () => {
    expect(new Set(icons.map((icon) => icon.id)).size).toBe(icons.length);
    for (const icon of icons) expect(shots.some((shot) => shot.icon === icon.id), `${icon.id} is in no shot`).toBe(true);
  });

  it.each(icons.map((icon) => [icon.id, icon] as const))("%s is cleared to show, original and all", (_, icon) => {
    expect(["artwork", "person"]).toContain(icon.kind);
    // The original is shown on the site (18.x), so its file must be free to show.
    expect(["Public domain", "CC0"]).toContain(icon.source.license);
    expect(icon.source.page).toMatch(/^https:\/\/commons\.wikimedia\.org\/wiki\/File:/);
    expect(icon.source.credit.length).toBeGreaterThan(0);
    expect(icon.cues.length).toBeGreaterThan(0);
    expect(`${icon.name} ${icon.work}`).not.toMatch(EXCLUDED);
    // Nobody the prompt check refuses: "Make this" must reproduce the shot.
    expect(REAL_PEOPLE).not.toContain(icon.name.toLowerCase());
  });
});
