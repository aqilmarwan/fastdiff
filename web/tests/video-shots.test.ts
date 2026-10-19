/**
 * The video snippet shot list (docs/video-launch-prompt.md, 12.2 and 12.3),
 * held to the rules its prompts were written by -- the rules that come from
 * how video models fail -- so a shot added later cannot quietly break them.
 */

import { readFileSync } from "node:fs";
import { join } from "node:path";

import { describe, expect, it } from "vitest";

import { recordedMedia } from "@/lib/media";
import { checkPrompt } from "@/lib/moderation/rules";
import { VIDEO_FORMAT_IDS, VIDEO_MODE_IDS } from "@/lib/pricing/video";
import { PRESET_IDS, composePrompt, promptWords } from "@/lib/video/presets";

type Shot = {
  id: string;
  group: string;
  slot: string;
  mode: string;
  task: "t2v" | "i2v";
  format: string;
  prompt: string;
  candidates: number;
  preset?: string;
  source?: string;
  pair?: string;
};

const ROOT = new URL("..", import.meta.url).pathname;
const { shots } = JSON.parse(readFileSync(join(ROOT, "scripts/media/video-shots.json"), "utf8")) as { shots: Shot[] };
const prompt = (shot: Shot) => composePrompt(shot.prompt, shot.preset);

// Words that put a person in frame (as for stills: the founder's rule).
const PERSON = /\b(woman|women|man|men|girl|boy|person|people|pedestrians?|dancer|fisherman|barista|creator|couple|friends)\b/i;
// Lettering warps across frames: no text on screen. "no label" says the opposite.
const TEXT = /\b(reads|reading|lettering|caption|logo|text|sign that says|labelled)\b/i;

describe("the video shot list", () => {
  it("has unique ids, real modes, formats and presets", () => {
    expect(new Set(shots.map((shot) => shot.id)).size).toBe(shots.length);
    for (const shot of shots) {
      expect(VIDEO_MODE_IDS, shot.id).toContain(shot.mode);
      expect(VIDEO_FORMAT_IDS, shot.id).toContain(shot.format);
      if (shot.preset) expect(PRESET_IDS, shot.id).toContain(shot.preset);
      expect(shot.candidates, shot.id).toBeGreaterThanOrEqual(2);
    }
  });

  it.each(shots.filter((shot) => shot.task === "t2v").map((shot) => [shot.id, shot] as const))("%s is one continuous shot", (_, shot) => {
    expect(prompt(shot).toLowerCase()).toContain("one continuous shot");
  });

  it.each(shots.map((shot) => [shot.id, shot] as const))("%s keeps any person fictional and puts no text on screen", (_, shot) => {
    if (PERSON.test(shot.prompt)) expect(shot.prompt).toMatch(/\bfictional\b/);
    expect(shot.prompt).not.toMatch(TEXT);
    expect(shot.prompt).not.toContain('"');
  });

  it.each(shots.map((shot) => [shot.id, shot] as const))("%s passes the site's own content rules", (_, shot) => {
    expect(checkPrompt(prompt(shot)).verdict).toBe("allow");
  });

  it("animates only approved stills, in their own orientation", () => {
    const media = new Map(recordedMedia().map((item) => [item.id, item]));
    for (const shot of shots.filter((each) => each.task === "i2v")) {
      const still = media.get(shot.source!);
      expect(still, `${shot.id} animates ${shot.source}`).toBeDefined();
      const tall = still!.height > still!.width;
      expect(tall, shot.id).toBe(shot.format === "9:16");
    }
  });

  it("pairs every comparison across both modes on the same prompt", () => {
    const pairs = Map.groupBy(shots.filter((shot) => shot.pair), (shot) => shot.pair!);
    for (const [pair, members] of pairs) {
      expect(members.map((shot) => shot.mode).sort(), pair).toEqual(["cinema", "quick"]);
      expect(new Set(members.map((shot) => shot.prompt)).size, pair).toBe(1);
    }
  });

  it("gives back the creator's own words from every recorded prompt", () => {
    for (const shot of shots) expect(promptWords(prompt(shot), shot.preset), shot.id).toBe(shot.prompt.trim());
    expect(promptWords("The camera slowly pushes in, by hand", "push-in")).toBe("The camera slowly pushes in, by hand");
  });

  it("previews every camera preset on one scene", () => {
    const previews = shots.filter((shot) => shot.group === "B");
    expect(previews.map((shot) => shot.preset).sort()).toEqual([...PRESET_IDS].sort());
    expect(new Set(previews.map((shot) => shot.prompt)).size).toBe(1);
  });
});
