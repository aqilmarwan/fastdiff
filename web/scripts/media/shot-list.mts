/**
 * Write docs/media/shot-list.md from scripts/media/shots.json: the document the
 * founder approves at the M2 gate (docs/frontend-rebuild-prompt.md, 18.5 and
 * 18.10), generated so that what is approved and what the renderer reads can
 * never drift apart. Edit shots.json, then run `pnpm media:shot-list`.
 */

import { readFileSync, writeFileSync } from "node:fs";
import { join } from "node:path";

import { modeById, type ModeId } from "../../lib/pricing/config";

type Shot = {
  id: string;
  group: string;
  name: string;
  surface: string;
  aspect: string;
  width: number;
  height: number;
  mode: string;
  candidates: number;
  treatment: string;
  prompt: string;
  keys?: string[];
  /** Why the prompt changed after it was first proposed, when it did. */
  revised?: string;
  /** The public-domain icon it reimagines (scripts/media/icons.json). */
  icon?: string;
  /** Feed category, for feed and model-row shots. */
  category?: string;
  /** What the lab (scripts/media/lab.json) showed for this line or prompt. */
  lab?: string;
  /** The creative line it belongs to (18.1): icons, products, animals, miniatures or food. */
  line?: string;
};

type Icon = { id: string; name: string; work: string; source: { page: string; license: string; credit: string } };
const { icons } = JSON.parse(readFileSync(join(import.meta.dirname, "icons.json"), "utf8")) as { icons: Icon[] };

const ROOT = join(import.meta.dirname, "..", "..", "..");
const { shots, negativePrompt } = JSON.parse(readFileSync(join(import.meta.dirname, "shots.json"), "utf8")) as {
  shots: Shot[];
  negativePrompt: string;
};

const GROUPS: Record<string, string> = {
  A: "Stage: hero Resolve shots",
  B: "Same-quality pairs (Fast against Max, same seed)",
  C: "Modes: one prompt, every mode",
  D: "Typography (Sharp, FLUX)",
  E: "Feed and model rows",
  F: "Motion loops",
};

/** Generations a shot costs to render as candidates, and what they would cost a customer. */
function renders(shot: Shot): { images: number; micros: number } {
  // An icon shot keeps its approved pick (round reimagined-1): nothing more to render.
  if (shot.icon) return { images: 0, micros: 0 };
  const modes = shot.mode.split("+") as ModeId[];
  const price = (mode: ModeId) => modeById(mode)?.priceMicros ?? 0;
  if (shot.treatment.startsWith("seed loop")) return { images: shot.candidates * 96, micros: shot.candidates * 96 * price(modes[0]) };
  if (shot.keys) {
    const frames = shot.keys.length * 36; // 24 per transition + 12 held per key
    return { images: shot.candidates * frames, micros: shot.candidates * frames * price(modes[0]) };
  }
  if (shot.group === "C") {
    // Candidates in Fast, then the chosen seed in Draft and Max; Sharp has its own candidates.
    return { images: shot.candidates + 2 + 3, micros: shot.candidates * price("fast") + price("draft") + price("max") + 3 * price("sharp") };
  }
  return { images: shot.candidates * modes.length, micros: shot.candidates * modes.reduce((sum, mode) => sum + price(mode), 0) };
}

const lines: string[] = [
  "# Shot list",
  "",
  "Generated from `web/scripts/media/shots.json` by `pnpm media:shot-list`; do not edit by hand.",
  "The plan these shots serve is docs/frontend-rebuild-prompt.md, section 18: five creative lines,",
  "the icons one of them. Approved at gate 1 (2026-10-27); the renders come back as contact sheets. The",
  "lab behind it is docs/media/reimagined/lab.md. Shots marked \"approved pick\" keep a select that",
  "gate 2 already approved and are not rendered again.",
  "",
  `Every SDXL shot uses the negative prompt: "${negativePrompt}". FLUX (Sharp) takes none.`,
  "",
  "| Group | Shots | Generations to render | At customer prices |",
  "|---|---|---|---|",
];
let totalImages = 0;
let totalMicros = 0;
for (const [group, title] of Object.entries(GROUPS)) {
  const inGroup = shots.filter((shot) => shot.group === group);
  const cost = inGroup.map(renders).reduce((a, b) => ({ images: a.images + b.images, micros: a.micros + b.micros }), { images: 0, micros: 0 });
  totalImages += cost.images;
  totalMicros += cost.micros;
  lines.push(`| ${group}. ${title} | ${inGroup.length} | ${cost.images.toLocaleString("en-US")} | $${(cost.micros / 1e6).toFixed(2)} |`);
}
lines.push(`| **Total** | **${shots.length}** | **${totalImages.toLocaleString("en-US")}** | **$${(totalMicros / 1e6).toFixed(2)}** |`, "");
lines.push(
  "Customer prices are what the renders would cost a customer; the GPU cost is the container",
  "time in docs/media/production-log.md, against the pass's $50 cap.",
  "",
);

for (const [group, title] of Object.entries(GROUPS)) {
  lines.push(`## ${group}. ${title}`, "");
  for (const shot of shots.filter((s) => s.group === group)) {
    const name = shot.name ? ` ${shot.name}` : "";
    lines.push(`### ${shot.id}${name}`, "");
    lines.push(
      `${shot.aspect} at ${shot.width}x${shot.height} · ${shot.mode} · ${shot.candidates} candidates · ${shot.treatment} · for: ${shot.surface}`,
      "",
    );
    if (shot.keys) {
      lines.push("Keyframes, in order:", "");
      for (const key of shot.keys) lines.push(`- ${key}`);
    } else {
      lines.push(`> ${shot.prompt}`);
    }
    if (shot.line) lines.push("", `Line: ${shot.line}.${shot.category ? ` Category: ${shot.category}.` : ""}`);
    if (shot.icon) {
      const icon = icons.find((each) => each.id === shot.icon);
      if (!icon) throw new Error(`${shot.id}: no icon ${shot.icon} in icons.json`);
      lines.push("", `Reimagines: ${icon.work} ([source](${icon.source.page}), ${icon.source.license}). Approved pick from round reimagined-1, not rendered again.`);
    }
    if (shot.lab) lines.push("", `Lab: ${shot.lab}.`);
    if (shot.revised) lines.push("", `Revised: ${shot.revised}.`);
    lines.push("");
  }
}

writeFileSync(join(ROOT, "docs", "media", "shot-list.md"), lines.join("\n"));
console.log(`docs/media/shot-list.md: ${shots.length} shots, ${totalImages} generations, $${(totalMicros / 1e6).toFixed(2)} at customer prices`);
