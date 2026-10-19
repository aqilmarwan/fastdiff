/**
 * Guards on the design system that nothing else can catch.
 *
 * Tailwind v4 never errors on a utility it cannot resolve. `text-fp16` with no
 * `--color-fp16`, `max-w-site` with no `--container-site`, a typo'd class name --
 * each one builds clean, lints clean, passes every smoke check, and renders
 * unstyled. The compiled-CSS assertions in scripts/smoke.mjs cover the runtime
 * half; these cover the source half, and they are plain filesystem reads so they
 * need neither a database nor a server.
 */

import { readFileSync, readdirSync, statSync } from "node:fs";
import { join } from "node:path";
import { describe, expect, it } from "vitest";

import { BRAND } from "@/lib/brand";
import { AA_LARGE, AA_TEXT, contrastRatio } from "@/lib/color/contrast";

const ROOT = new URL("..", import.meta.url).pathname;
const read = (path: string) => readFileSync(join(ROOT, path), "utf8");

function sourceFiles(dir: string, found: string[] = []): string[] {
  for (const entry of readdirSync(join(ROOT, dir))) {
    const rel = `${dir}/${entry}`;
    if (statSync(join(ROOT, rel)).isDirectory()) sourceFiles(rel, found);
    else if (/\.(tsx?|mjs)$/.test(entry)) found.push(rel);
  }
  return found;
}

const SOURCES = [...sourceFiles("app"), ...sourceFiles("components"), ...sourceFiles("lib")];

/**
 * Comments are prose, not markup.
 *
 * These checks look for a class name surrounded by quotes or whitespace, which
 * a sentence satisfies just as well as a className does -- an explanation that
 * happens to contain the word "card" or "surface" reads to the regex as a use
 * of `.card`. Scanning code only is what makes the guard mean what it says, and
 * it cuts the other way too: a class that survives only in a comment is dead.
 */
const stripComments = (source: string) =>
  source.replace(/\/\*[\s\S]*?\*\//g, "").replace(/^\s*\/\/.*$/gm, "");

const ALL_SOURCE = SOURCES.map((file) => stripComments(read(file))).join("\n");

describe("custom CSS classes", () => {
  const css = read("app/globals.css");

  /** Class selectors declared in @layer components / utilities. */
  const declared = [
    ...new Set(
      [...css.matchAll(/^\s{2}\.([a-z][a-z0-9-]*)/gm)].map((m) => m[1]),
    ),
  ];

  it("declares the ones we expect", () => {
    expect(declared.length).toBeGreaterThan(0);
  });

  // Defined but unused: the state this codebase was in, with six dead classes.
  it.each(declared)("`.%s` is actually used", (name) => {
    const used = new RegExp(`["'\`\\s]${name}[\\s"'\`]`).test(ALL_SOURCE);
    expect(used, `.${name} is declared in globals.css but used nowhere`).toBe(true);
  });

  // Used but undefined: the failure mode of deleting a class during the restyle.
  it("every custom class referenced in source is declared", () => {
    const custom = [
      "surface",
      "surface-hover",
      "glass",
      "app-backdrop",
      "hero-wafer",
      // Deleted during the restyle. Named here so they cannot quietly return.
      "card",
      "btn-glow",
      "text-grad",
    ];
    const referenced = custom.filter((name) =>
      new RegExp(`["'\`\\s]${name}[\\s"'\`]`).test(ALL_SOURCE),
    );
    for (const name of referenced) {
      expect(declared, `.${name} is used in source but not declared`).toContain(name);
    }
  });
});

describe("token literals restated for the docs page", () => {
  // app/(site)/docs/route.ts serves standalone HTML for Scalar and never renders
  // through app/layout.tsx, so it cannot use the tokens and restates them as
  // literals. That is deliberate and documented -- but it silently drifts, so
  // pin it here rather than hoping.
  const css = read("app/globals.css");
  const docs = read("app/(site)/docs/route.ts");

  const tokenValue = (name: string) =>
    css.match(new RegExp(`--color-${name}:\\s*([^;]+);`))?.[1]?.trim();

  it.each([
    ["ink", "--scalar-background-1"],
    ["ink-2", "--scalar-background-2"],
    ["panel", "--scalar-background-3"],
    ["fg", "--scalar-color-1"],
    ["muted", "--scalar-color-2"],
    ["faint", "--scalar-color-3"],
    // Scalar's "accent" is used for link text, so it takes the text-safe link
    // colour rather than the cobalt fill.
    ["link", "--scalar-color-accent"],
    ["good", "--scalar-color-green"],
    ["bad", "--scalar-color-red"],
    ["warn", "--scalar-color-yellow"],
  ])("%s matches %s", (token, scalarVar) => {
    const expected = tokenValue(token);
    expect(expected, `--color-${token} not found in globals.css`).toBeTruthy();
    const actual = docs.match(new RegExp(`${scalarVar}:\\s*([^;]+);`))?.[1]?.trim();
    expect(actual, `${scalarVar} missing from docs/route.ts`).toBe(expected);
  });
});

describe("tone maps use literal classes", () => {
  // The silent killer. Tailwind scans source for complete class strings, so
  // `text-${tone}` compiles to nothing at all -- no error, no warning, just an
  // unstyled badge that looks like a CSS bug rather than a build one.
  // Every component, not just the primitives: a tone map can live anywhere, and
  // this is cheap enough to run over all of them.
  const files = SOURCES.filter((f) => f.startsWith("components/"));

  it.each(files)("%s builds no class names by interpolation", (file) => {
    const source = stripComments(read(file));
    const interpolated = [...source.matchAll(/`[^`]*\$\{[^}]*\}[^`]*`/g)]
      .map((m) => m[0])
      .filter((literal) =>
        /\b(bg|text|border|ring|outline|fill|from|to|divide)-\$\{/.test(literal),
      );
    expect(interpolated, `${file} interpolates a Tailwind class name`).toEqual([]);
  });
});

describe("the brand name lives in one place", () => {
  // A rename has to be a one-line change in lib/brand.ts, which it only is if
  // nothing else spells the name out: neither the current one, read from BRAND
  // so this test follows a rename, nor the old one, which must not creep back.
  // Comments are stripped first: prose may mention either freely.
  //
  // Exempt, because they are protocol rather than branding (see lib/brand.ts):
  // the inference service's `fastdiff` response field. The `fd_live_` key
  // prefix needs no exemption -- it does not contain a name.
  const EXEMPT = new Set(["lib/brand.ts", "lib/api/inference.ts"]);
  const NAMES = new RegExp(`${BRAND.name}|fastdiff`, "i");

  it.each(SOURCES.filter((file) => !EXEMPT.has(file)))("%s does not hardcode it", (file) => {
    const hits = stripComments(read(file))
      .split("\n")
      .filter((line) => NAMES.test(line));
    expect(hits, `${file} spells out the brand; read it from BRAND instead`).toEqual([]);
  });

  it("lib/api/inference.ts mentions it only as the backend's wire field", () => {
    const hits = stripComments(read("lib/api/inference.ts"))
      .split("\n")
      .filter((line) => /fastdiff/i.test(line));
    for (const line of hits) expect(line).toMatch(/\bfastdiff\??[.:]/);
  });
});

/* ----------------------------------------------------------------------------
   The production tokens, measured.
---------------------------------------------------------------------------- */

const THEME = read("app/globals.css");
const TOKENS: Record<string, string> = Object.fromEntries(
  [...THEME.matchAll(/--color-([a-z0-9-]+):\s*(#[0-9a-f]{3,8})\s*;/gi)].map((m) => [m[1], m[2]]),
);

describe("token contrast (WCAG AA)", () => {
  const SURFACES = ["ink", "ink-2", "panel", "panel-2"];
  // Every colour that is ever set as text. Body text needs 4.5:1 on whatever
  // surface it lands on, and these can land on all four.
  const TEXT = ["fg", "muted", "faint", "link", "price", "good", "warn", "bad", "bf16", "fp16", "int8", "fp8"];
  // Fills and boundaries: shapes, borders that identify a control, large
  // display type. WCAG asks 3:1 of those (1.4.11), not 4.5.
  const UI = ["primary", "control", "pop-1", "pop-2"];

  it("parsed the theme", () => {
    for (const name of [...SURFACES, ...TEXT, ...UI, "on-primary", "on-price"]) {
      expect(TOKENS[name], `--color-${name} missing or not a plain hex`).toBeTruthy();
    }
  });

  it.each(TEXT.flatMap((fg) => SURFACES.map((bg) => [fg, bg])))("%s text on %s clears 4.5:1", (fg, bg) => {
    const ratio = contrastRatio(TOKENS[fg], TOKENS[bg]);
    expect(ratio, `${fg} on ${bg} is ${ratio.toFixed(2)}:1`).toBeGreaterThanOrEqual(AA_TEXT);
  });

  it.each(UI.flatMap((fg) => SURFACES.map((bg) => [fg, bg])))("%s on %s clears 3:1", (fg, bg) => {
    const ratio = contrastRatio(TOKENS[fg], TOKENS[bg]);
    expect(ratio, `${fg} on ${bg} is ${ratio.toFixed(2)}:1`).toBeGreaterThanOrEqual(AA_LARGE);
  });

  it.each([
    ["on-primary", "primary"],
    ["on-price", "price"],
    ["ink", "pop-1"],
    ["ink", "pop-2"],
  ])("%s on %s clears 4.5:1", (fg, bg) => {
    expect(contrastRatio(TOKENS[fg], TOKENS[bg])).toBeGreaterThanOrEqual(AA_TEXT);
  });

  it("keeps money its own colour", () => {
    const others = Object.entries(TOKENS).filter(([name]) => !["price", "on-price"].includes(name));
    for (const [name, value] of others) {
      expect(value.toLowerCase(), `--color-${name} reuses the money colour`).not.toBe(TOKENS.price.toLowerCase());
    }
  });
});

describe("colour utilities name a real token", () => {
  // Tailwind v4 compiles a colour utility it cannot resolve to nothing at all:
  // `text-accent` after --color-accent is gone builds clean, lints clean and
  // renders uncoloured. This catches the rename half of that failure, which is
  // exactly the half a restyle produces.
  const PALETTE =
    /^(slate|gray|zinc|neutral|stone|red|orange|amber|yellow|lime|green|emerald|teal|cyan|sky|blue|indigo|violet|purple|fuchsia|pink|rose)-\d{2,3}$/;
  const KEYWORDS = new Set(["white", "black", "transparent", "current", "inherit"]);
  // Same prefixes, not colours: sizes, alignment, widths (`border-b-2` reads as
  // border + "b-2"), styles, offsets.
  const NOT_COLOUR =
    /^(xs|sm|base|lg|xl|[2-9]xl|left|center|right|justify|start|end|wrap|nowrap|balance|pretty|ellipsis|clip|x|y|t|r|b|l|s|e|[trblxyse]-\d+|solid|dashed|dotted|double|wavy|none|hidden|collapse|separate|inset|cover|contain|fixed|local|scroll|repeat|no-repeat|auto|from-font|clone|slice|offset-.*|origin-.*|blend-.*|gradient-.*|linear-.*|radial-.*|conic-.*|repeat-.*|clip-.*)$/;
  // Prose that happens to look like a utility: the model task labels.
  const PROSE = new Set(["text-to-image", "text-to-video"]);

  const UTILITY =
    /(?<![\w-])(?:[a-z0-9-]+:)*(text|bg|border(?:-[trblxyse])?|divide|outline|ring|fill|stroke|from|to|via|accent|decoration|caret|placeholder)-([a-z][a-z0-9-]*)(?:\/\d+)?(?![\w-])/g;

  // Exempt: the brand lab, which carries its own palettes, and email templates,
  // which are inline CSS for mail clients -- no Tailwind, no custom properties,
  // so `text-decoration:none` there is CSS, not a utility.
  const EMAIL_TEMPLATES = new Set(["lib/auth/email.ts", "lib/video/notify.ts"]);
  const files = SOURCES.filter(
    (file) => !file.includes("%5Fbrand") && !file.startsWith("lib/brand-lab") && !EMAIL_TEMPLATES.has(file),
  );

  it.each(files)("%s uses only declared colours", (file) => {
    const unknown = [...stripComments(read(file)).matchAll(UTILITY)]
      .filter((m) => !PROSE.has(`${m[1]}-${m[2]}`))
      .map((m) => m[2])
      .filter((name) => !(name in TOKENS) && !KEYWORDS.has(name) && !PALETTE.test(name) && !NOT_COLOUR.test(name));
    expect([...new Set(unknown)], `${file} names colours the theme does not declare`).toEqual([]);
  });
});

describe("motion has one scale", () => {
  // Spec: docs/frontend-rebuild-prompt.md, 17.2. The CSS tokens and lib/motion.ts
  // are two spellings of one scale; a value changed in one and not the other is
  // a transition that no longer matches its neighbours.
  const css = read("app/globals.css");
  const token = (name: string) => css.match(new RegExp(`--${name}:\\s*([^;]+);`))?.[1].trim();

  it("lib/motion.ts mirrors every duration, ease and stagger token", async () => {
    const motion = await import("@/lib/motion");
    for (const [name, seconds] of Object.entries(motion.duration)) {
      expect(token(`duration-${name}`), `--duration-${name}`).toBe(`${Math.round(seconds * 1000)}ms`);
    }
    for (const [name, points] of Object.entries(motion.ease)) {
      expect(token(`ease-${name}`), `--ease-${name}`).toBe(`cubic-bezier(${points.join(", ")})`);
    }
    expect(token("stagger-grid")).toBe(`${Math.round(motion.stagger.grid * 1000)}ms`);
    expect(token("stagger-list")).toBe(`${Math.round(motion.stagger.list * 1000)}ms`);
  });

  // A component names the kind of moment (duration-(--duration-fast)), never a
  // number. Tailwind's numeric durations, arbitrary values, and numbers handed
  // to Motion all bypass the scale.
  const timed = SOURCES.filter((file) => file !== "lib/motion.ts" && !file.includes("%5Fbrand") && !file.startsWith("lib/brand-lab"));
  it.each(timed)("%s takes its timing from the scale", (file) => {
    const code = stripComments(read(file));
    const literals = [
      ...code.matchAll(/(?<![\w-])(?:[a-z0-9-]+:)*(?:duration|delay)-(?:\d+|\[[^\]]+\])/g),
      ...code.matchAll(/(?<![\w-])(?:[a-z0-9-]+:)*ease-\[[^\]]+\]/g),
      ...code.matchAll(/\b(?:duration|stiffness|damping):\s*\d/g),
    ].map((m) => m[0]);
    expect(literals, `${file} uses literal timing`).toEqual([]);
  });
});
