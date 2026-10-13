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
    ["accent", "--scalar-color-accent"],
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
  // The product is being renamed (docs/brand/naming.md). That has to be a
  // one-line change in lib/brand.ts, which it only is if nothing else spells
  // the name out. Comments are stripped first: prose may mention it freely.
  //
  // Exempt, because they are protocol rather than branding (see lib/brand.ts):
  // the inference service's `fastdiff` response field. The `fd_live_` key
  // prefix needs no exemption -- it does not contain the name.
  const EXEMPT = new Set(["lib/brand.ts", "lib/api/inference.ts"]);

  it.each(SOURCES.filter((file) => !EXEMPT.has(file)))("%s does not hardcode it", (file) => {
    const hits = stripComments(read(file))
      .split("\n")
      .filter((line) => /fastdiff/i.test(line));
    expect(hits, `${file} spells out the brand; read it from BRAND instead`).toEqual([]);
  });

  it("lib/api/inference.ts mentions it only as the backend's wire field", () => {
    const hits = stripComments(read("lib/api/inference.ts"))
      .split("\n")
      .filter((line) => /fastdiff/i.test(line));
    for (const line of hits) expect(line).toMatch(/\bfastdiff\??[.:]/);
  });
});
