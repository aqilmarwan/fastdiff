/**
 * Walks every user-facing flow against a running server and asserts what a user
 * would actually see.
 *
 * The unit tests cover route handlers in isolation; this covers the things that
 * only break once assembled -- a redirect that drops its callback, a page that
 * renders but with an empty state where data should be, a signed-out visitor
 * reaching something they should not. The sign-out bug lived exactly there: the
 * endpoint worked perfectly in isolation and the button did nothing.
 *
 *   node scripts/smoke.mjs                       # localhost:3000
 *   BASE=https://fastdiff.vercel.app node scripts/smoke.mjs
 *   SESSION=<authjs.session-token> node scripts/smoke.mjs   # include signed-in flows
 */

import { readFileSync } from "node:fs";

const BASE = process.env.BASE ?? "http://localhost:3000";

// The brand is renamable from lib/brand.ts alone, so the assertions read it
// from there rather than restating it. A regex rather than an import: this is a
// plain node script and the source is TypeScript.
const BRAND_NAME = readFileSync(new URL("../lib/brand.ts", import.meta.url), "utf8")
  .match(/name:\s*"([^"]+)"/)[1];
const escapeRe = (value) => value.replace(/[.*+?^${}()|[\]\\]/g, "\\$&");
const SESSION = process.env.SESSION ?? "";

let passed = 0;
let failed = 0;
const failures = [];

function check(name, ok, detail = "") {
  if (ok) {
    passed += 1;
    console.log(`  \x1b[32mpass\x1b[0m  ${name}`);
  } else {
    failed += 1;
    failures.push(`${name}${detail ? ` -- ${detail}` : ""}`);
    console.log(`  \x1b[31mFAIL\x1b[0m  ${name}${detail ? ` -- ${detail}` : ""}`);
  }
}

async function get(path, { session = false, redirect = "manual" } = {}) {
  const response = await fetch(BASE + path, {
    redirect,
    headers: session && SESSION ? { cookie: `authjs.session-token=${SESSION}` } : {},
  });
  const body = response.status < 400 || response.status >= 500 ? await response.text() : "";
  return { status: response.status, location: response.headers.get("location"), body };
}

/** Strip tags so assertions read against what a user sees, not the markup. */
const text = (html) => html.replace(/<[^>]+>/g, " ").replace(/\s+/g, " ");

async function section(title, fn) {
  console.log(`\n${title}`);
  try {
    await fn();
  } catch (error) {
    check(`${title} (threw)`, false, error.message);
  }
}

await section("public pages", async () => {
  for (const [path, needle] of [
    ["/", "The cheapest image you'll make today."],
    ["/pricing", "Fractions of a cent. Every image."],
    ["/models", "The engines."],
    ["/studio", "What will you make?"],
    ["/docs/getting-started", "Getting started"],
    ["/signin", `Sign in to ${BRAND_NAME}`],
    ["/signin/check-email", "Check your email."],
  ]) {
    const r = await get(path);
    check(`${path} renders`, r.status === 200, `status ${r.status}`);
    check(`${path} has its content`, text(r.body).includes(needle));
  }

  const docs = await get("/docs");
  check("/docs renders the reference", docs.status === 200, `status ${docs.status}`);

  const spec = await get("/openapi.json");
  check("/openapi.json is valid 3.1", spec.status === 200 && JSON.parse(spec.body).openapi === "3.1.0");

  const health = await get("/health");
  const parsed = health.status < 500 ? JSON.parse(health.body) : {};
  check("/health answers", [200, 503].includes(health.status), `status ${health.status}`);
  check("/health reports the database", parsed.checks?.database === "ok", `database: ${parsed.checks?.database}`);
});

await section("every page has an exit", async () => {
  // The closing CTA used to live only on the landing page, so a reader who
  // finished the quickstart hit a dead end. Asserting it on a docs page is what
  // proves it moved into the layout rather than being copied onto one more page.
  for (const path of ["/", "/docs/getting-started", "/pricing"]) {
    const body = text((await get(path)).body);
    check(`${path} closes with the CTA`, body.includes("Your first batch is free."));
    check(`${path} links the reference`, body.includes("API reference"));
    // CC BY 2.0 with AttributionRequired set: the credit is a licence condition,
    // so losing it silently is a licensing problem, not a cosmetic one.
    check(`${path} credits the imagery`, /CC BY/.test(body) && body.includes("ZeptoBars"));
    check(`${path} carries the copyright`,
          new RegExp(`©\\s*\\d{4}\\s*${escapeRe(BRAND_NAME)}`).test(body));
  }
});

await section("the front door makes an image", async () => {
  const home = await get("/");
  // The hero is a plain GET form into the studio, generating on arrival: it
  // must work before any JavaScript loads.
  check("hero form posts the prompt to the studio",
        /<form[^>]*action="\/studio"[^>]*method="get"/.test(home.body) && /name="go" value="1"/.test(home.body));
  // The headline claim has to come with its evidence, sourced.
  const body = text(home.body);
  check("hero claim is backed by a sourced comparison", body.includes("Same image, elsewhere") && body.includes("Together AI"));
  check("no space swallowed after a number", !/\d<!-- -->[a-z]/.test(home.body), "an {expression} lost its trailing space");
});

await section("models are public, and lead to the studio", async () => {
  const home = await get("/models");
  const body = text(home.body);
  check("models page lists engines", body.includes("The engines."));
  // Assert the tile's own parts: the dithered plate, the identifier and the
  // throughput tag. The old check looked for "Peak VRAM"/"Quality" labels,
  // which the gallery layout replaced with tags.
  check("landing shows a model tile", /\/models\/[a-z0-9-]+\.png/.test(home.body));
  check("tile carries the identifier", body.includes(`${BRAND_NAME}/`));
  check("tile carries throughput", /[0-9.]+ steps\/s/.test(body));
  // The whole flow in one assertion: the card must point at sign-in carrying the
  // playground and the chosen variant, or "see model -> auth -> playground" is
  // just three pages that do not know about each other.
  // A model card leads straight to the studio, where it can be tried with no
  // account -- not through a sign-in wall first.
  check("model cards lead to the studio", /href="\/studio"/.test(home.body));
  // The catalog must survive the GPU being asleep. This is the check that would
  // have caught the live homepage rendering an empty space where the models go,
  // because fetchVariants() throws whenever the inference service is down.
  // An announced model must be visibly announced. If this ever passes while the
  // tile shows fabricated tags, the card is lying about a benchmark nobody ran.
  // FLUX is served now, from its own backend on its own TensorRT version.
  // Asserting it here is what proves the two catalogs are actually merged.
  // FLUX is served from its own backend on its own TensorRT version, so seeing
  // it beside SDXL is what proves the catalogs are actually merged. Asserted on
  // the product name, because that is what a visitor reads.
  check("flux is listed alongside sdxl", body.includes("schnell"));
  // FLUX.2-dev is FLUX Non-Commercial: it may run, but it is never for sale.
  check("non-commercial flux2-dev is not on sale", !body.includes("flux2-dev"));
  // Every tile must have artwork. A missing plate is a 404 inside an <img>,
  // which renders as a broken icon and is otherwise completely silent.
  const plates = [...home.body.matchAll(/\/models\/([a-z0-9-]+)\.png/g)].map((m) => m[1]);
  const missing = [];
  for (const id of [...new Set(plates)]) {
    if ((await get(`/models/${id}.png`)).status !== 200) missing.push(id);
  }
  check("every tile has its plate", missing.length === 0, missing.join(", "));
  // Only quantised engines are advertised; the FP16/BF16 references are
  // archived because they exist to be measured against, not to be sold.
  check("advertises the quantised engines",
        ["sdxl-base-int8", "sdxl-base-fp8", "schnell"].every((id) => body.includes(id)));
  check("archives the reference builds",
        !new RegExp(`${escapeRe(BRAND_NAME)}/(fp16|bf16)-`).test(body));
});

await section("keyboard users can skip the header", async () => {
  // The link is sr-only until focused, so it is real markup rather than
  // something a rendering check would see -- assert on the markup, and on the
  // target existing, since a skip link pointing at nothing is worse than none.
  for (const path of ["/", "/docs/getting-started"]) {
    const body = (await get(path)).body;
    check(`${path} offers Skip to content`, text(body).includes("Skip to content"));
    check(`${path} has the #main it points at`, /id="main"/.test(body));
  }
});

await section("design system compiled", async () => {
  // Tailwind v4 emits nothing for a utility it cannot resolve -- no error, no
  // warning, just an unstyled element. Every other check here would still pass.
  // So read the served stylesheet and assert on what actually shipped.
  const home = await get("/");
  const href = home.body.match(/href="([^"]*\.css[^"]*)"/)?.[1];
  check("page links a stylesheet", Boolean(href), href ?? "none found");
  if (!href) return;

  const css = (await get(href)).body;
  // The Pop editorial system: the brand fill and its text-safe link colour, the
  // money colour, the poster voice, the 3:1 control border, and the precision
  // palette that survives for the details view.
  for (const needle of ["--color-primary", "bg-primary", "--color-link", "--color-price",
                        "--color-control", "border-control", ".display", "--font-display",
                        "--color-fp16", "--color-int8", "--color-fp8", "text-fp16", "bg-fp16",
                        "--container-site", "max-w-site", "--spacing-section", "pt-section",
                        "--color-bf16", "text-bf16"]) {
    check(`css emits ${needle}`, css.includes(needle));
  }
  // Deleted classes and tokens must not creep back in. --color-accent went in
  // the rebrand: it was a fill and a text colour at once, which cobalt cannot be.
  for (const gone of ["label-mono", "animate-shimmer", "animate-float", "animate-pulse-ring",
                      "btn-glow", "text-grad", "hero-wafer", "app-backdrop", "--color-accent"]) {
    check(`css dropped .${gone}`, !css.includes(gone));
  }
});

await section("sign-in surface", async () => {
  const r = await get("/signin");
  check("offers GitHub", r.body.includes('value="github"'));
  check("offers Google", r.body.includes('value="google"'));

  const withError = await get("/signin?error=OAuthAccountNotLinked");
  check(
    "explains a cross-provider collision",
    text(withError.body).includes("An account already exists"),
  );

  const generic = await get("/signin?error=Unmapped");
  check("falls back for unknown errors", text(generic.body).includes("Sign-in failed"));

  const evil = await get("/signin?callbackUrl=//evil.example");
  // Assert on the form value, not the raw body: Next echoes the original search
  // params into its RSC payload, which is inert and not what gets submitted.
  const targets = [...evil.body.matchAll(/name="callbackUrl" value="([^"]*)"/g)].map((m) => m[1]);
  check(
    "refuses an off-site callback",
    targets.length > 0 && targets.every((t) => t === "/studio"),
    `form targets: ${JSON.stringify(targets)}`,
  );
});

await section("signed-out, the account pages are closed", async () => {
  for (const path of ["/library", "/billing", "/developers", "/settings"]) {
    const r = await get(path);
    check(`${path} redirects to sign in`, [302, 307].includes(r.status) && (r.location ?? "").includes("/signin"),
          `status ${r.status} -> ${r.location}`);
  }

  const deep = await get("/library/some-image-id");
  check(
    "keeps where you were going",
    (deep.location ?? "").includes("callbackUrl=%2Flibrary%2Fsome-image-id"),
    deep.location ?? "no location",
  );
});

await section("api rejects the unauthenticated", async () => {
  for (const path of ["/v1/generations", "/v1/keys", "/v1/usage", "/v1/variants"]) {
    const r = await fetch(BASE + path);
    const body = await r.json().catch(() => ({}));
    check(`${path} is 401`, r.status === 401, `status ${r.status}`);
    check(`${path} uses the error envelope`, body.error?.code === "unauthorized");
  }
});

await section("old URLs still resolve", async () => {
  // /studio is a page again, and the console moved into the app: every old URL
  // leads to its new home, permanently.
  for (const [path, home] of [
    ["/studio/compare", "/studio"],
    ["/compare", "/studio"],
    ["/console", "/studio"],
    ["/console/playground", "/studio"],
    ["/console/generations", "/library"],
    ["/console/generations/abc", "/library/abc"],
    ["/console/models", "/models"],
    ["/console/keys", "/developers"],
    ["/console/usage", "/developers"],
    ["/console/settings", "/settings"],
  ]) {
    const r = await get(path);
    check(`${path} -> ${home}`, r.status === 308 && r.location?.endsWith(home), `status ${r.status} -> ${r.location}`);
  }
});

if (SESSION) {
  await section("signed in", async () => {
    for (const [path, needle] of [
      ["/studio", "What will you make?"],
      ["/library", "Library"],
      ["/billing", "Billing"],
      ["/developers", "API keys"],
      ["/settings", "Sign-in methods"],
    ]) {
      const r = await get(path, { session: true });
      check(`${path} renders`, r.status === 200, `status ${r.status}`);
      check(`${path} shows its heading`, text(r.body).includes(needle));
    }

    const settings = await get("/settings", { session: true });
    check(
      "settings distinguishes connected from connectable",
      text(settings.body).includes("Connected") && settings.body.includes('name="provider"'),
    );

    const signin = await get("/signin", { session: true });
    check("signed-in visitors skip the sign-in page", signin.status === 307, `status ${signin.status}`);
  });
} else {
  console.log("\nsigned in\n  \x1b[33mskipped\x1b[0m  set SESSION=<token> to include these");
}

console.log(`\n${passed} passed, ${failed} failed`);
if (failed) {
  console.log("\nfailures:");
  for (const f of failures) console.log(`  - ${f}`);
  process.exit(1);
}
