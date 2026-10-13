import Link from "next/link";

import { BRAND } from "@/lib/brand";
import { DIRECTIONS, PAIRINGS, type Direction, type DirectionId, type Tokens } from "@/lib/brand-lab/directions";
import { contrastRatio } from "@/lib/color/contrast";
import { marketReference } from "@/lib/pricing/market";

import { MotionDemo } from "./MotionDemo";

/* ----------------------------------------------------------------------------
   Illustrative numbers. Our prices are not decided (docs/frontend-rebuild-
   prompt.md section 16), so these exist only to show how money reads in each
   direction. Competitor figures are not illustrative: they come from the
   verified dataset in lib/pricing/market.ts through the same function a real
   receipt will use.
---------------------------------------------------------------------------- */

const SQUARE_SCHNELL = { width: 1024, height: 1024, steps: 4 };
const MODES = [
  { id: "draft", label: "Draft", usd: 0.0009, seconds: 1.1 },
  { id: "fast", label: "Fast", usd: 0.0014, seconds: 1.9 },
  { id: "max", label: "Max", usd: 0.0038, seconds: 4.6 },
] as const;
const BATCH = 4;
const CHOSEN = MODES[1];

const usd = (value: number, digits = 4) => `$${value.toFixed(digits)}`;
const checkedOn = (iso: string) =>
  new Date(`${iso}T00:00:00Z`).toLocaleDateString("en-GB", { day: "numeric", month: "short", timeZone: "UTC" });

const FONTS: Record<DirectionId, { display: string; ui: string }> = {
  sticker: { display: "var(--font-bricolage)", ui: "var(--font-inter)" },
  arcade: { display: "var(--font-pixelify)", ui: "var(--font-geist)" },
  editorial: { display: "var(--font-archivo)", ui: "var(--font-inter-tight)" },
};

const COPY: Record<DirectionId, { headline: string; sub: string; cta: string; summary: string }> = {
  sticker: {
    headline: "Make more. Pay less. See every cent.",
    sub: "The cheapest images on the market, with a receipt stuck to every one.",
    cta: "Generate",
    summary: "Today's shop",
  },
  arcade: {
    headline: "Press start on a thousand ideas.",
    sub: "More tries per coin than anywhere else. Every image comes with its score.",
    cta: "Generate",
    summary: "Session score",
  },
  editorial: {
    headline: "The cheapest image you'll make today.",
    sub: "Here's the receipt. Same open models, smarter engines, honest numbers.",
    cta: "Generate",
    summary: "This session",
  },
};

function cssVars(tokens: Tokens, id: DirectionId): React.CSSProperties {
  return {
    "--bl-bg": tokens.bg,
    "--bl-surface": tokens.surface,
    "--bl-surface2": tokens.surface2,
    "--bl-line": tokens.line,
    "--bl-fg": tokens.fg,
    "--bl-muted": tokens.muted,
    "--bl-primary": tokens.primary,
    "--bl-on-primary": tokens.onPrimary,
    "--bl-price": tokens.price,
    "--bl-on-price": tokens.onPrice,
    "--bl-accent1": tokens.accent1,
    "--bl-accent2": tokens.accent2,
    "--bl-good": tokens.good,
    "--bl-warn": tokens.warn,
    "--bl-bad": tokens.bad,
    "--bl-font-display": FONTS[id].display,
    "--bl-font-ui": FONTS[id].ui,
    "--bl-font-mono": "var(--font-geist-mono)",
  } as React.CSSProperties;
}

/* ------------------------------------------------------------------- marks */

function Mark({ id, size }: { id: DirectionId; size: number }) {
  const letter = BRAND.name.charAt(0).toLowerCase();
  if (id === "sticker") {
    // A price tag: the brand's whole promise in one shape.
    return (
      <svg width={size} height={size} viewBox="0 0 64 64" aria-hidden>
        <path
          d="M6 32 L24 8 H58 V56 H24 Z"
          fill="var(--bl-primary)"
          stroke="var(--bl-primary)"
          strokeWidth="6"
          strokeLinejoin="round"
        />
        <circle cx="21" cy="32" r="4.5" fill="var(--bl-bg)" />
        <text
          x="42"
          y="44"
          textAnchor="middle"
          fontFamily="var(--font-bricolage)"
          fontWeight="800"
          fontSize="34"
          fill="var(--bl-on-primary)"
        >
          {letter}
        </text>
      </svg>
    );
  }
  if (id === "arcade") {
    // An 8x8 coin, drawn on the pixel grid it will be shown on.
    const rows = ["..####..", ".######.", "##.##.##", "##.##.##", "##.##.##", "##....##", ".######.", "..####.."];
    return (
      <svg width={size} height={size} viewBox="0 0 8 8" shapeRendering="crispEdges" aria-hidden>
        {rows.flatMap((row, y) =>
          [...row].map((cell, x) =>
            cell === "#" ? <rect key={`${x}-${y}`} x={x} y={y} width="1" height="1" fill="var(--bl-primary)" /> : null,
          ),
        )}
      </svg>
    );
  }
  // A colour block with a letter knocked out: the magazine masthead.
  return (
    <svg width={size} height={size} viewBox="0 0 64 64" aria-hidden>
      <rect width="64" height="64" fill="var(--bl-primary)" />
      <rect x="40" y="0" width="24" height="24" fill="var(--bl-accent1)" />
      <text
        x="8"
        y="56"
        fontFamily="var(--font-archivo)"
        fontWeight="800"
        fontSize="54"
        style={{ fontStretch: "125%" }}
        fill="var(--bl-on-primary)"
      >
        {letter}
      </text>
    </svg>
  );
}

function Wordmark({ id }: { id: DirectionId }) {
  return (
    <span className="inline-flex items-center gap-2.5">
      <Mark id={id} size={30} />
      <span className="bl-display text-[1.6rem]">{BRAND.name}</span>
    </span>
  );
}

/* ----------------------------------------------------------------- pieces */

function Art({ n, className = "" }: { n: number; className?: string }) {
  const variants = ["bl-art-0", "bl-art-1", "bl-art-2", "bl-art-3"];
  return <div aria-hidden className={`bl-art ${variants[n % variants.length]} ${className}`} />;
}

function PriceTag({ value }: { value: string }) {
  return <span className="bl-tag">{value}</span>;
}

function SectionTitle({ kicker, title }: { kicker: string; title: string }) {
  return (
    <div className="mb-8 flex items-baseline gap-4 border-b border-[var(--bl-line)] pb-4">
      <span className="bl-mono text-xs uppercase tracking-[0.14em] bl-muted">{kicker}</span>
      <h2 className="bl-display text-3xl">{title}</h2>
    </div>
  );
}

/* ------------------------------------------------------------------- hero */

function Hero({ dir }: { dir: Direction }) {
  const copy = COPY[dir.id];
  const reference = marketReference("flux1-schnell", SQUARE_SCHNELL);

  return (
    <section className="relative overflow-hidden">
      {/* The truthful countdown: the end date lives in config, and the bar
          disappears when it passes. Illustrative here. */}
      <div className="bl-promo px-6 py-2 text-center">
        Launch offer: 500 bonus images on any plan · ends 31 Oct, 23:59 UTC
      </div>

      <header className="mx-auto flex max-w-[1240px] items-center gap-8 px-6 py-5">
        <Wordmark id={dir.id} />
        <nav className="flex gap-6 text-sm bl-muted">
          <span>Studio</span>
          <span>Explore</span>
          <span>Models</span>
          <span>Pricing</span>
          <span>API</span>
        </nav>
        <div className="ml-auto flex items-center gap-3">
          <span className="bl-chip">
            <span className="bl-price bl-num font-semibold">10</span> free images left
          </span>
          <span className="bl-btn bl-btn-ghost h-10">Sign up</span>
        </div>
      </header>

      <div className="mx-auto grid max-w-[1240px] gap-12 px-6 pt-10 pb-20 lg:grid-cols-[1.05fr_1fr]">
        <div>
          <h1 className="bl-display text-[4.6rem] [text-wrap:balance]">{copy.headline}</h1>
          <p className="mt-6 max-w-lg text-lg bl-muted">{copy.sub}</p>

          {/* The prompt box is the hero: it works without an account. */}
          <div className="bl-surface mt-10 p-4">
            <p className="text-[1.05rem]">a lighthouse at dusk, dramatic sky, long exposure</p>
            <div className="mt-5 flex flex-wrap items-center gap-2">
              {MODES.map((mode) => (
                <span key={mode.id} className="bl-chip" aria-pressed={mode.id === CHOSEN.id}>
                  {mode.label}
                  <span className="bl-price bl-num">{usd(mode.usd)}</span>
                  <span className="bl-muted bl-num">~{mode.seconds}s</span>
                </span>
              ))}
              <span className="bl-btn bl-btn-primary ml-auto">
                {copy.cta} {BATCH} · <span className="bl-num">{usd(CHOSEN.usd * BATCH)}</span>
              </span>
            </div>
          </div>

          {reference ? (
            <p className="mt-5 text-sm bl-muted">
              Same image elsewhere from{" "}
              <span className="bl-num text-[var(--bl-fg)]">{usd(reference.usd)}</span> ({reference.price.competitor},
              checked {checkedOn(reference.price.verifiedOn)}). Ours from{" "}
              <span className="bl-price bl-num font-semibold">{usd(MODES[0].usd)}</span>.
            </p>
          ) : null}
        </div>

        <div className="grid grid-cols-2 gap-3 self-start">
          {[0, 1, 2, 3].map((n) => (
            <div key={n} className="relative">
              <Art n={n} />
              <span className="absolute bottom-2.5 left-2.5">
                <PriceTag value={usd(CHOSEN.usd)} />
              </span>
            </div>
          ))}
        </div>
      </div>
    </section>
  );
}

/* --------------------------------------------------------------- identity */

function Identity({ dir }: { dir: Direction }) {
  const swatches: { key: keyof Tokens; label: string }[] = [
    { key: "bg", label: "Canvas" },
    { key: "surface", label: "Surface" },
    { key: "fg", label: "Text" },
    { key: "muted", label: "Muted" },
    { key: "primary", label: "Primary" },
    { key: "price", label: "Money" },
    { key: "accent1", label: "Accent 1" },
    { key: "accent2", label: "Accent 2" },
  ];
  const worst = Math.min(...PAIRINGS.map((p) => contrastRatio(dir.tokens[p.fg], dir.tokens[p.bg]) / p.min));

  return (
    <section className="mx-auto max-w-[1240px] px-6 py-20">
      <SectionTitle kicker="01" title="Identity" />
      <div className="grid gap-10 lg:grid-cols-3">
        <div className="bl-surface flex flex-col justify-between p-6">
          <p className="text-sm bl-muted">Logo, set in the placeholder name</p>
          <div className="py-10">
            <span className="inline-flex items-center gap-4">
              <Mark id={dir.id} size={72} />
              <span className="bl-display text-6xl">{BRAND.name}</span>
            </span>
          </div>
          <div className="flex items-end gap-5">
            {[64, 32, 16].map((size) => (
              <span key={size} className="flex flex-col items-center gap-2">
                <Mark id={dir.id} size={size} />
                <span className="bl-mono text-[11px] bl-muted">{size}px</span>
              </span>
            ))}
          </div>
        </div>

        <div className="bl-surface p-6">
          <p className="text-sm bl-muted">Palette</p>
          <div className="mt-5 grid grid-cols-4 gap-3">
            {swatches.map(({ key, label }) => (
              <div key={key}>
                <div
                  className="aspect-square rounded-[var(--bl-radius-sm)] border border-[var(--bl-line)]"
                  style={{ background: dir.tokens[key] }}
                />
                <p className="mt-2 text-xs">{label}</p>
                <p className="bl-mono text-[11px] bl-muted">{dir.tokens[key]}</p>
              </div>
            ))}
          </div>
          <p className="mt-6 text-sm bl-muted">
            All {PAIRINGS.length} text pairings clear WCAG AA. Tightest margin:{" "}
            <span className="bl-num text-[var(--bl-fg)]">{worst.toFixed(2)}x</span> its threshold.
          </p>
          <p className="mt-2 text-sm bl-muted">{dir.moneyIdea}</p>
        </div>

        <div className="bl-surface p-6">
          <p className="text-sm bl-muted">Type</p>
          <p className="bl-display mt-5 text-5xl">Aa Gg 42</p>
          <p className="mt-1 text-xs bl-muted">{dir.fonts.display}, display</p>
          <p className="mt-6 text-lg">More tries per dollar means better results.</p>
          <p className="mt-1 text-xs bl-muted">{dir.fonts.ui}, interface</p>
          <p className="bl-num mt-6 text-3xl">
            <span className="bl-price">$0.0014</span> · 1.9s · 63%
          </p>
          <p className="mt-1 text-xs bl-muted">Tabular numerals: prices line up in columns</p>
          <p className="mt-6 text-xs leading-relaxed bl-muted">{dir.fonts.note}</p>
        </div>
      </div>
    </section>
  );
}

/* ---------------------------------------------------------------- receipt */

function Receipt({ dir }: { dir: Direction }) {
  const reference = marketReference("flux1-schnell", SQUARE_SCHNELL);
  const paid = CHOSEN.usd * BATCH;
  const elsewhere = reference ? reference.usd * BATCH : null;
  const saved = elsewhere !== null && elsewhere > paid ? elsewhere - paid : null;
  const savedPct = saved !== null && elsewhere ? Math.round((saved / elsewhere) * 100) : null;
  const rows: [string, string][] = [
    ["Model", "schnell"],
    ["Mode", CHOSEN.label],
    ["Images", String(BATCH)],
    ["Time", `${(CHOSEN.seconds * BATCH).toFixed(1)}s`],
    ["Paid", usd(paid)],
  ];

  if (dir.id === "arcade") {
    return (
      <div className="bl-receipt p-6">
        <p className="bl-display text-sm text-[var(--bl-primary)]">Round complete</p>
        <p className="bl-display mt-3 text-6xl">+{BATCH} images</p>
        <div className="mt-6 grid grid-cols-3 gap-4 text-sm">
          <div>
            <p className="bl-muted">Coins</p>
            <p className="bl-price bl-num text-xl font-semibold">{usd(paid)}</p>
          </div>
          <div>
            <p className="bl-muted">Time</p>
            <p className="bl-num text-xl">{(CHOSEN.seconds * BATCH).toFixed(1)}s</p>
          </div>
          <div>
            <p className="bl-muted">Saved</p>
            <p className="bl-num text-xl text-[var(--bl-accent2)]">{savedPct !== null ? `${savedPct}%` : "n/a"}</p>
          </div>
        </div>
        <ReceiptFootnote reference={reference} />
      </div>
    );
  }

  if (dir.id === "editorial") {
    return (
      <div className="bl-receipt p-7">
        <p className="text-sm font-semibold uppercase tracking-[0.12em]">You saved</p>
        <p className="bl-display bl-num mt-2 text-8xl">{savedPct !== null ? `${savedPct}%` : "n/a"}</p>
        <div className="mt-6 grid grid-cols-5 gap-3 border-t border-current pt-4 text-sm">
          {rows.map(([label, value]) => (
            <div key={label}>
              <p className="opacity-75">{label}</p>
              <p className="bl-num font-semibold">{value}</p>
            </div>
          ))}
        </div>
        <ReceiptFootnote reference={reference} />
      </div>
    );
  }

  return (
    <div className="bl-receipt px-6 pt-6 text-sm">
      <p className="text-center font-semibold tracking-[0.2em] uppercase">{BRAND.name}</p>
      <p className="text-center text-xs opacity-70">receipt #7f3c · 13 Oct 2026 14:32</p>
      <div className="my-4 border-t border-dashed border-current" />
      {rows.map(([label, value]) => (
        <p key={label} className="flex justify-between">
          <span>{label}</span>
          <span className="bl-num">{value}</span>
        </p>
      ))}
      <div className="my-4 border-t border-dashed border-current" />
      <p className="flex items-center justify-between text-base font-bold">
        <span>You saved</span>
        <PriceTag value={saved !== null ? `${usd(saved)} (${savedPct}%)` : "n/a"} />
      </p>
      <ReceiptFootnote reference={reference} />
    </div>
  );
}

function ReceiptFootnote({ reference }: { reference: ReturnType<typeof marketReference> }) {
  if (!reference) return <p className="mt-4 text-xs opacity-75">No fresh market price on file, so no saving is claimed.</p>;
  return (
    <p className="mt-4 text-xs leading-relaxed opacity-75">
      Against {reference.price.competitor} at {usd(reference.usd)} an image, the cheapest comparable price we found
      (checked {checkedOn(reference.price.verifiedOn)}).
    </p>
  );
}

function ReceiptSection({ dir }: { dir: Direction }) {
  return (
    <section className="mx-auto max-w-[1240px] px-6 py-20">
      <SectionTitle kicker="02" title="The receipt" />
      <div className="grid items-start gap-10 lg:grid-cols-[1fr_1.1fr]">
        <div className="max-w-md">
          <Receipt dir={dir} />
        </div>
        <div className="space-y-8">
          <p className="text-lg">{dir.receiptIdea}</p>
          <div>
            <p className="mb-3 text-sm bl-muted">Compact, on every grid tile</p>
            <div className="flex gap-3">
              <PriceTag value={usd(CHOSEN.usd)} />
              <span className="bl-chip">
                <span className="bl-num">1.9s</span>
                <span className="bl-price bl-num">{usd(CHOSEN.usd)}</span>
              </span>
            </div>
          </div>
          <div>
            <p className="mb-3 text-sm bl-muted">Session summary, in the top bar</p>
            <span className="bl-chip">
              {COPY[dir.id].summary}: <span className="bl-num">24 images</span> ·{" "}
              <span className="bl-price bl-num">$0.0336</span> · saved{" "}
              <span className="bl-price bl-num">$0.0384</span>
            </span>
          </div>
          <MotionDemo direction={dir.id}>
            <Receipt dir={dir} />
          </MotionDemo>
        </div>
      </div>
    </section>
  );
}

/* ----------------------------------------------------------------- studio */

function Studio() {
  return (
    <section className="mx-auto max-w-[1240px] px-6 py-20">
      <SectionTitle kicker="03" title="Studio" />
      <div className="bl-surface grid min-h-[620px] grid-cols-[220px_1fr_280px] overflow-hidden">
        <aside className="space-y-6 border-r border-[var(--bl-line)] p-5 text-sm">
          <div>
            <p className="mb-2 bl-muted">Model</p>
            <div className="bl-surface-2 border border-[var(--bl-line)] px-3 py-2.5">
              <p>schnell</p>
              <p className="mt-0.5 text-xs bl-muted">Apache-2.0 · commercial</p>
            </div>
          </div>
          <div>
            <p className="mb-2 bl-muted">Mode</p>
            <div className="space-y-2">
              {MODES.map((mode) => (
                <span key={mode.id} className="bl-chip w-full justify-between" aria-pressed={mode.id === CHOSEN.id}>
                  {mode.label}
                  <span className="bl-price bl-num">{usd(mode.usd)}</span>
                </span>
              ))}
            </div>
          </div>
          <div>
            <p className="mb-2 bl-muted">Batch</p>
            <div className="flex gap-2">
              {[1, 2, 4, 8].map((n) => (
                <span key={n} className="bl-chip bl-num" aria-pressed={n === BATCH}>
                  {n}
                </span>
              ))}
            </div>
          </div>
          <p className="text-xs bl-muted">Advanced: steps, guidance, seed, negative prompt</p>
        </aside>

        <div className="flex flex-col">
          <div className="flex items-center justify-between border-b border-[var(--bl-line)] px-5 py-3 text-sm">
            <span className="bl-muted">a lighthouse at dusk, dramatic sky, long exposure</span>
            <span className="bl-chip">
              <span className="bl-num">#2</span> in line · about <span className="bl-num">4s</span>
            </span>
          </div>
          <div className="grid flex-1 grid-cols-2 gap-3 p-5">
            {[0, 1, 2, 3].map((n) => (
              <div
                key={n}
                className={`relative rounded-[var(--bl-radius-sm)] ${n === 0 ? "outline-2 outline-offset-2 outline-[var(--bl-fg)]" : ""}`}
              >
                <Art n={n} />
                <span className="absolute bottom-2.5 left-2.5">
                  <PriceTag value={usd(CHOSEN.usd)} />
                </span>
              </div>
            ))}
          </div>
          <div className="flex items-center gap-3 border-t border-[var(--bl-line)] p-4">
            <span className="bl-surface-2 flex-1 px-4 py-3 text-sm bl-muted">Describe the next one…</span>
            <span className="bl-btn bl-btn-primary">
              Generate {BATCH} · <span className="bl-num">{usd(CHOSEN.usd * BATCH)}</span>
            </span>
          </div>
        </div>

        <aside className="space-y-5 border-l border-[var(--bl-line)] p-5 text-sm">
          <p className="bl-display text-xl">Image 1 of 4</p>
          <div className="space-y-2">
            {[
              ["Paid", usd(CHOSEN.usd)],
              ["Time", `${CHOSEN.seconds}s`],
              ["Seed", "48213"],
            ].map(([label, value]) => (
              <p key={label} className="flex justify-between">
                <span className="bl-muted">{label}</span>
                <span className="bl-num">{value}</span>
              </p>
            ))}
          </div>
          <details className="bl-surface-2 p-3">
            <summary className="cursor-pointer">Details</summary>
            <div className="mt-3 space-y-1.5 text-xs">
              {[
                ["Engine", "FP8 TensorRT"],
                ["GPU", "NVIDIA L40S"],
                ["Quality vs reference", "measured per engine"],
                ["Denoise / decode", "1.62s / 0.21s"],
              ].map(([label, value]) => (
                <p key={label} className="flex justify-between gap-3">
                  <span className="bl-muted">{label}</span>
                  <span className="bl-num text-right">{value}</span>
                </p>
              ))}
            </div>
          </details>
          <div className="grid grid-cols-2 gap-2">
            {["Download", "Variations", "Publish", "Copy as code"].map((action) => (
              <span key={action} className="bl-chip justify-center">
                {action}
              </span>
            ))}
          </div>
        </aside>
      </div>
    </section>
  );
}

/* ---------------------------------------------------------------- pricing */

function Pricing() {
  const plans = [
    { name: "Starter", price: 9, images: "6,000", perImage: 0.0015, note: "Standard queue" },
    { name: "Plus", price: 24, images: "20,000", perImage: 0.0012, note: "Priority queue", recommended: true },
    { name: "Studio", price: 79, images: "80,000", perImage: 0.001, note: "Top priority, 4 parallel" },
  ];
  return (
    <section className="mx-auto max-w-[1240px] px-6 py-20">
      <SectionTitle kicker="04" title="Pricing" />
      <div className="mb-8 flex items-center gap-3 text-sm">
        <span className="bl-chip" aria-pressed="true">
          Annual
        </span>
        <span className="bl-chip">Monthly</span>
        <span className="bl-muted">Annual saves 20%: the real difference between the two prices.</span>
      </div>
      <div className="grid gap-5 lg:grid-cols-3">
        {plans.map((plan) => (
          <div
            key={plan.name}
            className={`bl-surface flex flex-col p-6 ${plan.recommended ? "outline-2 outline-[var(--bl-primary)]" : ""}`}
          >
            <div className="flex items-center justify-between">
              <p className="bl-display text-2xl">{plan.name}</p>
              {plan.recommended ? <span className="bl-tag">Recommended</span> : null}
            </div>
            <p className="mt-6">
              <span className="bl-display bl-num text-6xl">${plan.price}</span>
              <span className="bl-muted"> / month</span>
            </p>
            <p className="mt-4">
              <span className="bl-num">{plan.images}</span> Fast images a month
            </p>
            <p className="mt-1 text-sm">
              Works out at <span className="bl-price bl-num font-semibold">{usd(plan.perImage)}</span> an image
            </p>
            <p className="mt-1 text-sm bl-muted">{plan.note}</p>
            <span className={`bl-btn mt-8 justify-center ${plan.recommended ? "bl-btn-primary" : "bl-btn-ghost"}`}>
              Choose {plan.name}
            </span>
          </div>
        ))}
      </div>
      <p className="mt-6 text-sm bl-muted">
        Plan prices, credit amounts and per-image rates are placeholders until the founder sets them.
      </p>
    </section>
  );
}

/* ------------------------------------------------------------------ page */

export function Showcase({ dir }: { dir: Direction }) {
  const index = DIRECTIONS.findIndex((d) => d.id === dir.id);
  const prev = DIRECTIONS[(index + DIRECTIONS.length - 1) % DIRECTIONS.length];
  const next = DIRECTIONS[(index + 1) % DIRECTIONS.length];

  return (
    <div className="bl-root" data-dir={dir.id} style={cssVars(dir.tokens, dir.id)}>
      <LabBar dir={dir} prev={prev} next={next} />
      <Hero dir={dir} />
      <Identity dir={dir} />
      <ReceiptSection dir={dir} />
      <Studio />
      <Pricing />
    </div>
  );
}

function LabBar({ dir, prev, next }: { dir: Direction; prev: Direction; next: Direction }) {
  // Deliberately plain: the lab's own chrome must not compete with the direction.
  return (
    <div className="sticky top-0 z-50 border-b border-white/10 bg-black/85 px-6 py-2.5 font-[family-name:var(--font-geist)] text-[13px] text-white/80 backdrop-blur">
      <div className="mx-auto flex max-w-[1240px] flex-wrap items-center gap-x-6 gap-y-1">
        <Link href="/_brand" className="font-semibold text-white">
          Brand lab
        </Link>
        <span>
          Direction {dir.letter} of {DIRECTIONS.length}: <strong className="text-white">{dir.name}</strong>
        </span>
        <span className="text-white/60">Our prices and the image tiles are placeholders. Competitor prices are real.</span>
        <span className="ml-auto flex gap-4">
          <Link href={`/_brand/${prev.id}`}>&larr; {prev.name}</Link>
          <Link href={`/_brand/${next.id}`}>{next.name} &rarr;</Link>
        </span>
      </div>
    </div>
  );
}
