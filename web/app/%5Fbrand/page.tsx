import type { Metadata } from "next";
import Link from "next/link";
import { notFound } from "next/navigation";

import { DIRECTIONS } from "@/lib/brand-lab/directions";
import { brandLabEnabled } from "@/lib/brand-lab/enabled";

import { BrandLabShell } from "./_components/BrandLabShell";

/** Resolved even when the page 404s, so it is gated too: a 404 says nothing. */
export function generateMetadata(): Metadata {
  if (!brandLabEnabled()) return {};
  return { title: "Brand lab", robots: { index: false, follow: false } };
}

/**
 * The lab's front door: the three directions side by side, so the first
 * comparison is at a glance, then one click into each full showcase.
 */
export default function BrandLabIndex() {
  if (!brandLabEnabled()) notFound();

  return (
    <BrandLabShell>
      <main className="min-h-screen bg-[#0b0b0d] px-6 py-16 font-[family-name:var(--font-geist)] text-white">
        <div className="mx-auto max-w-[1240px]">
          <p className="text-sm text-white/60">Brand lab · P0 identity gate</p>
          <h1 className="mt-3 max-w-3xl text-4xl font-semibold tracking-tight">
            Three directions for a playful studio that is honest about price.
          </h1>
          <p className="mt-4 max-w-2xl text-white/70">
            Each one renders the same real screens: the hero with a live prompt box, the receipt, the studio and
            pricing. Pick one to build on, or name what to borrow from each. Every palette here clears WCAG AA,
            measured by the test suite rather than by eye.
          </p>
          <p className="mt-4 text-sm">
            <span className="text-white/60">Chosen: Pop editorial. </span>
            <Link href="/_brand/system" className="font-medium text-white underline underline-offset-4">
              See it built as the production design system &rarr;
            </Link>
          </p>

          <div className="mt-12 grid gap-5 lg:grid-cols-3">
            {DIRECTIONS.map((dir) => (
              <Link
                key={dir.id}
                href={`/_brand/${dir.id}`}
                className="group flex flex-col overflow-hidden rounded-xl border border-white/10 transition hover:border-white/30 focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-white"
              >
                <div className="flex h-40" aria-hidden>
                  {[dir.tokens.bg, dir.tokens.primary, dir.tokens.price, dir.tokens.accent1, dir.tokens.accent2].map(
                    (colour, i) => (
                      <span key={colour} className={i === 0 ? "flex-[2]" : "flex-1"} style={{ background: colour }} />
                    ),
                  )}
                </div>
                <div className="flex flex-1 flex-col p-6">
                  <p className="text-sm text-white/60">Direction {dir.letter}</p>
                  <h2 className="mt-1 text-2xl font-semibold">{dir.name}</h2>
                  <p className="mt-3 text-sm leading-relaxed text-white/75">{dir.concept}</p>
                  <p className="mt-4 text-xs text-white/60">
                    {dir.fonts.display} + {dir.fonts.ui}
                  </p>
                  <p className="mt-1 text-xs text-white/60">References: {dir.references}</p>
                  <span className="mt-6 text-sm font-medium text-white group-hover:underline">Open the showcase &rarr;</span>
                </div>
              </Link>
            ))}
          </div>
        </div>
      </main>
    </BrandLabShell>
  );
}
