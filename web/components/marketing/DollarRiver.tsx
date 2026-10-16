"use client";

/**
 * What a dollar makes (docs/frontend-rebuild-prompt.md, 8.1): a slow river of
 * real thumbnails under the count, so "cheap" reads as a quantity, not an
 * adjective. Every figure comes from lib/pricing/config.ts.
 *
 * CSS-only motion: two copies of the row slide by one row's width and loop.
 * It stops for reduced motion and "Pause motion", and on hover, so a tile can
 * be looked at. Decorative: the tiles are aria-hidden; the sentence carries
 * the meaning.
 */

import { Counter, Poster, useMotionPrefs } from "@/components/media";
import type { MediaItem } from "@/lib/media";

export function DollarRiver({ items, perDollar, modeLabel }: { items: MediaItem[]; perDollar: number; modeLabel: string }) {
  const prefs = useMotionPrefs();
  const row = items.slice(0, 18);
  return (
    <div>
      <p className="display text-5xl sm:text-7xl">
        $1 = <Counter value={perDollar} format="integer" className="text-price" /> images
      </p>
      <p className="mt-3 text-muted">{modeLabel} images, at today&apos;s price. These are some of them.</p>
      <div className="group relative mt-10 overflow-hidden" aria-hidden>
        <div
          className={`flex w-max gap-3 ${prefs.animate ? "animate-river group-hover:[animation-play-state:paused]" : ""}`}
        >
          {[...row, ...row].map((item, index) => (
            <div key={`${item.id}-${index}`} className="w-40 shrink-0 sm:w-48" style={{ aspectRatio: `${item.width} / ${item.height}` }}>
              <Poster item={item} sizes="12rem" />
            </div>
          ))}
        </div>
        <div className="pointer-events-none absolute inset-y-0 left-0 w-16 bg-linear-to-r from-ink to-transparent" />
        <div className="pointer-events-none absolute inset-y-0 right-0 w-16 bg-linear-to-l from-ink to-transparent" />
      </div>
    </div>
  );
}
