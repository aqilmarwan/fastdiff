"use client";

/**
 * The living feed (docs/frontend-rebuild-prompt.md, 8.1): a dense masonry of
 * real outputs in mixed shapes, where abundance is the point.
 *
 * Each tile is the most alive thing its item can be -- a loop if it has video
 * (MotionMedia, within the playback cap), a parallax still if it has a depth
 * map, otherwise a still -- and every tile resolves out of noise the first time
 * it scrolls in. Every tile carries its receipt, and opens the studio on its
 * prompt: browsing turns straight into making. A tile that reimagines an icon
 * has an "Original" toggle (18.15): the real source image in the same box,
 * labelled and credited, with no receipt and no "Make this", since it is not ours.
 *
 * Boxes take their shape from the manifest, so the masonry never reflows as
 * files land. CSS columns, no layout measurement in JavaScript.
 */

import Link from "next/link";
import { useState } from "react";

import { FOCUS_RING, PriceTag } from "@/components/ui";
import { makeThisHref, originalOf, type MediaItem } from "@/lib/media";
import { microsToUsd, modeById } from "@/lib/pricing/config";
import { videoModeById } from "@/lib/pricing/video";

import { MotionMedia } from "./MotionMedia";
import { NoiseReveal } from "./NoiseReveal";
import { OriginalPoster } from "./OriginalPoster";
import { Parallax } from "./Parallax";
import { Poster } from "./Poster";

export type FeedTab = { id: string; label: string; items: MediaItem[] };

const SIZES = "(min-width: 1024px) 18rem, (min-width: 768px) 30vw, 45vw";

export function Feed({ tabs, label = "What people make" }: { tabs: FeedTab[]; label?: string }) {
  const [active, setActive] = useState(tabs[0]?.id);
  const current = tabs.find((tab) => tab.id === active) ?? tabs[0];
  if (!current) return null;

  return (
    <div>
      <div role="tablist" aria-label={label} className="mb-8 flex flex-wrap gap-2">
        {tabs.map((tab) => (
          <button
            key={tab.id}
            type="button"
            role="tab"
            id={`feed-tab-${tab.id}`}
            aria-selected={tab.id === current.id}
            aria-controls={`feed-${tab.id}`}
            onClick={() => setActive(tab.id)}
            className={`border px-4 py-2 text-sm transition-colors duration-(--duration-fast) ${FOCUS_RING} ${
              tab.id === current.id ? "border-fg bg-fg text-ink" : "border-line text-muted hover:border-line-strong hover:text-fg"
            }`}
          >
            {tab.label}
          </button>
        ))}
      </div>
      <ul
        id={`feed-${current.id}`}
        role="tabpanel"
        aria-labelledby={`feed-tab-${current.id}`}
        className="columns-2 gap-3 md:columns-3 lg:columns-4"
      >
        {current.items.map((item) => (
          <li key={item.id} className="mb-3 break-inside-avoid">
            <FeedTile item={item} />
          </li>
        ))}
      </ul>
    </div>
  );
}

/**
 * "$0.0014" for a still, "96 frames · $0.134" for a clip, "96 frames from 180
 * generations" when a morph made more than it kept: the receipt counts every
 * generation (18.8).
 */
export function receiptLabel(item: MediaItem): { usd: number; note: string | null } {
  const usd = microsToUsd(item.priceMicros);
  // A Resolve is one image shown step by step: its receipt is one image.
  if (item.kind === "still" || item.kind === "resolve") return { usd, note: null };
  // A clip is one generation by a video model: its receipt is one clip.
  // Interpolated for the site, it says so (12.6): the model made fewer frames than it shows.
  if (item.kind === "clip") {
    const smoothed = item.post.find((step) => step.op === "interpolate");
    return { usd, note: `${Math.round((item.frames ?? 0) / (item.fps ?? 1))} s clip${smoothed ? `, interpolated to ${item.fps} fps` : ""}` };
  }
  const made = item.renders && item.renders > (item.frames ?? 0) ? ` from ${item.renders} generations` : "";
  return { usd, note: `${item.frames} frames${made}` };
}

export function FeedTile({ item }: { item: MediaItem }) {
  const original = originalOf(item);
  const [showOriginal, setShowOriginal] = useState(false);
  const receipt = receiptLabel(item);
  const media = item.videos?.length ? (
    <MotionMedia item={item} sizes={SIZES} />
  ) : item.depthMap ? (
    <Parallax item={item} sizes={SIZES} />
  ) : (
    <div style={{ aspectRatio: `${item.width} / ${item.height}` }}>
      <Poster item={item} sizes={SIZES} />
    </div>
  );

  return (
    <div className="relative">
      {original && showOriginal ? (
        // The same box and the same two caption lines: the masonry never moves.
        <figure>
          <div className="overflow-hidden" style={{ aspectRatio: `${item.width} / ${item.height}` }}>
            <OriginalPoster original={original} sizes={SIZES} />
          </div>
          <figcaption>
            <p className="mt-2 line-clamp-2 text-sm text-muted">
              <span className="text-fg">{original.name}</span>, the original: {original.work}
            </p>
            <p className="mt-0.5 text-xs text-faint">
              <a
                href={original.sourcePage}
                target="_blank"
                rel="noreferrer"
                className={`underline underline-offset-2 hover:text-fg ${FOCUS_RING}`}
              >
                {original.license}, via Wikimedia Commons
              </a>
            </p>
          </figcaption>
        </figure>
      ) : (
        <Link href={makeThisHref(item)} className={`group block ${FOCUS_RING}`} aria-label={`Make this: ${item.prompts[0]}`}>
          <NoiseReveal className="overflow-hidden bg-panel">
            <div className="transition-transform duration-(--duration-slow) ease-editorial group-hover:scale-[1.02]">{media}</div>
            <span className="pointer-events-none absolute bottom-2 left-2 flex items-center gap-1.5">
              {receipt.note ? <span className="bg-ink/80 px-1.5 py-0.5 text-xs tabular-nums text-fg">{receipt.note}</span> : null}
              <PriceTag usd={receipt.usd} unit={item.kind === "clip" ? "clip" : "image"} />
            </span>
            <span className="pointer-events-none absolute top-2 right-2 bg-ink/80 px-2 py-0.5 text-xs text-fg opacity-0 transition-opacity duration-(--duration-fast) group-hover:opacity-100 group-focus-visible:opacity-100">
              Make this
            </span>
          </NoiseReveal>
          <p className="mt-2 line-clamp-2 text-sm text-muted transition-colors duration-(--duration-fast) group-hover:text-fg">
            {item.prompts.join(" → ")}
          </p>
          <p className="mt-0.5 text-xs text-faint">
            {(modeById(item.mode) ?? videoModeById(item.mode))?.label} · {item.kind === "still" ? `seed ${item.seeds[0]}` : kindLabel(item)}
          </p>
        </Link>
      )}
      {original ? (
        // Beside the link, not in it: a button inside a link is not a button.
        <button
          type="button"
          aria-pressed={showOriginal}
          aria-label={`Show the original: ${original.name}`}
          onClick={() => setShowOriginal((shown) => !shown)}
          className={`absolute top-2 left-2 px-2 py-0.5 text-xs transition-colors duration-(--duration-fast) ${FOCUS_RING} ${
            showOriginal ? "bg-fg text-ink" : "bg-ink/80 text-fg hover:bg-ink"
          }`}
        >
          Original
        </button>
      ) : null}
    </div>
  );
}

function kindLabel(item: MediaItem): string {
  if (item.kind === "seed-loop") return `${item.seeds.length} seeds, looped`;
  if (item.kind === "concept-morph") return `${item.prompts.length} prompts, morphed`;
  if (item.kind === "resolve") return "denoise at real speed";
  if (item.kind === "clip") return item.shot?.task === "i2v" ? "from an image" : "from a prompt";
  return item.kind;
}
