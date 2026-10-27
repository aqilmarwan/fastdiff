"use client";

/**
 * Two images of the same prompt and seed, one over the other, split by a
 * handle (docs/frontend-rebuild-prompt.md, 8.1 and 17.10). The point is that
 * the cheaper one holds up -- so the pair shown is chosen by the median rule
 * (18.5 B), never the closest match, and the caption is the gate's measured
 * average, not a claim about this pair.
 *
 * The same slider shows a Reimagined pair (18.15): an icon's original, letterboxed
 * and labelled as not ours, against the image we made from words.
 *
 * Drag, click, or use the arrow keys (Home and End jump): an ARIA slider. On
 * touch, a sideways drag moves the handle and an up-or-down one still scrolls
 * the page (`touch-action: pan-y`), so the image is never a dead zone.
 */

import { ChevronsLeftRight } from "lucide-react";
import { useRef, useState, type KeyboardEvent, type PointerEvent, type ReactNode } from "react";

import { FOCUS_RING } from "@/components/ui";
import type { MediaItem, Original } from "@/lib/media";

import { OriginalPoster } from "./OriginalPoster";
import { Poster } from "./Poster";

type Side = { item: MediaItem; label: ReactNode } | { original: Original; label: ReactNode };
type Props = {
  left: Side;
  right: Side;
  sizes: string;
  className?: string;
  /** What the slider compares, for screen readers. */
  ariaLabel?: string;
};

/** A side's picture: one of our images, or an original, letterboxed (its label is the slider's own). */
function Picture({ side, sizes }: { side: Side; sizes: string }) {
  return "item" in side ? <Poster item={side.item} sizes={sizes} alt="" /> : <OriginalPoster original={side.original} sizes={sizes} label={false} />;
}

export function CompareSlider({ left, right, sizes, className = "", ariaLabel = "Compare the two images" }: Props) {
  // The frame is our image's shape; an original is letterboxed into it.
  const frame = "item" in left ? left.item : "item" in right ? right.item : null;
  const [split, setSplit] = useState(50);
  const box = useRef<HTMLDivElement>(null);
  const dragging = useRef(false);
  // A touch that has not yet shown which way it is going: where it started.
  const pending = useRef<{ x: number; y: number } | null>(null);

  const fromPointer = (event: PointerEvent) => {
    const rect = box.current!.getBoundingClientRect();
    setSplit(Math.min(100, Math.max(0, ((event.clientX - rect.left) / rect.width) * 100)));
  };
  const onKey = (event: KeyboardEvent) => {
    const step = event.shiftKey ? 10 : 2;
    const next = { ArrowLeft: split - step, ArrowRight: split + step, Home: 0, End: 100 }[event.key];
    if (next === undefined) return;
    event.preventDefault();
    setSplit(Math.min(100, Math.max(0, next)));
  };

  return (
    <div
      ref={box}
      className={`relative touch-pan-y select-none overflow-hidden bg-panel ${className}`}
      style={{ aspectRatio: frame ? `${frame.width} / ${frame.height}` : "1 / 1" }}
      onPointerDown={(event) => {
        // A finger may be starting a scroll: wait for it to move sideways. A
        // mouse or pen click jumps the handle there at once.
        if (event.pointerType === "touch") {
          pending.current = { x: event.clientX, y: event.clientY };
          return;
        }
        dragging.current = true;
        event.currentTarget.setPointerCapture(event.pointerId);
        fromPointer(event);
      }}
      onPointerMove={(event) => {
        if (pending.current) {
          const dx = Math.abs(event.clientX - pending.current.x);
          const dy = Math.abs(event.clientY - pending.current.y);
          if (dx < 6 || dx < dy) return;
          pending.current = null;
          dragging.current = true;
          event.currentTarget.setPointerCapture(event.pointerId);
        }
        if (dragging.current) fromPointer(event);
      }}
      onPointerUp={() => {
        dragging.current = false;
        pending.current = null;
      }}
      // The browser took the gesture for a scroll.
      onPointerCancel={() => {
        dragging.current = false;
        pending.current = null;
      }}
    >
      <div className="absolute inset-0">
        <Picture side={right} sizes={sizes} />
      </div>
      <div className="absolute inset-0" style={{ clipPath: `inset(0 ${100 - split}% 0 0)` }}>
        <Picture side={left} sizes={sizes} />
      </div>
      <span className="pointer-events-none absolute top-3 left-3 bg-ink/80 px-2 py-1 text-xs text-fg">{left.label}</span>
      <span className="pointer-events-none absolute top-3 right-3 bg-ink/80 px-2 py-1 text-xs text-fg">{right.label}</span>
      <div
        role="slider"
        tabIndex={0}
        aria-label={ariaLabel}
        aria-valuemin={0}
        aria-valuemax={100}
        aria-valuenow={Math.round(split)}
        aria-valuetext={`${Math.round(split)}% left image`}
        onKeyDown={onKey}
        className={`absolute inset-y-0 w-px -translate-x-1/2 cursor-ew-resize bg-fg ${FOCUS_RING}`}
        style={{ left: `${split}%` }}
      >
        <span className="absolute top-1/2 left-1/2 grid size-9 -translate-x-1/2 -translate-y-1/2 place-items-center border border-fg bg-ink text-fg">
          <ChevronsLeftRight aria-hidden className="size-4" />
        </span>
      </div>
    </div>
  );
}
