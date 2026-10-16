"use client";

/**
 * Two images of the same prompt and seed, one over the other, split by a
 * handle (docs/frontend-rebuild-prompt.md, 8.1 and 17.10). The point is that
 * the cheaper one holds up -- so the pair shown is chosen by the median rule
 * (18.5 B), never the closest match, and the caption is the gate's measured
 * average, not a claim about this pair.
 *
 * Drag, click, or use the arrow keys (Home and End jump): an ARIA slider.
 */

import { ChevronsLeftRight } from "lucide-react";
import { useRef, useState, type KeyboardEvent, type PointerEvent, type ReactNode } from "react";

import { FOCUS_RING } from "@/components/ui";
import type { MediaItem } from "@/lib/media";

import { Poster } from "./Poster";

type Side = { item: MediaItem; label: ReactNode };
type Props = { left: Side; right: Side; sizes: string; className?: string };

export function CompareSlider({ left, right, sizes, className = "" }: Props) {
  const [split, setSplit] = useState(50);
  const box = useRef<HTMLDivElement>(null);
  const dragging = useRef(false);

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
      className={`relative touch-none select-none overflow-hidden bg-panel ${className}`}
      style={{ aspectRatio: `${left.item.width} / ${left.item.height}` }}
      onPointerDown={(event) => {
        dragging.current = true;
        event.currentTarget.setPointerCapture(event.pointerId);
        fromPointer(event);
      }}
      onPointerMove={(event) => dragging.current && fromPointer(event)}
      onPointerUp={() => (dragging.current = false)}
    >
      <div className="absolute inset-0">
        <Poster item={right.item} sizes={sizes} alt="" />
      </div>
      <div className="absolute inset-0" style={{ clipPath: `inset(0 ${100 - split}% 0 0)` }}>
        <Poster item={left.item} sizes={sizes} alt="" />
      </div>
      <span className="pointer-events-none absolute top-3 left-3 bg-ink/80 px-2 py-1 text-xs text-fg">{left.label}</span>
      <span className="pointer-events-none absolute top-3 right-3 bg-ink/80 px-2 py-1 text-xs text-fg">{right.label}</span>
      <div
        role="slider"
        tabIndex={0}
        aria-label="Compare the two images"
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
