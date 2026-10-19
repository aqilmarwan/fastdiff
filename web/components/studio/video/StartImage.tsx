"use client";

/**
 * The start image of an image-to-video clip, and the part of it to use
 * (docs/video-launch-prompt.md, 7.5 and decision 24).
 *
 * When the image's shape is not the clip's, a frame in the clip's shape sits
 * over it: drag it, or move it with the arrow keys, along the one axis it can
 * travel. What is outside it is dimmed, and is what the clip will not show.
 * The crop goes to the server as fractions of the image, and the server cuts
 * exactly that (lib/video/dispatch.ts).
 */

import { useEffect, useRef, type KeyboardEvent, type PointerEvent } from "react";

import { FOCUS_RING } from "@/components/ui";
import type { VideoFormatId } from "@/lib/pricing/video";

export type Crop = { x: number; y: number; width: number; height: number };

/** The crop that fits `format` inside an image of this size, centred; null when the shapes already match. */
export function centredCrop(width: number, height: number, format: VideoFormatId): Crop | null {
  const target = format === "16:9" ? 16 / 9 : 9 / 16;
  const shape = width / height;
  if (Math.abs(shape - target) / target < 0.02) return null;
  if (shape > target) {
    const w = (height * target) / width;
    return { x: (1 - w) / 2, y: 0, width: w, height: 1 };
  }
  const h = width / target / height;
  return { x: 0, y: (1 - h) / 2, width: 1, height: h };
}

const clamp = (value: number, max: number) => Math.min(Math.max(value, 0), max);

export function StartImage({
  src,
  alt,
  width,
  height,
  crop,
  onCrop,
}: {
  src: string;
  alt: string;
  width: number;
  height: number;
  crop: Crop | null;
  onCrop: (crop: Crop) => void;
}) {
  const box = useRef<HTMLDivElement>(null);
  const drag = useRef<{ x: number; y: number; crop: Crop } | null>(null);
  const horizontal = crop ? crop.width < 1 : false;

  // Keep a stale crop (from before the format changed) inside the image.
  useEffect(() => {
    if (crop && (crop.x + crop.width > 1.0001 || crop.y + crop.height > 1.0001)) {
      onCrop({ ...crop, x: clamp(crop.x, 1 - crop.width), y: clamp(crop.y, 1 - crop.height) });
    }
  }, [crop, onCrop]);

  const move = (dx: number, dy: number, from: Crop) =>
    onCrop({ ...from, x: clamp(from.x + dx, 1 - from.width), y: clamp(from.y + dy, 1 - from.height) });

  const onPointerDown = (event: PointerEvent<HTMLDivElement>) => {
    if (!crop) return;
    event.currentTarget.setPointerCapture(event.pointerId);
    drag.current = { x: event.clientX, y: event.clientY, crop };
  };
  const onPointerMove = (event: PointerEvent<HTMLDivElement>) => {
    if (!drag.current || !box.current) return;
    const rect = box.current.getBoundingClientRect();
    move((event.clientX - drag.current.x) / rect.width, (event.clientY - drag.current.y) / rect.height, drag.current.crop);
  };
  const onKeyDown = (event: KeyboardEvent<HTMLDivElement>) => {
    if (!crop) return;
    const step = event.shiftKey ? 0.1 : 0.02;
    const delta = { ArrowLeft: [-step, 0], ArrowRight: [step, 0], ArrowUp: [0, -step], ArrowDown: [0, step] }[event.key];
    if (!delta) return;
    event.preventDefault();
    move(delta[0], delta[1], crop);
  };

  return (
    <div ref={box} className="relative overflow-hidden bg-panel" style={{ aspectRatio: `${width} / ${height}` }}>
      {/* eslint-disable-next-line @next/next/no-img-element -- a same-origin thumbnail or a local blob */}
      <img src={src} alt={alt} className="size-full object-cover" draggable={false} />
      {crop ? (
        <div
          role="slider"
          tabIndex={0}
          aria-label="The part of the image the clip uses: drag, or use the arrow keys"
          aria-orientation={horizontal ? "horizontal" : "vertical"}
          aria-valuemin={0}
          aria-valuemax={100}
          aria-valuenow={Math.round(((horizontal ? crop.x / (1 - crop.width) : crop.y / (1 - crop.height)) || 0) * 100)}
          onPointerDown={onPointerDown}
          onPointerMove={onPointerMove}
          onPointerUp={() => (drag.current = null)}
          onPointerCancel={() => (drag.current = null)}
          onKeyDown={onKeyDown}
          className={`absolute touch-none border-2 border-fg ${horizontal ? "cursor-ew-resize" : "cursor-ns-resize"} ${FOCUS_RING}`}
          style={{
            left: `${crop.x * 100}%`,
            top: `${crop.y * 100}%`,
            width: `${crop.width * 100}%`,
            height: `${crop.height * 100}%`,
            // Everything outside the frame, dimmed: what the clip will not show.
            boxShadow: "0 0 0 9999px color-mix(in oklab, var(--color-ink) 62%, transparent)",
          }}
        />
      ) : null}
    </div>
  );
}
