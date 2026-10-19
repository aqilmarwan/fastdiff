"use client";

/**
 * A clip tile's picture: the poster, and the clip itself while a pointer rests
 * on it (docs/video-launch-prompt.md, 7.4). Nothing loads until then, so a page
 * of tiles costs a page of posters. Under reduced motion, paused motion or
 * Save-Data it stays a poster: the clip is one tap away on its own page.
 */

import { useState } from "react";

import { useMotionPrefs } from "@/components/media";

export function HoverClip({ poster, video, alt, fit }: { poster: string; video: string | null; alt: string; fit: "cover" | "contain" }) {
  const { play } = useMotionPrefs();
  const [hovered, setHovered] = useState(false);
  const live = Boolean(video && play && hovered);
  const objectFit = fit === "cover" ? "object-cover" : "object-contain";

  return (
    <div
      className="relative size-full"
      onPointerEnter={(event) => event.pointerType === "mouse" && setHovered(true)}
      onPointerLeave={() => setHovered(false)}
    >
      {/* eslint-disable-next-line @next/next/no-img-element -- a signed, short-lived URL to private storage */}
      <img src={poster} alt={alt} loading="lazy" decoding="async" className={`size-full ${objectFit}`} />
      {live ? (
        <video
          src={video!}
          poster={poster}
          muted
          loop
          playsInline
          autoPlay
          aria-hidden
          className={`absolute inset-0 size-full ${objectFit}`}
        />
      ) : null}
    </div>
  );
}
