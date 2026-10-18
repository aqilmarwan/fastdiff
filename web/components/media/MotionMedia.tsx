"use client";

/**
 * The only way video appears on the site (docs/frontend-rebuild-prompt.md, 17.7).
 *
 * The poster renders first and always, sized by the manifest, so nothing
 * shifts and the page is complete without a byte of video. A muted loop mounts
 * over it only when all of these hold: the visitor gets video (motion-prefs:
 * not reduced motion, not paused, not Save-Data, not 2G), the player has a
 * slot in the concurrency cap (playback.ts), at least 35% of it is on screen,
 * the tab is visible, and the page has finished loading -- so the poster that
 * is the LCP element always wins the network. The video fades in on its first
 * frame and pauses, keeping its place, whenever any of those stops holding.
 *
 * The rendition is picked by the rendered width: the smallest that covers it
 * at the screen's density (capped at 1.5x; motion hides the difference), AV1
 * first with H.264 as the fallback every browser plays.
 */

import { useEffect, useRef, useState, useSyncExternalStore } from "react";

import { mediaUrl, type MediaItem, type Rendition } from "@/lib/media";

import { useMotionPrefs } from "./motion-prefs";
import { registerPlayer } from "./playback";
import { Poster } from "./Poster";

type Props = {
  item: MediaItem;
  sizes: string;
  alt?: string;
  /** The stage: always first in the queue, and its poster is the LCP element. */
  stage?: boolean;
  className?: string;
};

// The page has loaded and the browser has had an idle moment: shared by every player.
let loaded: Promise<void> | null = null;
function afterLoadAndIdle(): Promise<void> {
  loaded ??= new Promise((resolve) => {
    const idle = () =>
      "requestIdleCallback" in window ? requestIdleCallback(() => resolve(), { timeout: 1500 }) : setTimeout(resolve, 200);
    if (document.readyState === "complete") idle();
    else window.addEventListener("load", idle, { once: true });
  });
  return loaded;
}

const subscribeVisibility = (listener: () => void) => {
  document.addEventListener("visibilitychange", listener);
  return () => document.removeEventListener("visibilitychange", listener);
};
/** Whether the tab is in front: nothing plays in a background tab. */
export const useTabVisible = () =>
  useSyncExternalStore(subscribeVisibility, () => document.visibilityState === "visible", () => false);

/** The renditions to offer for a rendered width: one size, every codec, AV1 first. */
export function pickSources(videos: Rendition[], cssWidth: number, density: number): Rendition[] {
  const widths = [...new Set(videos.map((video) => video.width))].sort((a, b) => a - b);
  if (!widths.length) return [];
  const target = cssWidth * Math.min(density, 1.5);
  const width = widths.find((w) => w >= target) ?? widths[widths.length - 1];
  return videos
    .filter((video) => video.width === width)
    .sort((a, b) => (a.codec === "av1" ? -1 : 0) - (b.codec === "av1" ? -1 : 0));
}

const CODECS = { av1: 'video/mp4; codecs="av01.0.08M.08"', h264: 'video/mp4; codecs="avc1.640028"' } as const;

export function MotionMedia({ item, sizes, alt = "", stage = false, className = "" }: Props) {
  const prefs = useMotionPrefs();
  const tabVisible = useTabVisible();
  const box = useRef<HTMLDivElement>(null);
  const video = useRef<HTMLVideoElement>(null);
  const [allowed, setAllowed] = useState(false);
  const [ready, setReady] = useState(false);
  const [width, setWidth] = useState(0);
  const [mounted, setMounted] = useState(false);
  const [showing, setShowing] = useState(false);

  const hasVideo = (item.videos?.length ?? 0) > 0;
  const shouldPlay = hasVideo && prefs.play && allowed && ready && tabVisible;

  // Register with the cap, and report how much of the box is on screen.
  useEffect(() => {
    if (!hasVideo || !box.current) return;
    const slot = registerPlayer(stage, setAllowed);
    const observer = new IntersectionObserver(
      ([entry]) => {
        const { width: w, height: h } = entry.intersectionRect;
        slot.setArea(entry.intersectionRatio >= 0.35 ? w * h : 0);
      },
      { threshold: [0, 0.35, 0.6, 1] },
    );
    const sizer = new ResizeObserver(([entry]) => setWidth(entry.contentRect.width));
    observer.observe(box.current);
    sizer.observe(box.current);
    afterLoadAndIdle().then(() => setReady(true));
    return () => {
      observer.disconnect();
      sizer.disconnect();
      slot.unregister();
    };
  }, [hasVideo, stage]);

  // Mount once it may play; after that, keep the element and pause it. Set
  // during render (React's pattern for state derived from a change), so the
  // video mounts in the same commit that allows it.
  if (shouldPlay && !mounted) setMounted(true);

  useEffect(() => {
    const element = video.current;
    if (!element) return;
    if (shouldPlay) element.play().catch(() => {});
    else element.pause();
  }, [shouldPlay, mounted]);

  const sources = mounted ? pickSources(item.videos ?? [], width, window.devicePixelRatio || 1) : [];

  return (
    <div ref={box} className={`relative overflow-hidden ${className}`} style={{ aspectRatio: `${item.width} / ${item.height}` }}>
      <Poster item={item} sizes={sizes} alt={alt} priority={stage} />
      {sources.length > 0 ? (
        <video
          ref={video}
          muted
          playsInline
          loop={item.kind !== "resolve"}
          preload={stage ? "metadata" : "none"}
          aria-hidden
          tabIndex={-1}
          onPlaying={() => setShowing(true)}
          className={`absolute inset-0 size-full object-cover transition-opacity duration-(--duration-slow) ease-editorial ${
            showing ? "opacity-100" : "opacity-0"
          }`}
        >
          {sources.map((source) => (
            <source key={source.path} src={mediaUrl(source.path)} type={CODECS[source.codec ?? "h264"]} />
          ))}
        </video>
      ) : null}
    </div>
  );
}
