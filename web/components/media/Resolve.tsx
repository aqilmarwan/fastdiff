"use client";

/**
 * Resolve: the brand's signature moment (docs/frontend-rebuild-prompt.md, 17.4).
 *
 * A clip of every real denoise step of one generation, decoded and timed to the
 * engine's measured per-step time, plays at real speed: noise becomes an image
 * in about two seconds, because that is how long it takes. A ticker counts the
 * real elapsed time and the price accrues with it -- cost scales with GPU time,
 * so the accrual is honest -- landing exactly on what the image costs, and the
 * receipt prints as the last frame lands.
 *
 * The ticker and price are live DOM driven from the video's own clock and the
 * manifest's timeline, not burned into the frames: crisp, accessible, and in
 * step with the picture. One sentence is announced per cycle.
 *
 * The still state -- the finished image with its receipt printed -- is what
 * renders first, on the server, and all there is under reduced motion, "Pause
 * motion" or Save-Data (17.1).
 */

import { useEffect, useRef, useState, type RefObject } from "react";

import { generationMicros, mediaUrl, postMicros, type MediaItem } from "@/lib/media";
import { formatSeconds, formatUsd } from "@/lib/pricing/format";
import { microsToUsd } from "@/lib/pricing/config";

import { pickSources } from "./MotionMedia";
import { useMotionPrefs } from "./motion-prefs";
import { Poster } from "./Poster";

type Props = {
  item: MediaItem;
  sizes: string;
  /** "Fast", "Max", ... */
  modeLabel: string;
  /** The sourced saving line for the receipt, or null when there is no fresh reference. */
  saving?: string | null;
  /** Called when a cycle ends (after the hold), e.g. to move the stage to its next shot. */
  onCycleEnd?: () => void;
  /** The stage's clip: its poster is the LCP element. */
  stage?: boolean;
  /** For one of the stage's per-breakpoint copies: the media query it is shown at (see Poster). */
  shownWhen?: string;
  className?: string;
};

const CODECS = { av1: 'video/mp4; codecs="av01.0.08M.08"', h264: 'video/mp4; codecs="avc1.640028"' } as const;

export function Resolve({ item, sizes, modeLabel, saving = null, onCycleEnd, stage = false, shownWhen, className = "" }: Props) {
  const prefs = useMotionPrefs();
  const box = useRef<HTMLDivElement>(null);
  const video = useRef<HTMLVideoElement>(null);
  const ticker = useRef<HTMLSpanElement>(null);
  const price = useRef<HTMLSpanElement>(null);
  const [inView, setInView] = useState(false);
  const [width, setWidth] = useState(0);
  const [printed, setPrinted] = useState(true);
  const [announce, setAnnounce] = useState("");

  // Read when the clip ends, not a dependency of playback: callers pass a fresh
  // function each render, and restarting playback on every render paused and
  // replayed the video each frame, flickering the receipt (a CLS of 1.1 on phones).
  const cycleEnd = useRef(onCycleEnd);
  useEffect(() => {
    cycleEnd.current = onCycleEnd;
  });

  const timeline = item.timeline;
  // The clip is the generation: its ticker and receipt show what that cost.
  const usd = microsToUsd(generationMicros(item));
  const playable = Boolean(timeline && item.videos?.length) && prefs.play;
  const playing = playable && inView;

  useEffect(() => {
    if (!box.current) return;
    const observer = new IntersectionObserver(([entry]) => setInView(entry.intersectionRatio >= 0.35), {
      threshold: [0, 0.35],
    });
    const sizer = new ResizeObserver(([entry]) => setWidth(entry.contentRect.width));
    observer.observe(box.current);
    sizer.observe(box.current);
    return () => {
      observer.disconnect();
      sizer.disconnect();
    };
  }, []);

  // Drive the ticker and price from the video's clock, frame by frame,
  // writing straight to the DOM: no re-render per frame.
  useEffect(() => {
    const element = video.current;
    if (!playing || !element || !timeline) return;
    let frame = 0;
    let landed = false;
    const tick = () => {
      const elapsed = Math.min(Math.max(element.currentTime - timeline.leadIn, 0), timeline.run);
      if (ticker.current) ticker.current.textContent = `${elapsed.toFixed(2)}s`;
      if (price.current) price.current.textContent = formatUsd((usd * elapsed) / timeline.run);
      if (!landed && elapsed >= timeline.run) {
        landed = true;
        setPrinted(true);
        setAnnounce(`Generated in ${formatSeconds(timeline.run)} for ${formatUsd(usd)}.`);
      }
      frame = requestAnimationFrame(tick);
    };
    const restart = () => {
      landed = false;
      setPrinted(false);
    };
    const ended = () => {
      if (cycleEnd.current) cycleEnd.current();
      else {
        element.currentTime = 0;
        element.play().catch(() => {});
      }
    };
    element.addEventListener("play", restart);
    element.addEventListener("ended", ended);
    element.play().catch(() => {});
    frame = requestAnimationFrame(tick);
    return () => {
      cancelAnimationFrame(frame);
      element.removeEventListener("play", restart);
      element.removeEventListener("ended", ended);
      element.pause();
    };
  }, [playing, timeline, usd]);

  const sources = playing ? pickSources(item.videos ?? [], width, window.devicePixelRatio || 1) : [];

  return (
    <div ref={box} className={`relative overflow-hidden bg-ink ${className}`} style={{ aspectRatio: `${item.width} / ${item.height}` }}>
      <Poster item={item} sizes={sizes} alt={item.prompts[0]} priority={stage} shownWhen={shownWhen} />
      {sources.length > 0 ? (
        <video ref={video} muted playsInline preload="auto" aria-hidden tabIndex={-1} className="absolute inset-0 size-full object-cover">
          {sources.map((source) => (
            <source key={source.path} src={mediaUrl(source.path)} type={CODECS[source.codec ?? "h264"]} />
          ))}
        </video>
      ) : null}

      <ResolveReceipt
        item={item}
        modeLabel={modeLabel}
        saving={saving}
        printed={printed}
        animate={prefs.animate}
        ticker={ticker}
        price={price}
        announce={announce}
      />
    </div>
  );
}

type ReceiptProps = {
  /** The generation the receipt is for. */
  item: MediaItem;
  modeLabel: string;
  saving: string | null;
  /** Whether the receipt has printed; until then it is laid out but invisible. */
  printed: boolean;
  animate: boolean;
  /** Written to directly, frame by frame, by whoever drives the clock. */
  ticker: RefObject<HTMLSpanElement | null>;
  price: RefObject<HTMLSpanElement | null>;
  /** The sentence announced when a cycle lands. */
  announce: string;
};

/**
 * The ticker and the receipt in a Resolve's corner. The ticker shows the
 * finished time and price until a clock writes to it; a post step (Upscale 2x,
 * for the large posters) is its own receipt line.
 */
export function ResolveReceipt({ item, modeLabel, saving, printed, animate, ticker, price, announce }: ReceiptProps) {
  const usd = microsToUsd(generationMicros(item));
  const run = item.timeline?.run ?? item.gpuSeconds;
  const upscaled = item.post.some((step) => step.op === "upscale-2x");
  return (
    <>
      <div className="absolute right-4 bottom-4 flex flex-col items-end gap-2 sm:right-6 sm:bottom-6">
        <p className="flex items-center gap-3 bg-ink/80 px-3 py-1.5 font-mono text-sm tabular-nums text-fg">
          <span ref={ticker}>{formatSeconds(run)}</span>
          <span ref={price} className="text-price">
            {formatUsd(usd)}
          </span>
        </p>
        {/* Always laid out, hidden until it prints: the ticker above it never moves
            (no layout shift). Unprinting fades it out; each print is a new element,
            so the print animation replays. */}
        <p
          key={printed ? `printed-${item.id}` : "waiting"}
          aria-hidden={!printed}
          className={`bg-price px-3 py-2 text-sm text-on-price ${printed ? (animate ? "animate-print" : "") : animate ? "animate-unprint" : "invisible"}`}
        >
          <span className="font-semibold">
            1 {modeLabel} image · {formatUsd(usd)}
          </span>
          {" · "}
          <span className="tabular-nums">{formatSeconds(run)}</span>
          {upscaled ? <span className="block text-xs">Upscaled 2x · {formatUsd(microsToUsd(postMicros(item)))}</span> : null}
          {saving ? <span className="block text-xs opacity-80">{saving}</span> : null}
        </p>
      </div>
      <p className="sr-only" aria-live="polite">
        {announce}
      </p>
    </>
  );
}
