"use client";

/**
 * ResolveReel: Resolve clips played as one continuous reel -- the home stage
 * (docs/frontend-rebuild-prompt.md, 8.1 and 17.4).
 *
 * A shot never cuts to the next. While one holds its finished image, the next
 * clip is already loaded and parked on the first step of its denoise. At the
 * handoff it starts forming and fades in over the finished image, on the
 * stage's crossfade (1.6 s, the cinema ease). That ease starts slowly, so the
 * new clip only carries weight once it is past its dark first steps: the
 * picture melts into the soft beginnings of the next one, which then sharpens.
 * The stage's clips use the "forming" look (18.4.1) for exactly this: every
 * frame is a whole picture, so there is no static to dissolve through.
 *
 * Each shot also drifts slowly closer for its whole life on screen, the
 * dissolve included, so the reel never stands still between shots.
 *
 * One ticker and one receipt, driven by the clip that is forming: the receipt
 * clears as a handoff begins and prints again as the new image lands.
 *
 * The still state -- the first shot's finished image, its receipt printed --
 * renders first, on the server, and is all there is under reduced motion,
 * "Pause motion" or Save-Data (17.1). Nothing loads until the reel is on
 * screen, so the stage's hidden breakpoint never fetches a clip.
 */

import { useEffect, useRef, useState, type RefObject } from "react";

import { generationMicros, mediaUrl, type MediaItem } from "@/lib/media";
import { microsToUsd } from "@/lib/pricing/config";
import { formatSeconds, formatUsd } from "@/lib/pricing/format";

import { pickSources, useTabVisible } from "./MotionMedia";
import { useMotionPrefs } from "./motion-prefs";
import { Poster } from "./Poster";
import { ResolveReceipt } from "./Resolve";

type Props = {
  /** The shots, in order, all one aspect ratio. */
  items: MediaItem[];
  sizes: string;
  /** "Fast", "Max", ... */
  modeLabel: string;
  /** The sourced saving line for the receipt, or null when there is no fresh reference. */
  saving?: string | null;
  /** The media query this copy of the reel is shown at (see Poster). */
  shownWhen?: string;
  /** Called with a shot's index as it starts forming. */
  onShot?: (index: number) => void;
  className?: string;
};

const CODECS = { av1: 'video/mp4; codecs="av01.0.08M.08"', h264: 'video/mp4; codecs="avc1.640028"' } as const;

/** Each clip holds its finished image for 3 s; the reel gives it this much longer before the next forms. */
const EXTRA_HOLD_MS = 1500;
/** The handoff: --duration-epic, the stage's crossfade. */
const FADE_MS = 1600;

export function ResolveReel({ items, sizes, modeLabel, saving = null, shownWhen, onShot, className = "" }: Props) {
  const prefs = useMotionPrefs();
  const tabVisible = useTabVisible();
  const box = useRef<HTMLDivElement>(null);
  const ticker = useRef<HTMLSpanElement>(null);
  const price = useRef<HTMLSpanElement>(null);
  const [inView, setInView] = useState(false);
  const [width, setWidth] = useState(0);
  // Clips are counted for ever: clip `n` shows shot `n % items.length`.
  const [active, setActive] = useState(0);
  // The clip fading out under the active one, until the active one covers it.
  const [outgoing, setOutgoing] = useState<number | null>(null);
  // The latest clip to start forming: it and every clip before it are shown.
  const [formed, setFormed] = useState(-1);
  const [ended, setEnded] = useState(false);
  const [printed, setPrinted] = useState(true);
  // The receipt's generation: the last one that landed, until the next lands.
  const [receipt, setReceipt] = useState(0);
  const [announce, setAnnounce] = useState("");

  const playable = prefs.play && items.length > 0 && items.every((item) => item.timeline && item.videos?.length);
  const running = playable && inView && tabVisible;
  // Clips load only once the reel has been on screen to play.
  const [armed, setArmed] = useState(false);
  if (running && !armed) setArmed(true);

  const shot = (clip: number) => items[clip % items.length];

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

  // After the hold, the next clip forms.
  useEffect(() => {
    if (!running || !ended) return;
    const timer = setTimeout(() => {
      setOutgoing(active);
      setActive(active + 1);
      setEnded(false);
    }, EXTRA_HOLD_MS);
    return () => clearTimeout(timer);
  }, [running, ended, active]);

  // Once the active clip has covered the one before it, that one goes.
  useEffect(() => {
    if (outgoing === null || formed < active) return;
    const timer = setTimeout(() => setOutgoing(null), FADE_MS);
    return () => clearTimeout(timer);
  }, [outgoing, active, formed]);

  // The page follows the shot that is forming (the stage types its prompt).
  useEffect(() => {
    if (formed >= 0) onShot?.(formed % items.length);
  }, [formed, items.length, onShot]);

  const start = (clip: number) => {
    if (clip !== active || formed >= clip) return;
    setFormed(clip);
    setPrinted(false);
  };
  const land = (clip: number) => {
    const item = shot(clip);
    setReceipt(clip);
    setPrinted(true);
    setAnnounce(`Generated in ${formatSeconds(item.timeline?.run ?? item.gpuSeconds)} for ${formatUsd(microsToUsd(generationMicros(item)))}.`);
  };

  // Painted in this order: the clip fading out, the active one over it, and
  // the next, invisible, on top until its turn.
  const clips = armed ? [outgoing, active, active + 1].filter((clip): clip is number => clip !== null) : [];
  const density = typeof window === "undefined" ? 1 : window.devicePixelRatio || 1;
  const first = items[0];

  return (
    <div ref={box} className={`relative overflow-hidden bg-ink ${className}`} style={{ aspectRatio: `${first.width} / ${first.height}` }}>
      <Poster item={first} sizes={sizes} alt={first.prompts[0]} priority shownWhen={shownWhen} />
      {width > 0
        ? clips.map((clip) => (
            <Clip
              key={clip}
              item={shot(clip)}
              sources={pickSources(shot(clip).videos ?? [], width, density)}
              shown={clip <= formed}
              playing={clip === active && running && !ended}
              clocked={clip === active && running}
              ticker={ticker}
              price={price}
              onStart={() => start(clip)}
              onLand={() => land(clip)}
              onEnd={() => clip === active && setEnded(true)}
            />
          ))
        : null}
      <ResolveReceipt
        item={shot(receipt)}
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

type ClipProps = {
  item: MediaItem;
  sources: ReturnType<typeof pickSources>;
  /** Forming or holding, or fading out under the clip after it; hidden while it waits its turn. */
  shown: boolean;
  playing: boolean;
  /** Whether this clip's clock drives the ticker and price: while it is the one forming or holding. */
  clocked: boolean;
  ticker: RefObject<HTMLSpanElement | null>;
  price: RefObject<HTMLSpanElement | null>;
  /** It started forming. */
  onStart: () => void;
  /** Its image landed: the denoise is done. */
  onLand: () => void;
  /** Its hold is over. */
  onEnd: () => void;
};

/** One clip of the reel: parked on its first denoise step until its turn, then fading in as it forms. */
function Clip({ item, sources, shown, playing, clocked, ticker, price, onStart, onLand, onEnd }: ClipProps) {
  const video = useRef<HTMLVideoElement>(null);
  const timeline = item.timeline;
  const leadIn = timeline?.leadIn ?? 0;

  useEffect(() => {
    const element = video.current;
    if (!element) return;
    if (playing) element.play().catch(() => {});
    else element.pause();
  }, [playing]);

  // The ticker and price follow this clip's own clock, frame by frame, written
  // straight to the DOM: no re-render per frame.
  const landRef = useRef(onLand);
  useEffect(() => {
    landRef.current = onLand;
  });
  useEffect(() => {
    const element = video.current;
    if (!clocked || !element || !timeline) return;
    const usd = microsToUsd(generationMicros(item));
    let landed = element.currentTime - timeline.leadIn >= timeline.run;
    let frame = 0;
    const tick = () => {
      const elapsed = Math.min(Math.max(element.currentTime - timeline.leadIn, 0), timeline.run);
      if (ticker.current) ticker.current.textContent = `${elapsed.toFixed(2)}s`;
      if (price.current) price.current.textContent = formatUsd((usd * elapsed) / timeline.run);
      if (!landed && elapsed >= timeline.run) {
        landed = true;
        landRef.current();
      }
      frame = requestAnimationFrame(tick);
    };
    frame = requestAnimationFrame(tick);
    return () => cancelAnimationFrame(frame);
  }, [clocked, item, timeline, ticker, price]);

  return (
    <div
      aria-hidden
      className={`absolute inset-0 transition-[opacity,transform] ${shown ? "scale-[1.035] opacity-100" : "opacity-0"}`}
      // The fade is the stage's crossfade; the drift runs the shot's whole life, linear.
      style={{ transitionDuration: `${FADE_MS}ms, 11000ms`, transitionTimingFunction: "var(--ease-cinema), linear" }}
    >
      <video
        ref={video}
        muted
        playsInline
        preload="auto"
        tabIndex={-1}
        className="size-full object-cover"
        // Parked on the first denoise step: the clip's lead-in hold is for a
        // Resolve playing on its own, not for one forming out of another.
        onLoadedMetadata={(event) => {
          if (event.currentTarget.currentTime < leadIn) event.currentTarget.currentTime = leadIn;
        }}
        onPlaying={onStart}
        onEnded={onEnd}
      >
        {sources.map((source) => (
          <source key={source.path} src={mediaUrl(source.path)} type={CODECS[source.codec ?? "h264"]} />
        ))}
      </video>
    </div>
  );
}
