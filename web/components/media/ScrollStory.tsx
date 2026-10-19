"use client";

/**
 * A story told on a pinned stage while the page scrolls
 * (docs/frontend-rebuild-prompt.md, 17.5). Native scrolling throughout: the
 * stage is `position: sticky` inside a tall section, and the active chapter
 * follows scroll progress -- nothing hijacks the wheel or smooths the page.
 *
 * Every chapter's media shares one frame, one shape, so nothing on the stage
 * jumps. Crossing into the next chapter wipes its media up over the current
 * one, eased, and following the scroll itself: halfway through the wipe is
 * halfway through the scroll between them, in either direction. It is the
 * receipt's print (a clip from below), at the size of the stage; the media
 * underneath recedes a little as it is covered. The text hands off rather than
 * overlapping: the old clears in the first half of the wipe, the new rises in
 * the second. Under reduced motion each change is instant, at the boundary.
 *
 * Only the active chapter can be pointed at or focused (`inert` on the rest),
 * so a chapter's own controls -- the comparison's handle -- are never covered
 * by a transparent layer above them.
 *
 * A chapter's media can read its own progress (0 to 1 while it is active)
 * through useChapterProgress, which is how the filmstrip scrubs real denoise
 * frames.
 *
 * Below 768px there is no pinning: chapters stack, each with its media inline.
 */

import {
  cubicBezier,
  m,
  motionValue,
  useMotionValueEvent,
  useScroll,
  useTransform,
  type MotionValue,
} from "motion/react";
import { createContext, useContext, useRef, useState, type ReactNode } from "react";

import { ease } from "@/lib/motion";

import { useMotionPrefs } from "./motion-prefs";

export type Chapter = { id: string; kicker: string; title: string; body: ReactNode; media: ReactNode };

const Progress = createContext<{ progress: MotionValue<number> | null; index: number; count: number }>({
  progress: null,
  index: 0,
  count: 1,
});

/** This chapter's own progress, 0 to 1 while it is on stage. Null when stacked (no scroll story). */
export function useChapterProgress(): MotionValue<number> | null {
  const { progress, index, count } = useContext(Progress);
  const local = useTransform(progress ?? FALLBACK, [index / count, (index + 1) / count], [0, 1], { clamp: true });
  return progress ? local : null;
}
// useTransform needs a MotionValue even when there is no story to follow.
const FALLBACK = motionValue(0);

/** How much of a chapter's scroll a handoff takes, centred on the boundary. */
const HANDOFF = 0.35;
const cinema = cubicBezier(...ease.cinema);

type Props = {
  chapters: Chapter[];
  label: string;
  /** The stage's frame, which every chapter's media fills: "7 / 4". */
  aspect: string;
};

export function ScrollStory({ chapters, label, aspect }: Props) {
  const section = useRef<HTMLElement>(null);
  const { scrollYProgress } = useScroll({ target: section, offset: ["start start", "end end"] });
  const [active, setActive] = useState(0);
  useMotionValueEvent(scrollYProgress, "change", (value) =>
    setActive(Math.min(chapters.length - 1, Math.floor(value * chapters.length))),
  );

  return (
    <>
      {/* Phones: stacked, no pinning. */}
      <div aria-label={label} className="space-y-16 md:hidden">
        {chapters.map((chapter) => (
          <article key={chapter.id}>
            <ChapterText chapter={chapter} />
            <div className="mt-6">{chapter.media}</div>
          </article>
        ))}
      </div>

      {/* Tablet and up: a pinned stage, one viewport per chapter. */}
      <section
        ref={section}
        aria-label={label}
        className="relative hidden md:block"
        style={{ height: `${chapters.length * 85 + 15}vh` }}
      >
        <div className="sticky top-0 grid h-screen grid-cols-[minmax(0,5fr)_minmax(0,7fr)] items-center gap-12">
          <div>
            {/* Every chapter's text in one cell: the column is as tall as the
                longest, so nothing below it moves between chapters. */}
            <div className="grid">
              {chapters.map((chapter, index) => (
                <Handoff key={chapter.id} index={index} count={chapters.length} progress={scrollYProgress} active={index === active}>
                  {(reveal, cover) => <TextLayer reveal={reveal} cover={cover} chapter={chapter} />}
                </Handoff>
              ))}
            </div>
            <ol className="mt-10 flex gap-2" aria-label="Chapters">
              {chapters.map((chapter, index) => (
                <li
                  key={chapter.id}
                  aria-current={index === active ? "step" : undefined}
                  className={`h-0.5 w-8 transition-colors duration-(--duration-base) ${index === active ? "bg-fg" : "bg-line-strong"}`}
                />
              ))}
            </ol>
          </div>
          <div className="relative overflow-hidden bg-ink" style={{ aspectRatio: aspect }}>
            {chapters.map((chapter, index) => (
              <Handoff key={chapter.id} index={index} count={chapters.length} progress={scrollYProgress} active={index === active}>
                {(reveal, cover) => (
                  <MediaLayer reveal={reveal} cover={cover}>
                    <Progress.Provider value={{ progress: scrollYProgress, index, count: chapters.length }}>
                      {chapter.media}
                    </Progress.Provider>
                  </MediaLayer>
                )}
              </Handoff>
            ))}
          </div>
        </div>
      </section>
    </>
  );
}

type HandoffProps = {
  index: number;
  count: number;
  progress: MotionValue<number>;
  active: boolean;
  /** `reveal` runs 0 to 1 as this chapter takes the stage; `cover`, as the next takes it from this one. */
  children: (reveal: MotionValue<number>, cover: MotionValue<number>) => ReactNode;
};

/**
 * One chapter's share of the scroll: how far into its own handoff it is, and
 * into the next one's, eased. Inert while it is not the active chapter.
 */
function Handoff({ index, count, progress, active, children }: HandoffProps) {
  const prefs = useMotionPrefs();
  const span = HANDOFF / count;
  const over = (boundary: number) => (value: number) => {
    if (boundary <= 0) return 1;
    if (boundary >= 1) return 0;
    if (!prefs.animate) return value >= boundary ? 1 : 0;
    return cinema(Math.min(1, Math.max(0, (value - (boundary - span / 2)) / span)));
  };
  const reveal = useTransform(progress, over(index / count));
  const cover = useTransform(progress, over((index + 1) / count));
  return (
    // No box of its own: its layer is laid out as if this were not here.
    <div className="contents" inert={!active}>
      {children(reveal, cover)}
    </div>
  );
}

function MediaLayer({ reveal, cover, children }: { reveal: MotionValue<number>; cover: MotionValue<number>; children: ReactNode }) {
  // Revealed from below; receding a touch, and dimming, as the next covers it.
  const clipPath = useTransform(reveal, (r) => `inset(${((1 - r) * 100).toFixed(3)}% 0 0 0)`);
  const scale = useTransform(cover, (c) => 1 - 0.04 * c);
  const opacity = useTransform(cover, (c) => 1 - 0.5 * c);
  return (
    <m.div className="absolute inset-0" style={{ clipPath }}>
      <m.div className="size-full" style={{ scale, opacity }}>
        {children}
      </m.div>
    </m.div>
  );
}

function TextLayer({ reveal, cover, chapter }: { reveal: MotionValue<number>; cover: MotionValue<number>; chapter: Chapter }) {
  // In over the second half of its handoff, out over the first half of the next.
  const opacity = useTransform([reveal, cover], ([r, c]: number[]) => Math.min(1, Math.max(0, r * 2 - 1)) * (1 - Math.min(1, c * 2)));
  const y = useTransform([reveal, cover], ([r, c]: number[]) => 12 * (1 - Math.min(1, Math.max(0, r * 2 - 1))) - 12 * Math.min(1, c * 2));
  return (
    <m.div className="[grid-area:1/1]" style={{ opacity, y }}>
      <ChapterText chapter={chapter} />
    </m.div>
  );
}

function ChapterText({ chapter }: { chapter: Chapter }) {
  return (
    <>
      <p className="text-xs font-medium uppercase tracking-[0.14em] text-faint">{chapter.kicker}</p>
      <h3 className="display mt-3 text-4xl text-fg">{chapter.title}</h3>
      <div className="mt-4 max-w-md text-muted">{chapter.body}</div>
    </>
  );
}
