"use client";

/**
 * A story told on a pinned stage while the page scrolls
 * (docs/frontend-rebuild-prompt.md, 17.5). Native scrolling throughout: the
 * stage is `position: sticky` inside a tall section, and the active chapter
 * follows scroll progress -- nothing hijacks the wheel or smooths the page.
 *
 * Chapters cross-dissolve on the stage. A chapter's media can read its own
 * progress (0 to 1 while it is active) through useChapterProgress, which is how
 * the filmstrip scrubs real denoise frames.
 *
 * Below 768px there is no pinning: chapters stack, each with its media inline.
 */

import { m, motionValue, useMotionValueEvent, useScroll, useTransform, type MotionValue } from "motion/react";
import { createContext, useContext, useRef, useState, type ReactNode } from "react";

import { transition } from "@/lib/motion";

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

export function ScrollStory({ chapters, label }: { chapters: Chapter[]; label: string }) {
  const prefs = useMotionPrefs();
  const section = useRef<HTMLElement>(null);
  const { scrollYProgress } = useScroll({ target: section, offset: ["start start", "end end"] });
  const [active, setActive] = useState(0);
  useMotionValueEvent(scrollYProgress, "change", (value) =>
    setActive(Math.min(chapters.length - 1, Math.floor(value * chapters.length))),
  );
  const fade = prefs.animate ? transition.section : transition.still;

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
          <div className="relative">
            {chapters.map((chapter, index) => (
              <m.div
                key={chapter.id}
                initial={false}
                animate={{ opacity: index === active ? 1 : 0, y: index === active ? 0 : 12 }}
                transition={fade}
                className={index === active ? "relative" : "pointer-events-none absolute inset-x-0 top-0"}
                aria-hidden={index !== active}
              >
                <ChapterText chapter={chapter} />
              </m.div>
            ))}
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
          <div className="relative">
            {chapters.map((chapter, index) => (
              <m.div
                key={chapter.id}
                initial={false}
                animate={{ opacity: index === active ? 1 : 0 }}
                transition={fade}
                // The first chapter's media sets the stage's height; the rest are
                // layered over it, centred, so short media (a chart) sits where
                // its text does rather than at the top.
                className={index === 0 ? "relative" : "absolute inset-0 flex flex-col justify-center"}
                aria-hidden={index !== active}
              >
                <Progress.Provider value={{ progress: scrollYProgress, index, count: chapters.length }}>
                  {chapter.media}
                </Progress.Provider>
              </m.div>
            ))}
          </div>
        </div>
      </section>
    </>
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
