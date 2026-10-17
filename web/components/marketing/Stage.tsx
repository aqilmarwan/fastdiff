"use client";

/**
 * The home page's stage (docs/frontend-rebuild-prompt.md, 8.1 and 17.4): the
 * brand's signature moment, full bleed.
 *
 * Each stage shot is a Resolve -- a real generation's denoise steps at real
 * speed, its ticker and price accruing, the receipt printing as it lands --
 * and the stage cycles through them, crossfading between shots. 21:9 cuts on
 * wide screens, 9:16 cuts on phones; each shot keeps a calm safe zone where
 * the headline and prompt box sit.
 *
 * The prompt box's placeholder types the current shot's real prompt as it
 * resolves -- "this is the prompt, this is what it made, this is what it cost"
 * in one glance -- and gets out of the way the moment a visitor types. The form
 * is a plain GET to the studio, so it works before any JavaScript arrives.
 */

import { ArrowRight } from "lucide-react";
import { AnimatePresence, m } from "motion/react";
import { useCallback, useEffect, useState, type ReactNode } from "react";

import { Resolve, useMotionPrefs } from "@/components/media";
import { FOCUS_RING } from "@/components/ui";
import type { MediaItem } from "@/lib/media";
import { transition } from "@/lib/motion";

export type StageShot = { id: string; wide: MediaItem; tall: MediaItem | null };

type Props = {
  shots: StageShot[];
  modeLabel: string;
  saving: string | null;
  headline: ReactNode;
  lede: ReactNode;
  cta: string;
  starters: ReactNode;
};

const TYPE_MS = 28;

export function Stage({ shots, modeLabel, saving, headline, lede, cta, starters }: Props) {
  const prefs = useMotionPrefs();
  const [index, setIndex] = useState(0);
  const [typed, setTyped] = useState(0);
  const [touched, setTouched] = useState(false);
  const shot = shots[index];
  const prompt = shot.wide.prompts[0];

  // Type the shot's prompt into the placeholder while its Resolve plays.
  useEffect(() => {
    if (!prefs.animate || touched) return;
    let step = 0;
    const timer = setInterval(() => {
      step += 1;
      setTyped(step);
      if (step >= prompt.length) clearInterval(timer);
    }, TYPE_MS);
    return () => {
      clearInterval(timer);
      setTyped(0);
    };
  }, [prompt, prefs.animate, touched]);

  const next = useCallback(() => setIndex((current) => (current + 1) % shots.length), [shots.length]);
  const placeholder = !prefs.animate || touched ? "Describe an image…" : prompt.slice(0, typed) || " ";

  return (
    <section aria-label="Make an image" className="relative isolate overflow-hidden border-b border-line bg-ink">
      {/* The shot: 21:9 from 1024px up, 9:16 below. */}
      <AnimatePresence mode="sync" initial={false}>
        <m.div
          key={shot.id}
          initial={{ opacity: 0 }}
          animate={{ opacity: 1 }}
          exit={{ opacity: 0 }}
          transition={prefs.animate ? transition.stage : transition.still}
          className="absolute inset-0 -z-10"
        >
          <div className="hidden h-full lg:block">
            <Resolve item={shot.wide} sizes="100vw" modeLabel={modeLabel} saving={saving} onCycleEnd={shots.length > 1 ? next : undefined} stage shownWhen="(min-width: 1024px)" className="size-full" />
          </div>
          <div className="h-full lg:hidden">
            <Resolve
              item={shot.tall ?? shot.wide}
              sizes="100vw"
              modeLabel={modeLabel}
              saving={saving}
              onCycleEnd={shots.length > 1 ? next : undefined}
              stage
              shownWhen="(max-width: 1023.98px)"
              className="size-full"
            />
          </div>
        </m.div>
      </AnimatePresence>

      {/* Legibility over any shot: the safe zone darkens toward the copy. */}
      <div aria-hidden className="pointer-events-none absolute inset-0 -z-10 bg-linear-to-b from-ink/80 via-ink/20 to-transparent lg:bg-linear-to-r lg:from-ink/85 lg:via-ink/35" />

      <div className="mx-auto flex min-h-[min(100svh,56rem)] w-full max-w-site flex-col justify-start px-4 pt-20 pb-40 sm:px-6 lg:min-h-[min(calc(100vw/2.4),52rem)] lg:justify-center lg:py-16">
        <div className="max-w-xl">
          <h1 className="display text-5xl sm:text-7xl">{headline}</h1>
          <p className="mt-6 text-lg text-fg/85">{lede}</p>
          <form action="/studio" method="get" className="mt-8 flex flex-col gap-3 sm:flex-row">
            <input type="hidden" name="go" value="1" />
            <label className="flex-1">
              <span className="sr-only">Describe an image</span>
              <input
                name="prompt"
                required
                maxLength={2000}
                placeholder={placeholder}
                onFocus={() => setTouched(true)}
                onChange={() => setTouched(true)}
                className="h-14 w-full border border-control bg-ink/85 px-4 text-lg text-fg backdrop-blur-sm placeholder:text-faint focus:border-fg focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-link"
              />
            </label>
            <button
              type="submit"
              className={`inline-flex h-14 items-center justify-center gap-2 bg-primary px-6 text-base font-semibold text-on-primary hover:brightness-110 ${FOCUS_RING}`}
            >
              {cta} <ArrowRight size={18} aria-hidden />
            </button>
          </form>
          <div className="mt-4 text-sm text-fg/80">{starters}</div>
        </div>
      </div>
    </section>
  );
}
