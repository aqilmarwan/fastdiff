/**
 * The motion scale, for the Motion library. Every value mirrors a token in
 * app/globals.css (tests/design-system.test.ts keeps them in step), so a
 * transition written in CSS and one written in Motion move the same way.
 *
 * Components take their timing from here rather than writing numbers: the
 * spec (docs/frontend-rebuild-prompt.md, 17.2) is one scale, and a literal
 * duration in a component is a moment that has opted out of it.
 */

/** Seconds, as Motion wants them. CSS: --duration-*. */
export const duration = {
  instant: 0.09,
  fast: 0.16,
  base: 0.24,
  slow: 0.42,
  cinematic: 0.9,
  epic: 1.6,
} as const;

/** Cubic-bezier control points. CSS: --ease-*. */
export const ease = {
  editorial: [0.2, 0.8, 0.2, 1],
  cinema: [0.65, 0, 0.35, 1],
  exit: [0.4, 0, 1, 1],
} as const satisfies Record<string, readonly [number, number, number, number]>;

/** Seconds between siblings. CSS: --stagger-*. Grids stagger the first 8, then land together. */
export const stagger = { grid: 0.045, list: 0.08, gridCap: 8 } as const;

/** Springs for things a hand moved or a layout changed. */
export const spring = {
  ui: { type: "spring", stiffness: 520, damping: 38 },
  layout: { type: "spring", stiffness: 380, damping: 34 },
  gentle: { type: "spring", stiffness: 200, damping: 30 },
} as const;

/** How far a rising entrance travels, in px. Never more than 24. */
export const rise = 12;

/** The standard transitions, so call sites name a moment rather than assemble one. */
export const transition = {
  enter: { duration: duration.base, ease: ease.editorial },
  section: { duration: duration.slow, ease: ease.editorial },
  media: { duration: duration.cinematic, ease: ease.cinema },
  stage: { duration: duration.epic, ease: ease.cinema },
  exit: { duration: duration.fast, ease: ease.exit },
  /** No motion: what every transition becomes under reduced motion or "Pause motion". */
  still: { duration: 0 },
} as const;
