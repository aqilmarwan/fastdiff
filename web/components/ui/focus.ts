/**
 * One focus treatment, shared by buttons and form controls.
 *
 * Before this, buttons used a `focus-visible` ring and inputs used
 * `focus:outline-none focus:border-accent` -- two incompatible models for the
 * same state, so keyboard users got different feedback depending on what they
 * landed on.
 */

export const FOCUS_RING =
  "focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-accent";

/** For children clipped by a parent's rounded overflow: list rows, tabs. */
export const FOCUS_RING_INSET =
  "focus-visible:outline-2 focus-visible:-outline-offset-2 focus-visible:outline-accent";
