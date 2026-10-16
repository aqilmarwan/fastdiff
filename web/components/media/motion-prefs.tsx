"use client";

/**
 * Whether this visitor gets motion, and whether they get video.
 *
 * Every media component asks here, so the site makes one decision rather than
 * many slightly different ones (docs/frontend-rebuild-prompt.md, 17.6, 17.7):
 *
 * - `animate`: false under prefers-reduced-motion or when the visitor pressed
 *   "Pause motion". Entrances jump to their end state; loops do not play.
 * - `play`: `animate`, and the connection can afford video -- not Save-Data,
 *   not 2G. Otherwise media shows its poster, which is a complete design.
 *
 * Read through useSyncExternalStore, so a change (the OS setting flipped, the
 * pause pressed in another tab) reaches every component without effects. The
 * server snapshot says "no motion", which is also what the page renders
 * before hydration: posters first, always.
 *
 * `MotionPrefsOverride` forces a subtree into a given state, which is how the
 * /_media lab shows every component's still and Save-Data states side by side.
 */

import { createContext, useContext, useSyncExternalStore, type ReactNode } from "react";

export type MotionPrefs = {
  reduced: boolean;
  paused: boolean;
  saveData: boolean;
  slow: boolean;
  animate: boolean;
  play: boolean;
};

const PAUSE_KEY = "cs-motion-paused";

type Connection = EventTarget & { saveData?: boolean; effectiveType?: string };
const connection = (): Connection | undefined =>
  (navigator as Navigator & { connection?: Connection }).connection;

function readPaused(): boolean {
  try {
    return localStorage.getItem(PAUSE_KEY) === "1";
  } catch {
    return false;
  }
}

const listeners = new Set<() => void>();
const emit = () => listeners.forEach((listener) => listener());

export function setMotionPaused(paused: boolean) {
  try {
    if (paused) localStorage.setItem(PAUSE_KEY, "1");
    else localStorage.removeItem(PAUSE_KEY);
  } catch {
    // Storage blocked: the choice still applies to this page view.
    pausedFallback = paused;
  }
  emit();
}
let pausedFallback: boolean | null = null;

function subscribe(listener: () => void) {
  listeners.add(listener);
  const reduced = matchMedia("(prefers-reduced-motion: reduce)");
  const conn = connection();
  const onStorage = (event: StorageEvent) => event.key === PAUSE_KEY && emit();
  reduced.addEventListener("change", emit);
  conn?.addEventListener("change", emit);
  window.addEventListener("storage", onStorage);
  return () => {
    listeners.delete(listener);
    reduced.removeEventListener("change", emit);
    conn?.removeEventListener("change", emit);
    window.removeEventListener("storage", onStorage);
  };
}

function compose(reduced: boolean, paused: boolean, saveData: boolean, slow: boolean): MotionPrefs {
  const animate = !reduced && !paused;
  return { reduced, paused, saveData, slow, animate, play: animate && !saveData && !slow };
}

// Snapshots must be referentially stable between changes.
let cached: { key: string; prefs: MotionPrefs } | null = null;
function getSnapshot(): MotionPrefs {
  const conn = connection();
  const reduced = matchMedia("(prefers-reduced-motion: reduce)").matches;
  const paused = pausedFallback ?? readPaused();
  const saveData = conn?.saveData === true;
  const slow = conn?.effectiveType === "2g" || conn?.effectiveType === "slow-2g";
  const key = `${+reduced}${+paused}${+saveData}${+slow}`;
  if (cached?.key !== key) cached = { key, prefs: compose(reduced, paused, saveData, slow) };
  return cached.prefs;
}

const SERVER = compose(false, false, false, false);
const STILL = { ...SERVER, animate: false, play: false };
const getServerSnapshot = () => STILL;

const Override = createContext<Partial<MotionPrefs> | null>(null);

export function MotionPrefsOverride({ value, children }: { value: Partial<MotionPrefs>; children: ReactNode }) {
  return <Override.Provider value={value}>{children}</Override.Provider>;
}

export function useMotionPrefs(): MotionPrefs {
  const live = useSyncExternalStore(subscribe, getSnapshot, getServerSnapshot);
  const override = useContext(Override);
  if (!override) return live;
  const merged = { ...live, ...override };
  const animate = override.animate ?? (!merged.reduced && !merged.paused);
  return { ...merged, animate, play: override.play ?? (animate && !merged.saveData && !merged.slow) };
}
