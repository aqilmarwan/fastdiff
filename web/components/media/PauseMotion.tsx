"use client";

/**
 * "Pause motion": stops every loop and freezes every Resolve on its still
 * state, site-wide and remembered (WCAG 2.2.2; docs/frontend-rebuild-prompt.md,
 * 17.6). Under prefers-reduced-motion there is nothing to pause, so it says so
 * instead of offering a control that does nothing.
 */

import { Pause, Play } from "lucide-react";

import { FOCUS_RING } from "@/components/ui";

import { setMotionPaused, useMotionPrefs } from "./motion-prefs";

export function PauseMotion({ className = "" }: { className?: string }) {
  const prefs = useMotionPrefs();
  if (prefs.reduced) return <span className={`text-xs text-faint ${className}`}>Motion off (system setting)</span>;
  const Icon = prefs.paused ? Play : Pause;
  return (
    <button
      type="button"
      aria-pressed={prefs.paused}
      onClick={() => setMotionPaused(!prefs.paused)}
      className={`inline-flex items-center gap-1.5 text-xs text-muted hover:text-fg ${FOCUS_RING} ${className}`}
    >
      <Icon aria-hidden className="size-3.5" />
      {prefs.paused ? "Play motion" : "Pause motion"}
    </button>
  );
}
