"use client";

import { useEffect, useState } from "react";

import { getVariants } from "@/lib/api";
import { cn } from "@/lib/utils";

const STATES = {
  checking: { dot: "bg-faint", label: "connecting", title: "Probing inference API…" },
  live: { dot: "bg-good", label: "API live", title: "FastAPI inference reachable" },
  mock: {
    dot: "bg-warn",
    label: "demo data",
    title: "FastAPI not reachable — using in-browser mock",
  },
} as const;

/**
 * Whether the playground is driving a real GPU or the in-browser mock.
 *
 * Lives with the playground rather than in the site nav: it answers a question
 * you only have while generating, and on a landing page it was noise.
 */
export function ApiBadge() {
  const [source, setSource] = useState<keyof typeof STATES>("checking");

  useEffect(() => {
    let alive = true;
    getVariants().then((result) => alive && setSource(result.source));
    return () => {
      alive = false;
    };
  }, []);

  const state = STATES[source];

  return (
    <span
      title={state.title}
      className="flex items-center gap-1.5 rounded-full border border-line bg-ink-2/60 px-2.5 py-1 text-[11px] font-medium text-muted"
    >
      <span
        className={cn(
          "h-1.5 w-1.5 rounded-full",
          state.dot,
          source !== "checking" && "animate-pulse",
        )}
      />
      {state.label}
      <span className="sr-only" role="status" aria-live="polite">
        {state.title}
      </span>
    </span>
  );
}
