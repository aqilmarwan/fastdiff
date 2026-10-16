"use client";

/**
 * A number that rolls up once, the first time it is seen
 * (docs/frontend-rebuild-prompt.md, 17.10). The final value is in the markup
 * from the server -- the roll is decoration on a number that is already
 * right -- and under reduced motion it simply stays there.
 *
 * Tabular numerals, so the width holds still while digits change.
 */

import { animate, useInView } from "motion/react";
import { useEffect, useRef } from "react";

import { duration, ease } from "@/lib/motion";
import { formatUsd } from "@/lib/pricing/format";

import { useMotionPrefs } from "./motion-prefs";

const FORMATS = {
  usd: (value: number) => formatUsd(value),
  integer: (value: number) => Math.round(value).toLocaleString("en-US"),
  percent: (value: number) => `${Math.round(value)}%`,
} as const;

type Props = { value: number; format: keyof typeof FORMATS; className?: string };

export function Counter({ value, format, className = "" }: Props) {
  const prefs = useMotionPrefs();
  const ref = useRef<HTMLSpanElement>(null);
  const seen = useInView(ref, { once: true, amount: 0.6 });

  useEffect(() => {
    const element = ref.current;
    if (!element || !seen || !prefs.animate) return;
    const render = FORMATS[format];
    const controls = animate(0, value, {
      duration: duration.cinematic,
      ease: [...ease.editorial],
      onUpdate: (current) => {
        element.textContent = render(current);
      },
    });
    return () => controls.stop();
  }, [seen, prefs.animate, value, format]);

  return (
    <span ref={ref} className={`tabular-nums ${className}`}>
      {FORMATS[format](value)}
    </span>
  );
}
