"use client";

/**
 * Motion's feature set, loaded once for the whole app: the DOM animation
 * features only (transitions, layout, exit), about 15 KB, rather than the full
 * bundle -- the marketing JavaScript budget is 110 KB (docs/frontend-rebuild-
 * prompt.md, 17.8). `strict` makes a stray `motion.div` (which would pull the
 * full bundle back in) an error instead of a silent cost: use `m.div`.
 */

import { LazyMotion, domAnimation } from "motion/react";
import type { ReactNode } from "react";

export function MotionRoot({ children }: { children: ReactNode }) {
  return (
    <LazyMotion features={domAnimation} strict>
      {children}
    </LazyMotion>
  );
}
