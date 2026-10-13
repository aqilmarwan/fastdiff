"use client";

import { useState } from "react";

import type { DirectionId } from "@/lib/brand-lab/directions";

const LABEL: Record<DirectionId, string> = {
  sticker: "Ring it up",
  arcade: "Play the round",
  editorial: "Run the story",
};

/**
 * The moment a batch lands: the receipt prints out. Each direction plays it with
 * its own curve (a bouncy overshoot, stepped arcade frames, an editorial ease),
 * set as --bl-ease in brand-lab.css. Under reduced motion the global rule in
 * globals.css collapses it to an instant, and the receipt simply appears.
 */
export function MotionDemo({ direction, children }: { direction: DirectionId; children: React.ReactNode }) {
  const [run, setRun] = useState(0);

  return (
    <div>
      <p className="mb-3 text-sm bl-muted">Motion: the receipt arriving after a batch</p>
      <button type="button" className="bl-btn bl-btn-ghost h-10" onClick={() => setRun((n) => n + 1)}>
        {LABEL[direction]}
      </button>
      {run > 0 ? (
        <div key={run} className="bl-printing mt-5 max-w-md">
          {children}
        </div>
      ) : null}
    </div>
  );
}
