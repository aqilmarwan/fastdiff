"use client";

import { useEffect, useState } from "react";

import { FOCUS_RING, PriceTag } from "@/components/ui";
import { microsToUsd } from "@/lib/pricing/config";

import type { Job } from "./useStudio";

/**
 * One image in a batch, in whichever state it is honestly in.
 *
 * Queued and rendering show elapsed time, never a progress bar: the backend
 * does not report progress, and a bar that invents one teaches people to stop
 * trusting every other number on the page. A failed job says it was refunded,
 * because it was (lib/repo/generations.ts).
 */
export function ImageTile({
  job,
  startedAt,
  selected,
  onSelect,
}: {
  job: Job;
  startedAt: number;
  selected: boolean;
  onSelect: () => void;
}) {
  const [now, setNow] = useState(() => Date.now());
  const busy = job.status === "queued" || job.status === "running";

  useEffect(() => {
    if (!busy) return;
    const timer = setInterval(() => setNow(Date.now()), 100);
    return () => clearInterval(timer);
  }, [busy]);

  if (job.status === "succeeded" && job.imageUrl) {
    return (
      <button
        type="button"
        onClick={onSelect}
        aria-pressed={selected}
        aria-label={`Open image: ${job.prompt}`}
        className={`group relative block aspect-square w-full overflow-hidden bg-panel ${FOCUS_RING} ${
          selected ? "outline-2 outline-offset-2 outline-fg" : ""
        }`}
      >
        {/* Base64 from the API, so there is nothing for next/image to optimise. */}
        {/* eslint-disable-next-line @next/next/no-img-element */}
        <img
          src={job.imageUrl}
          alt=""
          // Mounts once, when the job succeeds: the image resolves out of the render.
          className="size-full animate-resolve object-cover transition duration-(--duration-slow) ease-editorial group-hover:scale-[1.02]"
        />
        <span className="absolute bottom-2 left-2 animate-pop [animation-delay:450ms]">
          {job.priceMicros > 0 ? (
            <PriceTag usd={microsToUsd(job.priceMicros)} />
          ) : (
            <span className="bg-price px-1.5 py-0.5 text-xs font-semibold text-on-price">Free</span>
          )}
        </span>
      </button>
    );
  }

  if (job.status === "failed" || job.status === "canceled") {
    return (
      <div className="grid aspect-square place-items-center border border-dashed border-line-strong bg-ink-2 p-4 text-center">
        <div>
          <p className="text-sm text-fg">{job.status === "failed" ? "Did not render" : "Canceled"}</p>
          <p className="mt-1 text-xs text-muted">
            {job.priceMicros > 0 ? "Refunded in full." : "This one did not count."}
          </p>
        </div>
      </div>
    );
  }

  const elapsed = Math.max(0, (now - startedAt) / 1000);
  return (
    <div className="relative grid aspect-square place-items-center overflow-hidden bg-panel" aria-busy="true">
      {/* A slow sweep, not a fake percentage. Collapses under reduced motion. */}
      <div aria-hidden className="absolute inset-0 animate-pulse bg-linear-to-br from-panel via-panel-2 to-panel" />
      <div className="relative text-center">
        <p className="text-sm text-fg">{job.status === "queued" ? "Waiting for a GPU" : "Rendering"}</p>
        <p className="mt-1 font-mono text-xs tabular-nums text-muted">{elapsed.toFixed(1)}s</p>
      </div>
    </div>
  );
}
