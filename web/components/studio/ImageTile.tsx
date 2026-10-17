"use client";

import { useEffect, useState } from "react";

import { FOCUS_RING, PriceTag } from "@/components/ui";
import { SDXL_WAKE_SECONDS, microsToUsd, modeById } from "@/lib/pricing/config";

import type { Job } from "./useStudio";

/**
 * One image in a batch, in whichever state it is honestly in.
 *
 * Rendering shows the image actually forming: real preview frames from the
 * engine (inference/previews.py), streamed every few steps, with the step each
 * was taken at and the elapsed time. Before the first frame, and if no
 * previews arrive, it shows elapsed time only -- never a progress bar the
 * backend did not report. The finished image resolves over its last preview.
 * A failed job says it was refunded, because it was (lib/repo/generations.ts).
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
  // Every state takes the image's real shape before it exists, so nothing shifts.
  const shape = { aspectRatio: `${job.width} / ${job.height}` };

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
        style={shape}
        className={`group relative block w-full overflow-hidden bg-panel ${FOCUS_RING} ${
          selected ? "outline-2 outline-offset-2 outline-fg" : ""
        }`}
      >
        {job.preview ? (
          // The last frame it showed while forming, under the image that resolves over it.
          // eslint-disable-next-line @next/next/no-img-element
          <img src={job.preview.image} alt="" aria-hidden className="absolute inset-0 size-full scale-105 object-cover blur-sm" />
        ) : null}
        {/* Base64 from the API, so there is nothing for next/image to optimise. */}
        {/* eslint-disable-next-line @next/next/no-img-element */}
        <img
          src={job.imageUrl}
          alt=""
          // Mounts once, when the job succeeds: the image resolves out of the render.
          className="relative size-full animate-resolve object-cover transition duration-(--duration-slow) ease-editorial group-hover:scale-[1.02]"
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
      <div style={shape} className="grid place-items-center border border-dashed border-line-strong bg-ink-2 p-4 text-center">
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
  if (job.preview) {
    return (
      <div style={shape} className="relative overflow-hidden bg-panel" aria-busy="true" aria-label="Rendering">
        {/* A real frame from the engine at this step, small and softened: a glimpse, not the image. */}
        {/* eslint-disable-next-line @next/next/no-img-element */}
        <img src={job.preview.image} alt="" className="size-full scale-105 object-cover blur-[2px]" />
        <p className="absolute bottom-2 left-2 bg-ink/80 px-2 py-0.5 font-mono text-xs tabular-nums text-fg">
          {job.preview.finishing ? "Finishing" : `${job.preview.step}/${job.preview.totalSteps}`} · {elapsed.toFixed(1)}s
        </p>
      </div>
    );
  }
  const waiting = pendingLabel(job, elapsed);
  return (
    <div style={shape} className="relative grid place-items-center overflow-hidden bg-panel" aria-busy="true">
      {/* A slow sweep, not a fake percentage. Collapses under reduced motion. */}
      <div aria-hidden className="absolute inset-0 animate-pulse bg-linear-to-br from-panel via-panel-2 to-panel" />
      <div className="relative px-3 text-center">
        <p className="text-sm text-fg">{waiting.title}</p>
        <p className="mt-1 font-mono text-xs tabular-nums text-muted">
          {waiting.note ? `${waiting.note} · ` : ""}
          {elapsed.toFixed(1)}s
        </p>
      </div>
    </div>
  );
}

/** Seconds of silence after which a mode whose GPU sleeps is taken to be waking up. A warm one has finished by then. */
export const WAKE_AFTER_SECONDS = 5;

/** What a tile with no preview yet says while it waits, given how long it has waited. */
export function pendingLabel(job: Pick<Job, "status" | "mode" | "sourceId">, elapsed: number): { title: string; note: string | null } {
  // Upscale runs on the SDXL service, whatever made the source image.
  const mode = job.mode ? modeById(job.mode) : undefined;
  const wake = job.sourceId ? SDXL_WAKE_SECONDS : mode?.wakeSeconds;
  if (wake && elapsed >= WAKE_AFTER_SECONDS) {
    const minutes = Math.ceil(wake / 60);
    const wait = wake < 60 ? `Up to ${wake}s` : `Up to ${minutes === 1 ? "a minute" : `${minutes} minutes`}`;
    return { title: job.sourceId ? "The upscaler is starting up" : `${mode!.label} is starting up`, note: `${wait} the first time` };
  }
  if (job.sourceId) return { title: job.status === "queued" ? "Waiting for a GPU" : "Upscaling", note: null };
  return { title: job.status === "queued" ? "Waiting for a GPU" : "Rendering", note: null };
}
