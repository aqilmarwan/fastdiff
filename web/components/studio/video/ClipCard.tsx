"use client";

/**
 * One clip, in whichever state it is honestly in (docs/video-launch-prompt.md,
 * 6 and 7.3).
 *
 * While it renders: the time so far against the estimate, and once it runs
 * past that, that the GPU is waking -- never a progress bar the backend did not
 * report, as for images. When it lands: the clip itself, its receipt, and what
 * to do next. A clip that failed or was withheld says it was refunded, because
 * it was (lib/repo/videos.ts).
 */

import { Download, Repeat2, Trash2 } from "lucide-react";
import { useEffect, useState } from "react";

import { Button, FOCUS_RING, Price } from "@/components/ui";
import { microsToUsd } from "@/lib/pricing/config";
import { formatPercent, formatSeconds } from "@/lib/pricing/format";
import { videoModeById, videoSaving } from "@/lib/pricing/video";
import { presetById, promptWords } from "@/lib/video/presets";

import { clipSettled, type Clip } from "./useVideoStudio";

const clock = (seconds: number) => `${Math.floor(seconds / 60)}:${String(Math.floor(seconds % 60)).padStart(2, "0")}`;

/** What the creator typed: the job records the camera preset's sentence too. */
export const wordsOf = (clip: Clip) => promptWords(clip.prompt, clip.preset);

export function ClipCard({ clip, onAgain, onRemove }: { clip: Clip; onAgain: () => void; onRemove: () => void }) {
  const [now, setNow] = useState(() => Date.now());
  const busy = !clipSettled(clip);
  const mode = videoModeById(clip.mode);
  const tall = clip.height > clip.width;
  const preset = presetById(clip.preset);

  useEffect(() => {
    if (!busy) return;
    const timer = setInterval(() => setNow(Date.now()), 1000);
    return () => clearInterval(timer);
  }, [busy]);

  const elapsed = Math.max(0, (now - new Date(clip.createdAt).getTime()) / 1000);
  const render = clip.estimate?.renderSeconds ?? 60;
  const waking = elapsed > render + 15;
  const saving = mode && clip.status === "succeeded" ? videoSaving(mode, clip.task) : null;

  return (
    <article aria-label={`Clip: ${wordsOf(clip)}`} className={tall ? "max-w-xs" : "max-w-2xl"}>
      <div className="relative overflow-hidden bg-panel" style={{ aspectRatio: `${clip.width} / ${clip.height}` }}>
        {clip.status === "succeeded" && clip.video ? (
          <video
            src={clip.video.url}
            poster={clip.poster?.url}
            controls
            muted
            loop
            playsInline
            preload="metadata"
            aria-label={wordsOf(clip)}
            className="size-full object-cover"
          />
        ) : busy ? (
          <div className="relative grid size-full place-items-center p-6 text-center" role="status" aria-live="polite">
            {clip.sourceId ? (
              // The image it starts from, dimmed behind the clock: which clip this is, at a glance.
              // eslint-disable-next-line @next/next/no-img-element -- owner-scoped thumbnail route
              <img src={`/api/images/${clip.sourceId}?w=512`} alt="" className="absolute inset-0 size-full object-cover opacity-25" />
            ) : null}
            <div className="relative">
              <p className="font-mono text-3xl tabular-nums text-fg">{clock(elapsed)}</p>
              <p className="mt-2 text-sm text-muted">
                {clip.status === "queued" ? "Waiting for the GPU" : waking ? "The GPU is waking up" : `Rendering, about ${formatSeconds(render)}`}
              </p>
              {waking && clip.estimate ? (
                <p className="mt-1 text-xs text-faint">Up to {Math.ceil(clip.estimate.coldStartSeconds / 60) + 1} min the first time. You can leave; it lands in your library.</p>
              ) : null}
            </div>
          </div>
        ) : (
          <div className="grid size-full place-items-center p-6 text-center">
            <div>
              <p className="text-sm text-fg">{clip.status === "canceled" ? "Canceled." : (clip.error ?? "This clip could not be made.")}</p>
              {clip.priceMicros > 0 ? <p className="mt-2 text-xs text-price">Refunded in full</p> : null}
            </div>
          </div>
        )}
      </div>

      <p className="mt-3 line-clamp-2 text-sm text-fg">{wordsOf(clip)}</p>
      <p className="mt-1 text-xs text-muted">
        {mode?.label ?? clip.mode} · {clip.task === "i2v" ? "from an image" : "from a prompt"}
        {preset ? ` · ${preset.name}` : ""} · {clip.format}
      </p>

      {clip.status === "succeeded" ? (
        <dl className="mt-3 grid grid-cols-2 gap-x-4 gap-y-1 border-t border-line pt-3 text-xs sm:grid-cols-4">
          <div>
            <dt className="text-faint">Paid</dt>
            <dd>
              <Price usd={microsToUsd(clip.priceMicros)} unit="clip" />
            </dd>
          </div>
          <div>
            <dt className="text-faint">Length</dt>
            <dd className="tabular-nums text-fg">{clip.seconds ? `${clip.seconds.toFixed(1)} s, ${clip.fps} fps, silent` : "n/a"}</dd>
          </div>
          <div>
            <dt className="text-faint">GPU time</dt>
            <dd className="tabular-nums text-fg">{clip.metrics ? formatSeconds(clip.metrics.gpuSeconds) : "n/a"}</dd>
          </div>
          <div>
            <dt className="text-faint">Model</dt>
            <dd className="text-fg">{clip.model}</dd>
          </div>
          {saving ? (
            <p className="col-span-full mt-1 text-faint">
              {formatPercent(saving.fraction)} under the cheapest price we found elsewhere ({saving.reference.price.competitor}).
            </p>
          ) : null}
        </dl>
      ) : null}

      <div className="mt-3 flex flex-wrap gap-2">
        {clip.status === "succeeded" ? (
          <a
            href={`/api/studio/videos/${clip.id}/download`}
            className={`inline-flex items-center gap-2 border border-line px-3 py-1.5 text-sm text-fg hover:border-line-strong hover:bg-panel-2 ${FOCUS_RING}`}
          >
            <Download size={15} aria-hidden /> Download
          </a>
        ) : null}
        {!busy ? (
          <Button size="sm" variant="secondary" onClick={onAgain}>
            <Repeat2 size={15} aria-hidden /> Make again
          </Button>
        ) : null}
        {clip.status === "queued" || !busy ? (
          <Button size="sm" variant="ghost" onClick={onRemove}>
            <Trash2 size={15} aria-hidden /> {busy ? "Cancel" : "Delete"}
          </Button>
        ) : null}
      </div>
    </article>
  );
}
