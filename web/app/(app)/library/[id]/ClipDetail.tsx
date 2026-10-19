import { Clapperboard, Download } from "lucide-react";

import { FOCUS_RING, LinkButton, Receipt, TextLink } from "@/components/ui";
import type { Generation } from "@/lib/db/schema";
import { microsToUsd } from "@/lib/pricing/config";
import { formatSeconds } from "@/lib/pricing/format";
import { clipSeconds, videoModeById, videoSaving } from "@/lib/pricing/video";
import { presetById, promptWords } from "@/lib/video/presets";
import { videoMedia } from "@/lib/video/urls";

/**
 * One clip: the clip itself, its receipt, and what went into it -- the page the
 * "your clip is ready" email links to (lib/video/notify.ts).
 */
export async function ClipDetail({ clip }: { clip: Generation }) {
  const mode = clip.mode ? videoModeById(clip.mode) : undefined;
  const task = clip.sourceId || clip.uploadId ? "i2v" : "t2v";
  const preset = presetById(clip.presetId);
  const words = promptWords(clip.prompt, clip.presetId);
  const { video, poster } = await videoMedia(clip);
  const metrics = clip.videoMetrics;

  return (
    <div className="mx-auto grid max-w-6xl gap-10 px-5 py-12 lg:grid-cols-[1fr_24rem]">
      <div>
        <TextLink href="/library?show=clips">Clips</TextLink>
        <div className={`mt-4 bg-panel ${clip.height > clip.width ? "mx-auto max-w-sm" : ""}`} style={{ aspectRatio: `${clip.width} / ${clip.height}` }}>
          {video ? (
            <video src={video.url} poster={poster?.url} controls muted loop playsInline autoPlay aria-label={words} className="size-full" />
          ) : (
            <p className="grid size-full place-items-center p-8 text-center text-muted">
              {clip.status === "failed"
                ? `${clip.error ?? "This clip could not be made."}${clip.priceMicros > 0 ? " It was refunded in full." : ""}`
                : clip.status === "canceled"
                  ? "Canceled before it rendered, and refunded."
                  : "Still rendering. Refresh in a moment."}
            </p>
          )}
        </div>
        <p className="mt-5 text-lg text-fg">{words}</p>
        <p className="mt-1 text-sm text-muted">
          {task === "i2v" ? "From a start image" : "From a prompt"}
          {preset ? ` · camera: ${preset.name}` : ""} · {clip.format}, silent
        </p>
      </div>

      <aside className="space-y-6">
        <div className="grid grid-cols-2 gap-2">
          {video ? (
            <a
              href={`/api/studio/videos/${clip.id}/download`}
              className={`inline-flex items-center justify-center gap-2 border border-line px-3 py-2.5 text-sm text-fg hover:border-line-strong hover:bg-panel-2 ${FOCUS_RING}`}
            >
              <Download size={15} aria-hidden /> Download
            </a>
          ) : (
            <span />
          )}
          <LinkButton href="/studio?tab=video" variant="primary">
            <Clapperboard size={15} aria-hidden /> Make a clip
          </LinkButton>
        </div>

        {clip.status === "succeeded" ? (
          <Receipt
            unit="clip"
            paidUsd={microsToUsd(clip.priceMicros)}
            seconds={metrics?.gpuSeconds ?? 0}
            images={1}
            saving={mode ? videoSaving(mode, task) : null}
            lines={[{ label: "Mode", value: mode?.label ?? clip.mode ?? "Custom" }]}
          />
        ) : null}

        <details className="border-t border-line pt-4 text-sm">
          <summary className={`cursor-pointer text-muted hover:text-fg ${FOCUS_RING}`}>Details</summary>
          <dl className="mt-3 space-y-1.5 text-xs">
            {[
              ["Model", mode?.model ?? clip.variantId],
              ["Size", `${clip.width} × ${clip.height}`],
              ["Length", mode ? `${clipSeconds(mode).toFixed(1)} s, ${clip.frames} frames at ${clip.fps} fps` : "n/a"],
              ["Seed", String(clip.seed)],
              ["Made", clip.createdAt.toISOString().replace("T", " ").slice(0, 16) + " UTC"],
              ["Rendering", metrics ? formatSeconds(metrics.renderSeconds) : "n/a"],
              ["GPU waking", metrics ? (metrics.cold ? formatSeconds(metrics.coldStartSeconds) : "already awake") : "n/a"],
            ].map(([label, value]) => (
              <div key={label} className="flex justify-between gap-4">
                <dt className="text-faint">{label}</dt>
                <dd className="font-mono tabular-nums text-fg">{value}</dd>
              </div>
            ))}
          </dl>
        </details>
      </aside>
    </div>
  );
}
