"use client";

/**
 * "How it's cheaper" (docs/frontend-rebuild-prompt.md, 8.1 and 17.5): four
 * claims on a pinned stage, each shown with its evidence rather than asserted.
 *
 * 1. Same models -- the models and their licences.
 * 2. Smarter engines -- a real generation's denoise steps, scrubbed by scroll,
 *    beside the measured INT8 speed-up.
 * 3. Same quality -- Fast and Max at the same seed, chosen by the median rule,
 *    captioned with the gate's measured average, not a claim about the pair.
 * 4. Cheaper GPUs -- what 1,000 images cost here and at the sourced providers.
 *
 * Each chapter falls back to a plain still until its media has been rendered.
 */

import { motionValue, useMotionValueEvent } from "motion/react";
import { useState } from "react";

import { CompareSlider, Poster, ScrollStory, useChapterProgress, type Chapter } from "@/components/media";
import { INT8_VS_FP16, speedup } from "@/lib/engines/measured";
import { mediaUrl, type MediaItem } from "@/lib/media";
import { formatUsd } from "@/lib/pricing/format";

type Props = {
  /** A Resolve clip with a filmstrip, for chapter 2. */
  resolve: MediaItem | null;
  /** Fast and Max renders of one prompt at one seed, for chapter 3. */
  pair: [MediaItem, MediaItem] | null;
  /** A still for chapters without their own media yet. */
  still: MediaItem;
  models: { name: string; licence: string }[];
  /** USD per 1,000 images: ours first, then each sourced provider. */
  costs: { label: string; usd: number; ours: boolean; source?: string }[];
};

// useMotionValueEvent needs a value even outside a story (stacked on phones).
const FALLBACK = motionValue(1);

function Filmstrip({ item }: { item: MediaItem }) {
  const progress = useChapterProgress();
  const frames = item.filmstrip ?? [];
  const at = (value: number) => Math.min(frames.length - 1, Math.floor(value * frames.length));
  // Where the scroll already is, so the strip wipes in on its first step rather
  // than on the finished image and then jumping back.
  const [index, setIndex] = useState(() => (progress ? at(progress.get()) : frames.length - 1));
  useMotionValueEvent(progress ?? FALLBACK, "change", (value) => setIndex(at(value)));
  const frame = frames[progress ? index : frames.length - 1];
  return (
    // The frames' own shape on a phone; the story's frame on the pinned stage.
    <figure className="relative size-full overflow-hidden bg-panel" style={{ aspectRatio: `${frame.width} / ${frame.height}` }}>
      {/* Every frame at once, the current one shown: scrubbing never waits on a
          download or a decode (hidden by opacity, so each is already painted).
          Lazy: several screens down the page, they must not compete with the
          stage's poster. */}
      {frames.map((each) => (
        // eslint-disable-next-line @next/next/no-img-element -- pre-sized frames from the media origin
        <img
          key={each.step}
          src={mediaUrl(each.path)}
          alt=""
          loading="lazy"
          className={`absolute inset-0 size-full object-cover ${each === frame ? "" : "opacity-0"}`}
        />
      ))}
      <div className="absolute inset-x-3 bottom-3 flex items-center gap-3">
        <span className="bg-ink/80 px-2 py-1 font-mono text-xs tabular-nums text-fg">
          step {frame.step}/{item.steps}
        </span>
        <ol className="grid flex-1 grid-cols-7 gap-1" aria-label="Denoise steps">
          {frames.map((f) => (
            <li key={f.step} className={`h-1 ${f.step <= frame.step ? "bg-fg" : "bg-fg/25"}`} />
          ))}
        </ol>
      </div>
    </figure>
  );
}

export function HowItsCheaper({ resolve, pair, still, models, costs }: Props) {
  const max = Math.max(...costs.map((cost) => cost.usd));
  const chapters: Chapter[] = [
    {
      id: "models",
      kicker: "1 · Same models",
      title: "The open models you know.",
      body: (
        <ul className="space-y-1">
          {models.map((model) => (
            <li key={model.name}>
              {model.name} <span className="text-faint">· {model.licence}, commercial use allowed</span>
            </li>
          ))}
        </ul>
      ),
      media: <Poster item={still} sizes="(min-width: 768px) 55vw, 100vw" />,
    },
    {
      id: "engines",
      kicker: "2 · Smarter engines",
      title: `${speedup().toFixed(2)}x faster, measured.`,
      body: (
        <p>
          Compiled to TensorRT and quantised to INT8 with SmoothQuant: {INT8_VS_FP16.int8Ms} ms of GPU against{" "}
          {INT8_VS_FP16.fp16Ms} ms for the full-precision original, for the same 1024 × 1024 image. Scroll to watch a real
          one form, step by step.
        </p>
      ),
      media: resolve?.filmstrip?.length ? <Filmstrip item={resolve} /> : <Poster item={still} sizes="55vw" />,
    },
    {
      id: "quality",
      kicker: "3 · Same quality",
      title: "Cheaper, not worse.",
      body: (
        <p>
          Every engine we sell is checked against the original before it ships: on 16 test prompts it scored{" "}
          {INT8_VS_FP16.int8Clip} for how well each image matches its prompt, against {INT8_VS_FP16.fp16Clip}.
          {pair ? " Drag to compare the same prompt and seed in both." : ""}
        </p>
      ),
      media: pair ? (
        <CompareSlider
          sizes="(min-width: 768px) 55vw, 100vw"
          left={{ item: pair[0], label: "Fast" }}
          right={{ item: pair[1], label: "Max" }}
          className="size-full"
        />
      ) : (
        <Poster item={still} sizes="55vw" />
      ),
    },
    {
      id: "gpus",
      kicker: "4 · Cheaper GPUs",
      title: "Priced from what it costs us.",
      body: <p>Workhorse cards kept busy, and prices set from measured cost. What 1,000 images cost, at published rates:</p>,
      media: (
        // On the stage, the chart sits centred in the frame, on the page's own ground.
        <ul className="flex size-full flex-col justify-center space-y-4 bg-ink md:px-10" aria-label="What 1,000 images cost">
          {costs.map((cost) => (
            <li key={cost.label}>
              <div className="flex justify-between text-sm">
                <span className={cost.ours ? "font-semibold text-fg" : "text-muted"}>{cost.label}</span>
                <span className={`tabular-nums ${cost.ours ? "text-price" : "text-fg"}`}>{formatUsd(cost.usd)}</span>
              </div>
              <div className="mt-2 h-3 bg-panel">
                <div className={`h-full ${cost.ours ? "bg-price" : "bg-line-strong"}`} style={{ width: `${(cost.usd / max) * 100}%` }} />
              </div>
            </li>
          ))}
        </ul>
      ),
    },
  ];
  // The stage takes the comparison's shape: the one chapter whose media must not be cropped.
  const aspect = pair ? `${pair[0].width} / ${pair[0].height}` : "7 / 4";
  return <ScrollStory label="How it is this cheap" chapters={chapters} aspect={aspect} />;
}
