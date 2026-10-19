import type { Metadata } from "next";
import { notFound } from "next/navigation";

import { CodeBlock } from "@/components/docs/CodeBlock";
import { MotionMedia, Poster } from "@/components/media";
import { Container } from "@/components/site/Container";
import { FOCUS_RING, LinkButton, Price, ReceiptChip, TextLink } from "@/components/ui";
import { BRAND } from "@/lib/brand";
import { clipsForShots, mediaById, mediaUrl, posterUrl, type MediaItem } from "@/lib/media";
import { microsToUsd } from "@/lib/pricing/config";
import { formatClipUsd, formatDay, formatPercent, formatSeconds } from "@/lib/pricing/format";
import { VIDEO_MODES, VIDEO_TASKS, clipSeconds, videoSaving, type VideoTask } from "@/lib/pricing/video";
import { CAMERA_PRESETS } from "@/lib/video/presets";
import { videoRollout } from "@/lib/video/service";

export const metadata: Metadata = {
  title: "AI video generator",
  description: `Five-second clips from a prompt or from any image, on Wan 2.2, priced in cents with a receipt on every one.`,
};

export const revalidate = 3600;

const cheapest = Math.min(...VIDEO_MODES.map((mode) => mode.priceMicros));
const TASK_LABEL: Record<VideoTask, string> = { t2v: "From a prompt", i2v: "From an image" };

const FAQ: { q: string; a: string }[] = [
  {
    q: "How long is a clip, and does it have sound?",
    a: "Five seconds, silent. Quick plays at 24 frames a second and Cinema at 16; both are five seconds of motion.",
  },
  {
    q: "What shapes can I make?",
    a: "16:9 landscape and 9:16 vertical, each rendered natively at that shape. A start image of another shape is cropped to the part you choose, never stretched.",
  },
  {
    q: "What happens to the images I upload?",
    a: "They are checked, stored privately for your account, and used only to make your clips. Delete the clip and its start frame goes with it.",
  },
  {
    q: "What if a clip fails?",
    a: "You are refunded in full, automatically, and the clip says so. The same goes for a clip our safety checks withhold.",
  },
  {
    q: "Can I use the clips commercially?",
    a: "Yes. Wan 2.2 and its distillations are Apache-2.0, and what you make is yours, within the acceptable use policy.",
  },
  {
    q: "Is it free?",
    a: "Clips are for signed-in accounts, from credit. Your welcome credit covers your first clips, up to two a day until you top up.",
  },
];

const API = `curl -X POST ${BRAND.origin}/v1/videos \\
  -H "Authorization: Bearer $${BRAND.apiKeyEnv}" \\
  -H "Content-Type: application/json" \\
  -d '{ "prompt": "waves rolling onto a black sand beach at sunset, one continuous shot",
        "mode": "cinema", "format": "16:9", "preset": "push-in" }'`;

/** schema.org VideoObject for each clip on the page (docs/video-launch-prompt.md, 7.2). */
function videoObjects(items: MediaItem[]) {
  return items.flatMap((item) =>
    item.videos?.length
      ? [
          {
            "@context": "https://schema.org",
            "@type": "VideoObject",
            name: item.prompts[0],
            description: item.prompts[0],
            thumbnailUrl: posterUrl(item, 1280),
            contentUrl: mediaUrl(item.videos[item.videos.length - 1].path),
            uploadDate: item.createdAt,
            duration: `PT${Math.round((item.frames ?? 80) / (item.fps ?? 16))}S`,
          },
        ]
      : [],
  );
}

function Clip({ item, sizes, className = "" }: { item: MediaItem; sizes: string; className?: string }) {
  return (
    <figure className={className}>
      <div className="relative overflow-hidden bg-panel" style={{ aspectRatio: item.aspect.replace(":", " / ") }}>
        <MotionMedia item={item} sizes={sizes} alt={item.prompts[0]} className="size-full" />
        <span className="absolute bottom-2 left-2">
          <ReceiptChip usd={microsToUsd(item.priceMicros)} seconds={item.gpuSeconds} />
        </span>
      </div>
    </figure>
  );
}

const kicker = "mb-4 text-xs font-medium uppercase tracking-[0.14em] text-faint";

export default function VideoPage() {
  // The page goes up with the rollout, never before it: no clip sold that a creator cannot make.
  if (videoRollout() === "off") notFound();

  const reel = clipsForShots(["VA1-wide", "VA2-wide", "VA3-wide", "VA4-wide", "VD1", "VD3"]).slice(0, 3);
  const presets = new Map(clipsForShots(CAMERA_PRESETS.map((preset) => `VB-${preset.id}`)).map((item) => [item.shot!.preset, item]));
  const animated = clipsForShots(["VC1", "VC3", "VC2"]).flatMap((clip) => {
    const still = clip.shot?.source ? mediaById(clip.shot.source) : undefined;
    return still ? [{ clip, still }] : [];
  });
  const compared = ["VE1", "VE2"].flatMap((pair) => {
    const [quick, cinema] = clipsForShots([`${pair}-quick`, `${pair}-cinema`]);
    return quick && cinema ? [{ pair, quick, cinema }] : [];
  });
  const shown = [...reel, ...presets.values(), ...animated.map((each) => each.clip), ...compared.flatMap((each) => [each.quick, each.cinema])];

  const market = VIDEO_MODES.flatMap((mode) => VIDEO_TASKS.map((task) => ({ mode, task, saving: videoSaving(mode, task) })));
  const references = [...new Map(market.flatMap(({ saving }) => (saving ? [[saving.reference.price.source, saving.reference.price]] : []))).values()];
  const checked = references.map((price) => price.verifiedOn).sort()[0];

  return (
    <Container>
      {shown.length > 0 ? (
        // Our own manifest's words, with "<" escaped so no prompt can close the script element.
        <script type="application/ld+json" dangerouslySetInnerHTML={{ __html: JSON.stringify(videoObjects(shown)).replace(/</g, "\\u003c") }} />
      ) : null}

      {/* -------------------------------------------------------------- hero */}
      <div className="pt-20 pb-16 sm:pt-28">
        <h1 className="display max-w-5xl text-5xl sm:text-7xl lg:text-8xl">Make it move.</h1>
        <p className="mt-8 max-w-2xl text-lg text-muted">
          Five-second clips from a prompt or from any image, from {formatClipUsd(microsToUsd(cheapest))} a clip. Open models, named, on
          engines we tuned ourselves, with a receipt on every clip.
        </p>
        <div className="mt-8 flex flex-wrap gap-3">
          <LinkButton href="/studio?tab=video" variant="primary" size="lg">
            Make a clip
          </LinkButton>
          <LinkButton href="#presets" variant="secondary" size="lg">
            See the camera moves
          </LinkButton>
        </div>
        {reel.length > 0 ? (
          <div className="mt-14 grid gap-3 md:grid-cols-3">
            {reel.map((item, index) => (
              <Clip key={item.id} item={item} sizes="(min-width: 768px) 33vw, 100vw" className={index > 0 ? "hidden md:block" : ""} />
            ))}
          </div>
        ) : null}
      </div>

      {/* ----------------------------------------------------------- presets */}
      <section id="presets" aria-labelledby="presets-title" className="scroll-mt-24 pt-section">
        <h2 id="presets-title" className="display text-5xl">
          Camera moves, by name
        </h2>
        <p className="mt-3 max-w-2xl text-muted">
          Pick a move and the clip is shot that way: the sentence below is put before your prompt, in the film terms the model was
          trained on. Or choose none, and let your words decide.
        </p>
        <ul className="mt-10 flex snap-x gap-3 overflow-x-auto pb-2 sm:grid sm:grid-cols-2 sm:overflow-visible lg:grid-cols-4">
          {CAMERA_PRESETS.map((preset) => {
            const clip = presets.get(preset.id);
            return (
              <li key={preset.id} className="flex w-72 shrink-0 snap-start flex-col border border-line sm:w-auto">
                {clip ? <Clip item={clip} sizes="(min-width: 1024px) 25vw, (min-width: 640px) 50vw, 18rem" /> : null}
                <div className="flex flex-1 flex-col p-4">
                  <p className="display text-2xl">{preset.name}</p>
                  <p className="mt-1 text-sm text-muted">{preset.line}</p>
                  <p className="mt-3 flex-1 text-xs leading-relaxed text-faint">&ldquo;{preset.template}&rdquo;</p>
                  <LinkButton href={`/studio?${new URLSearchParams({ tab: "video", preset: preset.id })}`} variant="secondary" size="sm" className="mt-4 self-start">
                    Use {preset.name.toLowerCase()}
                  </LinkButton>
                </div>
              </li>
            );
          })}
        </ul>
      </section>

      {/* ---------------------------------------------------- image to video */}
      <section aria-labelledby="animate-title" className="pt-section">
        <h2 id="animate-title" className="display text-5xl">
          Any image, one click from a clip
        </h2>
        <p className="mt-3 max-w-2xl text-muted">
          Animate any image you made here, or upload your own. Choose the part of it to use, describe how it moves, and it becomes the
          first frame of the clip.
        </p>
        {animated.length > 0 ? (
          <div className="mt-10 space-y-10">
            {animated.map(({ clip, still }) => (
              <div key={clip.id} className="grid items-center gap-3 md:grid-cols-2">
                <figure>
                  <div className="overflow-hidden bg-panel" style={{ aspectRatio: still.aspect.replace(":", " / ") }}>
                    <Poster item={still} sizes="(min-width: 768px) 50vw, 100vw" alt={still.prompts[0]} className="size-full" />
                  </div>
                  <figcaption className="mt-2 text-xs text-faint">The still, made here first</figcaption>
                </figure>
                <figure>
                  <Clip item={clip} sizes="(min-width: 768px) 50vw, 100vw" />
                  <figcaption className="mt-2 text-xs text-faint">The clip it became: {clip.prompts[0]}</figcaption>
                </figure>
              </div>
            ))}
          </div>
        ) : null}
        <LinkButton href="/library" variant="secondary" className="mt-8">
          Animate one of your images
        </LinkButton>
      </section>

      {/* ------------------------------------------------------------- modes */}
      <section aria-labelledby="modes-title" className="pt-section">
        <h2 id="modes-title" className="display text-5xl">
          Quick or Cinema
        </h2>
        <p className="mt-3 max-w-2xl text-muted">Quick to try an idea; Cinema for the one you keep.</p>
        <div className="mt-10 grid gap-3 md:grid-cols-2">
          {VIDEO_MODES.map((mode) => (
            <div key={mode.id} className="border border-line p-6">
              <div className="flex items-baseline justify-between gap-4">
                <p className="display text-3xl">{mode.label}</p>
                <Price usd={microsToUsd(mode.priceMicros)} unit="clip" className="text-xl font-semibold" />
              </div>
              <p className="mt-2 text-muted">{mode.pitch}</p>
              <dl className="mt-5 grid grid-cols-2 gap-y-2 text-sm">
                <dt className="text-faint">Model</dt>
                <dd className="text-fg">{mode.model}</dd>
                <dt className="text-faint">Size</dt>
                <dd className="tabular-nums text-fg">
                  {mode.sizes["16:9"].width} × {mode.sizes["16:9"].height}
                </dd>
                <dt className="text-faint">Length</dt>
                <dd className="tabular-nums text-fg">
                  {clipSeconds(mode).toFixed(1)} s at {mode.fps} fps, silent
                </dd>
                <dt className="text-faint">Time</dt>
                <dd className="tabular-nums text-fg">about {formatSeconds(mode.renderSeconds)}</dd>
                <dt className="text-faint">Licence</dt>
                <dd className="text-fg">{mode.licence}</dd>
              </dl>
            </div>
          ))}
        </div>
        {compared.map(({ pair, quick, cinema }) => (
          <div key={pair} className="mt-6">
            <div className="grid gap-3 md:grid-cols-2">
              <Clip item={quick} sizes="(min-width: 768px) 50vw, 100vw" />
              <Clip item={cinema} sizes="(min-width: 768px) 50vw, 100vw" />
            </div>
            <p className="mt-2 text-xs text-faint">The same prompt, Quick then Cinema: {quick.prompts[0]}</p>
          </div>
        ))}
      </section>

      {/* ------------------------------------------------------------ market */}
      <section aria-labelledby="market-title" className="pt-section">
        <h2 id="market-title" className={kicker}>
          Per clip, against the market
        </h2>
        <ul className="border-t border-line">
          {market.map(({ mode, task, saving }) => (
            <li key={`${mode.id}-${task}`} className="grid grid-cols-[1fr_auto] items-baseline gap-x-6 gap-y-1 border-b border-line py-4 sm:grid-cols-[1fr_8rem_12rem_6rem]">
              <p>
                <span className="text-fg">{mode.label}</span> <span className="text-sm text-muted">{TASK_LABEL[task]}</span>
              </p>
              <Price usd={microsToUsd(mode.priceMicros)} unit="clip" className="text-right text-lg font-semibold" />
              <p className="col-span-2 text-sm text-muted sm:col-span-1 sm:text-right">
                {saving ? (
                  <>
                    <span className="tabular-nums text-fg">{formatClipUsd(saving.reference.usd)}</span> at {saving.reference.price.competitor}
                  </>
                ) : (
                  "No current price to compare"
                )}
              </p>
              <p className="col-span-2 text-sm tabular-nums text-price sm:col-span-1 sm:text-right sm:text-lg">
                {saving ? `${formatPercent(saving.fraction)} less` : ""}
              </p>
            </li>
          ))}
        </ul>
        {checked ? (
          <p className="mt-4 text-xs leading-relaxed text-faint">
            Each price is for one five-second clip of the same model at the same resolution, from the seller&rsquo;s public pricing,
            checked {formatDay(checked)}. Sources:{" "}
            {references.map((price, index) => (
              <span key={price.source}>
                <a href={price.source} target="_blank" rel="noreferrer" className={`underline underline-offset-2 hover:text-muted ${FOCUS_RING}`}>
                  {price.competitor} {price.product.split("/").pop()}
                </a>
                {index < references.length - 1 ? ", " : "."}
              </span>
            ))}
          </p>
        ) : null}
      </section>

      {/* --------------------------------------------------------------- API */}
      <section aria-labelledby="api-title" className="pt-section grid gap-8 lg:grid-cols-[1fr_1.4fr]">
        <div>
          <h2 id="api-title" className="display text-5xl">
            The same clips, from the API
          </h2>
          <p className="mt-3 text-muted">
            Queue a clip, poll it, download the MP4. Same prices, same credit, refunded in full if it fails.
          </p>
          <TextLink href="/docs/video" className="mt-6 inline-block">
            Read the video docs
          </TextLink>
        </div>
        <CodeBlock code={API} label="curl" />
      </section>

      {/* --------------------------------------------------------------- FAQ */}
      <section aria-labelledby="faq-title" className="pt-section pb-section">
        <h2 id="faq-title" className="display mb-8 text-5xl">
          Questions
        </h2>
        <dl className="max-w-3xl divide-y divide-line border-y border-line">
          {FAQ.map(({ q, a }) => (
            <div key={q} className="py-5">
              <dt className="text-fg">{q}</dt>
              <dd className="mt-2 text-muted">{a}</dd>
            </div>
          ))}
        </dl>
      </section>
    </Container>
  );
}
