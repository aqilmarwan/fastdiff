import type { Metadata } from "next";
import { ArrowRight } from "lucide-react";

import { FeedTile, MotionMedia } from "@/components/media";
import { Container } from "@/components/site/Container";
import { FOCUS_RING, LinkButton, Price } from "@/components/ui";
import { fetchSellableVariants } from "@/lib/api/sellable";
import type { InferenceVariant } from "@/lib/api/inference";
import { BRAND } from "@/lib/brand";
import { FALLBACK_VARIANTS } from "@/lib/catalog";
import { allMedia, modeStills, type MediaItem } from "@/lib/media";
import { ANNOUNCED, galleryModels, isBenchmarked, typicalSeconds, type GalleryModel } from "@/lib/models";
import { MODES, microsToUsd } from "@/lib/pricing/config";
import { formatClipUsd, formatSeconds } from "@/lib/pricing/format";
import { VIDEO_MODES, clipSeconds, type VideoMode } from "@/lib/pricing/video";
import { modeCards } from "@/lib/studio/modes";
import { videoMarketed } from "@/lib/video/service";

export const metadata: Metadata = {
  title: "Models",
  description: "The open models behind the studio, licensed for commercial use, on engines measured before they ship.",
};

/** The catalog changes only when the inference service redeploys. */
export const revalidate = 300;

/**
 * The catalog, live when possible and static when not: a page that loses half
 * its products because one GPU is asleep is the wrong tradeoff, and the catalog
 * only changes on redeploy. galleryModels() drops anything not for sale.
 */
async function variants(): Promise<InferenceVariant[]> {
  let live: InferenceVariant[] = [];
  try {
    live = await fetchSellableVariants();
  } catch {
    // Every backend unreachable. The snapshot alone still fills the page.
  }
  const byId = new Map(FALLBACK_VARIANTS.map((variant) => [variant.id, variant]));
  for (const variant of live) byId.set(variant.id, variant);
  return [...byId.values()];
}

/** Which manifest model a catalog family's outputs are filed under. */
function mediaModel(family: string): MediaItem["model"] | null {
  if (/sdxl/i.test(family)) return "sdxl";
  if (/schnell/i.test(family)) return "flux-schnell";
  return null;
}

/**
 * The models (docs/frontend-rebuild-prompt.md, 8.5): each family with what it
 * makes -- real outputs, each with its receipt and a way to make it -- the
 * modes that run on it, its licence, and its engines with what was measured on
 * them. Announced models say so, with no numbers nobody measured.
 */
export default async function ModelsPage() {
  const catalog = await variants();
  const products = galleryModels([...catalog].sort((a, b) => b.stepsPerSec - a.stepsPerSec));
  const families = [...new Set(products.map((model) => model.family))];
  const media = allMedia();
  const cards = modeCards();
  const video = videoMarketed();

  return (
    <Container>
      <div className="pt-20 pb-12 sm:pt-28">
        <h1 className="display max-w-3xl text-5xl sm:text-7xl">The models.</h1>
        <p className="mt-6 max-w-2xl text-lg text-muted">
          Open models, licensed for commercial use, on engines measured before they ship: throughput and memory on the
          serving GPU, quality against the full-precision original.
        </p>
      </div>

      {families.map((family) => {
        const engines = products.filter((model) => model.family === family);
        const model = mediaModel(family);
        const engineIds = new Set(catalog.filter((variant) => variant.base === family).map((variant) => variant.id));
        const modes = MODES.filter((mode) => engineIds.has(mode.variantId));
        return (
          <section key={family} aria-labelledby={`family-${family}`} className="border-t border-line py-16">
            <div className="flex flex-wrap items-end justify-between gap-6">
              <div>
                <h2 id={`family-${family}`} className="display text-4xl sm:text-5xl">
                  {family}
                </h2>
                <p className="mt-3 text-muted">
                  {engines[0]?.licence}, commercial use allowed
                  {modes.length ? ` · runs ${modes.map((mode) => mode.label).join(", ")}` : " · not in the studio yet"}
                </p>
              </div>
              {modes.length ? (
                <LinkButton href="/studio" variant="secondary">
                  Try it free <ArrowRight size={16} aria-hidden />
                </LinkButton>
              ) : null}
            </div>

            {/* One row per mode the family runs: what it is for, what it costs, and its own work. */}
            {modes.map((mode) => {
              const about = cards.find((each) => each.id === mode.id);
              const reel = model ? modeStills(media, model, mode.id) : [];
              if (!about) return null;
              return (
                <div key={mode.id} className="mt-12">
                  <div className="flex flex-wrap items-baseline gap-x-3 gap-y-1">
                    <h3 className="display text-2xl sm:text-3xl">{about.label}</h3>
                    <Price usd={microsToUsd(about.priceMicros)} className="text-lg font-semibold" />
                  </div>
                  <p className="mt-2 max-w-3xl text-muted">
                    {about.pitch}{" "}
                    <span className="text-sm text-faint">
                      {about.steps} steps on the {about.precision} engine
                      {about.seconds ? `, about ${formatSeconds(about.seconds)} an image` : ""}
                    </span>
                  </p>
                  {reel.length ? (
                    <ul className="mt-5 grid grid-cols-2 gap-3 md:grid-cols-4" aria-label={`Made in ${about.label} mode`}>
                      {reel.map((item) => (
                        <li key={item.id}>
                          <FeedTile item={item} />
                        </li>
                      ))}
                    </ul>
                  ) : null}
                </div>
              );
            })}

            <EngineTable engines={engines} />
          </section>
        );
      })}

      {video ? VIDEO_MODES.map((mode) => <VideoModel key={mode.id} mode={mode} clips={media.filter((item) => item.kind === "clip" && item.mode === mode.id).slice(0, 4)} />) : null}

      <section aria-labelledby="announced" className="border-t border-line py-16">
        <h2 id="announced" className="display text-4xl">
          Coming next
        </h2>
        <ul className="mt-8 grid gap-4 md:grid-cols-2">
          {/* The video models, until clips are on sale: named and credited, with no price or number before one is measured. */}
          {video ? null : VIDEO_MODES.map((mode) => <VideoComing key={mode.id} mode={mode} />)}
          {ANNOUNCED.map((model) => (
            <li key={model.id} className="border border-line p-6">
              <p className="flex items-baseline justify-between gap-4">
                <span className="text-lg text-fg">{model.label}</span>
                <span className="font-mono text-xs text-faint">coming soon</span>
              </p>
              <p className="mt-3 text-sm leading-relaxed text-muted">{model.blurb}</p>
              <p className="mt-3 text-xs text-faint">{model.licence} · not benchmarked yet</p>
            </li>
          ))}
        </ul>
      </section>
    </Container>
  );
}

/** A family's engines and what was measured on each: dense, because these numbers are compared, not read. */
function EngineTable({ engines }: { engines: GalleryModel[] }) {
  return (
    <div className="mt-10 overflow-x-auto">
      <table className="w-full min-w-[36rem] border-collapse text-left text-sm">
        <caption className="mb-3 text-left text-xs uppercase tracking-[0.14em] text-faint">Engines, measured on the serving GPU</caption>
        <thead>
          <tr className="border-b border-line text-xs text-faint">
            <th scope="col" className="py-2 font-medium">Engine</th>
            <th scope="col" className="py-2 font-medium">Precision</th>
            <th scope="col" className="py-2 text-right font-medium">Steps/s</th>
            <th scope="col" className="py-2 text-right font-medium">Peak VRAM</th>
            <th scope="col" className="py-2 text-right font-medium">Quality</th>
            <th scope="col" className="py-2 text-right font-medium">Per image</th>
          </tr>
        </thead>
        <tbody>
          {engines.map((engine) => (
            <tr key={engine.id} className="border-b border-line">
              <th scope="row" className="py-3 font-normal">
                <a href="/studio" className={`hover:text-link ${FOCUS_RING}`}>
                  <span className="text-faint">{`${BRAND.name}/`}</span>
                  <span className="text-fg">{engine.displayId}</span>
                </a>
              </th>
              <td className="py-3 font-mono text-xs text-muted">{engine.precision}</td>
              {isBenchmarked(engine.metrics) && engine.metrics ? (
                <>
                  <td className="py-3 text-right tabular-nums text-fg">{engine.metrics.stepsPerSec.toFixed(1)} steps/s</td>
                  <td className="py-3 text-right tabular-nums text-fg">{engine.metrics.vramGB.toFixed(1)} GB</td>
                  <td className="py-3 text-right tabular-nums text-fg">
                    {engine.metrics.quality > 0 ? `q${engine.metrics.quality}` : "-"}
                  </td>
                  <td className="py-3 text-right tabular-nums text-fg">~{typicalSeconds(engine.metrics).toFixed(1)}s</td>
                </>
              ) : (
                <td colSpan={4} className="py-3 text-right text-xs text-faint">
                  not benchmarked yet
                </td>
              )}
            </tr>
          ))}
        </tbody>
      </table>
    </div>
  );
}

/**
 * Where each video model comes from, credited: the base model's card, and the
 * distillation a mode runs, by whoever made it (docs/video-launch-prompt.md, 5.1).
 */
const VIDEO_SOURCES: Record<VideoMode["id"], { base: { label: string; url: string }[]; distillation?: { label: string; url: string; licence: string; note: string } }> = {
  quick: {
    base: [{ label: "Wan2.2-TI2V-5B", url: "https://huggingface.co/Wan-AI/Wan2.2-TI2V-5B" }],
  },
  cinema: {
    base: [
      { label: "Wan2.2-T2V-A14B", url: "https://huggingface.co/Wan-AI/Wan2.2-T2V-A14B" },
      { label: "Wan2.2-I2V-A14B", url: "https://huggingface.co/Wan-AI/Wan2.2-I2V-A14B" },
    ],
    distillation: {
      label: "Wan2.2-Lightning",
      url: "https://huggingface.co/lightx2v/Wan2.2-Lightning",
      licence: "Apache-2.0",
      note: "four steps, without classifier-free guidance",
    },
  },
};

/** A video model: what it is, where it comes from, what a clip is, and its engines -- with no numbers until they are measured. */
function VideoModel({ mode, clips }: { mode: VideoMode; clips: MediaItem[] }) {
  const sources = VIDEO_SOURCES[mode.id];
  const link = `underline underline-offset-2 hover:text-fg ${FOCUS_RING}`;
  return (
    <section aria-labelledby={`family-${mode.id}`} className="border-t border-line py-16">
      <div className="flex flex-wrap items-end justify-between gap-6">
        <div>
          <h2 id={`family-${mode.id}`} className="display text-4xl sm:text-5xl">
            {mode.model}
          </h2>
          <p className="mt-3 text-muted">
            {mode.licence}, commercial use allowed · runs {mode.label}, {formatClipUsd(microsToUsd(mode.priceMicros))} a clip
          </p>
          <p className="mt-2 text-sm text-faint">
            From{" "}
            {sources.base.map((base, index) => (
              <span key={base.url}>
                <a href={base.url} target="_blank" rel="noreferrer" className={link}>
                  {base.label}
                </a>
                {index < sources.base.length - 1 ? " and " : ""}
              </span>
            ))}{" "}
            by Wan-AI
            {sources.distillation ? (
              <>
                , distilled by{" "}
                <a href={sources.distillation.url} target="_blank" rel="noreferrer" className={link}>
                  {sources.distillation.label}
                </a>{" "}
                ({sources.distillation.licence}) to {sources.distillation.note}
              </>
            ) : null}
            .
          </p>
        </div>
        <LinkButton href="/studio?tab=video" variant="secondary">
          Make a clip <ArrowRight size={16} aria-hidden />
        </LinkButton>
      </div>

      {clips.length ? (
        <ul className="mt-10 grid gap-3 sm:grid-cols-2" aria-label={`Made with ${mode.model}`}>
          {clips.map((item) => (
            <li key={item.id} className="overflow-hidden bg-panel" style={{ aspectRatio: item.aspect.replace(":", " / ") }}>
              <MotionMedia item={item} sizes="(min-width: 640px) 50vw, 100vw" alt={item.prompts[0]} className="size-full" />
            </li>
          ))}
        </ul>
      ) : null}

      <div className="mt-10 overflow-x-auto">
        <table className="w-full min-w-[36rem] border-collapse text-left text-sm">
          <caption className="mb-3 text-left text-xs uppercase tracking-[0.14em] text-faint">Engines, measured on the serving GPU</caption>
          <thead>
            <tr className="border-b border-line text-xs text-faint">
              <th scope="col" className="py-2 font-medium">Engine</th>
              <th scope="col" className="py-2 font-medium">Clip</th>
              <th scope="col" className="py-2 text-right font-medium">Steps</th>
              <th scope="col" className="py-2 text-right font-medium">Per clip</th>
            </tr>
          </thead>
          <tbody>
            {[...new Set(Object.values(mode.variants))].map((variant) => (
              <tr key={variant} className="border-b border-line">
                <th scope="row" className="py-3 font-normal">
                  <span className="text-faint">{`${BRAND.name}/`}</span>
                  <span className="text-fg">{variant}</span>
                </th>
                <td className="py-3 tabular-nums text-muted">
                  {mode.sizes["16:9"].width} × {mode.sizes["16:9"].height}, {clipSeconds(mode).toFixed(1)} s at {mode.fps} fps
                </td>
                <td className="py-3 text-right tabular-nums text-fg">{mode.steps}</td>
                <td className="py-3 text-right text-xs text-faint">
                  {mode.provisional ? "not benchmarked yet" : `~${mode.renderSeconds} s`}
                </td>
              </tr>
            ))}
          </tbody>
        </table>
      </div>
    </section>
  );
}

/** A video model before clips are sold: what it will do and where it comes from, no price, no numbers. */
function VideoComing({ mode }: { mode: VideoMode }) {
  const sources = VIDEO_SOURCES[mode.id];
  const link = `underline underline-offset-2 hover:text-muted ${FOCUS_RING}`;
  return (
    <li className="border border-line p-6">
      <p className="flex items-baseline justify-between gap-4">
        <span className="text-lg text-fg">{mode.model}</span>
        <span className="font-mono text-xs text-faint">coming soon</span>
      </p>
      <p className="mt-3 text-sm leading-relaxed text-muted">
        Video, as the studio&rsquo;s {mode.label} mode: {mode.pitch.charAt(0).toLowerCase()}
        {mode.pitch.slice(1)} Five-second silent clips from a prompt or from an image, in 16:9 or 9:16.
      </p>
      <p className="mt-3 text-xs leading-relaxed text-faint">
        {mode.licence} · not benchmarked yet · from{" "}
        {sources.base.map((base, index) => (
          <span key={base.url}>
            <a href={base.url} target="_blank" rel="noreferrer" className={link}>
              {base.label}
            </a>
            {index < sources.base.length - 1 ? " and " : ""}
          </span>
        ))}{" "}
        by Wan-AI
        {sources.distillation ? (
          <>
            , distilled by{" "}
            <a href={sources.distillation.url} target="_blank" rel="noreferrer" className={link}>
              {sources.distillation.label}
            </a>
          </>
        ) : null}
      </p>
    </li>
  );
}
