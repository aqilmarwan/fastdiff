import type { Metadata } from "next";
import { ArrowRight } from "lucide-react";

import { FeedTile } from "@/components/media";
import { Container } from "@/components/site/Container";
import { FOCUS_RING, LinkButton } from "@/components/ui";
import { fetchSellableVariants } from "@/lib/api/sellable";
import type { InferenceVariant } from "@/lib/api/inference";
import { BRAND } from "@/lib/brand";
import { FALLBACK_VARIANTS } from "@/lib/catalog";
import { CATEGORIES, allMedia, type MediaItem } from "@/lib/media";
import { ANNOUNCED, galleryModels, isBenchmarked, typicalSeconds, type GalleryModel } from "@/lib/models";
import { MODES } from "@/lib/pricing/config";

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

/** The feed's own tabs: a model's reel shows what it makes, not the comparison pairs or the per-mode set. */
const FEED = new Set<string>(CATEGORIES.map((category) => category.id));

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
        const reel = model
          ? media.filter((item) => item.model === model && item.kind === "still" && FEED.has(item.category)).slice(0, 8)
          : [];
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

            {reel.length ? (
              <ul className="mt-10 grid grid-cols-2 gap-3 md:grid-cols-4" aria-label={`Made with ${family}`}>
                {reel.map((item) => (
                  <li key={item.id}>
                    <FeedTile item={item} />
                  </li>
                ))}
              </ul>
            ) : null}

            <EngineTable engines={engines} />
          </section>
        );
      })}

      <section aria-labelledby="announced" className="border-t border-line py-16">
        <h2 id="announced" className="display text-4xl">
          Coming next
        </h2>
        <ul className="mt-8 grid gap-4 md:grid-cols-2">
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
