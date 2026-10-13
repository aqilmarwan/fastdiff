import type { Metadata } from "next";

import { ModelCard } from "@/components/models/ModelCard";
import { Container } from "@/components/site/Container";
import { fetchSellableVariants } from "@/lib/api/sellable";
import type { InferenceVariant } from "@/lib/api/inference";
import { FALLBACK_VARIANTS } from "@/lib/catalog";
import { ANNOUNCED, galleryModels } from "@/lib/models";

export const metadata: Metadata = {
  title: "Models",
  description: "The engines behind the studio: measured throughput and memory, and the licence each one ships under.",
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

/**
 * The engines, for whoever wants the details under the modes (translate, then
 * reveal). Creators pick a mode in the studio; this is where the numbers it is
 * built on live.
 */
export default async function ModelsPage() {
  const catalog = await variants();
  const models = [...galleryModels([...catalog].sort((a, b) => b.stepsPerSec - a.stepsPerSec)), ...ANNOUNCED];

  return (
    <Container>
      <div className="pt-20 pb-12 sm:pt-28">
        <h1 className="display max-w-3xl text-5xl sm:text-7xl">The engines.</h1>
        <p className="mt-6 max-w-2xl text-lg text-muted">
          Throughput and peak memory measured on the serving GPU, not estimated. Every engine here is licensed for
          commercial use; the studio&apos;s modes run on them.
        </p>
      </div>
      <div className="grid gap-4 sm:grid-cols-2 lg:grid-cols-3">
        {models.map((model) => (
          <ModelCard key={model.id} model={model} href={model.status === "announced" ? "/docs" : "/studio"} />
        ))}
      </div>
    </Container>
  );
}
