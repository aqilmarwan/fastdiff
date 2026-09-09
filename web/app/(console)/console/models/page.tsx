import type { Metadata } from "next";
import { ModelCard } from "@/components/models/ModelCard";
import { ErrorState, PageHeader } from "@/components/ui";
import { fetchVariants, type InferenceVariant } from "@/lib/api/inference";
import { ANNOUNCED, galleryModels, servable } from "@/lib/models";

export const metadata: Metadata = { title: "Models · fastdiff console" };

/** The catalog only changes when the inference service redeploys. */
export const revalidate = 300;

export default async function ModelsPage() {
  let catalog: InferenceVariant[];
  try {
    catalog = await fetchVariants();
  } catch {
    return (
      <>
        <PageHeader title="Models" description="Every engine the service can serve." />
        <ErrorState
          title="Catalog unavailable"
          description="The inference service did not answer. The models list comes straight from it, so there is nothing to show until it is reachable."
        />
      </>
    );
  }

  // Ready engines first, then fastest first -- the page should open on
  // something you can actually run.
  const sorted = [...catalog].sort((a, b) => {
    const ready = Number(servable(b)) - Number(servable(a));
    return ready !== 0 ? ready : b.stepsPerSec - a.stepsPerSec;
  });
  // Count what the page actually shows: the quantised engines. The reference
  // FP16/BF16 builds are archived, so including them would report a total
  // nobody can see.
  const shown = galleryModels(sorted);
  const ready = shown.filter(servable).length;

  return (
    <>
      <PageHeader
        title="Models"
        description={`${ready} of ${shown.length} quantised engines are ready to serve. The FP16 and BF16 reference builds are archived: they exist to measure these against, not to serve.`}
      />
      <div className="grid gap-4 sm:grid-cols-2 lg:grid-cols-3 xl:grid-cols-4">
        {[...shown, ...ANNOUNCED].map((model) => (
          <ModelCard
            key={model.id}
            model={model}
            showAvailability
            href={
              model.status === "announced"
                ? "/docs"
                : `/console/playground?variant=${encodeURIComponent(model.id)}`
            }
          />
        ))}
      </div>
    </>
  );
}
