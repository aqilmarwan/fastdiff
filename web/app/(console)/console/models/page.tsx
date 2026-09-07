import type { Metadata } from "next";
import { ArrowRight } from "lucide-react";

import { ModelCard } from "@/components/models/ModelCard";
import { ErrorState, LinkButton, PageHeader } from "@/components/ui";
import { fetchVariants, type InferenceVariant } from "@/lib/api/inference";
import { servable } from "@/lib/models";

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
  const ready = sorted.filter(servable).length;

  return (
    <>
      <PageHeader
        title="Models"
        description={`${ready} of ${catalog.length} engines are ready to serve. Every one is SDXL at 1024×1024; they differ in the precision the weights are quantised to.`}
      />
      <div className="grid gap-4 lg:grid-cols-2">
        {sorted.map((variant) => (
          <ModelCard
            key={variant.id}
            variant={variant}
            showAvailability
            action={
              <LinkButton
                href={`/console/playground?variant=${encodeURIComponent(variant.id)}`}
                variant="secondary"
                size="sm"
              >
                Open in playground
                <ArrowRight size={15} aria-hidden />
              </LinkButton>
            }
          />
        ))}
      </div>
    </>
  );
}
