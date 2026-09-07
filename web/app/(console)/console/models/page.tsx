import type { Metadata } from "next";
import { ArrowRight } from "lucide-react";

import {
  ErrorState,
  LinkButton,
  Metric,
  PrecisionBadge,
  Surface,
  PageHeader,
} from "@/components/ui";
import { fetchVariants, type InferenceVariant } from "@/lib/api/inference";
import { precisionOf } from "@/lib/precision";
import { servable } from "@/lib/models";

export const metadata: Metadata = { title: "Models · fastdiff console" };

/** The catalog only changes when the inference service redeploys. */
export const revalidate = 300;

/**
 * The coloured left rule, keyed off precision.
 *
 * Written as complete literal strings. Tailwind scans source for whole class
 * names, so `border-l-${precision}` compiles to nothing at all -- no error, no
 * warning, just an uncoloured card. tests/design-system.test.ts guards this.
 */
const RULE: Record<string, string> = {
  fp16: "border-l-fp16",
  int8: "border-l-int8",
  fp8: "border-l-fp8",
};

function ModelCard({ variant }: { variant: InferenceVariant }) {
  const precision = precisionOf(variant.id);
  const ready = servable(variant);
  const rule = precision ? RULE[precision] : "border-l-line-strong";

  return (
    <Surface
      as="article"
      className={`flex flex-col border-l-2 p-5 ${rule} ${ready ? "" : "opacity-60"}`}
    >
      <div className="flex flex-wrap items-start justify-between gap-3">
        <div>
          <h2 className="text-base text-fg">{variant.label}</h2>
          <p className="mt-0.5 font-mono text-xs text-faint">{variant.id}</p>
        </div>
        <PrecisionBadge precision={variant.precision} />
      </div>

      <p className="mt-3 text-sm leading-relaxed text-muted">{variant.blurb}</p>

      {/* The three numbers you actually choose on. Everything else is detail. */}
      <dl className="mt-5 grid grid-cols-3 gap-4">
        <Metric label="Throughput" value={`${variant.stepsPerSec.toFixed(1)}/s`} />
        <Metric label="Peak VRAM" value={`${variant.vramGB.toFixed(1)} GB`} />
        <Metric label="Quality" value={`${variant.quality}`} />
      </dl>

      <p className="mt-5 text-xs leading-relaxed text-faint">
        {variant.base} · {variant.sizeGB.toFixed(1)} GB on disk · {variant.defaultSteps} steps
        by default · {variant.licence}
      </p>

      {/* mt-auto pins the action to the bottom, so cards of differing blurb
          length still line their buttons up across the grid. */}
      <div className="mt-auto pt-5">
        {ready ? (
          <LinkButton
            href={`/console/playground?variant=${encodeURIComponent(variant.id)}`}
            variant="secondary"
            size="sm"
          >
            Open in playground
            <ArrowRight size={15} aria-hidden />
          </LinkButton>
        ) : (
          <p className="text-xs text-faint">
            Engine bundle not on the serving volume yet, so this variant cannot run.
          </p>
        )}
      </div>
    </Surface>
  );
}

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
          <ModelCard key={variant.id} variant={variant} />
        ))}
      </div>
    </>
  );
}
