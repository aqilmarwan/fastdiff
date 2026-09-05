import type { Metadata } from "next";
import { ArrowLeft } from "lucide-react";
import { notFound } from "next/navigation";

import { ErrorState, LinkButton, Panel, Row, StatusBadge, Surface } from "@/components/ui";
import { requireActor } from "@/lib/console/session";
import { getGeneration } from "@/lib/repo/generations";

export const metadata: Metadata = { title: "Generation · fastdiff console" };

/** Queued and running jobs refresh so the page settles without a manual reload. */
export const revalidate = 0;

export default async function GenerationDetailPage({
  params,
}: {
  params: Promise<{ id: string }>;
}) {
  const { id } = await params;
  const actor = await requireActor();
  const row = await getGeneration(actor, id);

  // Scoped fetch, so another user's id is indistinguishable from a missing one.
  if (!row) notFound();

  const pending = row.status === "queued" || row.status === "running";

  return (
    <>
      <LinkButton
        href="/console/generations"
        variant="ghost"
        size="sm"
        className="mb-6 -ml-3"
      >
        <ArrowLeft size={15} aria-hidden />
        Generations
      </LinkButton>

      <div className="mb-6 flex flex-wrap items-start justify-between gap-4">
        <div className="min-w-0">
          <h1 className="text-2xl tracking-tight text-fg">{row.prompt}</h1>
          <p className="mt-1 font-mono text-xs text-faint">{row.id}</p>
        </div>
        <StatusBadge status={row.status} />
      </div>

      <div className="grid gap-6 lg:grid-cols-[1.2fr_1fr]">
        <div>
          {row.status === "succeeded" && row.imageUrl ? (
            /* A base64 data URL, so there is nothing for the optimizer to fetch. */
            /* alt="" on purpose. The prompt is the only description this image
               has, and it is already the <h1> directly above -- repeating it
               here makes a screen reader announce the same unbounded free text
               twice in a row. An image whose description is adjacent in the
               text is decorative in the accessibility sense. */
            // eslint-disable-next-line @next/next/no-img-element
            <img
              src={row.imageUrl}
              alt=""
              className="w-full rounded-lg border border-line"
            />
          ) : row.status === "failed" ? (
            <ErrorState
              title="Generation failed"
              description={row.error ?? "The backend did not say why."}
            />
          ) : pending ? (
            <Surface
              className="grid aspect-square place-items-center text-center"
              aria-busy="true"
            >
              <div>
                <div className="mx-auto mb-3 size-6 animate-spin rounded-full border-2 border-line-strong border-t-accent" />
                <p className="text-sm text-fg">
                  {row.status === "queued" ? "Waiting for the GPU" : "Rendering"}
                </p>
                <p className="mt-1 max-w-xs text-xs text-muted">
                  Generations run one at a time on a single warm GPU. Refresh to check
                  progress.
                </p>
              </div>
            </Surface>
          ) : (
            <Surface className="grid aspect-square place-items-center">
              <p className="text-sm text-muted">Canceled before it ran.</p>
            </Surface>
          )}
        </div>

        <div className="space-y-6">
          <Panel title="Parameters">
            <dl className="divide-y divide-line">
              <Row mono label="Variant" value={row.variantId} />
              <Row mono label="Steps" value={row.steps} />
              <Row mono label="Guidance" value={row.guidance} />
              <Row mono label="Seed" value={row.seed} />
              <Row mono label="Size" value={`${row.width}×${row.height}`} />
              {row.negativePrompt ? (
                <Row mono label="Negative" value={row.negativePrompt} />
              ) : null}
            </dl>
          </Panel>

          {row.metrics ? (
            <Panel
              title="Measured"
              hint="Taken server-side around the real work, not estimated."
            >
              <dl className="divide-y divide-line">
                <Row
                  mono
                  label="Total"
                  value={`${(row.metrics.latencyMs.total / 1000).toFixed(2)}s`}
                />
                <Row
                  mono
                  label="Denoise"
                  value={`${(row.metrics.latencyMs.denoise / 1000).toFixed(2)}s`}
                />
                <Row
                  mono
                  label="VAE decode"
                  value={`${(row.metrics.latencyMs.vaeDecode / 1000).toFixed(2)}s`}
                />
                <Row
                  mono
                  label="Cold load"
                  value={
                    row.metrics.cold
                      ? `${(row.metrics.latencyMs.coldLoad / 1000).toFixed(2)}s`
                      : "warm"
                  }
                />
                <Row
                  mono
                  label="Throughput"
                  value={`${row.metrics.throughputStepsPerSec.toFixed(1)} steps/s`}
                />
                <Row mono label="Peak VRAM" value={`${row.metrics.vramPeakGB.toFixed(1)} GB`} />
              </dl>
            </Panel>
          ) : null}
        </div>
      </div>
    </>
  );
}
