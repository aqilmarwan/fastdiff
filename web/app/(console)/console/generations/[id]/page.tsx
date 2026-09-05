import type { Metadata } from "next";
import { ArrowLeft } from "lucide-react";
import { notFound } from "next/navigation";

import { ErrorState, LinkButton, StatusBadge, Surface } from "@/components/ui";
import { requireActor } from "@/lib/console/session";
import { getGeneration } from "@/lib/repo/generations";

export const metadata: Metadata = { title: "Generation · fastdiff console" };

/** Queued and running jobs refresh so the page settles without a manual reload. */
export const revalidate = 0;

function Field({ label, value }: { label: string; value: React.ReactNode }) {
  return (
    <div className="flex justify-between gap-4 py-2 text-sm">
      <dt className="text-muted">{label}</dt>
      <dd className="text-right font-mono text-fg tabular-nums">{value}</dd>
    </div>
  );
}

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
          <Surface className="p-4">
            <h2 className="mb-2 text-sm font-medium text-fg">Parameters</h2>
            <dl className="divide-y divide-line">
              <Field label="Variant" value={row.variantId} />
              <Field label="Steps" value={row.steps} />
              <Field label="Guidance" value={row.guidance} />
              <Field label="Seed" value={row.seed} />
              <Field label="Size" value={`${row.width}×${row.height}`} />
              {row.negativePrompt ? (
                <Field label="Negative" value={row.negativePrompt} />
              ) : null}
            </dl>
          </Surface>

          {row.metrics ? (
            <Surface className="p-4">
              <h2 className="mb-2 text-sm font-medium text-fg">Measured</h2>
              <p className="mb-2 text-xs text-faint">
                Taken server-side around the real work, not estimated.
              </p>
              <dl className="divide-y divide-line">
                <Field
                  label="Total"
                  value={`${(row.metrics.latencyMs.total / 1000).toFixed(2)}s`}
                />
                <Field
                  label="Denoise"
                  value={`${(row.metrics.latencyMs.denoise / 1000).toFixed(2)}s`}
                />
                <Field
                  label="VAE decode"
                  value={`${(row.metrics.latencyMs.vaeDecode / 1000).toFixed(2)}s`}
                />
                <Field
                  label="Cold load"
                  value={
                    row.metrics.cold
                      ? `${(row.metrics.latencyMs.coldLoad / 1000).toFixed(2)}s`
                      : "warm"
                  }
                />
                <Field
                  label="Throughput"
                  value={`${row.metrics.throughputStepsPerSec.toFixed(1)} steps/s`}
                />
                <Field label="Peak VRAM" value={`${row.metrics.vramPeakGB.toFixed(1)} GB`} />
              </dl>
            </Surface>
          ) : null}
        </div>
      </div>
    </>
  );
}
