import type { Metadata } from "next";
import { Clapperboard, Download, Sparkles } from "lucide-react";
import { notFound, redirect } from "next/navigation";

import { CopyAsCode } from "@/components/studio/CopyAsCode";
import type { Job } from "@/components/studio/useStudio";
import { FOCUS_RING, LinkButton, Receipt, TextLink } from "@/components/ui";
import { serializeGeneration } from "@/lib/api/serialize";
import { auth } from "@/lib/auth";
import { savingForImage } from "@/lib/pricing/compare";
import { microsToUsd, modeById } from "@/lib/pricing/config";
import { formatSeconds } from "@/lib/pricing/format";
import type { Actor } from "@/lib/repo/actor";
import { getGeneration } from "@/lib/repo/generations";
import { settleIfOverdue } from "@/lib/video/reconcile";
import { videoAllowed } from "@/lib/video/service";

import { ClipDetail } from "./ClipDetail";

export const metadata: Metadata = { title: "Library" };

/** One image or clip: full size, its receipt, and the ways to use it or make more like it. */
export default async function LibraryImagePage({ params }: { params: Promise<{ id: string }> }) {
  const session = await auth();
  const { id } = await params;
  if (!session?.user?.id) redirect(`/signin?callbackUrl=${encodeURIComponent(`/library/${id}`)}`);
  const actor: Actor = { userId: session.user.id, apiKeyId: null, via: "session" };

  let job = await getGeneration(actor, id).catch(() => null);
  // Another owner's id and a missing one look the same, as everywhere.
  if (!job) notFound();
  if (job.kind === "video") {
    // A clip past its deadline is settled on sight, as when the studio polls it.
    if (await settleIfOverdue(job)) job = (await getGeneration(actor, id))!;
    return <ClipDetail clip={job} />;
  }
  const canAnimate = job.status === "succeeded" && (await videoAllowed(actor));

  const mode = job.mode ? modeById(job.mode) : undefined;
  const succeeded = job.status === "succeeded";
  const again = `/studio?${new URLSearchParams({ prompt: job.prompt })}`;

  return (
    <div className="mx-auto grid max-w-6xl gap-10 px-5 py-12 lg:grid-cols-[1fr_24rem]">
      <div>
        <TextLink href="/library">Library</TextLink>
        <div className="mt-4 bg-panel">
          {succeeded ? (
            // eslint-disable-next-line @next/next/no-img-element
            <img src={`/api/images/${job.id}`} alt={job.prompt} width={1024} height={1024} className="w-full" />
          ) : (
            <p className="grid aspect-square place-items-center p-8 text-center text-muted">
              {job.status === "failed"
                ? `This one did not render${job.priceMicros > 0 ? ", and was refunded in full" : ""}.`
                : job.status === "canceled"
                  ? "Canceled before it rendered."
                  : "Still rendering. Refresh in a moment."}
            </p>
          )}
        </div>
        <p className="mt-5 text-lg text-fg">{job.prompt}</p>
        {job.negativePrompt ? <p className="mt-1 text-sm text-muted">Avoiding: {job.negativePrompt}</p> : null}
      </div>

      <aside className="space-y-6">
        <div className="grid grid-cols-2 gap-2">
          {succeeded ? (
            <a
              href={`/api/images/${job.id}?download=1`}
              className={`inline-flex items-center justify-center gap-2 border border-line px-3 py-2.5 text-sm text-fg hover:border-line-strong hover:bg-panel-2 ${FOCUS_RING}`}
            >
              <Download size={15} aria-hidden /> Download
            </a>
          ) : (
            <span />
          )}
          <LinkButton href={again} variant="primary">
            <Sparkles size={15} aria-hidden /> Make more
          </LinkButton>
          {canAnimate ? (
            <LinkButton href={`/studio?${new URLSearchParams({ tab: "video", image: job.id })}`} variant="secondary" className="col-span-2">
              <Clapperboard size={15} aria-hidden /> Animate
            </LinkButton>
          ) : null}
        </div>

        <Receipt
          paidUsd={microsToUsd(job.priceMicros)}
          seconds={(job.metrics?.latencyMs.total ?? 0) / 1000}
          images={1}
          saving={savingForImage(job.mode, job.steps, job.priceMicros)}
          lines={[{ label: "Mode", value: mode?.label ?? "Custom" }]}
          note={job.priceMicros === 0 ? "Made with a free image." : undefined}
        />

        <details className="border-t border-line pt-4 text-sm">
          <summary className={`cursor-pointer text-muted hover:text-fg ${FOCUS_RING}`}>Details</summary>
          <dl className="mt-3 space-y-1.5 text-xs">
            {[
              ["Engine", job.variantId],
              ["Steps", String(job.steps)],
              ["Seed", String(job.seed)],
              ["Prompt strength", job.guidance.toFixed(1)],
              ["Made", job.createdAt.toISOString().replace("T", " ").slice(0, 16) + " UTC"],
              ["Rendering", job.metrics ? formatSeconds(job.metrics.latencyMs.total / 1000) : "n/a"],
              ["Peak VRAM", job.metrics ? `${job.metrics.vramPeakGB.toFixed(1)} GB` : "n/a"],
            ].map(([label, value]) => (
              <div key={label} className="flex justify-between gap-4">
                <dt className="text-faint">{label}</dt>
                <dd className="font-mono tabular-nums text-fg">{value}</dd>
              </div>
            ))}
          </dl>
        </details>

        <div>
          <p className="mb-2 text-xs font-medium uppercase tracking-[0.12em] text-faint">Make it with the API</p>
          <CopyAsCode job={serializeGeneration(job) as Job} variantId={job.variantId} />
        </div>
      </aside>
    </div>
  );
}
