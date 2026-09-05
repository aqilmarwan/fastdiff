"use client";

import { ImageIcon, Loader2, Play } from "lucide-react";
import Link from "next/link";
import { useEffect, useRef, useState } from "react";

import { EmptyState, StatusBadge, Surface, buttonClass } from "@/components/ui";

type Variant = {
  id: string;
  label: string;
  precision: string;
  defaultSteps: number;
  blurb: string;
};

type Generation = {
  id: string;
  status: "queued" | "running" | "succeeded" | "failed" | "canceled";
  imageUrl: string | null;
  error: string | null;
  metrics: {
    cold: boolean;
    latencyMs: { coldLoad: number; denoise: number; vaeDecode: number; total: number };
    throughputStepsPerSec: number;
    vramPeakGB: number;
  } | null;
};

const POLL_MS = 1000;
const SETTLED = ["succeeded", "failed", "canceled"];

/**
 * Runs against the real `/v1` API using the console session, not a private path.
 *
 * That is the point of putting it here: a job started in the playground is an
 * ordinary generation. It lands in your generations list, counts against your
 * quota, and fails the same way an API call would. The old public studio talked
 * to the inference service directly over SSE, which made it a nicer demo and a
 * worse answer to "why does my API call behave differently?".
 */
export function Playground() {
  const [variants, setVariants] = useState<Variant[] | null>(null);
  const [catalogError, setCatalogError] = useState<string | null>(null);

  const [prompt, setPrompt] = useState("a lighthouse at dusk, dramatic sky");
  const [variantId, setVariantId] = useState("");
  const [steps, setSteps] = useState(30);
  const [seed, setSeed] = useState(0);

  const [job, setJob] = useState<Generation | null>(null);
  const [submitting, setSubmitting] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const polling = useRef<ReturnType<typeof setTimeout> | null>(null);

  useEffect(() => {
    let alive = true;
    fetch("/v1/variants")
      .then(async (response) => {
        const body = await response.json();
        if (!response.ok) throw new Error(body.error?.message ?? "Could not load variants.");
        return body.data as Variant[];
      })
      .then((data) => {
        if (!alive) return;
        setVariants(data);
        setVariantId((current) => current || data[0]?.id || "");
        setSteps(data[0]?.defaultSteps ?? 30);
      })
      .catch((cause) => alive && setCatalogError(cause.message));
    return () => {
      alive = false;
    };
  }, []);

  // Stop polling if the component goes away mid-job.
  useEffect(() => () => { if (polling.current) clearTimeout(polling.current); }, []);

  async function poll(id: string) {
    try {
      const response = await fetch(`/v1/generations/${id}`);
      const body = (await response.json()) as Generation & { error?: { message?: string } };
      if (!response.ok) throw new Error("Lost track of the job.");

      setJob(body);
      if (!SETTLED.includes(body.status)) {
        polling.current = setTimeout(() => poll(id), POLL_MS);
      }
    } catch (cause) {
      setError(cause instanceof Error ? cause.message : "Polling failed.");
    }
  }

  async function submit(event: React.FormEvent) {
    event.preventDefault();
    setSubmitting(true);
    setError(null);
    setJob(null);
    try {
      const response = await fetch("/v1/generations", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ prompt, variantId, steps, seed }),
      });
      const body = await response.json();
      if (!response.ok) throw new Error(body.error?.message ?? "Could not queue the job.");
      setJob(body as Generation);
      poll(body.id);
    } catch (cause) {
      setError(cause instanceof Error ? cause.message : "Could not queue the job.");
    } finally {
      setSubmitting(false);
    }
  }

  const busy = submitting || (job !== null && !SETTLED.includes(job.status));

  return (
    <div className="grid gap-6 lg:grid-cols-[360px_1fr]">
      <form onSubmit={submit} className="space-y-4">
        <Surface className="space-y-4 p-4">
          <div>
            <label htmlFor="prompt" className="block text-sm text-muted">
              Prompt
            </label>
            <textarea
              id="prompt"
              value={prompt}
              onChange={(event) => setPrompt(event.target.value)}
              required
              rows={3}
              maxLength={2000}
              className="mt-1.5 w-full resize-y rounded-lg border border-line bg-ink-2 px-3 py-2 text-sm text-fg placeholder:text-faint focus:border-accent focus:outline-none"
            />
          </div>

          <div>
            <label htmlFor="variant" className="block text-sm text-muted">
              Variant
            </label>
            {catalogError ? (
              <p className="mt-1.5 text-sm text-bad">{catalogError}</p>
            ) : (
              <select
                id="variant"
                value={variantId}
                onChange={(event) => setVariantId(event.target.value)}
                disabled={!variants}
                className="mt-1.5 w-full rounded-lg border border-line bg-ink-2 px-3 py-2 text-sm text-fg focus:border-accent focus:outline-none disabled:opacity-50"
              >
                {variants ? (
                  variants.map((variant) => (
                    <option key={variant.id} value={variant.id}>
                      {variant.label}
                    </option>
                  ))
                ) : (
                  <option>Loading…</option>
                )}
              </select>
            )}
          </div>

          <div>
            <label htmlFor="steps" className="flex justify-between text-sm text-muted">
              Steps
              <span className="font-mono text-fg tabular-nums">{steps}</span>
            </label>
            <input
              id="steps"
              type="range"
              min={1}
              max={60}
              value={steps}
              onChange={(event) => setSteps(Number(event.target.value))}
              className="mt-2 w-full accent-accent"
            />
          </div>

          <div>
            <label htmlFor="seed" className="block text-sm text-muted">
              Seed <span className="text-faint">(0 picks one)</span>
            </label>
            <input
              id="seed"
              type="number"
              min={0}
              value={seed}
              onChange={(event) => setSeed(Number(event.target.value))}
              className="mt-1.5 w-full rounded-lg border border-line bg-ink-2 px-3 py-2 font-mono text-sm text-fg focus:border-accent focus:outline-none"
            />
          </div>

          <button
            type="submit"
            disabled={busy || !variantId}
            className={buttonClass({ variant: "primary", block: true })}
          >
            {busy ? (
              <>
                <Loader2 size={15} className="animate-spin" aria-hidden />
                {job?.status === "queued" ? "Queued…" : "Generating…"}
              </>
            ) : (
              <>
                <Play size={15} aria-hidden />
                Generate
              </>
            )}
          </button>
        </Surface>

        <p className="text-xs leading-relaxed text-faint">
          This runs through the same <code className="font-mono">/v1</code> endpoints your
          API key would. Jobs appear in{" "}
          <Link href="/console/generations" className="text-accent underline underline-offset-4">
            Generations
          </Link>{" "}
          and count against your monthly quota.
        </p>
      </form>

      <div>
        {error ? (
          <Surface className="border-bad/30 bg-bad/5 p-4 text-sm text-bad" role="alert">
            {error}
          </Surface>
        ) : null}

        {!job && !error ? (
          <EmptyState
            icon={<ImageIcon size={18} aria-hidden />}
            title="Nothing generated yet"
            description="Set a prompt and hit Generate. The job is queued through the public API, so you will see exactly what an API consumer sees."
          />
        ) : null}

        {job ? (
          <Surface className="overflow-hidden">
            <div className="flex items-center justify-between border-b border-line px-4 py-3">
              <span className="font-mono text-xs text-faint">{job.id}</span>
              <StatusBadge status={job.status} />
            </div>

            {job.status === "succeeded" && job.imageUrl ? (
              /* Base64 data URL, so there is nothing for the optimizer to fetch. */
              // eslint-disable-next-line @next/next/no-img-element
              <img src={job.imageUrl} alt={prompt} className="w-full" />
            ) : job.status === "failed" ? (
              <p className="p-6 text-sm text-bad">{job.error ?? "The backend did not say why."}</p>
            ) : (
              <div className="grid aspect-square place-items-center text-center" aria-busy="true">
                <div>
                  <Loader2 size={22} className="mx-auto mb-3 animate-spin text-accent" aria-hidden />
                  <p className="text-sm text-fg">
                    {job.status === "queued" ? "Waiting for the GPU" : "Rendering"}
                  </p>
                  <p className="mt-1 max-w-xs px-6 text-xs text-muted">
                    Generations run one at a time on a single warm GPU.
                  </p>
                </div>
              </div>
            )}

            {job.metrics ? (
              <dl className="grid grid-cols-2 gap-x-6 border-t border-line p-4 text-sm sm:grid-cols-4">
                {[
                  ["Total", `${(job.metrics.latencyMs.total / 1000).toFixed(2)}s`],
                  ["Denoise", `${(job.metrics.latencyMs.denoise / 1000).toFixed(2)}s`],
                  ["Throughput", `${job.metrics.throughputStepsPerSec.toFixed(1)}/s`],
                  ["Peak VRAM", `${job.metrics.vramPeakGB.toFixed(1)} GB`],
                ].map(([label, value]) => (
                  <div key={label}>
                    <dt className="text-xs text-faint">{label}</dt>
                    <dd className="font-mono text-fg tabular-nums">{value}</dd>
                  </div>
                ))}
              </dl>
            ) : null}
          </Surface>
        ) : null}
      </div>
    </div>
  );
}
