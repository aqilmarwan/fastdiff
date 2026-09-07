"use client";

import { ImageIcon, Loader2, Play } from "lucide-react";
import { useEffect, useRef, useState } from "react";

import {
  Button,
  EmptyState,
  Field,
  Input,
  Metric,
  Range,
  Select,
  StatusBadge,
  Surface,
  TextLink,
  Textarea,
  buttonClass,
} from "@/components/ui";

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
 * Starting points, not a gallery.
 *
 * The blank-textarea problem is real here: this page exists to show what the
 * engines do, and "think of a prompt" is a poor first step when you came to
 * measure throughput. Six is enough to cover the ground -- landscape, macro,
 * portrait, architecture, still life, night -- without becoming a menu to read.
 *
 * The chips show a one-word label rather than the prompt itself: the form column
 * is 360px, and six full prompts would be a wall of text above the control they
 * fill in. The full text goes in aria-label so it is not sighted-only, and it
 * appears in the textarea the instant you click, which is the real feedback.
 *
 * Each prompt names a subject and a lighting or lens treatment, because that is
 * what separates an SDXL prompt that renders well from one that renders mush --
 * and a playground whose examples produce mush teaches the wrong lesson about
 * the engines.
 */
const EXAMPLES: { label: string; prompt: string }[] = [
  { label: "Lighthouse", prompt: "a lighthouse at dusk, dramatic sky, long exposure" },
  { label: "Wafer", prompt: "a silicon wafer under a microscope, macro, iridescent diffraction" },
  { label: "Snow leopard", prompt: "a snow leopard in falling snow, telephoto, shallow depth of field" },
  { label: "Library", prompt: "a brutalist concrete library at dawn, fog, wide angle, soft light" },
  { label: "Still life", prompt: "still life with citrus and cut glass, studio lighting, film grain" },
  { label: "Night market", prompt: "a rain-slicked night market, neon reflections, 35mm, bokeh" },
];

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

  const selected = variants?.find((variant) => variant.id === variantId);
  const busy = submitting || (job !== null && !SETTLED.includes(job.status));

  return (
    <div className="grid gap-6 lg:grid-cols-[360px_1fr]">
      <form onSubmit={submit} className="space-y-4">
        <Surface className="space-y-4 p-4">
          <Field label="Prompt">
            {(control) => (
              <Textarea
                {...control}
                value={prompt}
                onChange={(event) => setPrompt(event.target.value)}
                required
                rows={3}
                maxLength={2000}
              />
            )}
          </Field>

          <div>
            <p id="examples-label" className="text-xs text-faint">
              Or start from one of these
            </p>
            {/* A list, so a screen reader announces how many there are before
                reading six buttons. type="button" is load-bearing: these sit
                inside the form, and a button with no type defaults to submit,
                so clicking a suggestion would fire a generation. */}
            <ul aria-labelledby="examples-label" className="mt-2 flex flex-wrap gap-1.5">
              {EXAMPLES.map((example) => (
                <li key={example.label}>
                  <Button
                    type="button"
                    size="sm"
                    aria-label={`Use example prompt: ${example.prompt}`}
                    onClick={() => setPrompt(example.prompt)}
                  >
                    {example.label}
                  </Button>
                </li>
              ))}
            </ul>
          </div>

          <Field
            label="Variant"
            error={catalogError}
            hint={selected ? selected.blurb : undefined}
          >
            {(control) => (
              <Select
                {...control}
                value={variantId}
                onChange={(event) => setVariantId(event.target.value)}
                disabled={!variants}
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
              </Select>
            )}
          </Field>

          <Field
            label="Steps"
            aside={<span className="font-mono text-sm text-fg tabular-nums">{steps}</span>}
          >
            {(control) => (
              <Range
                {...control}
                min={1}
                max={60}
                value={steps}
                onChange={(event) => setSteps(Number(event.target.value))}
              />
            )}
          </Field>

          <Field label="Seed" hint="0 picks one for you">
            {(control) => (
              <Input
                {...control}
                type="number"
                min={0}
                value={seed}
                onChange={(event) => setSeed(Number(event.target.value))}
                className="font-mono"
              />
            )}
          </Field>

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
          <TextLink href="/console/generations">Generations</TextLink>{" "}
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
              /* alt="" for the same reason as the generation detail page: the
                 prompt is right there in the textarea that produced it, so
                 echoing it into alt announces the same text twice. */
              // eslint-disable-next-line @next/next/no-img-element
              <img src={job.imageUrl} alt="" className="w-full" />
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
              <dl className="grid grid-cols-2 gap-x-6 gap-y-3 border-t border-line p-4 sm:grid-cols-4">
                {[
                  ["Total", `${(job.metrics.latencyMs.total / 1000).toFixed(2)}s`],
                  ["Denoise", `${(job.metrics.latencyMs.denoise / 1000).toFixed(2)}s`],
                  ["Throughput", `${job.metrics.throughputStepsPerSec.toFixed(1)}/s`],
                  ["Peak VRAM", `${job.metrics.vramPeakGB.toFixed(1)} GB`],
                ].map(([label, value]) => (
                  <Metric key={label} size="sm" label={label} value={value} />
                ))}
              </dl>
            ) : null}
          </Surface>
        ) : null}
      </div>
    </div>
  );
}
