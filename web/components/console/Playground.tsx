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
/**
 * Output sizes, and which the deployed engines can actually serve.
 *
 * The API accepts any width and height from 256 to 1024, but a TensorRT engine
 * is built against a fixed shape profile, and these were built for 1024x1024
 * only. Every other size fails inside the GPU with a tensor mismatch -- probed
 * against the live endpoint, 1024x768, 768x1024, 768x768, 896x896, 640x640 and
 * 512x512 all fail, and the numbers in the error track the latent grid (a 512
 * request reports 64 against the engine's 128).
 *
 * So the unavailable sizes are listed and disabled rather than hidden. Free
 * width and height inputs would let you queue a job that burns quota, occupies
 * the GPU and fails, and hiding them would leave you wondering why an API that
 * documents 256..1024 only ever does one size. Disabled options say what the
 * ceiling is and why.
 *
 * When an engine is rebuilt with more profiles, flip `available` here -- that is
 * the only change this file needs.
 */
const SIZES: { value: string; label: string; available: boolean }[] = [
  { value: "1024x1024", label: "1024 × 1024 · square", available: true },
  { value: "1024x768", label: "1024 × 768 · landscape", available: false },
  { value: "768x1024", label: "768 × 1024 · portrait", available: false },
  { value: "768x768", label: "768 × 768 · square", available: false },
  { value: "512x512", label: "512 × 512 · square", available: false },
];

const DEFAULT_SIZE = SIZES.find((size) => size.available)!.value;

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
export function Playground({ initialVariantId }: { initialVariantId?: string }) {
  const [variants, setVariants] = useState<Variant[] | null>(null);
  const [catalogError, setCatalogError] = useState<string | null>(null);

  const [prompt, setPrompt] = useState("a lighthouse at dusk, dramatic sky");
  const [negativePrompt, setNegativePrompt] = useState("");
  const [variantId, setVariantId] = useState(initialVariantId ?? "");
  const [size, setSize] = useState(DEFAULT_SIZE);
  const [steps, setSteps] = useState(30);
  const [guidance, setGuidance] = useState(6.5);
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
        // A ?variant= from the models page wins, but only if the catalog still
        // serves it -- the id arrives in a URL anyone can edit, and a <select>
        // whose value matches no <option> renders blank and submits nothing.
        setVariantId((current) => {
          const known = data.some((variant) => variant.id === current);
          return known ? current : data[0]?.id ?? "";
        });
        const chosen = data.find((variant) => variant.id === initialVariantId) ?? data[0];
        setSteps(chosen?.defaultSteps ?? 30);
      })
      .catch((cause) => alive && setCatalogError(cause.message));
    return () => {
      alive = false;
    };
  }, [initialVariantId]);

  // Stop polling if the component goes away mid-job.
  useEffect(() => () => { if (polling.current) clearTimeout(polling.current); }, []);

  /**
   * Polls a generation job's status until it reaches a settled state.
   * Fetches the job from the API and schedules the next poll if still in progress.
   */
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

  /**
   * Handles form submission to create a new generation.
   * Queues a job with the prompt, negative prompt, guidance, dimensions and other
   * parameters, then starts polling for results.
   */
  async function submit(event: React.FormEvent) {
    event.preventDefault();
    setSubmitting(true);
    setError(null);
    setJob(null);
    try {
      const [width, height] = size.split("x").map(Number);
      const response = await fetch("/v1/generations", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          prompt,
          negativePrompt,
          variantId,
          steps,
          guidance,
          seed,
          width,
          height,
        }),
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

          <Field label="Negative prompt" hint="What to steer away from. Optional.">
            {(control) => (
              <Textarea
                {...control}
                value={negativePrompt}
                onChange={(event) => setNegativePrompt(event.target.value)}
                rows={2}
                maxLength={2000}
                placeholder="blurry, low quality, watermark"
              />
            )}
          </Field>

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
                  // The field's error already says why; the control must not keep
                  // claiming it is still loading something that has failed.
                  <option>{catalogError ? "Unavailable" : "Loading…"}</option>
                )}
              </Select>
            )}
          </Field>

          <Field
            label="Size"
            hint="These engines are built for a fixed 1024 × 1024 shape. Other sizes need an engine rebuilt with a matching profile."
          >
            {(control) => (
              <Select
                {...control}
                value={size}
                onChange={(event) => setSize(event.target.value)}
              >
                {SIZES.map((option) => (
                  <option
                    key={option.value}
                    value={option.value}
                    disabled={!option.available}
                  >
                    {option.available ? option.label : `${option.label} (engine not built)`}
                  </option>
                ))}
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

          <Field
            label="Guidance"
            hint="How literally to follow the prompt. Lower gives the model more freedom."
            aside={
              <span className="font-mono text-sm text-fg tabular-nums">
                {guidance.toFixed(1)}
              </span>
            }
          >
            {(control) => (
              <Range
                {...control}
                min={0}
                max={20}
                step={0.5}
                value={guidance}
                onChange={(event) => setGuidance(Number(event.target.value))}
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
                  <Loader2 size={22} className="mx-auto mb-3 animate-spin text-link" aria-hidden />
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
