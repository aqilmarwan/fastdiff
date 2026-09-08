import type { Metadata } from "next";
import { ArrowRight } from "lucide-react";

import { CodeBlock } from "@/components/docs/CodeBlock";
import { ModelCard } from "@/components/models/ModelCard";
import { Container } from "@/components/site/Container";
import { LinkButton, PrecisionBadge, TextLink } from "@/components/ui";
import { fetchVariants, type InferenceVariant } from "@/lib/api/inference";
import { FALLBACK_VARIANTS } from "@/lib/catalog";
import { ANNOUNCED, toGallery } from "@/lib/models";

export const metadata: Metadata = {
  title: "fastdiff — SDXL image generation API with measured metrics",
  description:
    "Generate images from prompts with SDXL running as prebuilt TensorRT engines, and get back the server-measured latency, throughput and VRAM behind every run.",
};

/** The catalog changes only on redeploy of the inference service. */
export const revalidate = 300;

const QUICKSTART = `curl -X POST https://fastdiff.vercel.app/v1/generations \\
  -H "Authorization: Bearer $FASTDIFF_API_KEY" \\
  -d '{ "prompt": "a lighthouse at dusk", "variantId": "fp16-base" }'`;

const RESPONSE = `{
  "status": "succeeded",
  "imageUrl": "data:image/png;base64,…",
  "metrics": {
    "latencyMs": { "denoise": 2640, "total": 2930 },
    "throughputStepsPerSec": 11.4,
    "vramPeakGB": 18.4
  }
}`;

/**
 * Live catalog. Hidden entirely when the inference service is unreachable -- a
 * page claiming engines that aren't serving is worse than one that says nothing.
 */
/**
 * The catalog, live when possible and static when not.
 *
 * This page used to render nothing where the models should be whenever the
 * inference service was unreachable, which includes every moment the GPU is
 * scaled down or stopped. That is the wrong tradeoff for the first thing anyone
 * sees: the catalog only changes when the service redeploys, so a snapshot is
 * perfectly good content and the page should never be empty because a GPU is
 * asleep.
 *
 * Every variant is shown, including ones whose engine bundle is not currently
 * on the serving volume. Which engines happen to be warm is an operational
 * detail, and the landing page is a shop window, not a status board.
 */
async function variants(): Promise<InferenceVariant[]> {
  try {
    return await fetchVariants();
  } catch {
    return FALLBACK_VARIANTS;
  }
}

/**
 * One column, generous gaps, no frames.
 *
 * Sections are separated by space rather than cards. The only rule on the page
 * is the hairline under each section heading, which carries structure; the
 * bordered `.card` this used to use was decoration competing with the content.
 */
function Section({ title, children }: { title?: string; children: React.ReactNode }) {
  return (
    <section className="pt-section">
      {title ? (
        <h2 className="mb-8 border-b border-line pb-4 text-sm text-muted">{title}</h2>
      ) : null}
      {children}
    </section>
  );
}

export default async function LandingPage() {
  const catalog = await variants();
  const fastest = catalog?.reduce((a, b) => (b.stepsPerSec > a.stepsPerSec ? b : a));
  const slowest = catalog?.reduce((a, b) => (b.stepsPerSec < a.stepsPerSec ? b : a));

  return (
    <>
      {/*
        overflow-hidden is mandatory: the band is full-bleed and absolutely
        positioned, and without it the page scrolls sideways at every width.
        `relative` on the content wrapper is equally mandatory, or the h1 paints
        underneath the band. Neither mistake throws -- they just look like
        somebody else's bug.

        No negative z-index here. .app-backdrop is already `fixed; z-index: -1`
        in the body's stacking context, and competing with it means reasoning
        about two stacking contexts at once. `absolute inset-0` on the band plus
        `relative` on the content is one rule that cannot go wrong.

        No offset for the nav either: .glass is sticky, so it occupies normal
        flow and the band already begins below it.
      */}
      <section className="relative overflow-hidden">
        <div aria-hidden className="hero-wafer" />
        <Container>
          <div className="relative pt-24 pb-4 sm:pt-36">
            <h1 className="max-w-3xl text-4xl text-fg sm:text-6xl">
              Inference you can measure
            </h1>
            <p className="mt-6 max-w-xl text-lg leading-relaxed text-muted">
              SDXL on prebuilt TensorRT engines. Every response carries the latency
              breakdown, throughput and peak VRAM measured around the real work.
            </p>

            <div className="mt-10 flex flex-wrap items-center gap-6">
              <LinkButton href="/signin" variant="primary" size="lg">
                Start building
                <ArrowRight size={16} aria-hidden />
              </LinkButton>
              <TextLink href="/docs">Read the docs</TextLink>
            </div>

            {/* The rest of the five-second read: three precisions, and the top
                number they buy. Hidden when the catalog is unreachable, for the
                same reason the engines table is. */}
            {fastest ? (
              <p className="mt-10 flex flex-wrap items-center gap-2 text-sm text-muted">
                <PrecisionBadge precision="fp16" />
                <PrecisionBadge precision="int8" />
                <PrecisionBadge precision="fp8" />
                <span className="ml-1">
                  up to{" "}
                  <span className="font-mono tabular-nums text-fg">
                    {fastest.stepsPerSec.toFixed(1)} steps/s
                  </span>
                </span>
              </p>
            ) : null}
          </div>
        </Container>
      </section>

      <Container>

      {/* Stacked, not a two-column grid. At 64rem each column got about 30rem,
          so both <pre> blocks scrolled sideways and the reader got two truncated
          things instead of one legible one. Vertically they also read in the
          order you actually make the calls. */}
      <Section title="Two calls">
        <CodeBlock label="POST /v1/generations" code={QUICKSTART} />
        <p className="my-6 max-w-xl text-sm leading-relaxed text-muted">
          You get a job id straight away. One warm GPU serves one request at a time,
          so there is nothing to hold a connection open for.
        </p>
        <CodeBlock label="GET /v1/generations/:id" code={RESPONSE} />
        <p className="mt-6 max-w-xl text-sm leading-relaxed text-muted">
          <TextLink href="/docs/getting-started">The quickstart</TextLink> has the same
          two calls in JavaScript and Python.
        </p>
      </Section>

      {catalog && catalog.length > 0 && fastest && slowest ? (
        <Section title="Available engines">
          {slowest.id !== fastest.id ? (
            <div className="mb-10 max-w-xl">
              <p className="text-2xl leading-snug text-fg">
                <span className="font-mono tabular-nums text-muted">
                  {slowest.stepsPerSec.toFixed(1)}
                </span>
                <span className="px-3 text-faint">→</span>
                <span className="font-mono tabular-nums text-accent">
                  {fastest.stepsPerSec.toFixed(1)} steps/s
                </span>
              </p>
              <p className="mt-3 text-base leading-relaxed text-muted">
                {(fastest.stepsPerSec / slowest.stepsPerSec).toFixed(1)}× faster at{" "}
                {fastest.quality}/100 quality, from the same model at a lower precision.
              </p>
            </div>
          ) : null}

          <p className="mb-8 max-w-xl text-sm leading-relaxed text-muted">
            Throughput and peak VRAM are measured on the serving GPU, not estimated.
            Pick one and it opens in the playground once you have signed in.
          </p>

          {/* Fastest first: the whole point of the section is the tradeoff, and
              the top of the grid should be the end of the curve people came for. */}
          <div className="grid gap-4 sm:grid-cols-2 lg:grid-cols-3">
            {[
              ...[...catalog].sort((a, b) => b.stepsPerSec - a.stepsPerSec).map(toGallery),
              // Announced models come last: what you can run today should be
              // what you see first.
              ...ANNOUNCED,
            ].map((model) => (
              <ModelCard
                key={model.id}
                model={model}
                href={
                  model.status === "announced"
                    ? "/docs"
                    : `/signin?callbackUrl=${encodeURIComponent(
                        `/console/playground?variant=${model.id}`,
                      )}`
                }
              />
            ))}
          </div>
        </Section>
      ) : null}

      </Container>
    </>
  );
}
