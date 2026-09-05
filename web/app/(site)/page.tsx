import type { Metadata } from "next";
import { ArrowRight } from "lucide-react";

import { CodeBlock } from "@/components/docs/CodeBlock";
import { Container } from "@/components/site/Container";
import { LinkButton, PrecisionBadge, TextLink } from "@/components/ui";
import { fetchVariants, type InferenceVariant } from "@/lib/api/inference";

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
async function variants(): Promise<InferenceVariant[] | null> {
  try {
    return await fetchVariants();
  } catch {
    return null;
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
    <Container>
      <section className="pt-24 sm:pt-36">
        <h1 className="max-w-3xl text-4xl text-fg sm:text-6xl">Inference you can measure</h1>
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
      </section>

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

          {/* The caption sits outside the scroll wrapper on purpose: a <caption>
              renders inside the table box and would scroll away sideways on a
              phone, taking the units sentence with it. */}
          <p id="engines-caption" className="mb-4 max-w-xl text-sm leading-relaxed text-muted">
            Every engine currently served. Throughput and peak VRAM are measured on the
            serving GPU, not estimated.
          </p>
          <div className="overflow-x-auto">
            <table
              aria-describedby="engines-caption"
              className="w-full min-w-[560px] text-left text-sm"
            >
              <thead>
                {/* Units live in the header, not repeated down every cell. */}
                <tr className="text-xs text-faint">
                  <th scope="col" className="pb-3 pr-4 font-normal">Variant</th>
                  <th scope="col" className="pb-3 pr-4 font-normal">Precision</th>
                  <th scope="col" className="pb-3 pr-4 text-right font-normal">Throughput (steps/s)</th>
                  <th scope="col" className="pb-3 pr-4 text-right font-normal">Peak VRAM (GB)</th>
                  <th scope="col" className="pb-3 text-right font-normal">Quality (/100)</th>
                </tr>
              </thead>
              <tbody className="divide-y divide-line">
                {catalog.map((variant) => (
                  <tr key={variant.id}>
                    <th scope="row" className="py-4 pr-4 font-mono text-xs font-normal text-fg">
                      {variant.id}
                    </th>
                    <td className="py-4 pr-4">
                      <PrecisionBadge precision={variant.precision} />
                    </td>
                    <td className="py-4 pr-4 text-right font-mono text-xs text-muted tabular-nums">
                      {variant.stepsPerSec.toFixed(1)}
                    </td>
                    <td className="py-4 pr-4 text-right font-mono text-xs text-muted tabular-nums">
                      {variant.vramGB.toFixed(1)}
                    </td>
                    <td className="py-4 text-right font-mono text-xs text-muted tabular-nums">
                      {variant.quality}
                    </td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        </Section>
      ) : null}

    </Container>
  );
}
