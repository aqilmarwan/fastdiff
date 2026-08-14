import type { Metadata } from "next";
import { ArrowRight, Boxes, Gauge, Timer } from "lucide-react";
import Link from "next/link";

import { CodeBlock } from "@/components/docs/CodeBlock";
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
  -H "Content-Type: application/json" \\
  -d '{
    "prompt": "a lighthouse at dusk, dramatic sky",
    "variantId": "fp16-base",
    "steps": 30
  }'`;

const RESPONSE = `{
  "id": "gen_7f3c…",
  "status": "succeeded",
  "imageUrl": "data:image/png;base64,…",
  "metrics": {
    "latencyMs": { "denoise": 2640, "vaeDecode": 290, "total": 2930 },
    "throughputStepsPerSec": 11.4,
    "vramPeakGB": 18.4,
    "cold": false
  }
}`;

/**
 * Reads the live catalog from the inference service. Hidden entirely when that
 * is unreachable -- a landing page claiming engines that aren't serving is
 * worse than one that says nothing.
 */
async function variants(): Promise<InferenceVariant[] | null> {
  try {
    return await fetchVariants();
  } catch {
    return null;
  }
}

function Feature({
  icon,
  title,
  children,
}: {
  icon: React.ReactNode;
  title: string;
  children: React.ReactNode;
}) {
  return (
    <div className="card p-6">
      <div className="mb-4 grid size-9 place-items-center rounded-lg border border-line bg-panel-2 text-accent">
        {icon}
      </div>
      <h3 className="text-[15px] font-medium text-fg">{title}</h3>
      <p className="mt-2 text-sm leading-relaxed text-muted">{children}</p>
    </div>
  );
}

export default async function LandingPage() {
  const catalog = await variants();

  return (
    <div className="mx-auto max-w-5xl px-5 pb-24">
      {/* ------------------------------------------------------------ hero -- */}
      <section className="pt-20 pb-16 sm:pt-28">
        <p className="font-mono text-xs uppercase tracking-widest text-accent">
          Image generation API
        </p>
        <h1 className="mt-4 max-w-3xl text-4xl font-semibold leading-[1.1] tracking-tight text-fg sm:text-5xl">
          SDXL on prebuilt TensorRT engines, with the{" "}
          <span className="text-grad">numbers to prove it</span>
        </h1>
        <p className="mt-5 max-w-2xl text-base leading-relaxed text-muted">
          Most image APIs hand you a picture and a bill. This one also returns the
          latency breakdown, throughput and peak VRAM measured server-side around the
          real denoise loop, so you can see exactly what you paid for.
        </p>

        <div className="mt-8 flex flex-wrap gap-3">
          <Link
            href="/signin"
            className="inline-flex items-center gap-2 rounded-lg btn-glow px-5 py-2.5 text-sm font-medium text-ink"
          >
            Get an API key
            <ArrowRight size={15} aria-hidden />
          </Link>
          <Link
            href="/docs"
            className="inline-flex items-center rounded-lg border border-line px-5 py-2.5 text-sm font-medium text-fg transition hover:border-line-strong"
          >
            Read the docs
          </Link>
          <Link
            href="/console/playground"
            className="inline-flex items-center rounded-lg px-5 py-2.5 text-sm font-medium text-muted transition hover:text-fg"
          >
            Try it in the console
          </Link>
        </div>
      </section>

      {/* ------------------------------------------------------- quickstart -- */}
      <section className="grid gap-4 lg:grid-cols-2">
        <div>
          <h2 className="mb-3 text-sm font-medium text-fg">Queue a generation</h2>
          <CodeBlock label="curl" code={QUICKSTART} />
        </div>
        <div>
          <h2 className="mb-3 text-sm font-medium text-fg">Poll it, get measurements</h2>
          <CodeBlock label="200 OK" code={RESPONSE} />
        </div>
      </section>
      <p className="mt-4 text-sm text-muted">
        Generation is asynchronous: <code className="font-mono text-xs">POST</code> returns
        a queued job, then you poll it.{" "}
        <Link
          href="/docs/getting-started"
          className="text-accent underline underline-offset-4 hover:text-fg"
        >
          Full quickstart
        </Link>{" "}
        has JavaScript and Python.
      </p>

      {/* --------------------------------------------------------- features -- */}
      <section className="mt-20 grid gap-4 sm:grid-cols-3">
        <Feature icon={<Gauge size={17} aria-hidden />} title="Measured, not estimated">
          Every response carries cold-load, denoise and VAE latency, steps per second and
          peak VRAM, taken around the real work rather than inferred from a price sheet.
        </Feature>
        <Feature icon={<Boxes size={17} aria-hidden />} title="Precision you choose">
          The same model served as FP16, INT8 and FP8 engines, base or LoRA. Pick the point
          on the speed-quality curve that suits the request.
        </Feature>
        <Feature icon={<Timer size={17} aria-hidden />} title="Honest queueing">
          Jobs are asynchronous because one warm GPU serves one generation at a time. You
          get a job id immediately instead of a connection held open until it times out.
        </Feature>
      </section>

      {/* --------------------------------------------------------- variants -- */}
      {catalog && catalog.length > 0 ? (
        <section className="mt-20">
          <h2 className="text-lg font-medium tracking-tight text-fg">Available engines</h2>
          <p className="mt-1 text-sm text-muted">
            Live from the serving catalog. Pass the id as{" "}
            <code className="font-mono text-xs">variantId</code>.
          </p>

          <div className="mt-5 overflow-x-auto">
            <table className="w-full min-w-[560px] text-left text-sm">
              <thead>
                <tr className="border-b border-line text-xs uppercase tracking-wider text-faint">
                  <th scope="col" className="py-2 pr-4 font-normal">Variant</th>
                  <th scope="col" className="py-2 pr-4 font-normal">Precision</th>
                  <th scope="col" className="py-2 pr-4 text-right font-normal">Throughput</th>
                  <th scope="col" className="py-2 pr-4 text-right font-normal">Peak VRAM</th>
                  <th scope="col" className="py-2 text-right font-normal">Quality</th>
                </tr>
              </thead>
              <tbody className="divide-y divide-line">
                {catalog.map((variant) => (
                  <tr key={variant.id}>
                    <td className="py-3 pr-4 font-mono text-xs text-fg">{variant.id}</td>
                    <td className="py-3 pr-4 text-muted">{variant.precision}</td>
                    <td className="py-3 pr-4 text-right font-mono text-xs text-muted tabular-nums">
                      {variant.stepsPerSec.toFixed(1)} steps/s
                    </td>
                    <td className="py-3 pr-4 text-right font-mono text-xs text-muted tabular-nums">
                      {variant.vramGB.toFixed(1)} GB
                    </td>
                    <td className="py-3 text-right font-mono text-xs text-muted tabular-nums">
                      {variant.quality}
                    </td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        </section>
      ) : null}

      {/* ------------------------------------------------------------- cta -- */}
      <section className="card mt-20 flex flex-wrap items-center justify-between gap-6 p-8">
        <div>
          <h2 className="text-lg font-medium tracking-tight text-fg">
            Start with a key and one request
          </h2>
          <p className="mt-1 text-sm text-muted">
            Sign in with GitHub, create a key, and you are one curl away.
          </p>
        </div>
        <Link
          href="/signin"
          className="inline-flex items-center gap-2 rounded-lg btn-glow px-5 py-2.5 text-sm font-medium text-ink"
        >
          Get an API key
          <ArrowRight size={15} aria-hidden />
        </Link>
      </section>
    </div>
  );
}
