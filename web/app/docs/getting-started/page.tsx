import type { Metadata } from "next";
import Link from "next/link";

import { CodeBlock } from "@/components/docs/CodeBlock";

export const metadata: Metadata = {
  title: "Getting started · fastdiff API",
  description: "Create a key, make your first request, and poll a generation.",
};

const CURL = `# 1. queue a generation
curl -sS -X POST https://your-app.vercel.app/v1/generations \\
  -H "Authorization: Bearer $FASTDIFF_API_KEY" \\
  -H "Content-Type: application/json" \\
  -d '{
    "prompt": "a lighthouse at dusk, dramatic sky",
    "variantId": "fp16-base",
    "steps": 30
  }'

# -> 202 { "id": "7f3c...", "status": "queued", ... }

# 2. poll until it settles
curl -sS https://your-app.vercel.app/v1/generations/7f3c... \\
  -H "Authorization: Bearer $FASTDIFF_API_KEY"`;

const JS = `const BASE = "https://your-app.vercel.app";
const headers = {
  Authorization: \`Bearer \${process.env.FASTDIFF_API_KEY}\`,
  "Content-Type": "application/json",
};

const queued = await fetch(\`\${BASE}/v1/generations\`, {
  method: "POST",
  headers,
  body: JSON.stringify({
    prompt: "a lighthouse at dusk, dramatic sky",
    variantId: "fp16-base",
    steps: 30,
  }),
}).then((r) => r.json());

// Poll until the job settles. Generations are serialized on one GPU, so a
// job can sit queued while another finishes.
let job = queued;
while (job.status === "queued" || job.status === "running") {
  await new Promise((resolve) => setTimeout(resolve, 1000));
  job = await fetch(\`\${BASE}/v1/generations/\${queued.id}\`, { headers })
    .then((r) => r.json());
}

if (job.status !== "succeeded") throw new Error(job.error ?? job.status);

console.log(job.metrics.latencyMs.denoise, "ms denoising");
// job.imageUrl is a base64 data URL`;

const PY = `import os, time, base64, urllib.request, json

BASE = "https://your-app.vercel.app"
HEADERS = {
    "Authorization": f"Bearer {os.environ['FASTDIFF_API_KEY']}",
    "Content-Type": "application/json",
}


def call(path, method="GET", body=None):
    request = urllib.request.Request(
        BASE + path,
        method=method,
        headers=HEADERS,
        data=json.dumps(body).encode() if body else None,
    )
    with urllib.request.urlopen(request) as response:
        return json.load(response)


job = call("/v1/generations", "POST", {
    "prompt": "a lighthouse at dusk, dramatic sky",
    "variantId": "fp16-base",
    "steps": 30,
})

while job["status"] in ("queued", "running"):
    time.sleep(1)
    job = call(f"/v1/generations/{job['id']}")

if job["status"] != "succeeded":
    raise RuntimeError(job.get("error") or job["status"])

print(job["metrics"]["latencyMs"]["denoise"], "ms denoising")

_, _, payload = job["imageUrl"].partition("base64,")
open("out.png", "wb").write(base64.b64decode(payload))`;

const ERROR = `{
  "error": {
    "code": "invalid_request",
    "message": "Request body failed validation.",
    "details": [
      { "path": "steps", "message": "Too big: expected number to be <=60" }
    ],
    "requestId": "9c1e6a4f-2b77-4b0e-9a1f-3c5d8e2b7a10"
  }
}`;

function Step({
  n,
  title,
  children,
}: {
  n: number;
  title: string;
  children: React.ReactNode;
}) {
  return (
    <section className="border-t border-line pt-8">
      <h2 className="flex items-center gap-3 text-lg font-medium text-fg">
        <span
          className="grid size-7 shrink-0 place-items-center rounded-full border border-accent/40 bg-accent/10 font-mono text-sm text-accent"
          aria-hidden
        >
          {n}
        </span>
        {title}
      </h2>
      <div className="mt-4 space-y-4 text-sm leading-relaxed text-muted">{children}</div>
    </section>
  );
}

export default function GettingStartedPage() {
  return (
    <main className="mx-auto max-w-3xl px-6 py-16">
      <p className="font-mono text-xs uppercase tracking-widest text-accent">
        fastdiff API
      </p>
      <h1 className="mt-3 text-3xl font-semibold tracking-tight text-fg">
        Getting started
      </h1>
      <p className="mt-4 text-base leading-relaxed text-muted">
        Generate images from prompts with SDXL running as prebuilt TensorRT engines, and
        get back the server-measured timings behind every run. Three steps: create a key,
        queue a generation, poll it.
      </p>

      <div className="mt-12 space-y-12">
        <Step n={1} title="Create an API key">
          <p>
            Keys are created from the console at{" "}
            <Link
              href="/console/keys"
              className="text-accent underline underline-offset-4 hover:text-fg"
            >
              /console/keys
            </Link>
            . The secret is shown <strong className="text-fg">once</strong>, at creation,
            and is not recoverable afterwards. Store it somewhere your code can read, then
            keep it out of version control.
          </p>
          <CodeBlock label="shell" code={`export FASTDIFF_API_KEY="fd_live_..."`} />
          <p>
            Every request authenticates with{" "}
            <code className="rounded bg-panel px-1.5 py-0.5 font-mono text-xs text-fg">
              Authorization: Bearer $FASTDIFF_API_KEY
            </code>
            . Keys are stored hashed, so a lost key is replaced rather than recovered.
          </p>
        </Step>

        <Step n={2} title="Queue a generation">
          <p>
            Generation is asynchronous. <code className="font-mono text-xs">POST</code>{" "}
            returns <code className="font-mono text-xs">202</code> with a queued job
            immediately, rather than holding the connection open. Generations run one at a
            time on a single warm GPU, so a synchronous call would simply time out when
            anyone else was mid-render.
          </p>
          <CodeBlock label="curl" code={CURL} />
          <p>
            Call{" "}
            <Link
              href="/docs"
              className="text-accent underline underline-offset-4 hover:text-fg"
            >
              GET /v1/variants
            </Link>{" "}
            for the engines you can pass as <code className="font-mono text-xs">variantId</code>
            , along with their size, VRAM, throughput, and quality.
          </p>
        </Step>

        <Step n={3} title="Poll until it settles">
          <p>
            Poll the job until <code className="font-mono text-xs">status</code> is{" "}
            <code className="font-mono text-xs">succeeded</code> or{" "}
            <code className="font-mono text-xs">failed</code>. On success,{" "}
            <code className="font-mono text-xs">imageUrl</code> is a base64 data URL and{" "}
            <code className="font-mono text-xs">metrics</code> holds the timings measured
            around the real denoise loop.
          </p>
          <CodeBlock label="javascript" code={JS} />
          <CodeBlock label="python" code={PY} />
        </Step>

        <Step n={4} title="Handle errors">
          <p>
            Every non-2xx response uses the same envelope. Branch on{" "}
            <code className="font-mono text-xs">code</code>, which is stable;{" "}
            <code className="font-mono text-xs">message</code> is for humans and may be
            reworded. Quote <code className="font-mono text-xs">requestId</code> when
            reporting a problem, and it identifies the exact request in our logs.
          </p>
          <CodeBlock label="400 Bad Request" code={ERROR} />
          <ul className="space-y-2 pl-5 [&>li]:list-disc">
            <li>
              <code className="font-mono text-xs text-fg">invalid_request</code> — body or
              query failed validation; <code className="font-mono text-xs">details</code>{" "}
              lists the offending fields.
            </li>
            <li>
              <code className="font-mono text-xs text-fg">unauthorized</code> — missing,
              malformed, or revoked key.
            </li>
            <li>
              <code className="font-mono text-xs text-fg">rate_limited</code> — too many
              requests; honour <code className="font-mono text-xs">Retry-After</code>.
            </li>
            <li>
              <code className="font-mono text-xs text-fg">quota_exceeded</code> — monthly
              generation ceiling reached; resets at the start of next month.
            </li>
            <li>
              <code className="font-mono text-xs text-fg">upstream_error</code> — the GPU
              backend is unreachable or refused the job. Safe to retry.
            </li>
          </ul>
        </Step>
      </div>

      <div className="mt-16 flex flex-wrap gap-3 border-t border-line pt-8">
        <Link
          href="/docs"
          className="rounded-lg bg-accent px-4 py-2 text-sm font-medium text-ink transition hover:opacity-90 focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-accent"
        >
          Full API reference
        </Link>
        <Link
          href="/console"
          className="rounded-lg border border-line px-4 py-2 text-sm font-medium text-fg transition hover:border-line-strong focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-accent"
        >
          Open the console
        </Link>
      </div>
    </main>
  );
}
