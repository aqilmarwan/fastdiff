import type { Metadata } from "next";
import { notFound } from "next/navigation";

import { CodeBlock } from "@/components/docs/CodeBlock";
import { Container } from "@/components/site/Container";
import { TextLink } from "@/components/ui";
import { BRAND } from "@/lib/brand";
import { microsToUsd } from "@/lib/pricing/config";
import { formatClipUsd } from "@/lib/pricing/format";
import { VIDEO_MODES, clipSeconds } from "@/lib/pricing/video";
import { videoRollout } from "@/lib/video/service";

export const metadata: Metadata = {
  title: { absolute: `Video · ${BRAND.name} API` },
  description: "Queue a five-second clip from a prompt or an image, poll it, and download the MP4.",
};

const CURL = `# 1. queue a clip (the Idempotency-Key makes a retry safe)
curl -sS -X POST ${BRAND.origin}/v1/videos \\
  -H "Authorization: Bearer $${BRAND.apiKeyEnv}" \\
  -H "Content-Type: application/json" \\
  -H "Idempotency-Key: lighthouse-0001" \\
  -d '{
    "prompt": "a lone lighthouse at blue hour, its beam sweeping the dark sky, one continuous shot",
    "mode": "cinema",
    "format": "16:9",
    "preset": "push-in"
  }'

# -> 202 { "id": "4b1e...", "status": "queued", "priceMicros": ..., ... }

# 2. poll until it settles
curl -sS ${BRAND.origin}/v1/videos/4b1e... \\
  -H "Authorization: Bearer $${BRAND.apiKeyEnv}"`;

const JS = `const BASE = "${BRAND.origin}";
const headers = {
  Authorization: \`Bearer \${process.env.${BRAND.apiKeyEnv}}\`,
  "Content-Type": "application/json",
};

const queued = await fetch(\`\${BASE}/v1/videos\`, {
  method: "POST",
  headers: { ...headers, "Idempotency-Key": crypto.randomUUID() },
  body: JSON.stringify({
    prompt: "waves rolling onto a black sand beach at sunset, one continuous shot",
    mode: "quick",
    format: "9:16",
  }),
}).then((r) => r.json());

// A clip takes about a minute, and longer when the GPU has to wake.
let clip = queued;
while (clip.status === "queued" || clip.status === "running") {
  await new Promise((resolve) => setTimeout(resolve, 5000));
  clip = await fetch(\`\${BASE}/v1/videos/\${queued.id}\`, { headers }).then((r) => r.json());
}
if (clip.status !== "succeeded") throw new Error(clip.error ?? clip.status);

// clip.video.url is signed and expires: download now, or fetch the job again later.
const mp4 = await fetch(clip.video.url).then((r) => r.arrayBuffer());`;

const PY = `import os, time, json, uuid, urllib.request

BASE = "${BRAND.origin}"
HEADERS = {
    "Authorization": f"Bearer {os.environ['${BRAND.apiKeyEnv}']}",
    "Content-Type": "application/json",
}


def call(path, method="GET", body=None, headers=None):
    request = urllib.request.Request(
        BASE + path,
        method=method,
        headers={**HEADERS, **(headers or {})},
        data=json.dumps(body).encode() if body else None,
    )
    with urllib.request.urlopen(request) as response:
        return json.load(response)


clip = call("/v1/videos", "POST", {
    "prompt": "snow falling under a single streetlamp, static locked-off shot",
    "mode": "cinema",
    "format": "16:9",
}, {"Idempotency-Key": str(uuid.uuid4())})

while clip["status"] in ("queued", "running"):
    time.sleep(5)
    clip = call(f"/v1/videos/{clip['id']}")

if clip["status"] != "succeeded":
    raise RuntimeError(clip.get("error") or clip["status"])

urllib.request.urlretrieve(clip["video"]["url"], "clip.mp4")`;

const FROM_IMAGE = `{
  "prompt": "a slow push-in; steam rises from the bowl, a drop of oil falls into the broth",
  "mode": "cinema",
  "format": "9:16",
  "image": { "generationId": "7f3c..." },
  "crop": { "x": 0.22, "y": 0, "width": 0.5625, "height": 1 }
}`;

function Step({ n, title, children }: { n: number; title: string; children: React.ReactNode }) {
  return (
    <section>
      <h2 className="border-b border-line pb-4 text-sm text-muted">
        <span className="font-mono text-faint">{n}</span>
        <span className="pl-3 text-fg">{title}</span>
      </h2>
      <div className="mt-4 space-y-4 text-sm leading-relaxed text-muted">{children}</div>
    </section>
  );
}

const code = (text: string) => <code className="font-mono text-xs text-fg">{text}</code>;

export default function VideoDocsPage() {
  // Documented only while video is rolled out: never advertise what a key cannot use.
  if (videoRollout() === "off") notFound();

  return (
    <Container className="pt-24">
      <h1 className="max-w-2xl text-4xl text-fg">Video</h1>
      <p className="mt-6 max-w-xl text-lg leading-relaxed text-muted">
        Five-second silent clips, from a prompt or from a start image, in 16:9 or 9:16. Asynchronous like everything here:
        queue a clip, poll it, download the MP4. The price is debited when it is queued and refunded in full if it fails.
      </p>

      <div className="mt-12 max-w-2xl border border-line">
        {VIDEO_MODES.map((mode) => (
          <div key={mode.id} className="flex items-baseline justify-between gap-6 border-b border-line px-5 py-4 last:border-b-0">
            <div>
              <p className="text-fg">
                {code(mode.id)} <span className="pl-2">{mode.label}</span>
              </p>
              <p className="mt-1 text-sm text-muted">
                {mode.model}, {mode.sizes["16:9"].width} x {mode.sizes["16:9"].height} or {mode.sizes["9:16"].width} x{" "}
                {mode.sizes["9:16"].height}, {mode.fps} fps, {clipSeconds(mode).toFixed(1)} s
              </p>
            </div>
            <p className="font-mono text-sm text-price tabular-nums">{formatClipUsd(microsToUsd(mode.priceMicros))}</p>
          </div>
        ))}
      </div>

      <div className="mt-20 space-y-20">
        <Step n={1} title="Queue a clip">
          <p>
            {code("POST /v1/videos")} answers {code("202")} with a queued job and its price, already debited. Send an{" "}
            {code("Idempotency-Key")} with each clip you mean to make: if the request is retried, the repeat answers {code("200")}{" "}
            with the job already paid for instead of paying again.
          </p>
          <CodeBlock label="curl" code={CURL} />
          <p>
            {code("preset")} starts the prompt with a tested camera move; {code("GET /v1/videos/presets")} lists them. Without one,
            the prompt alone decides how the camera moves.
          </p>
        </Step>

        <Step n={2} title="Poll, then download">
          <p>
            A clip takes about a minute, and a few more when its GPU has been asleep; the job&apos;s {code("estimate")} says how long.
            Poll every few seconds until {code("status")} is {code("succeeded")} or {code("failed")}. On success,{" "}
            {code("video.url")} is a signed MP4 URL that expires: download it, or fetch the job again for a fresh one.
          </p>
          <CodeBlock label="javascript" code={JS} />
          <CodeBlock label="python" code={PY} />
        </Step>

        <Step n={3} title="Start from an image">
          <p>
            Pass one of your finished images as {code("image")} and describe the motion, not the scene: the image already says
            what is there. When its shape differs from the clip&apos;s, {code("crop")} picks the part to use, as fractions of its
            width and height; without one, the centre is used.
          </p>
          <CodeBlock label="request body" code={FROM_IMAGE} />
        </Step>

        <Step n={4} title="Refunds and limits">
          <ul className="space-y-2 pl-5 [&>li]:list-disc">
            <li>A clip that fails, or that our content checks withhold, is refunded in full and says why in {code("error")}.</li>
            <li>
              {code("parallel_limit_reached")} (429): as many clips are rendering as your plan makes at once. Try again when one
              finishes.
            </li>
            <li>{code("free_limit_reached")} (429): today&apos;s clips on free credit are used. Paid credit is never capped.</li>
            <li>{code("insufficient_credit")} (402): top up or choose a plan.</li>
            <li>{code("unavailable")} (503): video is paused for the rest of the day; {code("Retry-After")} says until when.</li>
          </ul>
          <p>
            A clip&apos;s {code("seed")} makes it again, though not bit-identically. The full contract is in the{" "}
            <TextLink href="/docs">API reference</TextLink>.
          </p>
        </Step>
      </div>
    </Container>
  );
}
