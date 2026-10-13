"use client";

import { Check, Copy } from "lucide-react";
import { useState } from "react";

import { FOCUS_RING } from "@/components/ui";
import { BRAND } from "@/lib/brand";

import type { Job } from "./useStudio";

const LANGUAGES = ["cURL", "Python", "JavaScript"] as const;
type Language = (typeof LANGUAGES)[number];

/**
 * The exact API call that makes this image again.
 *
 * Built from the job itself -- engine, steps, seed, guidance -- not from the
 * studio's current controls, so it reproduces what you are looking at rather
 * than what you might make next. This is the studio's handoff to the API: the
 * developer path starts from a picture they already like.
 */
export function CopyAsCode({ job, variantId }: { job: Job; variantId: string }) {
  const [language, setLanguage] = useState<Language>("cURL");
  const [copied, setCopied] = useState(false);

  const body = {
    prompt: job.prompt,
    variantId,
    steps: job.steps,
    seed: job.seed,
    guidance: job.guidance,
    ...(job.negativePrompt ? { negativePrompt: job.negativePrompt } : {}),
  };
  const json = JSON.stringify(body, null, 2);
  const url = `${BRAND.origin}/v1/generations`;

  const code: Record<Language, string> = {
    cURL: `curl -X POST ${url} \\\n  -H "Authorization: Bearer $${BRAND.apiKeyEnv}" \\\n  -H "Content-Type: application/json" \\\n  -d '${JSON.stringify(body).replace(/'/g, "'\\''")}'`,
    Python: `import os, requests\n\njob = requests.post(\n    "${url}",\n    headers={"Authorization": f"Bearer {os.environ['${BRAND.apiKeyEnv}']}"},\n    json=${json.replace(/\n/g, "\n    ")},\n).json()`,
    JavaScript: `const job = await fetch("${url}", {\n  method: "POST",\n  headers: {\n    Authorization: \`Bearer \${process.env.${BRAND.apiKeyEnv}}\`,\n    "Content-Type": "application/json",\n  },\n  body: JSON.stringify(${json.replace(/\n/g, "\n  ")}),\n}).then((r) => r.json());`,
  };

  async function copy() {
    await navigator.clipboard.writeText(code[language]);
    setCopied(true);
    setTimeout(() => setCopied(false), 1500);
  }

  return (
    <div className="border border-line">
      <div className="flex items-center border-b border-line">
        <div role="tablist" aria-label="Language" className="flex">
          {LANGUAGES.map((name) => (
            <button
              key={name}
              type="button"
              role="tab"
              aria-selected={language === name}
              onClick={() => setLanguage(name)}
              className={`px-3 py-2 text-xs ${FOCUS_RING} ${
                language === name ? "bg-panel-2 text-fg" : "text-muted hover:text-fg"
              }`}
            >
              {name}
            </button>
          ))}
        </div>
        <button
          type="button"
          onClick={copy}
          className={`ml-auto inline-flex items-center gap-1.5 px-3 py-2 text-xs text-muted hover:text-fg ${FOCUS_RING}`}
        >
          {copied ? <Check size={13} aria-hidden /> : <Copy size={13} aria-hidden />}
          {copied ? "Copied" : "Copy"}
        </button>
      </div>
      <pre className="max-h-56 overflow-auto p-3 font-mono text-[11px] leading-relaxed text-fg">
        <code>{code[language]}</code>
      </pre>
      {job.seed === 0 ? (
        // The backend picked this image's seed and does not report it, so the
        // call makes an image like this one, not this one. Say so.
        <p className="border-t border-line px-3 py-2 text-xs text-muted">
          This image used a random seed, so the call makes a new one like it. Set a seed under Advanced to make images
          you can reproduce exactly.
        </p>
      ) : null}
    </div>
  );
}
