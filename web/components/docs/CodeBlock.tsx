"use client";

import { Check, Copy } from "lucide-react";
import { useState } from "react";

/**
 * Copyable code block.
 *
 * The copy button is a real <button> with a live region announcing the result,
 * so it works from the keyboard and says what happened rather than only changing
 * an icon.
 */
export function CodeBlock({ code, label }: { code: string; label?: string }) {
  const [copied, setCopied] = useState(false);

  async function copy() {
    try {
      await navigator.clipboard.writeText(code);
      setCopied(true);
      setTimeout(() => setCopied(false), 2000);
    } catch {
      // Clipboard unavailable (insecure origin, denied permission). The code is
      // selectable, so failing quietly is better than an alert.
    }
  }

  return (
    <div className="group relative overflow-hidden rounded-lg border border-line bg-ink-2">
      {label ? (
        <div className="border-b border-line px-4 py-2 font-mono text-xs text-faint">
          {label}
        </div>
      ) : null}

      <button
        type="button"
        onClick={copy}
        className="absolute right-2 top-2 z-10 rounded-md border border-line bg-panel p-2 text-muted opacity-0 transition hover:text-fg focus-visible:opacity-100 focus-visible:outline-2 focus-visible:outline-accent group-hover:opacity-100"
        style={label ? { top: "2.75rem" } : undefined}
        aria-label={copied ? "Copied to clipboard" : "Copy code to clipboard"}
      >
        {copied ? <Check size={14} aria-hidden /> : <Copy size={14} aria-hidden />}
      </button>

      <pre className="overflow-x-auto p-4 text-sm leading-relaxed">
        <code className="font-mono text-fg">{code}</code>
      </pre>

      <span role="status" aria-live="polite" className="sr-only">
        {copied ? "Copied to clipboard" : ""}
      </span>
    </div>
  );
}
