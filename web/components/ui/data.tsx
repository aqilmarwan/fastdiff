/**
 * Things that display data: badges, figures, rows.
 *
 * The precision tones matter more than they look. `--color-fp16/int8/fp8` were
 * defined with a comment calling them "the headline" and then used nowhere, so
 * the speed-quality tradeoff -- the thing this product exists to measure --
 * rendered as grey text like every other column.
 */

import Link from "next/link";
import type { ReactNode } from "react";

import { FOCUS_RING_INSET } from "./focus";
import { Surface } from "./layout";

export type BadgeTone =
  | "neutral"
  | "quiet"
  | "accent"
  | "good"
  | "warn"
  | "bad"
  | "bf16"
  | "fp16"
  | "int8"
  | "fp8";

// Complete literal strings. `text-${tone}` compiles to nothing in Tailwind v4 --
// no error, no warning, just an unstyled badge. tests/design-system.test.ts
// guards this.
const TONE: Record<BadgeTone, string> = {
  neutral: "border-line-strong bg-panel-2 text-muted",
  quiet: "border-line-strong bg-panel-2 text-faint",
  accent: "border-accent/30 bg-accent/10 text-accent",
  good: "border-good/30 bg-good/10 text-good",
  warn: "border-warn/30 bg-warn/10 text-warn",
  bad: "border-bad/30 bg-bad/10 text-bad",
  bf16: "border-bf16/30 bg-bf16/10 text-bf16",
  fp16: "border-fp16/30 bg-fp16/10 text-fp16",
  int8: "border-int8/30 bg-int8/10 text-int8",
  fp8: "border-fp8/30 bg-fp8/10 text-fp8",
};

export function Badge({
  tone = "neutral",
  mono = true,
  className = "",
  children,
}: {
  tone?: BadgeTone;
  mono?: boolean;
  className?: string;
  children: ReactNode;
}) {
  return (
    <span
      className={`inline-flex items-center gap-1.5 rounded-full border px-2.5 py-0.5 text-xs ${
        mono ? "font-mono" : ""
      } ${TONE[tone]} ${className}`}
    >
      {children}
    </span>
  );
}

const STATUS_TONE: Record<string, BadgeTone> = {
  succeeded: "good",
  running: "accent",
  queued: "neutral",
  failed: "bad",
  canceled: "quiet",
};

export function StatusBadge({ status }: { status: string }) {
  return <Badge tone={STATUS_TONE[status] ?? "neutral"}>{status}</Badge>;
}

export function PrecisionBadge({ precision }: { precision: string }) {
  const tone = precision.toLowerCase();
  if (tone !== "bf16" && tone !== "fp16" && tone !== "int8" && tone !== "fp8") {
    return <Badge tone="neutral">{precision}</Badge>;
  }
  return <Badge tone={tone}>{precision}</Badge>;
}

/**
 * A figure with its label. The console's stat tiles, the playground's timings
 * and the landing page's throughput numbers are all this shape.
 */
export function Metric({
  label,
  value,
  hint,
  size = "md",
}: {
  label: ReactNode;
  value: ReactNode;
  hint?: ReactNode;
  size?: "sm" | "md" | "lg";
}) {
  const valueSize = { sm: "text-sm", md: "text-lg", lg: "text-2xl" }[size];
  return (
    <div>
      <dt className="text-xs uppercase tracking-wider text-faint">{label}</dt>
      <dd className={`mt-1 font-mono text-fg tabular-nums ${valueSize}`}>{value}</dd>
      {hint ? <p className="mt-1 text-xs text-muted">{hint}</p> : null}
    </div>
  );
}

export function StatTile(props: Parameters<typeof Metric>[0]) {
  return (
    <Surface className="p-4">
      <dl>
        <Metric size="lg" {...props} />
      </dl>
    </Surface>
  );
}

/** One line of a definition list. Was written three times, with three paddings. */
export function Row({
  label,
  value,
  mono = false,
}: {
  label: ReactNode;
  value: ReactNode;
  mono?: boolean;
}) {
  return (
    <div className="flex flex-wrap items-center justify-between gap-4 py-2.5 text-sm">
      <dt className="text-muted">{label}</dt>
      <dd className={`text-right text-fg ${mono ? "font-mono tabular-nums" : ""}`}>{value}</dd>
    </div>
  );
}

/**
 * A clickable row in a list. The markup was duplicated verbatim between the
 * console overview and the generations list.
 *
 * `accent` draws a coloured left rule, which is how precision reads at a glance
 * while scanning.
 */
export function ListRow({
  href,
  title,
  meta,
  trailing,
  accent,
}: {
  href: string;
  title: ReactNode;
  meta?: ReactNode;
  trailing?: ReactNode;
  accent?: "bf16" | "fp16" | "int8" | "fp8" | null;
}) {
  const rule = accent
    ? { bf16: "border-l-2 border-l-bf16", fp16: "border-l-2 border-l-fp16", int8: "border-l-2 border-l-int8", fp8: "border-l-2 border-l-fp8" }[accent]
    : "";

  return (
    <Link
      href={href}
      className={`surface-hover flex items-center gap-4 p-4 transition ${rule} ${FOCUS_RING_INSET}`}
    >
      <div className="min-w-0 flex-1">
        <p className="truncate text-sm text-fg">{title}</p>
        {meta ? <p className="mt-0.5 font-mono text-xs text-faint">{meta}</p> : null}
      </div>
      {trailing}
    </Link>
  );
}
