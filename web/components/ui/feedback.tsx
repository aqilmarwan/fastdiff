/**
 * The three answers every data view owes the user: nothing yet, still loading,
 * or this broke. A spinner on a blank page says none of them.
 */

import type { ReactNode } from "react";

import { Surface } from "./layout";

export type Tone = "bad" | "warn" | "good" | "info";

const TONE: Record<Tone, string> = {
  bad: "border-bad/30 bg-bad/10 text-bad",
  warn: "border-warn/30 bg-warn/10 text-warn",
  good: "border-good/30 bg-good/10 text-good",
  info: "border-line-strong bg-panel-2 text-muted",
};

/**
 * Inline message. The `bad` string was typed out verbatim in three files, and
 * three more places rendered a bare red `<p>` with no affordance at all.
 *
 * `role` follows tone: an error interrupts, a confirmation does not.
 */
export function Alert({
  tone = "bad",
  icon,
  className = "",
  children,
}: {
  tone?: Tone;
  icon?: ReactNode;
  className?: string;
  children: ReactNode;
}) {
  return (
    <div
      role={tone === "bad" ? "alert" : "status"}
      className={`flex items-start gap-2 rounded-lg border px-3 py-2 text-sm ${TONE[tone]} ${className}`}
    >
      {icon ? <span className="mt-px shrink-0">{icon}</span> : null}
      <span className="min-w-0">{children}</span>
    </div>
  );
}

export function EmptyState({
  icon,
  title,
  description,
  action,
  tone = "neutral",
}: {
  icon?: ReactNode;
  title: string;
  description: string;
  action?: ReactNode;
  tone?: "neutral" | "bad";
}) {
  const bad = tone === "bad";
  return (
    <Surface
      className={`flex flex-col items-center justify-center px-6 text-center ${
        bad ? "border-bad/30 bg-bad/5 py-10" : "py-16"
      }`}
      {...(bad ? { role: "alert" as const } : {})}
    >
      {icon ? (
        <div className="mb-4 grid size-11 place-items-center rounded-lg border border-line bg-panel-2 text-muted">
          {icon}
        </div>
      ) : null}
      <p className="text-sm font-medium text-fg">{title}</p>
      <p className="mt-1 max-w-sm text-sm text-muted">{description}</p>
      {action ? <div className="mt-5 flex flex-wrap justify-center gap-2">{action}</div> : null}
    </Surface>
  );
}

/** Same block, red. Kept as its own name so call sites read by intent. */
export function ErrorState({
  title = "Could not load this",
  description,
  retry,
}: {
  title?: string;
  description: string;
  retry?: ReactNode;
}) {
  return <EmptyState tone="bad" title={title} description={description} action={retry} />;
}

/**
 * CSS ring rather than lucide's Loader2, so this module pulls in no icon library
 * and stays usable from server components.
 */
export function Spinner({ className = "size-6" }: { className?: string }) {
  return (
    <div
      className={`animate-spin rounded-full border-2 border-line-strong border-t-accent ${className}`}
      aria-hidden
    />
  );
}

/** Work in flight. Was written twice, with two different spinner techniques. */
export function PendingState({
  title,
  description,
}: {
  title: string;
  description: string;
}) {
  return (
    <Surface className="grid aspect-square place-items-center text-center" aria-busy="true">
      <div>
        <Spinner className="mx-auto mb-3 size-6" />
        <p className="text-sm text-fg">{title}</p>
        <p className="mt-1 max-w-xs px-6 text-xs text-muted">{description}</p>
      </div>
    </Surface>
  );
}

export function Skeleton({ className = "" }: { className?: string }) {
  return <div className={`animate-pulse rounded-md bg-panel-2 ${className}`} aria-hidden />;
}

/** Placeholder rows shaped like the real ones, so nothing jumps on load. */
export function ListSkeleton({ rows = 4 }: { rows?: number }) {
  return (
    <Surface className="divide-y divide-line" aria-busy="true" aria-live="polite">
      <span className="sr-only">Loading…</span>
      {Array.from({ length: rows }).map((_, index) => (
        <div key={index} className="flex items-center gap-4 p-4">
          <Skeleton className="size-10 shrink-0 rounded-lg" />
          <div className="flex-1 space-y-2">
            <Skeleton className="h-3 w-1/3" />
            <Skeleton className="h-3 w-1/5" />
          </div>
          <Skeleton className="h-6 w-20 rounded-full" />
        </div>
      ))}
    </Surface>
  );
}
