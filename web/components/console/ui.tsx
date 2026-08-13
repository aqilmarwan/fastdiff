/**
 * Console primitives.
 *
 * `EmptyState`, `ErrorState` and `Skeleton` exist so that every data view has a
 * real answer for "nothing yet", "this broke", and "still loading". A spinner on
 * a blank page tells the user nothing about which of the three they are looking
 * at.
 */

import Link from "next/link";
import type { ComponentProps, ReactNode } from "react";

export function PageHeader({
  title,
  description,
  action,
}: {
  title: string;
  description?: string;
  action?: ReactNode;
}) {
  return (
    <div className="mb-8 flex flex-wrap items-start justify-between gap-4">
      <div>
        <h1 className="text-2xl font-semibold tracking-tight text-fg">{title}</h1>
        {description ? <p className="mt-1 text-sm text-muted">{description}</p> : null}
      </div>
      {action}
    </div>
  );
}

export function Surface({ className = "", ...props }: ComponentProps<"div">) {
  return <div className={`surface ${className}`} {...props} />;
}

export function StatTile({
  label,
  value,
  hint,
}: {
  label: string;
  value: ReactNode;
  hint?: string;
}) {
  return (
    <Surface className="p-4">
      <p className="text-xs uppercase tracking-wider text-faint">{label}</p>
      <p className="mt-2 font-mono text-2xl text-fg tabular-nums">{value}</p>
      {hint ? <p className="mt-1 text-xs text-muted">{hint}</p> : null}
    </Surface>
  );
}

export function EmptyState({
  icon,
  title,
  description,
  action,
}: {
  icon?: ReactNode;
  title: string;
  description: string;
  action?: ReactNode;
}) {
  return (
    <Surface className="flex flex-col items-center justify-center px-6 py-16 text-center">
      {icon ? (
        <div className="mb-4 grid size-11 place-items-center rounded-xl border border-line bg-panel-2 text-muted">
          {icon}
        </div>
      ) : null}
      <p className="text-sm font-medium text-fg">{title}</p>
      <p className="mt-1 max-w-sm text-sm text-muted">{description}</p>
      {action ? <div className="mt-5 flex flex-wrap justify-center gap-2">{action}</div> : null}
    </Surface>
  );
}

export function ErrorState({
  title = "Could not load this",
  description,
  retry,
}: {
  title?: string;
  description: string;
  retry?: ReactNode;
}) {
  return (
    <Surface className="border-bad/30 bg-bad/5 px-6 py-10 text-center" role="alert">
      <p className="text-sm font-medium text-fg">{title}</p>
      <p className="mt-1 text-sm text-muted">{description}</p>
      {retry ? <div className="mt-5">{retry}</div> : null}
    </Surface>
  );
}

export function Skeleton({ className = "" }: { className?: string }) {
  return (
    <div className={`animate-pulse rounded-md bg-panel-2 ${className}`} aria-hidden />
  );
}

/** Placeholder rows that match the real list's shape, so nothing jumps on load. */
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

const STATUS_STYLES: Record<string, string> = {
  succeeded: "border-good/30 bg-good/10 text-good",
  running: "border-accent/30 bg-accent/10 text-accent",
  queued: "border-line-strong bg-panel-2 text-muted",
  failed: "border-bad/30 bg-bad/10 text-bad",
  canceled: "border-line-strong bg-panel-2 text-faint",
};

export function StatusBadge({ status }: { status: string }) {
  return (
    <span
      className={`inline-flex items-center rounded-full border px-2.5 py-0.5 font-mono text-xs ${
        STATUS_STYLES[status] ?? STATUS_STYLES.queued
      }`}
    >
      {status}
    </span>
  );
}

const BUTTON_BASE =
  "inline-flex items-center justify-center gap-2 rounded-lg px-3.5 py-2 text-sm font-medium transition disabled:cursor-not-allowed disabled:opacity-50 focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-accent";

export const buttonStyles = {
  primary: `${BUTTON_BASE} bg-accent text-ink hover:opacity-90`,
  secondary: `${BUTTON_BASE} border border-line text-fg hover:border-line-strong hover:bg-panel-2`,
  danger: `${BUTTON_BASE} border border-bad/40 text-bad hover:bg-bad/10`,
};

export function LinkButton({
  href,
  variant = "secondary",
  children,
}: {
  href: string;
  variant?: keyof typeof buttonStyles;
  children: ReactNode;
}) {
  return (
    <Link href={href} className={buttonStyles[variant]}>
      {children}
    </Link>
  );
}
