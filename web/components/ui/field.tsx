/**
 * Form controls.
 *
 * There was no primitive here at all: five hand-written class strings across two
 * files, each drifting slightly, and every one of them using
 * `focus:outline-none focus:border-accent` -- a different focus model from the
 * buttons sitting next to them. Keyboard users got different feedback depending
 * on what they landed on.
 *
 * `Field` takes a render prop rather than plain children. That is the one shape
 * in this codebase that is not plainly explicit, and it earns the exception: it
 * hands the control its `id` and `aria-describedby` already wired, so a label
 * that points at nothing, or a hint no screen reader ever announces, stops being
 * possible rather than merely discouraged.
 *
 * Deliberately no `useId()`, which would force `"use client"` on this module and
 * lock every server component out of it. Ids come from the label instead.
 */

import type { ComponentProps, ReactNode } from "react";

import { FOCUS_RING } from "./focus";

/**
 * Shared by every control, so they cannot drift apart again.
 *
 * `border-control`, not `border-line`: on a field the border is the only thing
 * that says "type here", so it has to clear 3:1 against the surface (WCAG
 * 1.4.11). The decorative `line` sits around 1.6:1 and left inputs as dark
 * rectangles on a dark panel.
 */
export function controlClass(extra = ""): string {
  return [
    "w-full border border-control bg-ink-2 px-3 py-2 text-sm text-fg",
    "placeholder:text-faint transition hover:border-muted focus:border-fg",
    "disabled:cursor-not-allowed disabled:opacity-50",
    FOCUS_RING,
    extra,
  ]
    .filter(Boolean)
    .join(" ");
}

export function Input({ className = "", ...props }: ComponentProps<"input">) {
  return <input className={controlClass(className)} {...props} />;
}

export function Textarea({ className = "", ...props }: ComponentProps<"textarea">) {
  return <textarea className={controlClass(`resize-y ${className}`)} {...props} />;
}

export function Select({ className = "", ...props }: ComponentProps<"select">) {
  return <select className={controlClass(className)} {...props} />;
}

export function Range({ className = "", ...props }: ComponentProps<"input">) {
  return <input type="range" className={`w-full accent-primary ${className}`} {...props} />;
}

/** What the render prop hands back. Spread it onto the control. */
export type ControlProps = {
  id: string;
  "aria-describedby"?: string;
  "aria-invalid"?: true;
};

const slug = (value: ReactNode): string =>
  typeof value === "string"
    ? value.toLowerCase().replace(/[^a-z0-9]+/g, "-").replace(/^-|-$/g, "")
    : "field";

export function Field({
  label,
  hint,
  error,
  aside,
  id,
  children,
}: {
  label: ReactNode;
  /** Guidance shown under the control, announced with it. */
  hint?: ReactNode;
  /** Replaces the hint when present, and marks the control invalid. */
  error?: string | null;
  /** Right-aligned in the label row: a live value, a unit, a count. */
  aside?: ReactNode;
  /** Only needed when two fields on a page share a label. */
  id?: string;
  children: (control: ControlProps) => ReactNode;
}) {
  const fieldId = id ?? slug(label);
  const describedBy = error ? `${fieldId}-error` : hint ? `${fieldId}-hint` : undefined;

  return (
    <div>
      <div className="flex items-baseline justify-between gap-2">
        <label htmlFor={fieldId} className="text-sm text-muted">
          {label}
        </label>
        {aside}
      </div>

      <div className="mt-1.5">
        {children({
          id: fieldId,
          ...(describedBy ? { "aria-describedby": describedBy } : {}),
          ...(error ? { "aria-invalid": true as const } : {}),
        })}
      </div>

      {error ? (
        <p id={`${fieldId}-error`} className="mt-1.5 text-sm text-bad">
          {error}
        </p>
      ) : hint ? (
        <p id={`${fieldId}-hint`} className="mt-1.5 text-xs text-faint">
          {hint}
        </p>
      ) : null}
    </div>
  );
}
