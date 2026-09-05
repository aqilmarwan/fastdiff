/**
 * The one button.
 *
 * There were six recipes before this: three in the landing hero alone, two more
 * in the quickstart, another in the nav, plus two icon buttons that each dropped
 * a different part of the focus ring. One of them -- the primary call to action
 * on the landing page -- had no focus ring at all.
 *
 * **How many variants a surface may use.** The marketing site gets `primary` and
 * `TextLink`, nothing else: one obvious next step per page, everything else a
 * link. The console additionally gets `secondary` and `danger`, because it has
 * real secondary and destructive actions that a landing page does not. `ghost`
 * is for navigation. Keep it that way -- the discipline is the design.
 */

import Link from "next/link";
import type { ComponentProps } from "react";

import { FOCUS_RING } from "./focus";

export type ButtonVariant = "primary" | "secondary" | "danger" | "ghost";
export type ButtonSize = "sm" | "md" | "lg";

// Written as complete literal strings, never interpolated: Tailwind scans source
// for whole class names, so `bg-${variant}` would silently compile to nothing.
const VARIANT: Record<ButtonVariant, string> = {
  primary: "bg-accent text-ink hover:opacity-90",
  secondary: "border border-line text-fg hover:border-line-strong hover:bg-panel-2",
  danger: "border border-bad/40 text-bad hover:bg-bad/10",
  ghost: "text-muted hover:text-fg",
};

const SIZE: Record<ButtonSize, string> = {
  sm: "gap-1.5 rounded-lg px-3 py-1.5 text-sm",
  md: "gap-2 rounded-lg px-3.5 py-2 text-sm",
  lg: "gap-2 rounded-lg px-5 py-2.5 text-base",
};

const BASE =
  "inline-flex items-center justify-center font-medium transition disabled:cursor-not-allowed disabled:opacity-50";

export function buttonClass({
  variant = "secondary",
  size = "md",
  block = false,
  className = "",
}: {
  variant?: ButtonVariant;
  size?: ButtonSize;
  block?: boolean;
  className?: string;
} = {}): string {
  return [BASE, FOCUS_RING, VARIANT[variant], SIZE[size], block ? "w-full" : "", className]
    .filter(Boolean)
    .join(" ");
}

type Styling = { variant?: ButtonVariant; size?: ButtonSize; block?: boolean };

export function Button({
  variant,
  size,
  block,
  className,
  ...props
}: ComponentProps<"button"> & Styling) {
  return <button className={buttonClass({ variant, size, block, className })} {...props} />;
}

export function LinkButton({
  variant,
  size,
  block,
  className,
  ...props
}: ComponentProps<typeof Link> & Styling) {
  return <Link className={buttonClass({ variant, size, block, className })} {...props} />;
}

/**
 * Icon-only. `label` is required and becomes the accessible name -- the whole
 * reason this exists rather than callers hand-rolling a square button and
 * forgetting it.
 */
export function IconButton({
  label,
  outline = true,
  className = "",
  ...props
}: ComponentProps<"button"> & { label: string; outline?: boolean }) {
  return (
    <button
      aria-label={label}
      className={[
        "inline-grid place-items-center rounded-md p-2 text-muted transition hover:text-fg",
        outline ? "border border-line" : "",
        FOCUS_RING,
        className,
      ]
        .filter(Boolean)
        .join(" ")}
      {...props}
    />
  );
}

/** Inline link inside prose. Was five near-copies, one of which lost its hover. */
export function TextLink({ className = "", ...props }: ComponentProps<typeof Link>) {
  return (
    <Link
      className={`rounded-md text-accent underline underline-offset-4 transition hover:text-fg ${FOCUS_RING} ${className}`}
      {...props}
    />
  );
}
