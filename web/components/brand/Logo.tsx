import { BRAND } from "@/lib/brand";
import { cn } from "@/lib/utils";

/**
 * The mark: a cobalt block with a pink corner and a "c" knocked out of it, the
 * masthead of the Pop editorial direction (docs/brand/directions.md).
 *
 * The letter is a drawn arc, not text. public/favicon.svg is the same drawing,
 * and a favicon cannot load a web font, so a typeset "c" would render in
 * whatever the browser falls back to at exactly the size where shape matters
 * most. A geometric arc is also what survives at 16px: a 2px stroke, an open
 * side, nothing finer to blur.
 */
export function Mark({ size = 24, className }: { size?: number; className?: string }) {
  return (
    <svg width={size} height={size} viewBox="0 0 64 64" aria-hidden className={className}>
      <rect width="64" height="64" fill="var(--color-primary)" />
      <rect x="40" width="24" height="24" fill="var(--color-pop-1)" />
      <path
        d="M37.5 31 A14 14 0 1 0 37.5 49"
        fill="none"
        stroke="var(--color-on-primary)"
        strokeWidth="9"
      />
    </svg>
  );
}

/** Mark plus the name, set in the display face. The name comes from lib/brand.ts. */
export function Logo({ className, size = 24 }: { className?: string; size?: number }) {
  return (
    <span className={cn("inline-flex items-center gap-2.5", className)}>
      <Mark size={size} />
      <span className="font-display text-lg font-extrabold tracking-[-0.03em] [font-stretch:125%]">
        {BRAND.name}
      </span>
    </span>
  );
}
