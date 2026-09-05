import type { ReactNode } from "react";

/**
 * The site's one horizontal measure.
 *
 * The gutter was `px-6` on the site and `px-4 sm:px-6` in the console, so the
 * two halves of the app disagreed about where a page begins on a phone. This is
 * the console's value, because the narrower gutter buys real content width at
 * 390px and the wider one only looked deliberate on desktop, where both agree.
 *
 * The nav uses it too. That is not a nicety: the header and the page below it
 * have to resolve to the same left edge, or the logo sits a few pixels off the
 * h1 underneath it at every breakpoint.
 *
 * `max-w-site` is load-bearing beyond layout. Tailwind v4 tree-shakes `@theme`,
 * so `--container-site` only reaches the shipped stylesheet because this class
 * is written here as a literal string -- and scripts/smoke.mjs asserts that it
 * does. Inlining this container somewhere and dropping the class would remove a
 * theme variable from the build, silently, with nothing but smoke to catch it.
 */
export function Container({
  className = "",
  children,
}: {
  className?: string;
  children: ReactNode;
}) {
  return (
    <div className={`mx-auto w-full max-w-site px-4 sm:px-6 ${className}`}>{children}</div>
  );
}
