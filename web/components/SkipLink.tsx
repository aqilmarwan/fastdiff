import { FOCUS_RING } from "@/components/ui/focus";

/**
 * The first thing in the tab order, on both layouts.
 *
 * Without it a keyboard or screen-reader user pays for the header on every
 * navigation: four links on the marketing nav, and on the console a logo, a
 * docs link, an account menu and five tabs before the page itself begins.
 *
 * `sr-only` until focused, then a real, visible control -- a skip link that
 * stays invisible when focused is worse than none, because sighted keyboard
 * users lose track of where they are.
 *
 * The target is `<main id="main" tabIndex={-1}>`. The negative tabindex is
 * load-bearing: `<main>` is not focusable by default, so several browsers move
 * the visual viewport but leave focus at the top of the document, and the next
 * Tab lands back in the header. It keeps `main` out of the tab order.
 */
export function SkipLink() {
  return (
    <a
      href="#main"
      className={`sr-only rounded-lg focus:not-sr-only focus:fixed focus:top-4 focus:left-4 focus:z-50 focus:border focus:border-line-strong focus:bg-panel focus:px-4 focus:py-2 focus:text-sm focus:text-fg ${FOCUS_RING}`}
    >
      Skip to content
    </a>
  );
}
