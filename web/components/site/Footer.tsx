import { ArrowRight } from "lucide-react";

import { PauseMotion } from "@/components/media/PauseMotion";
import { Container } from "@/components/site/Container";
import { LinkButton } from "@/components/ui";
import { FREE } from "@/lib/pricing/config";
import { BRAND } from "@/lib/brand";

const LINKS = [
  { href: "/studio", label: "Studio" },
  { href: "/pricing", label: "Pricing" },
  { href: "/models", label: "Models" },
  { href: "/docs/getting-started", label: "Quickstart" },
  { href: "/docs", label: "API reference" },
  { href: "/acceptable-use", label: "Acceptable use" },
];

/**
 * Fixed, not `new Date().getFullYear()`.
 *
 * The site pages are statically rendered, so a computed year would be frozen at
 * build time anyway -- it would look dynamic while being exactly as stale as a
 * literal, just less obviously so. A constant is honest about that, and it is
 * one edit when the year turns.
 */
const COPYRIGHT_YEAR = 2026;

/**
 * The site's one exit, and its closing call to action.
 *
 * The landing page used to end with a standalone CTA section that existed only
 * there, so the docs and quickstart pages simply stopped -- a reader who
 * finished the quickstart had nowhere obvious to go next. Moving it into the
 * layout means every public page ends the same way, and the landing page loses
 * a section rather than gaining one.
 */
export function Footer({ video = false }: { video?: boolean }) {
  const links = video ? [LINKS[0], { href: "/video", label: "Video" }, ...LINKS.slice(1)] : LINKS;
  return (
    <footer className="mt-section border-t border-line">
      <Container className="py-16">
        <div className="flex flex-wrap items-end justify-between gap-8">
          <div>
            <h2 className="display text-4xl text-fg">Your first batch is free.</h2>
            <p className="mt-3 max-w-sm text-base leading-relaxed text-muted">
              {FREE.anonymousDailyImages} images, no account. Sign up and get {FREE.signupImages} more.
            </p>
          </div>
          <LinkButton href="/studio" variant="primary" size="lg">
            Open the studio
            <ArrowRight size={16} aria-hidden />
          </LinkButton>
        </div>

        <div className="mt-16 border-t border-line pt-8">
          {/* ghost, not TextLink. These are navigation, which is what ghost is
              for per components/ui/button.tsx, and it matches the Docs and
              Quickstart links in the header. TextLink is the prose link, and
              underlining three standalone nav items reads heavier than it
              should. It was also written here as `no-underline hover:underline`
              over a TextLink, which does nothing at all: `underline` and
              `no-underline` set the same property, and the winner is decided by
              order in the compiled stylesheet, not order in the class attribute.
              -ml-3 cancels the button's padding so the first label sits on the
              same left edge as the copyright line below it. */}
          <nav aria-label="Footer" className="-ml-3 flex flex-wrap">
            {links.map(({ href, label }) => (
              <LinkButton key={href} href={href} variant="ghost" size="sm">
                {label}
              </LinkButton>
            ))}
          </nav>

          {/* The fine print: whose site this is, and the pause for every loop on it. */}
          <div className="mt-6 flex flex-wrap items-center justify-between gap-x-6 gap-y-2 text-xs text-faint">
            <p className="flex items-center gap-6">
              <span>&copy; {COPYRIGHT_YEAR} {BRAND.name}</span>
              {/* Stops every loop on the site and remembers it (WCAG 2.2.2). */}
              <PauseMotion />
            </p>

          </div>
        </div>
      </Container>
    </footer>
  );
}
