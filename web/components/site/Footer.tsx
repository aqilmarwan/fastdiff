import { ArrowRight } from "lucide-react";

import { Container } from "@/components/site/Container";
import { FOCUS_RING, LinkButton, TextLink } from "@/components/ui";

const LINKS = [
  { href: "/docs", label: "API reference" },
  { href: "/docs/getting-started", label: "Quickstart" },
  { href: "/console", label: "Console" },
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
export function Footer() {
  return (
    <footer className="mt-section border-t border-line">
      <Container className="py-16">
        <div className="flex flex-wrap items-end justify-between gap-8">
          <div>
            <h2 className="text-2xl text-fg">A key and one request</h2>
            <p className="mt-3 max-w-sm text-base leading-relaxed text-muted">
              Sign in with GitHub or Google, create a key, and you are one curl away.
            </p>
          </div>
          <LinkButton href="/signin" variant="primary" size="lg">
            Start building
            <ArrowRight size={16} aria-hidden />
          </LinkButton>
        </div>

        <div className="mt-16 border-t border-line pt-8">
          <nav aria-label="Footer" className="flex flex-wrap gap-x-6 gap-y-2 text-sm">
            {LINKS.map(({ href, label }) => (
              <TextLink key={href} href={href} className="no-underline hover:underline">
                {label}
              </TextLink>
            ))}
          </nav>

          {/* The two pieces of fine print, on one line: whose site this is, and
              whose photograph the hero is built from. */}
          <div className="mt-6 flex flex-wrap items-center justify-between gap-x-6 gap-y-2 text-xs text-faint">
            <p>&copy; {COPYRIGHT_YEAR} fastdiff</p>

            {/* Not decoration. The hero band derives from a Commons photograph
                published CC BY 2.0 with AttributionRequired set, so this credit
                is a licence condition. scripts/wafer.py has the provenance. */}
            <p>
              Wafer image by .RGB.,{" "}
              <a
                href="https://creativecommons.org/licenses/by/2.0"
                rel="license noopener noreferrer"
                target="_blank"
                className={`rounded-sm underline underline-offset-4 hover:text-muted ${FOCUS_RING}`}
              >
                CC BY 2.0
              </a>
            </p>
          </div>
        </div>
      </Container>
    </footer>
  );
}
