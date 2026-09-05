import { ArrowRight } from "lucide-react";

import { Container } from "@/components/site/Container";
import { LinkButton, TextLink } from "@/components/ui";

const LINKS = [
  { href: "/docs", label: "API reference" },
  { href: "/docs/getting-started", label: "Quickstart" },
  { href: "/console", label: "Console" },
];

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

        <nav
          aria-label="Footer"
          className="mt-16 flex flex-wrap gap-x-6 gap-y-2 border-t border-line pt-8 text-sm"
        >
          {LINKS.map(({ href, label }) => (
            <TextLink key={href} href={href} className="no-underline hover:underline">
              {label}
            </TextLink>
          ))}
        </nav>
      </Container>
    </footer>
  );
}
