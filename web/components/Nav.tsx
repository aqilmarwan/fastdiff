"use client";

import Link from "next/link";
import { usePathname } from "next/navigation";

import { Container } from "@/components/site/Container";
import { LinkButton } from "@/components/ui";
import { cn } from "@/lib/utils";
import { BRAND } from "@/lib/brand";

const TABS = [
  { href: "/docs", label: "Docs" },
  { href: "/docs/getting-started", label: "Quickstart" },
];

/** Marketing nav for the public site. */
export function Nav() {
  const pathname = usePathname();

  return (
    <header className="sticky top-0 z-50 glass">
      <Container className="flex h-14 items-center gap-4">
        <Link href="/" className="flex items-center gap-2.5 text-base text-fg">
          <span
            aria-hidden
            className="grid size-6 place-items-center rounded-md bg-accent font-mono text-xs font-medium text-ink"
          >
            f
          </span>
          {BRAND.name}
        </Link>

        <nav className="ml-2 hidden items-center gap-1 sm:flex">
          {TABS.map(({ href, label }) => {
            const active =
              href === "/docs" ? pathname === href : pathname.startsWith(href);
            return (
              <LinkButton
                key={href}
                href={href}
                variant="ghost"
                size="sm"
                aria-current={active ? "page" : undefined}
                className={cn(active && "text-fg")}
              >
                {label}
              </LinkButton>
            );
          })}
        </nav>

        <div className="ml-auto flex items-center gap-2">
          <LinkButton href="/console" variant="ghost" size="sm">
            Console
          </LinkButton>
          {/* /signin is now a page of this site, so the nav should say when you
              are on it. Hiding the CTA instead would shift the whole bar. */}
          <LinkButton
            href="/signin"
            variant="primary"
            size="sm"
            aria-current={pathname === "/signin" ? "page" : undefined}
          >
            Get an API key
          </LinkButton>
        </div>
      </Container>
    </header>
  );
}
