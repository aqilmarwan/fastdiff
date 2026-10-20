"use client";

import Link from "next/link";
import { usePathname } from "next/navigation";

import { Logo } from "@/components/brand/Logo";
import { Container } from "@/components/site/Container";
import { MobileMenu } from "@/components/site/MobileMenu";
import { LinkButton } from "@/components/ui";
import { cn } from "@/lib/utils";
import { BRAND } from "@/lib/brand";

const TABS = [
  { href: "/studio", label: "Studio" },
  { href: "/pricing", label: "Pricing" },
  { href: "/models", label: "Models" },
  { href: "/docs/getting-started", label: "API" },
];

/** Marketing nav for the public site; Video joins it once clips are sold (lib/video/service.ts). */
export function Nav({ video = false }: { video?: boolean }) {
  const pathname = usePathname();
  const tabs = video ? [TABS[0], { href: "/video", label: "Video" }, ...TABS.slice(1)] : TABS;

  return (
    <header className="sticky top-0 z-50 glass">
      <Container className="flex h-14 items-center gap-4">
        <Link href="/" className="text-fg" aria-label={`${BRAND.name} home`}>
          <Logo />
        </Link>

        <nav className="ml-2 hidden items-center gap-1 sm:flex">
          {tabs.map(({ href, label }) => {
            const active = pathname.startsWith(href);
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
          <LinkButton
            href="/signin"
            variant="ghost"
            size="sm"
            aria-current={pathname === "/signin" ? "page" : undefined}
            className={cn("hidden sm:inline-flex", pathname === "/signin" && "text-fg")}
          >
            Sign in
          </LinkButton>
          {/* Creators first: the primary action is making an image, free, not
              getting an API key. Developers find the API in the tabs. */}
          <LinkButton href="/studio" variant="primary" size="sm">
            Start free
          </LinkButton>
          <MobileMenu links={[...tabs, { href: "/signin", label: "Sign in" }]} />
        </div>
      </Container>
    </header>
  );
}
