"use client";

import Link from "next/link";
import { usePathname } from "next/navigation";
import { Cpu } from "lucide-react";

import { LinkButton } from "@/components/ui";
import { cn } from "@/lib/utils";

const TABS = [
  { href: "/docs", label: "Docs" },
  { href: "/docs/getting-started", label: "Quickstart" },
];

/** Marketing nav for the public site. */
export function Nav() {
  const pathname = usePathname();

  return (
    <header className="sticky top-0 z-50 glass">
      <div className="mx-auto flex h-14 max-w-[1400px] items-center gap-4 px-5">
        <Link href="/" className="flex items-center gap-2.5">
          <span className="grid h-7 w-7 place-items-center rounded-lg btn-glow text-ink">
            <Cpu className="h-4 w-4" strokeWidth={2.5} />
          </span>
          <span className="text-[15px] font-semibold tracking-tight">
            Fast<span className="text-grad">Diff</span>
          </span>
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
          <LinkButton href="/signin" variant="primary" size="sm">
            Get an API key
          </LinkButton>
        </div>
      </div>
    </header>
  );
}
