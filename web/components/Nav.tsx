"use client";

import Link from "next/link";
import { usePathname } from "next/navigation";
import { Cpu } from "lucide-react";

import { cn } from "@/lib/utils";

const TABS = [
  { href: "/docs", label: "Docs" },
  { href: "/docs/getting-started", label: "Quickstart" },
  { href: "/studio", label: "Playground" },
];

/**
 * Marketing nav for the public site.
 *
 * The live/demo API badge that used to sit here belonged to the studio, where
 * "am I talking to a real GPU?" is the question you actually have. It moved to
 * the studio page; on a landing page it was answering a question nobody asked.
 */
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
              <Link
                key={href}
                href={href}
                className={cn(
                  "rounded-full px-3.5 py-1.5 text-[13px] font-medium transition-colors",
                  active ? "bg-white/10 text-fg" : "text-muted hover:text-fg",
                )}
              >
                {label}
              </Link>
            );
          })}
        </nav>

        <div className="ml-auto flex items-center gap-2">
          <Link
            href="/console"
            className="rounded-full px-3.5 py-1.5 text-[13px] font-medium text-muted transition-colors hover:text-fg"
          >
            Console
          </Link>
          <Link
            href="/signin"
            className="rounded-full btn-glow px-3.5 py-1.5 text-[13px] font-medium text-ink"
          >
            Get an API key
          </Link>
        </div>
      </div>
    </header>
  );
}
