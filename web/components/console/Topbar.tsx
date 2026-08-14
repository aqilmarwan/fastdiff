"use client";

import { Activity, Images, KeyRound, LayoutGrid, Wand2 } from "lucide-react";
import Link from "next/link";
import { usePathname } from "next/navigation";

import { UserMenu } from "./UserMenu";

const TABS = [
  { href: "/console", label: "Overview", icon: LayoutGrid },
  { href: "/console/playground", label: "Playground", icon: Wand2 },
  { href: "/console/generations", label: "Generations", icon: Images },
  { href: "/console/keys", label: "API keys", icon: KeyRound },
  { href: "/console/usage", label: "Usage", icon: Activity },
];

/** `/console` is only active on an exact match, or every tab lights up. */
function isActive(pathname: string, href: string): boolean {
  return href === "/console" ? pathname === href : pathname.startsWith(href);
}

export function Topbar({ user }: { user: { name?: string | null; email?: string | null; image?: string | null } }) {
  const pathname = usePathname();

  return (
    <header className="sticky top-0 z-40 border-b border-line bg-ink/85 backdrop-blur">
      <div className="mx-auto flex h-14 max-w-7xl items-center gap-4 px-4 sm:px-6">
        <Link
          href="/console"
          className="flex items-center gap-2 rounded-md focus-visible:outline-2 focus-visible:outline-offset-4 focus-visible:outline-accent"
        >
          {/* Placeholder mark. Swap for real branding. */}
          <span
            aria-hidden
            className="grid size-6 place-items-center rounded-md bg-accent font-mono text-xs font-bold text-ink"
          >
            f
          </span>
          <span className="text-sm font-semibold tracking-tight text-fg">fastdiff</span>
        </Link>

        <span className="hidden text-faint sm:inline" aria-hidden>
          /
        </span>
        <span className="hidden text-sm text-muted sm:inline">Console</span>

        <div className="ml-auto flex items-center gap-2">
          <Link
            href="/docs"
            className="rounded-lg px-3 py-1.5 text-sm text-muted transition hover:text-fg focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-accent"
          >
            Docs
          </Link>
          <UserMenu user={user} />
        </div>
      </div>

      <nav aria-label="Console" className="mx-auto max-w-7xl px-4 sm:px-6">
        <ul className="-mb-px flex gap-1 overflow-x-auto">
          {TABS.map((tab) => {
            const active = isActive(pathname, tab.href);
            return (
              <li key={tab.href}>
                <Link
                  href={tab.href}
                  aria-current={active ? "page" : undefined}
                  className={`flex items-center gap-2 whitespace-nowrap border-b-2 px-3 py-2.5 text-sm transition focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-accent ${
                    active
                      ? "border-accent text-fg"
                      : "border-transparent text-muted hover:text-fg"
                  }`}
                >
                  <tab.icon size={15} aria-hidden />
                  {tab.label}
                </Link>
              </li>
            );
          })}
        </ul>
      </nav>
    </header>
  );
}
