"use client";

import { usePathname } from "next/navigation";

import { LinkButton } from "@/components/ui";
import { cn } from "@/lib/utils";

import { appLinks } from "./links";

/** The app's sections, with the current one marked for sight and for screen readers. */
export function AppNav({ signedIn }: { signedIn: boolean }) {
  const pathname = usePathname();
  const tabs = appLinks(signedIn);

  return (
    <nav aria-label="App" className="hidden items-center gap-1 sm:flex">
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
  );
}
