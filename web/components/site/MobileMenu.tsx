"use client";

import * as Dialog from "@radix-ui/react-dialog";
import { Menu, X } from "lucide-react";
import Link from "next/link";
import { usePathname } from "next/navigation";
import { useState } from "react";

import { FOCUS_RING } from "@/components/ui";

export type MenuLink = { href: string; label: string };

/**
 * The nav, on phones.
 *
 * Below the `sm` breakpoint the header has room for the logo and one action,
 * so its links move here: a full-screen sheet, because a creator on a phone is
 * deciding where to go next, not reading. Radix brings the focus trap, Escape
 * to close and the dialog semantics. Following a link closes it.
 */
export function MobileMenu({ links }: { links: MenuLink[] }) {
  const pathname = usePathname();
  // Open on a particular page, not just open: navigating anywhere (a link
  // here, back, forward) changes the path, and the sheet is closed by
  // derivation rather than by an effect resetting state after the fact.
  const [openOn, setOpenOn] = useState<string | null>(null);
  const open = openOn === pathname;

  return (
    <Dialog.Root open={open} onOpenChange={(next) => setOpenOn(next ? pathname : null)}>
      <Dialog.Trigger asChild>
        <button type="button" aria-label="Menu" className={`p-2 text-fg sm:hidden ${FOCUS_RING}`}>
          <Menu size={20} aria-hidden />
        </button>
      </Dialog.Trigger>
      <Dialog.Portal>
        <Dialog.Content className="fixed inset-0 z-50 flex flex-col bg-ink p-5 focus:outline-none">
          <div className="flex items-center justify-between">
            <Dialog.Title className="text-sm text-muted">Menu</Dialog.Title>
            <Dialog.Close asChild>
              <button type="button" aria-label="Close menu" className={`p-2 text-fg ${FOCUS_RING}`}>
                <X size={20} aria-hidden />
              </button>
            </Dialog.Close>
          </div>
          <Dialog.Description className="sr-only">Site navigation</Dialog.Description>
          <nav aria-label="Menu" className="mt-8">
            <ul className="divide-y divide-line border-y border-line">
              {links.map(({ href, label }) => {
                const active = pathname.startsWith(href);
                return (
                  <li key={href}>
                    <Link
                      href={href}
                      onClick={() => setOpenOn(null)}
                      aria-current={active ? "page" : undefined}
                      className={`display block py-5 text-4xl ${FOCUS_RING} ${active ? "text-fg" : "text-muted"}`}
                    >
                      {label}
                    </Link>
                  </li>
                );
              })}
            </ul>
          </nav>
        </Dialog.Content>
      </Dialog.Portal>
    </Dialog.Root>
  );
}
