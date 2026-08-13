"use client";

import * as DropdownMenu from "@radix-ui/react-dropdown-menu";
import { LogOut, Settings, User } from "lucide-react";
import Link from "next/link";

import { signOutAction } from "@/app/(console)/actions";

type Props = {
  user: { name?: string | null; email?: string | null; image?: string | null };
};

/**
 * Radix rather than a hand-rolled menu: focus trapping, roving tabindex, escape
 * and outside-click dismissal, and the aria wiring are all things that are easy
 * to get subtly wrong and tedious to test.
 */
export function UserMenu({ user }: Props) {
  const label = user.name ?? user.email ?? "Account";
  const initial = (user.name ?? user.email ?? "?").charAt(0).toUpperCase();

  return (
    <DropdownMenu.Root>
      <DropdownMenu.Trigger
        className="grid size-8 place-items-center rounded-full border border-line bg-panel text-xs font-medium text-fg transition hover:border-line-strong focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-accent"
        aria-label={`Account menu for ${label}`}
      >
        {user.image ? (
          /* Avatar host is the OAuth provider's CDN; not worth a remotePatterns entry. */
          // eslint-disable-next-line @next/next/no-img-element
          <img src={user.image} alt="" className="size-full rounded-full object-cover" />
        ) : (
          initial
        )}
      </DropdownMenu.Trigger>

      <DropdownMenu.Portal>
        <DropdownMenu.Content
          align="end"
          sideOffset={8}
          className="z-50 w-56 overflow-hidden rounded-xl border border-line bg-panel p-1 shadow-2xl shadow-black/50"
        >
          <div className="px-3 py-2">
            <p className="truncate text-sm text-fg">{label}</p>
            {user.email ? (
              <p className="truncate text-xs text-faint">{user.email}</p>
            ) : null}
          </div>

          <DropdownMenu.Separator className="my-1 h-px bg-line" />

          <DropdownMenu.Item asChild>
            <Link
              href="/console/settings"
              className="flex cursor-pointer items-center gap-2 rounded-lg px-3 py-2 text-sm text-muted outline-none data-highlighted:bg-panel-2 data-highlighted:text-fg"
            >
              <Settings size={14} aria-hidden />
              Settings
            </Link>
          </DropdownMenu.Item>

          <DropdownMenu.Item asChild>
            <Link
              href="/"
              className="flex cursor-pointer items-center gap-2 rounded-lg px-3 py-2 text-sm text-muted outline-none data-highlighted:bg-panel-2 data-highlighted:text-fg"
            >
              <User size={14} aria-hidden />
              Back to studio
            </Link>
          </DropdownMenu.Item>

          <DropdownMenu.Separator className="my-1 h-px bg-line" />

          <DropdownMenu.Item asChild>
            <form action={signOutAction}>
              <button
                type="submit"
                className="flex w-full cursor-pointer items-center gap-2 rounded-lg px-3 py-2 text-left text-sm text-muted outline-none data-highlighted:bg-panel-2 data-highlighted:text-fg"
              >
                <LogOut size={14} aria-hidden />
                Sign out
              </button>
            </form>
          </DropdownMenu.Item>
        </DropdownMenu.Content>
      </DropdownMenu.Portal>
    </DropdownMenu.Root>
  );
}
