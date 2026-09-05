"use client";

import * as DropdownMenu from "@radix-ui/react-dropdown-menu";
import { Home, Loader2, LogOut, Settings } from "lucide-react";
import Link from "next/link";
import { useTransition } from "react";

import { signOutAction } from "@/app/(console)/actions";
import { FOCUS_RING, FOCUS_RING_INSET } from "@/components/ui";

type Props = {
  user: { name?: string | null; email?: string | null; image?: string | null };
};

/**
 * Radix rather than a hand-rolled menu: focus trapping, roving tabindex, escape
 * and outside-click dismissal, and the aria wiring are all things that are easy
 * to get subtly wrong and tedious to test.
 *
 * The items carry both `data-highlighted` colours and the shared focus ring,
 * and the two are not redundant. Radix sets `data-highlighted` on pointer hover
 * as well as keyboard traversal, so on its own it is a hover style doing double
 * duty as a focus indicator -- which is why these items used to say
 * `outline-none` and show a keyboard user nothing but a background tint. The
 * ring is `focus-visible:`, never bare `focus:`: Radix moves real DOM focus via
 * its roving tabindex, so a bare `focus:` ring would light up under the mouse
 * too. Ring for keyboard, tint for both.
 *
 * FOCUS_RING_INSET rather than FOCUS_RING because Content is `overflow-hidden`
 * and would clip a positive outline offset on the first and last item.
 */
export function UserMenu({ user }: Props) {
  const [signingOut, startSignOut] = useTransition();
  const label = user.name ?? user.email ?? "Account";
  const initial = (user.name ?? user.email ?? "?").charAt(0).toUpperCase();

  return (
    <DropdownMenu.Root>
      <DropdownMenu.Trigger
        className={`grid size-8 place-items-center rounded-full border border-line bg-panel text-xs font-medium text-fg transition hover:border-line-strong ${FOCUS_RING}`}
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
          className="z-50 w-56 overflow-hidden rounded-lg border border-line bg-panel p-1 shadow-2xl shadow-black/50"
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
              className={`flex cursor-pointer items-center gap-2 rounded-lg px-3 py-2 text-sm text-muted data-highlighted:bg-panel-2 data-highlighted:text-fg ${FOCUS_RING_INSET}`}
            >
              <Settings size={14} aria-hidden />
              Settings
            </Link>
          </DropdownMenu.Item>

          <DropdownMenu.Item asChild>
            <Link
              href="/"
              className={`flex cursor-pointer items-center gap-2 rounded-lg px-3 py-2 text-sm text-muted data-highlighted:bg-panel-2 data-highlighted:text-fg ${FOCUS_RING_INSET}`}
            >
              <Home size={14} aria-hidden />
              fastdiff home
            </Link>
          </DropdownMenu.Item>

          <DropdownMenu.Separator className="my-1 h-px bg-line" />

          {/*
            Not a <form action={...}> wrapped in `asChild`, which is the obvious
            shape and silently does nothing: selecting an Item closes the menu,
            unmounting the form before the submit event can fire. Calling the
            server action from onSelect, with the default prevented so the menu
            stays mounted for the duration, is what actually works.
          */}
          <DropdownMenu.Item
            disabled={signingOut}
            onSelect={(event) => {
              event.preventDefault();
              startSignOut(() => {
                void signOutAction();
              });
            }}
            className={`flex w-full cursor-pointer items-center gap-2 rounded-lg px-3 py-2 text-left text-sm text-muted data-disabled:opacity-50 data-highlighted:bg-panel-2 data-highlighted:text-fg ${FOCUS_RING_INSET}`}
          >
            {signingOut ? (
              <Loader2 size={14} className="animate-spin" aria-hidden />
            ) : (
              <LogOut size={14} aria-hidden />
            )}
            {signingOut ? "Signing out…" : "Sign out"}
          </DropdownMenu.Item>
        </DropdownMenu.Content>
      </DropdownMenu.Portal>
    </DropdownMenu.Root>
  );
}
