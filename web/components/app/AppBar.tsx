import Link from "next/link";

import { Logo } from "@/components/brand/Logo";
import { UserMenu } from "@/components/console/UserMenu";
import { FOCUS_RING, LinkButton } from "@/components/ui";
import { BRAND } from "@/lib/brand";
import type { Viewer } from "@/lib/studio/wallet";

import { MobileMenu } from "@/components/site/MobileMenu";

import { AppNav } from "./AppNav";
import { WalletChip } from "./WalletChip";

/**
 * The app's top bar: where you are, what you can spend, who you are.
 *
 * The wallet chip is always visible because it is the product's promise made
 * concrete -- free images left, or credit in mint -- and the place more of
 * either is one click away.
 */
export function AppBar({ viewer }: { viewer: Viewer }) {
  return (
    <header className="sticky top-0 z-40 h-14 border-b border-line bg-ink/90 backdrop-blur">
      <div className="flex h-full items-center gap-6 px-5">
        <Link href="/" aria-label={`${BRAND.name} home`} className={`text-fg ${FOCUS_RING}`}>
          <Logo />
        </Link>
        <AppNav signedIn={Boolean(viewer.user)} />
        <div className="ml-auto flex items-center gap-3">
          <WalletChip />
          {viewer.user ? (
            <UserMenu user={viewer.user} />
          ) : (
            <LinkButton href="/signin?callbackUrl=/studio" variant="primary" size="sm">
              Sign up free
            </LinkButton>
          )}
          <MobileMenu
            links={[
              { href: "/studio", label: "Studio" },
              ...(viewer.user
                ? [
                    { href: "/console/generations", label: "Library" },
                    { href: "/billing", label: "Billing" },
                  ]
                : [{ href: "/pricing", label: "Pricing" }]),
              { href: "/docs", label: "API" },
            ]}
          />
        </div>
      </div>
    </header>
  );
}
