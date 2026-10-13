"use client";

import Link from "next/link";

import { useWallet } from "@/components/studio/WalletContext";
import { FOCUS_RING } from "@/components/ui";
import { DEFAULT_MODE, modeById } from "@/lib/pricing/config";
import { formatBalance } from "@/lib/pricing/format";

/**
 * Free images left, or credit, in the money colour.
 *
 * Credit shows as images too: a batch costs fractions of a cent, so the dollar
 * figure (rounded down to the cent, never up) can sit still through dozens of
 * images, while the image count moves every time -- and "images left" is the
 * unit a creator actually spends.
 */
export function WalletChip() {
  const { wallet } = useWallet();
  const base = `hidden items-center gap-1.5 border border-line px-2.5 py-1 text-xs text-muted hover:border-line-strong sm:inline-flex ${FOCUS_RING}`;

  if (wallet.kind === "visitor") {
    return (
      <Link href="/signin?callbackUrl=/studio" className={base}>
        <span className="font-semibold tabular-nums text-price">{wallet.freeRemaining}</span>
        free {wallet.freeRemaining === 1 ? "image" : "images"} left today
      </Link>
    );
  }
  const mode = modeById(DEFAULT_MODE)!;
  const images = Math.floor(wallet.balanceMicros / mode.priceMicros);
  return (
    <Link href="/console/usage" className={base} title={`${images.toLocaleString("en-US")} ${mode.label} images`}>
      <span className="font-semibold tabular-nums text-price">{formatBalance(wallet.balanceMicros)}</span>
      <span aria-hidden>·</span>
      <span className="tabular-nums">{images.toLocaleString("en-US")} images</span>
    </Link>
  );
}
