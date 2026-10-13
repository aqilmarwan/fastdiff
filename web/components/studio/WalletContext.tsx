"use client";

import { createContext, useContext, useState, type ReactNode } from "react";

import type { Wallet } from "@/lib/studio/wallet";

type WalletState = { wallet: Wallet; setWallet: (next: Wallet) => void };

const WalletContext = createContext<WalletState | null>(null);

/**
 * One wallet for the app bar and the studio: a generation's response updates
 * it, and the chip in the bar moves with it. Seeded from the server render so
 * the first paint is already right.
 */
export function WalletProvider({ initial, children }: { initial: Wallet; children: ReactNode }) {
  const [wallet, setWallet] = useState(initial);
  return <WalletContext.Provider value={{ wallet, setWallet }}>{children}</WalletContext.Provider>;
}

export function useWallet(): WalletState {
  const state = useContext(WalletContext);
  if (!state) throw new Error("useWallet needs a WalletProvider above it");
  return state;
}
