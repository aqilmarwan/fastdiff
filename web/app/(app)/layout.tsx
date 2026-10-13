import { AppBar } from "@/components/app/AppBar";
import { SkipLink } from "@/components/SkipLink";
import { WalletProvider } from "@/components/studio/WalletContext";
import { currentViewer } from "@/lib/studio/wallet";

/**
 * The app: the studio now, the library and billing as they move out of the
 * console. Open to visitors -- the studio is the no-signup playground -- so the
 * viewer is read here, once, for the bar and the page alike.
 */
export default async function AppLayout({ children }: { children: React.ReactNode }) {
  const viewer = await currentViewer();
  return (
    <WalletProvider initial={viewer.wallet}>
      <SkipLink />
      <AppBar viewer={viewer} />
      <main id="main" tabIndex={-1} className="flex-1">
        {children}
      </main>
    </WalletProvider>
  );
}
