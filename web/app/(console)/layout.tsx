import type { Metadata } from "next";
import { redirect } from "next/navigation";

import { SkipLink } from "@/components/SkipLink";
import { Topbar } from "@/components/console/Topbar";
import { auth } from "@/lib/auth";
import { BRAND } from "@/lib/brand";

/** Pages set their own name; the suffix is the brand, from one place. */
export const metadata: Metadata = {
  title: { template: `%s · ${BRAND.name} console`, default: `${BRAND.name} console` },
};

/**
 * The console's auth gate. Every page below this is signed-in only.
 *
 * This guards *navigation*. It is not the security boundary -- that is the
 * owner-scoped repository layer, which holds whether or not a request came
 * through here.
 */
export default async function ConsoleLayout({ children }: { children: React.ReactNode }) {
  const session = await auth();
  if (!session?.user) redirect("/signin");

  return (
    <div className="flex min-h-full flex-col bg-ink">
      <SkipLink />
      <Topbar user={session.user} />
      <main
        id="main"
        tabIndex={-1}
        className="mx-auto w-full max-w-7xl flex-1 px-4 py-8 sm:px-6"
      >
        {children}
      </main>
    </div>
  );
}
