import { redirect } from "next/navigation";

import { Topbar } from "@/components/console/Topbar";
import { auth } from "@/lib/auth";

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
      <Topbar user={session.user} />
      <main className="mx-auto w-full max-w-7xl flex-1 px-4 py-8 sm:px-6">{children}</main>
    </div>
  );
}
