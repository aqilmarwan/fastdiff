import type { Metadata } from "next";

import { KeyManager } from "@/components/console/KeyManager";
import { UsageSection } from "@/components/developers/Usage";
import { LinkButton } from "@/components/ui";
import { serializeKey } from "@/lib/api/serialize";
import { requireActor } from "@/lib/console/session";
import { listKeys } from "@/lib/repo/keys";

export const metadata: Metadata = { title: "Developers" };

/**
 * The API side of an account: keys and what they have been used for. Credit is
 * shared with the studio, so there is no second balance to manage here -- it is
 * on the billing page, like everything else money.
 */
export default async function DevelopersPage() {
  const actor = await requireActor("/developers");
  const keys = await listKeys(actor);

  return (
    <div className="mx-auto max-w-5xl space-y-14 px-5 py-12">
      <div>
        <h1 className="display text-5xl sm:text-6xl">Developers</h1>
        <p className="mt-3 max-w-2xl text-muted">
          The same images over an API, at the same prices, from the same credit as the studio.
        </p>
        <div className="mt-6 flex flex-wrap gap-3">
          <LinkButton href="/docs/getting-started" variant="secondary">
            Quickstart
          </LinkButton>
          <LinkButton href="/docs" variant="secondary">
            API reference
          </LinkButton>
        </div>
      </div>
      {/* KeyManager renders its own header: its action opens the create
          dialog, which is client state this server component cannot hold. */}
      <KeyManager keys={keys.map(serializeKey)} />
      <UsageSection />
    </div>
  );
}
