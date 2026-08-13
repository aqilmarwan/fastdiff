import type { Metadata } from "next";

import { KeyManager } from "@/components/console/KeyManager";
import { PageHeader } from "@/components/console/ui";
import { serializeKey } from "@/lib/api/serialize";
import { requireActor } from "@/lib/console/session";
import { listKeys } from "@/lib/repo/keys";

export const metadata: Metadata = { title: "API keys · fastdiff console" };

export default async function KeysPage() {
  const actor = await requireActor();
  const keys = await listKeys(actor);

  return (
    <>
      <PageHeader
        title="API keys"
        description="Keys authenticate requests to /v1. Secrets are stored hashed and shown only once."
      />
      <KeyManager keys={keys.map(serializeKey)} />
    </>
  );
}
