import type { Metadata } from "next";

import { KeyManager } from "@/components/console/KeyManager";
import { serializeKey } from "@/lib/api/serialize";
import { requireActor } from "@/lib/console/session";
import { listKeys } from "@/lib/repo/keys";

export const metadata: Metadata = { title: "API keys · fastdiff console" };

export default async function KeysPage() {
  const actor = await requireActor();
  const keys = await listKeys(actor);

  /* KeyManager renders the page header too: its action opens the create dialog,
     which is client state this server component cannot hold. */
  return <KeyManager keys={keys.map(serializeKey)} />;
}
