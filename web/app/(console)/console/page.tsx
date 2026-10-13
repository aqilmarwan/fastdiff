import type { Metadata } from "next";
import { Images, KeyRound } from "lucide-react";
import { Suspense } from "react";

import {
  EmptyState,
  LinkButton,
  ListSkeleton,
  PageHeader,
  StatTile,
  ListRow,
  StatusBadge,
  Surface,
} from "@/components/ui";
import { DEFAULT_MODE, microsToUsd, modeById } from "@/lib/pricing/config";
import { formatUsd } from "@/lib/pricing/format";
import { precisionOf } from "@/lib/precision";
import { requireActor } from "@/lib/console/session";
import { balanceMicros } from "@/lib/repo/credits";
import { countSince, listGenerations } from "@/lib/repo/generations";
import { listKeys } from "@/lib/repo/keys";

export const metadata: Metadata = { title: "Overview" };

function monthStart(): Date {
  const now = new Date();
  return new Date(Date.UTC(now.getUTCFullYear(), now.getUTCMonth(), 1));
}

async function Stats() {
  const actor = await requireActor();
  const [balance, used, keys] = await Promise.all([
    balanceMicros(actor),
    countSince(actor, monthStart()),
    listKeys(actor),
  ]);

  const fast = modeById(DEFAULT_MODE)!;
  const live = keys.filter((key) => !key.revokedAt).length;

  return (
    <div className="grid gap-3 sm:grid-cols-3">
      {/* Credit first: it is what decides whether the next request runs. */}
      <StatTile
        label="Credit"
        value={formatUsd(microsToUsd(balance))}
        hint={`About ${Math.floor(balance / fast.priceMicros).toLocaleString()} ${fast.label} images`}
      />
      <StatTile label="Generations this month" value={used.toLocaleString()} />
      <StatTile
        label="Active API keys"
        value={live.toLocaleString()}
        hint={keys.length > live ? `${keys.length - live} revoked` : undefined}
      />
    </div>
  );
}

function StatsSkeleton() {
  return (
    <div className="grid gap-3 sm:grid-cols-3" aria-busy="true">
      {[0, 1, 2].map((index) => (
        <Surface key={index} className="h-[92px] animate-pulse" />
      ))}
    </div>
  );
}

async function RecentGenerations() {
  const actor = await requireActor();
  const { items } = await listGenerations(actor, {
    limit: 5,
    offset: 0,
    sort: "created_at",
    order: "desc",
  });

  if (items.length === 0) {
    return (
      <EmptyState
        icon={<Images size={18} aria-hidden />}
        title="Nothing here yet"
        description="Queue your first generation from the API and it will show up here with its measured latency and VRAM."
        action={
          <>
            <LinkButton href="/docs/getting-started" variant="primary">
              Getting started
            </LinkButton>
            <LinkButton href="/console/keys">Create an API key</LinkButton>
          </>
        }
      />
    );
  }

  return (
    <Surface className="divide-y divide-line overflow-hidden">
      {items.map((row) => (
        <ListRow
          key={row.id}
          href={`/console/generations/${row.id}`}
          accent={precisionOf(row.variantId)}
          title={row.prompt}
          meta={`${row.variantId} · ${row.steps} steps · ${row.width}×${row.height}`}
          trailing={<StatusBadge status={row.status} />}
        />
      ))}
    </Surface>
  );
}

export default function ConsoleOverviewPage() {
  return (
    <>
      <PageHeader
        title="Overview"
        description="Your generations, keys, and quota at a glance."
        action={
          <LinkButton href="/console/keys" variant="primary">
            <KeyRound size={15} aria-hidden />
            Create API key
          </LinkButton>
        }
      />

      <Suspense fallback={<StatsSkeleton />}>
        <Stats />
      </Suspense>

      <section className="mt-10">
        <div className="mb-3 flex items-center justify-between">
          <h2 className="text-sm font-medium text-fg">Recent generations</h2>
          <LinkButton href="/console/generations" variant="ghost" size="sm">
            View all
          </LinkButton>
        </div>
        <Suspense fallback={<ListSkeleton rows={3} />}>
          <RecentGenerations />
        </Suspense>
      </section>
    </>
  );
}
