import type { Metadata } from "next";
import { Images, KeyRound } from "lucide-react";
import Link from "next/link";
import { Suspense } from "react";

import {
  EmptyState,
  LinkButton,
  ListSkeleton,
  PageHeader,
  StatTile,
  StatusBadge,
  Surface,
} from "@/components/console/ui";
import { limits } from "@/lib/api/ratelimit";
import { requireActor } from "@/lib/console/session";
import { countSince, listGenerations } from "@/lib/repo/generations";
import { listKeys } from "@/lib/repo/keys";

export const metadata: Metadata = { title: "Overview · fastdiff console" };

function monthStart(): Date {
  const now = new Date();
  return new Date(Date.UTC(now.getUTCFullYear(), now.getUTCMonth(), 1));
}

async function Stats() {
  const actor = await requireActor();
  const [used, keys, recent] = await Promise.all([
    countSince(actor, monthStart()),
    listKeys(actor),
    listGenerations(actor, { limit: 1, offset: 0, sort: "created_at", order: "desc" }),
  ]);

  const quota = limits.monthlyQuota();
  const live = keys.filter((key) => !key.revokedAt).length;

  return (
    <div className="grid gap-3 sm:grid-cols-3">
      <StatTile
        label="Generations this month"
        value={used.toLocaleString()}
        hint={`${Math.max(quota - used, 0).toLocaleString()} of ${quota.toLocaleString()} remaining`}
      />
      <StatTile label="Total generations" value={recent.total.toLocaleString()} />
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
    <Surface className="divide-y divide-line">
      {items.map((row) => (
        <Link
          key={row.id}
          href={`/console/generations/${row.id}`}
          className="surface-hover flex items-center gap-4 p-4 transition first:rounded-t-xl last:rounded-b-xl focus-visible:outline-2 focus-visible:-outline-offset-2 focus-visible:outline-accent"
        >
          <div className="min-w-0 flex-1">
            <p className="truncate text-sm text-fg">{row.prompt}</p>
            <p className="mt-0.5 font-mono text-xs text-faint">
              {row.variantId} · {row.steps} steps · {row.width}×{row.height}
            </p>
          </div>
          <StatusBadge status={row.status} />
        </Link>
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
          <Link
            href="/console/generations"
            className="text-sm text-muted transition hover:text-fg"
          >
            View all
          </Link>
        </div>
        <Suspense fallback={<ListSkeleton rows={3} />}>
          <RecentGenerations />
        </Suspense>
      </section>
    </>
  );
}
