import type { Metadata } from "next";
import { Images } from "lucide-react";
import Link from "next/link";
import { Suspense } from "react";

import {
  EmptyState,
  LinkButton,
  ListSkeleton,
  PageHeader,
  ListRow,
  StatusBadge,
  Surface,
  buttonClass,
} from "@/components/ui";
import { GENERATION_STATUSES } from "@/lib/api/schemas";
import { precisionOf } from "@/lib/precision";
import { requireActor } from "@/lib/console/session";
import { listGenerations } from "@/lib/repo/generations";
import type { Generation } from "@/lib/db/schema";

export const metadata: Metadata = { title: "Generations · fastdiff console" };

const PAGE_SIZE = 20;

type Search = { status?: string; page?: string };

function isStatus(value: string | undefined): value is Generation["status"] {
  return !!value && (GENERATION_STATUSES as readonly string[]).includes(value);
}

async function Results({ search }: { search: Search }) {
  const actor = await requireActor();
  const page = Math.max(1, Number(search.page) || 1);
  const status = isStatus(search.status) ? search.status : undefined;

  const { items, total } = await listGenerations(actor, {
    limit: PAGE_SIZE,
    offset: (page - 1) * PAGE_SIZE,
    status,
    sort: "created_at",
    order: "desc",
  });

  if (items.length === 0) {
    return status ? (
      <EmptyState
        icon={<Images size={18} aria-hidden />}
        title={`No ${status} generations`}
        description="Nothing matches this filter. Try clearing it to see everything."
        action={<LinkButton href="/console/generations">Clear filter</LinkButton>}
      />
    ) : (
      <EmptyState
        icon={<Images size={18} aria-hidden />}
        title="No generations yet"
        description="Queue one through the API and it will appear here with its measured latency, throughput, and peak VRAM."
        action={
          <LinkButton href="/docs/getting-started" variant="primary">
            Getting started
          </LinkButton>
        }
      />
    );
  }

  const pages = Math.ceil(total / PAGE_SIZE);

  return (
    <>
      <Surface className="divide-y divide-line overflow-hidden">
        {items.map((row) => (
          <ListRow
            key={row.id}
            href={`/console/generations/${row.id}`}
            accent={precisionOf(row.variantId)}
            title={row.prompt}
            meta={`${row.variantId} · ${row.steps} steps · ${row.width}×${row.height} · ${new Date(row.createdAt).toLocaleString()}`}
            trailing={
              <>
                {row.metrics ? (
                  <span className="hidden font-mono text-xs text-muted tabular-nums sm:inline">
                    {(row.metrics.latencyMs.total / 1000).toFixed(2)}s
                  </span>
                ) : null}
                <StatusBadge status={row.status} />
              </>
            }
          />
        ))}
      </Surface>

      {pages > 1 ? (
        <nav className="mt-4 flex items-center justify-between" aria-label="Pagination">
          <p className="text-sm text-faint">
            Page {page} of {pages} · {total.toLocaleString()} total
          </p>
          <div className="flex gap-2">
            {page > 1 ? (
              <LinkButton
                href={`/console/generations?page=${page - 1}${status ? `&status=${status}` : ""}`}
              >
                Previous
              </LinkButton>
            ) : null}
            {page < pages ? (
              <LinkButton
                href={`/console/generations?page=${page + 1}${status ? `&status=${status}` : ""}`}
              >
                Next
              </LinkButton>
            ) : null}
          </div>
        </nav>
      ) : null}
    </>
  );
}

export default async function GenerationsPage({
  searchParams,
}: {
  searchParams: Promise<Search>;
}) {
  const search = await searchParams;
  const active = isStatus(search.status) ? search.status : undefined;

  return (
    <>
      <PageHeader title="Generations" description="Every job you have queued, newest first." />

      <div className="mb-4 flex flex-wrap gap-2" role="group" aria-label="Filter by status">
        <Link
          href="/console/generations"
          aria-current={active ? undefined : "true"}
          className={buttonClass({ variant: active ? "secondary" : "primary" })}
        >
          All
        </Link>
        {GENERATION_STATUSES.map((status) => (
          <Link
            key={status}
            href={`/console/generations?status=${status}`}
            aria-current={active === status ? "true" : undefined}
            className={buttonClass({ variant: active === status ? "primary" : "secondary" })}
          >
            {status}
          </Link>
        ))}
      </div>

      <Suspense key={`${search.status}-${search.page}`} fallback={<ListSkeleton />}>
        <Results search={search} />
      </Suspense>
    </>
  );
}
