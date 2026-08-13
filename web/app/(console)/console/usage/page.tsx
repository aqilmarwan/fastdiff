import type { Metadata } from "next";
import { Activity } from "lucide-react";
import { Suspense } from "react";

import {
  EmptyState,
  LinkButton,
  ListSkeleton,
  PageHeader,
  StatTile,
  Surface,
} from "@/components/console/ui";
import { limits } from "@/lib/api/ratelimit";
import { requireActor } from "@/lib/console/session";
import { countSince } from "@/lib/repo/generations";
import { summarize } from "@/lib/repo/usage";

export const metadata: Metadata = { title: "Usage · fastdiff console" };

const WINDOW_DAYS = 30;

/** Bars rather than a chart library: one series, thirty points, no interaction. */
function Bars({ data }: { data: { day: string; requests: number; errors: number }[] }) {
  const peak = Math.max(...data.map((d) => d.requests), 1);

  return (
    <Surface className="p-4">
      <h2 className="text-sm font-medium text-fg">Requests per day</h2>
      <ul className="mt-4 flex h-32 items-end gap-1">
        {data.map((point) => (
          <li key={point.day} className="group relative flex-1">
            <div
              className="w-full rounded-sm bg-accent/70 transition group-hover:bg-accent"
              style={{ height: `${Math.max((point.requests / peak) * 100, 2)}%` }}
            />
            <span className="sr-only">
              {point.day}: {point.requests} requests, {point.errors} errors
            </span>
            <span
              aria-hidden
              className="pointer-events-none absolute bottom-full left-1/2 z-10 mb-1 -translate-x-1/2 whitespace-nowrap rounded border border-line bg-panel px-2 py-1 font-mono text-xs text-fg opacity-0 transition group-hover:opacity-100"
            >
              {point.day} · {point.requests}
            </span>
          </li>
        ))}
      </ul>
    </Surface>
  );
}

function monthStart(): Date {
  const now = new Date();
  return new Date(Date.UTC(now.getUTCFullYear(), now.getUTCMonth(), 1));
}

function windowStart(): Date {
  return new Date(Date.now() - WINDOW_DAYS * 86_400_000);
}

async function UsageBody() {
  const actor = await requireActor();

  const [summary, used] = await Promise.all([
    summarize(actor, windowStart()),
    countSince(actor, monthStart()),
  ]);

  if (summary.totalRequests === 0) {
    return (
      <EmptyState
        icon={<Activity size={18} aria-hidden />}
        title="No requests yet"
        description="Once you start calling the API, request volume, error rate, and quota usage will appear here."
        action={
          <LinkButton href="/docs/getting-started" variant="primary">
            Make your first request
          </LinkButton>
        }
      />
    );
  }

  const quota = limits.monthlyQuota();
  const errorRate = (summary.errorRequests / summary.totalRequests) * 100;

  return (
    <div className="space-y-6">
      <div className="grid gap-3 sm:grid-cols-3">
        <StatTile
          label={`Requests · ${WINDOW_DAYS}d`}
          value={summary.totalRequests.toLocaleString()}
        />
        <StatTile
          label="Error rate"
          value={`${errorRate.toFixed(1)}%`}
          hint={`${summary.errorRequests.toLocaleString()} failed`}
        />
        <StatTile
          label="Quota used"
          value={`${used} / ${quota}`}
          hint={`${Math.max(quota - used, 0)} generations left this month`}
        />
      </div>

      {summary.byDay.length > 0 ? <Bars data={summary.byDay} /> : null}

      <Surface>
        <h2 className="border-b border-line px-4 py-3 text-sm font-medium text-fg">
          Recent requests
        </h2>
        <ul className="divide-y divide-line">
          {summary.recent.map((event, index) => (
            <li key={index} className="flex items-center gap-4 px-4 py-2.5 font-mono text-xs">
              <span
                className={
                  event.status >= 400 ? "w-10 shrink-0 text-bad" : "w-10 shrink-0 text-good"
                }
              >
                {event.status}
              </span>
              <span className="w-14 shrink-0 text-muted">{event.method}</span>
              <span className="min-w-0 flex-1 truncate text-fg">{event.route}</span>
              <span className="shrink-0 text-faint tabular-nums">{event.durationMs}ms</span>
              <span className="hidden shrink-0 text-faint sm:inline">
                {new Date(event.createdAt).toLocaleTimeString()}
              </span>
            </li>
          ))}
        </ul>
      </Surface>
    </div>
  );
}

export default function UsagePage() {
  return (
    <>
      <PageHeader
        title="Usage"
        description={`Request volume and quota over the last ${WINDOW_DAYS} days.`}
      />
      <Suspense fallback={<ListSkeleton rows={5} />}>
        <UsageBody />
      </Suspense>
    </>
  );
}
