import { Activity } from "lucide-react";
import { Suspense } from "react";

import {
  EmptyState,
  LinkButton,
  ListSkeleton,
  PageHeader,
  Panel,
  StatTile,
} from "@/components/ui";
import { DEFAULT_MODE, modeById } from "@/lib/pricing/config";
import { formatBalance } from "@/lib/pricing/format";
import { requireActor } from "@/lib/console/session";
import { balanceMicros } from "@/lib/repo/credits";
import { countSince } from "@/lib/repo/generations";
import { summarize } from "@/lib/repo/usage";


const WINDOW_DAYS = 30;

/** Bars rather than a chart library: one series, thirty points, no interaction. */
type Day = { day: string; requests: number; errors: number };

/**
 * One slot per day of the window, quiet days included at zero. Plotting only
 * the days that had traffic made a single busy day one bar the width of the
 * whole chart, which reads as a rendering fault rather than as "one day".
 */
function everyDay(data: Day[], days: number, now = new Date()): Day[] {
  const byDay = new Map(data.map((d) => [d.day, d]));
  return Array.from({ length: days }, (_, i) => {
    const day = new Date(Date.UTC(now.getUTCFullYear(), now.getUTCMonth(), now.getUTCDate() - (days - 1 - i)))
      .toISOString()
      .slice(0, 10);
    return byDay.get(day) ?? { day, requests: 0, errors: 0 };
  });
}

function Bars({ data: busy }: { data: Day[] }) {
  const data = everyDay(busy, WINDOW_DAYS);
  const peak = Math.max(...data.map((d) => d.requests), 1);

  return (
    <Panel title="Requests per day">
      <ul className="mt-1 flex h-32 items-end gap-1">
        {data.map((point) => (
          // h-full: the bar's height is a percentage, and of a list item with no
          // height of its own every bar computed to zero.
          <li key={point.day} className="group relative flex h-full flex-1 items-end">
            <div
              className="w-full rounded-md bg-primary/70 transition group-hover:bg-primary"
              style={{ height: point.requests > 0 ? `${Math.max((point.requests / peak) * 100, 4)}%` : "1px" }}
            />
            <span className="sr-only">
              {point.day}: {point.requests} requests, {point.errors} errors
            </span>
            <span
              aria-hidden
              className="pointer-events-none absolute bottom-full left-1/2 z-10 mb-1 -translate-x-1/2 whitespace-nowrap rounded-md border border-line bg-panel px-2 py-1 font-mono text-xs text-fg opacity-0 transition group-hover:opacity-100"
            >
              {point.day} · {point.requests}
            </span>
          </li>
        ))}
      </ul>
    </Panel>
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
  const actor = await requireActor("/developers");

  const [summary, used, balance] = await Promise.all([
    summarize(actor, windowStart()),
    countSince(actor, monthStart()),
    balanceMicros(actor),
  ]);

  if (summary.totalRequests === 0) {
    return (
      <EmptyState
        icon={<Activity size={18} aria-hidden />}
        title="No requests yet"
        description="Once you start calling the API, request volume, error rate, and spending will appear here."
        action={
          <LinkButton href="/docs/getting-started" variant="primary">
            Make your first request
          </LinkButton>
        }
      />
    );
  }

  const fast = modeById(DEFAULT_MODE)!;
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
          label="Credit"
          value={formatBalance(balance)}
          hint={`${used.toLocaleString()} generations this month · about ${Math.floor(balance / fast.priceMicros).toLocaleString()} ${fast.label} images left`}
        />
      </div>

      {summary.byDay.length > 0 ? <Bars data={summary.byDay} /> : null}

      <Panel title="Recent requests" flush>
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
      </Panel>
    </div>
  );
}

/** API usage over the last month, for the developers page. */
export function UsageSection() {
  return (
    <section aria-labelledby="usage">
      <PageHeader title="Usage" description={`Request volume and spending over the last ${WINDOW_DAYS} days.`} />
      <Suspense fallback={<ListSkeleton rows={5} />}>
        <UsageBody />
      </Suspense>
    </section>
  );
}
