/**
 * GET /v1/usage -- request counts, error rate, and quota headroom.
 *
 * Reports the same numbers the rate limiter and quota enforce, because both read
 * the same tables. There is no separate counter that can drift from what you are
 * actually charged against.
 */

import { authenticated, ok } from "@/lib/api/handler";
import { limits } from "@/lib/api/ratelimit";
import { usageQuery } from "@/lib/api/schemas";
import { parseQuery } from "@/lib/api/validate";
import { preflight } from "@/lib/api/cors";
import { countSince } from "@/lib/repo/generations";
import { summarize } from "@/lib/repo/usage";

export const OPTIONS = preflight;

export const GET = authenticated("/v1/usage", async ({ request, actor }) => {
  const { days } = parseQuery(request, usageQuery);
  const since = new Date(Date.now() - days * 86_400_000);

  const now = new Date();
  const monthStart = new Date(Date.UTC(now.getUTCFullYear(), now.getUTCMonth(), 1));

  const [summary, generationsThisMonth] = await Promise.all([
    summarize(actor, since),
    countSince(actor, monthStart),
  ]);

  return ok({
    windowDays: days,
    totalRequests: summary.totalRequests,
    errorRequests: summary.errorRequests,
    generationsThisMonth,
    monthlyQuota: limits.monthlyQuota(),
    byDay: summary.byDay,
    recent: summary.recent.map((event) => ({
      ...event,
      createdAt: event.createdAt.toISOString(),
    })),
  });
});
