/**
 * Sweeps generations stranded in `queued` or `running`.
 *
 * Dispatch happens in an `after()` continuation, which dies with its function.
 * A cold deploy, an OOM, or a platform timeout mid-generation would otherwise
 * leave a row queued forever, and to the user that reads as a hung job rather
 * than a failure. Anything older than the dispatch timeout has no continuation
 * left alive to finish it, so it is safe to fail.
 *
 * Schedule in vercel.json. Guarded by CRON_SECRET.
 *
 * That file lists this one path 24 times, at `0 0` through `0 23`, which looks
 * redundant but is the Hobby plan's shape: a single cron may only run once per
 * day, so an every-five-minutes expression fails the deploy outright, while a
 * project may have 100 cron jobs and Vercel supports several sharing one path.
 * 24 daily jobs is therefore hourly cover. Scheduling is only accurate to the
 * hour on Hobby (plus or minus 59 min, UTC), so more than one entry per hour
 * would not buy a tighter gap.
 */

import { log } from "@/lib/api/logger";
import { reconcileStranded } from "@/lib/repo/generations";
import { checkVideoAlerts } from "@/lib/video/alerts";
import { reconcileVideos } from "@/lib/video/reconcile";

/** Comfortably beyond the 120s inference timeout plus dispatch overhead. */
const STALE_AFTER_MS = 5 * 60_000;

export async function GET(request: Request): Promise<Response> {
  const secret = process.env.CRON_SECRET;
  if (!secret || request.headers.get("authorization") !== `Bearer ${secret}`) {
    return Response.json(
      { error: { code: "unauthorized", message: "Invalid cron credentials." } },
      { status: 401 },
    );
  }

  const failed = await reconcileStranded(new Date(Date.now() - STALE_AFTER_MS));
  if (failed > 0) log.warn("reconciled stranded generations", { failed });
  // Clips run for minutes and are settled by their own deadlines.
  const clips = await reconcileVideos();
  // Spend and failure alerts to the admins, each once a day; a failure to send is logged, not fatal to the sweep.
  const alerts = await checkVideoAlerts().catch((error: unknown) => {
    log.error("video alerts failed", { error: error instanceof Error ? error.message : String(error) });
    return [];
  });
  if (alerts.length) log.warn("video alerts sent", { alerts });

  return Response.json({ reconciled: failed, clips, alerts });
}
