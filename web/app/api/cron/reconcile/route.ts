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
 */

import { log } from "@/lib/api/logger";
import { reconcileStranded } from "@/lib/repo/generations";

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

  return Response.json({ reconciled: failed });
}
