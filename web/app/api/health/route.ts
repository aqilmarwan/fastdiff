/**
 * GET /health -- unauthenticated liveness probe.
 *
 * Reports database and inference-backend reachability separately, and stays 200
 * when only the backend is down: the API is still able to serve reads and queue
 * work, so paging on that would be a false alarm. 503 is reserved for the
 * database, without which nothing works.
 */

import { publicRoute, ok } from "@/lib/api/handler";
import { backends } from "@/lib/api/inference";
import { db } from "@/lib/db";
import { sql } from "drizzle-orm";

async function reachable(check: () => Promise<unknown>): Promise<"ok" | "down"> {
  try {
    await check();
    return "ok";
  } catch {
    return "down";
  }
}

export const GET = publicRoute("/health", async () => {
  const [database, inference] = await Promise.all([
    reachable(() => db.execute(sql`select 1`)),
    // Any backend answering counts as up. This reads the same list the client
    // routes on rather than one env var: it used to probe INFERENCE_URL
    // directly, so the moment the backends moved to a list it reported "down"
    // against a GPU that was serving traffic perfectly well.
    // Each on its catalog address, which never wakes a GPU that scales to zero.
    reachable(async () => {
      const list = backends();
      if (list.length === 0) throw new Error("unconfigured");
      const probes = await Promise.allSettled(
        list.map(async ({ catalog }) => {
          const response = await fetch(`${catalog}/healthz`, {
            signal: AbortSignal.timeout(3000),
            cache: "no-store",
          });
          if (!response.ok) throw new Error(String(response.status));
        }),
      );
      if (!probes.some((p) => p.status === "fulfilled")) throw new Error("all down");
    }),
  ]);

  return ok(
    {
      status: database === "ok" ? "ok" : "degraded",
      checks: { database, inference },
      time: new Date().toISOString(),
    },
    database === "ok" ? 200 : 503,
  );
});
