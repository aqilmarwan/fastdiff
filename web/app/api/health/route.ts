/**
 * GET /health -- unauthenticated liveness probe.
 *
 * Reports database and inference-backend reachability separately, and stays 200
 * when only the backend is down: the API is still able to serve reads and queue
 * work, so paging on that would be a false alarm. 503 is reserved for the
 * database, without which nothing works.
 */

import { publicRoute, ok } from "@/lib/api/handler";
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
    reachable(async () => {
      const url = process.env.INFERENCE_URL;
      if (!url) throw new Error("unconfigured");
      const response = await fetch(`${url.replace(/\/$/, "")}/healthz`, {
        signal: AbortSignal.timeout(3000),
        cache: "no-store",
      });
      if (!response.ok) throw new Error(String(response.status));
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
