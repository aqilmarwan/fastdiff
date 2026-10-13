/**
 * Per-key rate limiting and per-user generation quota.
 *
 * Two different jobs, deliberately kept separate:
 *
 *   * the rate limit shapes burst traffic, counting requests for one key in a
 *     sliding one-minute window;
 *   * the quota bounds *spend*, counting generations for one user in a calendar
 *     month. Rate limits alone don't do this -- 60 requests a minute, sustained,
 *     is a very large GPU bill.
 *
 * Both count rows in the tables we already write. That is a real tradeoff: a
 * COUNT per request costs a round trip, and under genuine concurrency two
 * requests can both observe a count below the limit and both proceed. For a
 * spend guard measured in hundreds per month, an occasional overshoot of one is
 * not worth operating Redis for. Swap in Upstash here if traffic justifies it.
 */

import { rateLimited, quotaExceeded } from "./errors";
import type { Actor } from "@/lib/repo/actor";
import { countSince } from "@/lib/repo/generations";
import { countForKey } from "@/lib/repo/usage";

const WINDOW_MS = 60_000;

function perMinute(): number {
  const parsed = Number(process.env.RATE_LIMIT_PER_MINUTE);
  return Number.isFinite(parsed) && parsed > 0 ? parsed : 60;
}

/**
 * A monthly safety cap on generations, not a free allowance.
 *
 * Before credits this was the only thing bounding GPU spend, at 500. Credits
 * gate spending now -- a request with no balance is refused with 402 -- so the
 * cap only has to stop the pathological case, a leaked key draining a large
 * balance, without ever blocking an honest customer: 100,000 is above what the
 * biggest plan buys in a month (about 57,000 Fast images). It stays because
 * GET /v1/usage publishes it as `monthlyQuota`, and a published limit that is
 * not enforced would be a lie.
 */
function monthlyQuota(): number {
  const parsed = Number(process.env.MONTHLY_GENERATION_QUOTA);
  return Number.isFinite(parsed) && parsed > 0 ? parsed : 100_000;
}

export async function enforceRateLimit(apiKeyId: string): Promise<void> {
  const limit = perMinute();
  const used = await countForKey(apiKeyId, new Date(Date.now() - WINDOW_MS));
  if (used >= limit) throw rateLimited(Math.ceil(WINDOW_MS / 1000));
}

/** Called only on the generation path, which is the only endpoint that spends. */
export async function enforceGenerationQuota(actor: Actor): Promise<void> {
  const limit = monthlyQuota();
  const now = new Date();
  const monthStart = new Date(Date.UTC(now.getUTCFullYear(), now.getUTCMonth(), 1));
  const used = await countSince(actor, monthStart);
  if (used >= limit) throw quotaExceeded(limit);
}

export const limits = { perMinute, monthlyQuota };
