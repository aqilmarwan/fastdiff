/**
 * GET /api/studio/wallet -- what the generate button can spend.
 *
 * An account's credit balance, or a visitor's free images left today. A 401
 * here means "a visitor who has not generated yet", and the studio shows the
 * full daily allowance for it: the cookie is only minted by a first generation.
 */

import { authenticated, ok } from "@/lib/api/handler";
import { FREE } from "@/lib/pricing/config";
import { allowance } from "@/lib/repo/anonymous";
import { balanceMicros } from "@/lib/repo/credits";

export const GET = authenticated(
  "/api/studio/wallet",
  async ({ actor }) => {
    if (actor.via === "anonymous") {
      const { remaining } = await allowance(actor);
      return ok({ kind: "visitor", freeRemaining: remaining, freeDaily: FREE.anonymousDailyImages });
    }
    return ok({ kind: "account", balanceMicros: await balanceMicros(actor) });
  },
  { keys: false, anonymous: "read" },
);
