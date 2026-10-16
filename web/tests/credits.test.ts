/**
 * Credits: money moves with the job, exactly once, and never goes negative.
 *
 * The invariant every test ends on: a customer's balance equals the sum of
 * their ledger. The ledger is the truth and the balance row is its cache; if
 * those ever disagree, a customer was charged or refunded something nobody
 * can explain.
 */

import { eq, sql } from "drizzle-orm";
import { describe, expect, it, vi } from "vitest";

import { POST as createRoute } from "@/app/api/v1/generations/route";
import { db } from "@/lib/db";
import { creditLedger, generations } from "@/lib/db/schema";
import { MODES, modeById } from "@/lib/pricing/config";
import { quote } from "@/lib/pricing/price";
import { balanceMicros, grantCredits, grantWelcomeBonus, listLedger } from "@/lib/repo/credits";
import {
  cancelGeneration,
  createGeneration,
  markFailed,
  markRunning,
  markSucceeded,
  reconcileStranded,
} from "@/lib/repo/generations";
import { json, makeUser, request } from "./helpers";

vi.mock("@/lib/auth", () => ({ auth: vi.fn(async () => null) }));

const INPUT = {
  variantId: "int8-base",
  prompt: "a lighthouse at dusk",
  negativePrompt: "",
  steps: 30,
  guidance: 6.5,
  seed: 1,
  width: 1024,
  height: 1024,
};
const FAST = { priceMicros: modeById("fast")!.priceMicros, mode: "fast" };

async function ledgerSum(ownerId: string): Promise<number> {
  const [row] = await db
    .select({ total: sql<string>`coalesce(sum(${creditLedger.amountMicros}), 0)` })
    .from(creditLedger)
    .where(eq(creditLedger.ownerId, ownerId));
  return Number(row.total);
}

async function expectConsistent(user: { id: string; actor: Parameters<typeof balanceMicros>[0] }) {
  expect(await balanceMicros(user.actor)).toBe(await ledgerSum(user.id));
}

/** A user holding exactly `micros` of credit. */
async function userWith(name: string, micros: number) {
  const user = await makeUser(name, { credit: false });
  if (micros > 0) {
    await grantCredits({ ownerId: user.id, micros, reason: "test", idempotencyKey: `test:${user.id}` });
  }
  return user;
}

describe("pricing a request", () => {
  it("charges the cheapest mode that covers the steps", () => {
    expect(quote("int8-base", 20)).toEqual({ priceMicros: modeById("draft")!.priceMicros, mode: "draft" });
    expect(quote("int8-base", 25)).toEqual({ priceMicros: modeById("fast")!.priceMicros, mode: "fast" });
    expect(quote("fp16-base", 30)).toEqual({ priceMicros: modeById("max")!.priceMicros, mode: "max" });
  });

  it("scales past the largest mode, rounding up, never down", () => {
    const fast = modeById("fast")!;
    expect(quote("int8-base", 60)).toEqual({ priceMicros: fast.priceMicros * 2, mode: null });
    expect(quote("int8-base", 31)!.priceMicros).toBe(Math.ceil((fast.priceMicros * 31) / 30));
  });

  it("has no price for an engine nobody priced", () => {
    expect(quote("fp8-base", 28)).toBeNull();
    expect(quote("fp8-schnell", 4)).toBeNull();
  });

  it("prices FLUX.1-schnell as Sharp", () => {
    expect(quote("bf16-schnell", 4)).toEqual({ priceMicros: 1_900, mode: "sharp" });
  });

  it("prices every mode through its own engine", () => {
    for (const mode of MODES) expect(quote(mode.variantId, mode.steps)?.priceMicros).toBe(mode.priceMicros);
  });
});

describe("grants", () => {
  it("land once per key, however often they are retried", async () => {
    const user = await userWith("grant-retry", 0);
    const grant = { ownerId: user.id, micros: 5_000_000, reason: "Top-up", idempotencyKey: `evt:${user.id}` };
    expect(await grantCredits(grant)).toBe(true);
    expect(await grantCredits(grant)).toBe(false);
    expect(await grantCredits(grant)).toBe(false);
    expect(await balanceMicros(user.actor)).toBe(5_000_000);
    await expectConsistent(user);
  });

  it("gives the welcome bonus exactly once", async () => {
    const user = await userWith("welcome", 0);
    expect(await grantWelcomeBonus(user.id)).toBe(true);
    expect(await grantWelcomeBonus(user.id)).toBe(false);
    expect(await balanceMicros(user.actor)).toBe(100 * modeById("fast")!.priceMicros);
  });

  it("refuses a grant that is not a positive whole amount", async () => {
    const user = await userWith("bad-grant", 0);
    await expect(grantCredits({ ownerId: user.id, micros: -5, reason: "x", idempotencyKey: "x1" })).rejects.toThrow();
    await expect(grantCredits({ ownerId: user.id, micros: 1.5, reason: "x", idempotencyKey: "x2" })).rejects.toThrow();
  });
});

describe("spending", () => {
  it("debits the price and records it against the job", async () => {
    const user = await userWith("spend", 10_000);
    const job = await createGeneration(user.actor, INPUT, FAST);

    expect(job?.priceMicros).toBe(FAST.priceMicros);
    expect(job?.mode).toBe("fast");
    expect(await balanceMicros(user.actor)).toBe(10_000 - FAST.priceMicros);

    // Found by kind, not position: the grant and the debit can share a clock
    // tick, and then "newest first" is a coin toss.
    const debit = (await listLedger(user.actor, { limit: 10, offset: 0 })).find((e) => e.kind === "debit")!;
    expect(debit).toBeDefined();
    expect(debit.amountMicros).toBe(-FAST.priceMicros);
    expect(debit.generationId).toBe(job?.id);
    await expectConsistent(user);
  });

  it("writes nothing at all when the balance does not cover it", async () => {
    const user = await userWith("broke", FAST.priceMicros - 1);
    expect(await createGeneration(user.actor, INPUT, FAST)).toBeNull();

    const jobs = await db.select().from(generations).where(eq(generations.ownerId, user.id));
    expect(jobs).toHaveLength(0);
    expect(await balanceMicros(user.actor)).toBe(FAST.priceMicros - 1);
    await expectConsistent(user);
  });

  it("cannot spend the same credit twice, however many requests race for it", async () => {
    const user = await userWith("race", FAST.priceMicros * 2);
    const results = await Promise.all(
      Array.from({ length: 6 }, () => createGeneration(user.actor, INPUT, FAST)),
    );
    expect(results.filter(Boolean)).toHaveLength(2);
    expect(await balanceMicros(user.actor)).toBe(0);
    await expectConsistent(user);
  });

  it("is refused by the database itself if anything drove a balance negative", async () => {
    const user = await userWith("check", 100);
    await expect(
      db.execute(sql`UPDATE credit_balances SET micros = -1 WHERE owner_id = ${user.id}`),
    ).rejects.toThrow();
  });
});

describe("refunds", () => {
  it("refunds a failed job, once, however often failure is recorded", async () => {
    const user = await userWith("fail", 10_000);
    const job = (await createGeneration(user.actor, INPUT, FAST))!;
    await markRunning(job.id);

    await markFailed(job.id, "GPU fell over");
    await markFailed(job.id, "and again");
    await reconcileStranded(new Date(Date.now() + 60_000));

    expect(await balanceMicros(user.actor)).toBe(10_000);
    const refunds = (await listLedger(user.actor, { limit: 10, offset: 0 })).filter((e) => e.kind === "refund");
    expect(refunds).toHaveLength(1);
    expect(refunds[0].amountMicros).toBe(FAST.priceMicros);
    await expectConsistent(user);
  });

  it("refunds a canceled job, and keeps it canceled if the GPU finishes anyway", async () => {
    const user = await userWith("cancel", 10_000);
    const job = (await createGeneration(user.actor, INPUT, FAST))!;

    expect((await cancelGeneration(user.actor, job.id))?.status).toBe("canceled");
    await markSucceeded(job.id, {
      imageUrl: "data:image/png;base64,AAAA",
      metrics: {
        cold: false,
        latencyMs: { coldLoad: 0, denoise: 1, vaeDecode: 1, total: 2 },
        throughputStepsPerSec: 1,
        vramPeakGB: 1,
      },
    });

    const [row] = await db.select().from(generations).where(eq(generations.id, job.id));
    expect(row.status).toBe("canceled");
    expect(row.imageUrl).toBeNull();
    expect(await balanceMicros(user.actor)).toBe(10_000);
    await expectConsistent(user);
  });

  it("refunds stranded jobs when the reconciler sweeps them", async () => {
    const user = await userWith("stranded", 10_000);
    await createGeneration(user.actor, INPUT, FAST);
    await createGeneration(user.actor, INPUT, FAST);

    expect(await reconcileStranded(new Date(Date.now() + 60_000))).toBeGreaterThanOrEqual(2);
    expect(await balanceMicros(user.actor)).toBe(10_000);
    await expectConsistent(user);
  });

  it("does not refund a job that succeeded", async () => {
    const user = await userWith("kept", 10_000);
    const job = (await createGeneration(user.actor, INPUT, FAST))!;
    await markSucceeded(job.id, {
      imageUrl: "data:image/png;base64,AAAA",
      metrics: {
        cold: false,
        latencyMs: { coldLoad: 0, denoise: 1, vaeDecode: 1, total: 2 },
        throughputStepsPerSec: 1,
        vramPeakGB: 1,
      },
    });
    await markFailed(job.id, "late failure report");
    await reconcileStranded(new Date(Date.now() + 60_000));

    expect(await balanceMicros(user.actor)).toBe(10_000 - FAST.priceMicros);
    await expectConsistent(user);
  });

  it("cannot be used to refund another user's job", async () => {
    const owner = await userWith("victim", 10_000);
    const thief = await userWith("thief", 0);
    const job = (await createGeneration(owner.actor, INPUT, FAST))!;

    expect(await cancelGeneration(thief.actor, job.id)).toBeNull();
    expect(await balanceMicros(thief.actor)).toBe(0);
    expect(await balanceMicros(owner.actor)).toBe(10_000 - FAST.priceMicros);
  });
});

describe("POST /v1/generations", () => {
  const post = (key: string, body: unknown) =>
    createRoute(request("/v1/generations", { method: "POST", key, body }), undefined);

  it("charges the request's price", async () => {
    const user = await userWith("api-charge", 10_000);
    const response = await post(user.key, { prompt: "a lighthouse", variantId: "int8-base", steps: 20 });
    expect(response.status).toBe(202);
    expect(await balanceMicros(user.actor)).toBe(10_000 - modeById("draft")!.priceMicros);
  });

  it("answers 402 with what it needed and what there was", async () => {
    const user = await userWith("api-broke", 0);
    const response = await post(user.key, { prompt: "a lighthouse", variantId: "int8-base" });
    expect(response.status).toBe(402);
    const body = await json<{ error: { code: string; details: { requiredMicros: number; balanceMicros: number } } }>(
      response,
    );
    expect(body.error.code).toBe("insufficient_credit");
    expect(body.error.details).toEqual({ requiredMicros: FAST.priceMicros, balanceMicros: 0 });
  });

  it("refuses an engine with no price before charging anything", async () => {
    const user = await userWith("api-unpriced", 10_000);
    const response = await post(user.key, { prompt: "a lighthouse", variantId: "fp8-base" });
    expect(response.status).toBe(400);
    expect(await balanceMicros(user.actor)).toBe(10_000);
  });
});
