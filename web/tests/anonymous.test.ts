/**
 * The no-signup playground: free images for visitors, exactly the allowance,
 * never a way into the paid API, and theirs to keep when they sign up.
 */

import { beforeAll, describe, expect, it, vi } from "vitest";

import { GET as walletRoute } from "@/app/api/studio/wallet/route";
import { GET as studioGetRoute } from "@/app/api/studio/generations/[id]/route";
import { POST as studioRoute } from "@/app/api/studio/generations/route";
import { POST as apiRoute } from "@/app/api/v1/generations/route";
import { auth } from "@/lib/auth";
import { FREE, modeById } from "@/lib/pricing/config";
import { ANON_COOKIE, PER_IP_DAILY, claimVisitor, findVisitor } from "@/lib/repo/anonymous";
import { balanceMicros } from "@/lib/repo/credits";
import { listGenerations } from "@/lib/repo/generations";
import { json, makeUser, params, request } from "./helpers";

vi.mock("@/lib/auth", () => ({ auth: vi.fn(async () => null) }));
const signedInAs = (userId: string) =>
  vi.mocked(auth as unknown as () => Promise<unknown>).mockResolvedValueOnce({ user: { id: userId } });

beforeAll(() => {
  vi.stubEnv("AUTH_SECRET", "test-secret-for-ip-hashing");
});

type Job = { id: string; status: string; seed: number; priceMicros: number; mode: string };
type Created = { data: Job[]; wallet: { kind: string; freeRemaining?: number; balanceMicros?: number } };
type ErrorBody = { error: { code: string; details?: { remaining?: number } } };

let ipCounter = 0;
/** A fresh address per visitor, so the per-IP brake only bites where a test means it to. */
const freshIp = () => `203.0.113.${++ipCounter}`;

function generate(body: Record<string, unknown>, { cookie, ip = freshIp() }: { cookie?: string; ip?: string } = {}) {
  return studioRoute(
    request("/api/studio/generations", {
      method: "POST",
      body: { prompt: "a lighthouse at dusk", ...body },
      headers: { "x-forwarded-for": ip, ...(cookie ? { cookie } : {}) },
    }),
    undefined,
  );
}

/** The visitor cookie a response minted, as a request Cookie header. */
function cookieFrom(response: Response): string {
  const header = response.headers.get("set-cookie") ?? "";
  const pair = header.split(";")[0];
  expect(pair.startsWith(`${ANON_COOKIE}=`), "no visitor cookie was set").toBe(true);
  return pair;
}

describe("a first-time visitor", () => {
  it("gets a free batch with no account, and a cookie that remembers them", async () => {
    const response = await generate({ n: 4 });
    expect(response.status).toBe(202);
    cookieFrom(response);

    const body = await json<Created>(response);
    expect(body.data).toHaveLength(4);
    expect(body.data.every((job) => job.priceMicros === 0 && job.mode === "fast")).toBe(true);
    expect(body.wallet).toEqual({ kind: "visitor", freeRemaining: 0, freeDaily: FREE.anonymousDailyImages });
  });

  it("is refused once today's allowance is spent, with when it resets", async () => {
    const first = await generate({ n: FREE.anonymousDailyImages });
    const cookie = cookieFrom(first);

    const second = await generate({ n: 1 }, { cookie });
    expect(second.status).toBe(429);
    expect(second.headers.get("retry-after")).toMatch(/^\d+$/);
    const body = await json<ErrorBody>(second);
    expect(body.error.code).toBe("free_limit_reached");
    expect(body.error.details?.remaining).toBe(0);
  });

  it("can spend the allowance in pieces, and no further", async () => {
    const ip = freshIp();
    const cookie = cookieFrom(await generate({ n: 2 }, { ip }));
    expect((await generate({ n: 2 }, { cookie, ip })).status).toBe(202);
    expect((await generate({ n: 1 }, { cookie, ip })).status).toBe(429);
  });

  it("cannot take the allowance twice with parallel requests", async () => {
    const ip = freshIp();
    const cookie = cookieFrom(await generate({ n: 1 }, { ip }));
    const results = await Promise.all([
      generate({ n: 3 }, { cookie, ip }),
      generate({ n: 3 }, { cookie, ip }),
      generate({ n: 3 }, { cookie, ip }),
    ]);
    expect(results.map((r) => r.status).sort()).toEqual([202, 429, 429]);
  });

  it("does not get a fresh allowance by clearing cookies on the same address", async () => {
    const ip = freshIp();
    const visitors = PER_IP_DAILY / FREE.anonymousDailyImages;
    for (let i = 0; i < visitors; i++) {
      expect((await generate({ n: FREE.anonymousDailyImages }, { ip })).status).toBe(202);
    }
    const another = await generate({ n: 1 }, { ip });
    expect(another.status).toBe(429);
  });
});

describe("what a visitor can see", () => {
  it("polls its own jobs, and nobody else's", async () => {
    const mine = await generate({ n: 1 });
    const cookie = cookieFrom(mine);
    const [job] = (await json<Created>(mine)).data;

    const own = await studioGetRoute(request(`/api/studio/generations/${job.id}`, { headers: { cookie } }), params({ id: job.id }));
    expect(own.status).toBe(200);

    const otherCookie = cookieFrom(await generate({ n: 1 }));
    const theirs = await studioGetRoute(
      request(`/api/studio/generations/${job.id}`, { headers: { cookie: otherCookie } }),
      params({ id: job.id }),
    );
    expect(theirs.status).toBe(404);

    const nobody = await studioGetRoute(request(`/api/studio/generations/${job.id}`), params({ id: job.id }));
    expect(nobody.status).toBe(401);
  });

  it("is never let into the paid API", async () => {
    const cookie = cookieFrom(await generate({ n: 1 }));
    const response = await apiRoute(
      request("/v1/generations", {
        method: "POST",
        body: { prompt: "x", variantId: "int8-base" },
        headers: { cookie },
      }),
      undefined,
    );
    expect(response.status).toBe(401);
  });

  it("gets the same wallet shape from a generation as from the wallet route", async () => {
    // The studio replaces its wallet with whichever arrived last; a field one
    // response lacks rendered as "0 of undefined" on screen.
    const created = await generate({ n: 1 });
    const cookie = cookieFrom(created);
    const fromGenerate = (await json<Created>(created)).wallet;
    const fromWallet = await json(await walletRoute(request("/api/studio/wallet", { headers: { cookie } }), undefined));
    expect(Object.keys(fromGenerate).sort()).toEqual(Object.keys(fromWallet).sort());
  });

  it("reads its wallet", async () => {
    const cookie = cookieFrom(await generate({ n: 1 }));
    const response = await walletRoute(request("/api/studio/wallet", { headers: { cookie } }), undefined);
    expect(await json(response)).toEqual({
      kind: "visitor",
      freeRemaining: FREE.anonymousDailyImages - 1,
      freeDaily: FREE.anonymousDailyImages,
    });
  });
});

describe("a signed-in creator", () => {
  it("pays for the whole batch from credit", async () => {
    const user = await makeUser("studio-paid");
    const before = await balanceMicros(user.actor);
    signedInAs(user.id);

    const response = await generate({ n: 4, mode: "draft" });
    expect(response.status).toBe(202);
    expect(response.headers.get("set-cookie")).toBeNull();
    const body = await json<Created>(response);
    expect(body.data).toHaveLength(4);
    expect(await balanceMicros(user.actor)).toBe(before - 4 * modeById("draft")!.priceMicros);
    expect(body.wallet).toEqual({ kind: "account", balanceMicros: await balanceMicros(user.actor) });
  });

  it("is refused the whole batch, not charged for part of it, when credit runs short", async () => {
    const user = await makeUser("studio-short", { credit: false });
    signedInAs(user.id);
    const response = await generate({ n: 4 });
    expect(response.status).toBe(402);
    expect(await listGenerations(user.actor, { limit: 10, offset: 0, sort: "created_at", order: "desc" })).toEqual({
      items: [],
      total: 0,
    });
  });

  it("gets four different images from a fixed seed, each reproducible", async () => {
    const user = await makeUser("studio-seeds");
    signedInAs(user.id);
    const fixed = (await json<Created>(await generate({ n: 4, seed: 100 }))).data.map((job) => job.seed);
    expect(fixed.sort((a, b) => a - b)).toEqual([100, 101, 102, 103]);

    // Seed 0 means "pick one": a real seed per image, recorded, so the batch is
    // four different images and each can be made again. Passing 0 through to the
    // backend, which takes seeds literally, made four copies of one image.
    signedInAs(user.id);
    const random = (await json<Created>(await generate({ n: 4, seed: 0 }))).data.map((job) => job.seed);
    expect(new Set(random).size).toBe(4);
    for (const seed of random) expect(seed).toBeGreaterThan(0);
  });
});

describe("signing up keeps what you made", () => {
  it("moves a visitor's images into the new account and retires the visitor", async () => {
    const response = await generate({ n: 2 });
    const token = cookieFrom(response).split("=")[1];
    const ids = (await json<Created>(response)).data.map((job) => job.id).sort();

    const user = await makeUser("claimer");
    expect(await claimVisitor(token, user.id)).toBe(2);

    const { items } = await listGenerations(user.actor, { limit: 10, offset: 0, sort: "created_at", order: "desc" });
    expect(items.map((job) => job.id).sort()).toEqual(ids);
    expect(await findVisitor(token)).toBeNull();
    expect(await claimVisitor(token, user.id)).toBe(0);
  });
});
