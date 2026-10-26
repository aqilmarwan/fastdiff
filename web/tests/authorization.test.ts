/**
 * The authorization boundary: one user must never reach another's records.
 *
 * Tested at both levels. The repository tests are the important ones -- that is
 * where the rule is enforced -- and the route tests confirm the handlers inherit
 * it rather than reimplementing it.
 */

import { beforeAll, describe, expect, it, vi } from "vitest";

import { GET as getGeneration, DELETE as cancelRoute } from "@/app/api/v1/generations/[id]/route";
import { GET as listRoute, POST as createRoute } from "@/app/api/v1/generations/route";
import { DELETE as revokeRoute } from "@/app/api/v1/keys/[id]/route";
import {
  cancelGeneration,
  createGeneration,
  getGeneration as repoGet,
  listGenerations,
} from "@/lib/repo/generations";
import { listConnections } from "@/lib/repo/accounts";
import { getKey, listKeys, revokeKey } from "@/lib/repo/keys";
import { record, summarize } from "@/lib/repo/usage";
import { json, makeUser, params, request, type TestUser } from "./helpers";

vi.mock("@/lib/auth", () => ({ auth: vi.fn(async () => null) }));

const input = {
  variantId: "fp16-base",
  prompt: "a lighthouse at dusk",
  negativePrompt: "",
  steps: 4,
  guidance: 6.5,
  seed: 1,
  width: 512,
  height: 512,
};

let alice: TestUser;
let bob: TestUser;
let aliceGeneration: string;

beforeAll(async () => {
  alice = await makeUser("alice");
  bob = await makeUser("bob");
  const row = await createGeneration(alice.actor, input);
  aliceGeneration = row.id;
});

describe("repository scoping", () => {
  it("hides another user's generation from a direct fetch", async () => {
    expect(await repoGet(alice.actor, aliceGeneration)).not.toBeNull();
    expect(await repoGet(bob.actor, aliceGeneration)).toBeNull();
  });

  it("never includes another user's rows in a list", async () => {
    const { items } = await listGenerations(bob.actor, {
      limit: 100,
      offset: 0,
      sort: "created_at",
      order: "desc",
    });
    expect(items.every((row) => row.ownerId === bob.id)).toBe(true);
    expect(items.map((row) => row.id)).not.toContain(aliceGeneration);
  });

  it("counts only the caller's rows in the list total", async () => {
    // A caller of its own, so the total cannot depend on what other tests made for bob.
    const empty = await makeUser("authz-empty");
    const { total } = await listGenerations(empty.actor, {
      limit: 1,
      offset: 0,
      sort: "created_at",
      order: "desc",
    });
    // Pagination totals leak counts if they are computed unscoped.
    expect(total).toBe(0);
  });

  it("refuses to cancel another user's generation", async () => {
    expect(await cancelGeneration(bob.actor, aliceGeneration)).toBeNull();
    // ...and leaves it untouched.
    expect((await repoGet(alice.actor, aliceGeneration))?.status).toBe("queued");
  });

  it("hides another user's API keys", async () => {
    expect(await getKey(bob.actor, alice.keyId)).toBeNull();
    const keys = await listKeys(bob.actor);
    expect(keys.map((key) => key.id)).not.toContain(alice.keyId);
  });

  it("refuses to revoke another user's API key", async () => {
    expect(await revokeKey(bob.actor, alice.keyId)).toBeNull();
    expect((await getKey(alice.sessionActor, alice.keyId))?.revokedAt).toBeNull();
  });

  it("hides another user's linked sign-in providers", async () => {
    const linked = await makeUser("linked", { providers: ["github", "google"] });

    const theirs = await listConnections(linked.sessionActor);
    expect(theirs.map((c) => c.provider).sort()).toEqual(["github", "google"]);

    // Bob has none of his own, and must not inherit anyone else's.
    expect(await listConnections(bob.sessionActor)).toEqual([]);
  });

  it("scopes usage aggregates to the caller", async () => {
    // A marker route, so the assertion is about this exact event rather than
    // absolute counts that shift as other cases record traffic.
    const marker = `/v1/marker-${crypto.randomUUID()}`;
    await record(alice.actor, {
      route: marker,
      method: "GET",
      status: 200,
      durationMs: 1,
    });

    const [alices, bobs] = await Promise.all([
      summarize(alice.actor, new Date(0)),
      summarize(bob.actor, new Date(0)),
    ]);

    expect(alices.recent.some((event) => event.route === marker)).toBe(true);
    expect(bobs.recent.some((event) => event.route === marker)).toBe(false);
  });
});

describe("routes inherit the boundary", () => {
  it("returns 404, not 403, for another user's generation", async () => {
    const response = await getGeneration(
      request(`/v1/generations/${aliceGeneration}`, { key: bob.key }),
      params({ id: aliceGeneration }),
    );
    // 403 would confirm the row exists. 404 is indistinguishable from absent.
    expect(response.status).toBe(404);
    expect((await json<{ error: { code: string } }>(response)).error.code).toBe("not_found");
  });

  it("returns the same 404 for an id that does not exist at all", async () => {
    const response = await getGeneration(
      request("/v1/generations/00000000-0000-4000-8000-000000000000", { key: bob.key }),
      params({ id: "00000000-0000-4000-8000-000000000000" }),
    );
    expect(response.status).toBe(404);
  });

  it("returns 404 when cancelling another user's generation", async () => {
    const response = await cancelRoute(
      request(`/v1/generations/${aliceGeneration}`, { method: "DELETE", key: bob.key }),
      params({ id: aliceGeneration }),
    );
    expect(response.status).toBe(404);
  });

  it("returns 404 when revoking another user's key from a session", async () => {
    const { auth } = await import("@/lib/auth");
    vi.mocked(auth as unknown as () => Promise<unknown>).mockResolvedValueOnce({
      user: { id: bob.id },
    });

    const response = await revokeRoute(
      request(`/v1/keys/${alice.keyId}`, { method: "DELETE" }),
      params({ id: alice.keyId }),
    );
    expect(response.status).toBe(404);
  });

  it("shows a caller only their own generations", async () => {
    await createRoute(
      request("/v1/generations", { method: "POST", key: bob.key, body: input }),
      undefined,
    );

    const body = await json<{ data: { id: string }[]; pagination: { total: number } }>(
      await listRoute(request("/v1/generations", { key: bob.key }), undefined),
    );
    expect(body.data.map((row) => row.id)).not.toContain(aliceGeneration);
    expect(body.pagination.total).toBe(1);
  });
});
