/**
 * Authentication: who gets in, who doesn't, and what a caller learns from being
 * refused.
 */

import { beforeAll, describe, expect, it, vi } from "vitest";

import { GET as listGenerations } from "@/app/api/v1/generations/route";
import { GET as listKeys, POST as createKeyRoute } from "@/app/api/v1/keys/route";
import { DELETE as revokeKeyRoute } from "@/app/api/v1/keys/[id]/route";
import { hashKey, mintKey, bearerFrom } from "@/lib/api/keys";
import { revokeKey } from "@/lib/repo/keys";
import { json, makeUser, params, request, type TestUser } from "./helpers";

// No session unless a test says otherwise; API-key auth must not depend on one.
vi.mock("@/lib/auth", () => ({ auth: vi.fn(async () => null) }));
const { auth } = await import("@/lib/auth");
const mockedAuth = vi.mocked(auth as unknown as () => Promise<unknown>);

let user: TestUser;

beforeAll(async () => {
  user = await makeUser("auth");
});

describe("credentials", () => {
  it("rejects a request with no credentials", async () => {
    const response = await listGenerations(request("/v1/generations"), undefined);
    expect(response.status).toBe(401);

    const body = await json<{ error: { code: string; requestId: string } }>(response);
    expect(body.error.code).toBe("unauthorized");
    // Every error carries the id that identifies it in the logs.
    expect(body.error.requestId).toMatch(/[0-9a-f-]{36}/);
  });

  it("accepts a valid API key", async () => {
    const response = await listGenerations(
      request("/v1/generations", { key: user.key }),
      undefined,
    );
    expect(response.status).toBe(200);
  });

  it("rejects a well-formed key that was never issued", async () => {
    const response = await listGenerations(
      request("/v1/generations", { key: mintKey().plaintext }),
      undefined,
    );
    expect(response.status).toBe(401);
  });

  it("rejects a revoked key immediately", async () => {
    const victim = await makeUser("revoked");
    expect(
      (await listGenerations(request("/v1/generations", { key: victim.key }), undefined))
        .status,
    ).toBe(200);

    await revokeKey(victim.sessionActor, victim.keyId);

    expect(
      (await listGenerations(request("/v1/generations", { key: victim.key }), undefined))
        .status,
    ).toBe(401);
  });

  it("ignores malformed Authorization headers without hitting the database", () => {
    expect(bearerFrom(null)).toBeNull();
    expect(bearerFrom("Basic abc")).toBeNull();
    expect(bearerFrom("Bearer not-a-fastdiff-key")).toBeNull();
    expect(bearerFrom("Bearer fd_live_tooshort")).toBeNull();
    expect(bearerFrom(`Bearer ${mintKey().plaintext}`)).toMatch(/^fd_live_/);
  });

  it("returns the request id the caller supplied, for tracing across hops", async () => {
    const response = await listGenerations(
      request("/v1/generations", { key: user.key, headers: { "x-request-id": "trace-1" } }),
      undefined,
    );
    expect(response.headers.get("x-request-id")).toBe("trace-1");
  });
});

describe("key storage", () => {
  it("never stores the plaintext, and hashes deterministically", async () => {
    const minted = mintKey();
    expect(minted.hash).toBe(hashKey(minted.plaintext));
    expect(minted.hash).not.toContain(minted.plaintext);
    expect(minted.prefix.length).toBeLessThan(minted.plaintext.length);
    expect(minted.plaintext.startsWith(minted.prefix)).toBe(true);
  });

  it("mints a distinct key every time", () => {
    const keys = new Set(Array.from({ length: 50 }, () => mintKey().plaintext));
    expect(keys.size).toBe(50);
  });

  it("returns the secret once on creation and never again", async () => {
    mockedAuth.mockResolvedValueOnce({ user: { id: user.id } });
    const created = await json<{ key?: string; id: string }>(
      await createKeyRoute(
        request("/v1/keys", { method: "POST", body: { name: "ci" } }),
        undefined,
      ),
    );
    expect(created.key).toMatch(/^fd_live_/);

    const listed = await json<{ data: { id: string; key?: string }[] }>(
      await listKeys(request("/v1/keys", { key: user.key }), undefined),
    );
    const same = listed.data.find((k) => k.id === created.id);
    expect(same).toBeDefined();
    expect(same).not.toHaveProperty("key");
  });
});

describe("privilege separation between sessions and keys", () => {
  it("refuses to mint a key when authenticated by a key", async () => {
    const response = await createKeyRoute(
      request("/v1/keys", { method: "POST", key: user.key, body: { name: "child" } }),
      undefined,
    );
    expect(response.status).toBe(403);
    expect((await json<{ error: { code: string } }>(response)).error.code).toBe("forbidden");
  });

  it("refuses to revoke a key when authenticated by a key", async () => {
    const response = await revokeKeyRoute(
      request(`/v1/keys/${user.keyId}`, { method: "DELETE", key: user.key }),
      params({ id: user.keyId }),
    );
    expect(response.status).toBe(403);
  });
});
