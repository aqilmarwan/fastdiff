/**
 * Validation: bad input is refused with a structured 400, and the bounds the
 * docs advertise are the bounds actually enforced.
 */

import { beforeAll, describe, expect, it, vi } from "vitest";

import { GET as listRoute, POST as createRoute } from "@/app/api/v1/generations/route";
import { DELETE as cancelRoute } from "@/app/api/v1/generations/[id]/route";
import { GET as usageRoute } from "@/app/api/v1/usage/route";
import { json, makeUser, params, request, type TestUser } from "./helpers";

vi.mock("@/lib/auth", () => ({ auth: vi.fn(async () => null) }));

type ErrorBody = {
  error: { code: string; message: string; details?: { path: string; message: string }[] };
};

const valid = { prompt: "a lighthouse at dusk", variantId: "fp16-base" };

let user: TestUser;

beforeAll(async () => {
  user = await makeUser("validation");
});

const post = (body: unknown) =>
  createRoute(request("/v1/generations", { method: "POST", key: user.key, body }), undefined);

describe("request bodies", () => {
  it("accepts a minimal body and fills defaults", async () => {
    const response = await post(valid);
    expect(response.status).toBe(202);

    const body = await json<{ steps: number; guidance: number; width: number; status: string }>(
      response,
    );
    expect(body.status).toBe("queued");
    expect(body.steps).toBe(30);
    expect(body.guidance).toBe(6.5);
    expect(body.width).toBe(1024);
  });

  it("rejects a missing required field, naming it", async () => {
    const response = await post({ prompt: "no variant" });
    expect(response.status).toBe(400);

    const body = await json<ErrorBody>(response);
    expect(body.error.code).toBe("invalid_request");
    expect(body.error.details?.map((d) => d.path)).toContain("variantId");
  });

  it("rejects an empty prompt", async () => {
    const body = await json<ErrorBody>(await post({ ...valid, prompt: "" }));
    expect(body.error.details?.map((d) => d.path)).toContain("prompt");
  });

  it.each([
    ["steps above the ceiling", { steps: 61 }, "steps"],
    ["steps below the floor", { steps: 0 }, "steps"],
    ["guidance out of range", { guidance: 99 }, "guidance"],
    ["width above the ceiling", { width: 4096 }, "width"],
    ["height below the floor", { height: 64 }, "height"],
    ["negative seed", { seed: -1 }, "seed"],
    ["non-integer steps", { steps: 3.5 }, "steps"],
  ])("rejects %s", async (_name, patch, field) => {
    const response = await post({ ...valid, ...patch });
    expect(response.status).toBe(400);
    const body = await json<ErrorBody>(response);
    expect(body.error.details?.map((d) => d.path)).toContain(field);
  });

  it("reports every offending field at once, not just the first", async () => {
    const body = await json<ErrorBody>(await post({ ...valid, steps: 99, width: 4096 }));
    expect(body.error.details?.map((d) => d.path).sort()).toEqual(["steps", "width"]);
  });

  it("rejects a body that is not JSON", async () => {
    const response = await createRoute(
      new Request("http://test.local/v1/generations", {
        method: "POST",
        headers: { Authorization: `Bearer ${user.key}`, "Content-Type": "application/json" },
        body: "{ not json",
      }),
      undefined,
    );
    expect(response.status).toBe(400);
    expect((await json<ErrorBody>(response)).error.message).toMatch(/valid JSON/i);
  });

  it("ignores unknown fields rather than failing the request", async () => {
    const response = await post({ ...valid, somethingElse: true });
    expect(response.status).toBe(202);
  });
});

describe("query parameters", () => {
  it("coerces numeric strings from the query string", async () => {
    const body = await json<{ pagination: { limit: number; offset: number } }>(
      await listRoute(
        request("/v1/generations", { key: user.key, query: { limit: "5", offset: "0" } }),
        undefined,
      ),
    );
    expect(body.pagination.limit).toBe(5);
  });

  it.each([
    ["limit above the ceiling", { limit: "500" }],
    ["limit below the floor", { limit: "0" }],
    ["negative offset", { offset: "-1" }],
    ["unknown status", { status: "exploded" }],
    ["unknown sort order", { order: "sideways" }],
  ])("rejects %s", async (_name, query) => {
    const response = await listRoute(
      request("/v1/generations", { key: user.key, query }),
      undefined,
    );
    expect(response.status).toBe(400);
    expect((await json<ErrorBody>(response)).error.code).toBe("invalid_request");
  });

  it("rejects a usage window beyond the maximum", async () => {
    const response = await usageRoute(
      request("/v1/usage", { key: user.key, query: { days: "365" } }),
      undefined,
    );
    expect(response.status).toBe(400);
  });

  it("applies defaults when the query is empty", async () => {
    const body = await json<{ windowDays: number; monthlyQuota: number }>(
      await usageRoute(request("/v1/usage", { key: user.key }), undefined),
    );
    expect(body.windowDays).toBe(30);
    expect(body.monthlyQuota).toBeGreaterThan(0);
  });
});

describe("state transitions", () => {
  it("404s a cancel for an unknown id", async () => {
    const id = "11111111-1111-4111-8111-111111111111";
    const response = await cancelRoute(
      request(`/v1/generations/${id}`, { method: "DELETE", key: user.key }),
      params({ id }),
    );
    expect(response.status).toBe(404);
  });

  it("409s a cancel for a generation that already finished", async () => {
    // The mocked inference client resolves immediately, and the mocked after()
    // runs inline, so this job is already succeeded by the time POST returns.
    const created = await json<{ id: string; status: string }>(await post(valid));

    const response = await cancelRoute(
      request(`/v1/generations/${created.id}`, { method: "DELETE", key: user.key }),
      params({ id: created.id }),
    );
    expect(response.status).toBe(409);
    expect((await json<ErrorBody>(response)).error.code).toBe("conflict");
  });
});
