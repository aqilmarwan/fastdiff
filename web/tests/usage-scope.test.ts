/**
 * API usage is the API: /v1 requests are metered, the studio's own requests
 * (including its once-a-second polling) are not.
 */

import { describe, expect, it, vi } from "vitest";

import { POST as studioRoute } from "@/app/api/studio/generations/route";
import { POST as apiRoute } from "@/app/api/v1/generations/route";
import { auth } from "@/lib/auth";
import { summarize } from "@/lib/repo/usage";
import { makeUser, request } from "./helpers";

vi.mock("@/lib/auth", () => ({ auth: vi.fn(async () => null) }));

describe("usage", () => {
  it("counts /v1 requests and not the studio's", async () => {
    const user = await makeUser("usage-scope");

    vi.mocked(auth as unknown as () => Promise<unknown>).mockResolvedValueOnce({ user: { id: user.id } });
    const studio = await studioRoute(
      request("/api/studio/generations", { method: "POST", body: { prompt: "x", n: 1 } }),
      undefined,
    );
    expect(studio.status).toBe(202);

    const api = await apiRoute(
      request("/v1/generations", { method: "POST", key: user.key, body: { prompt: "x", variantId: "int8-base" } }),
      undefined,
    );
    expect(api.status).toBe(202);

    const summary = await summarize(user.actor, new Date(Date.now() - 60_000));
    expect(summary.totalRequests).toBe(1);
    expect(summary.recent.map((event) => event.route)).toEqual(["/v1/generations"]);
  });
});
