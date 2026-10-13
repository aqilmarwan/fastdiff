/**
 * Licensing: a model whose licence forbids commercial use is never sold.
 *
 * FLUX.2-dev ships under the FLUX Non-Commercial licence. It may run on our GPUs
 * for internal benchmarking, but it must not be listed, advertised or generated
 * with by a customer. These tests hold that at every customer-facing door.
 */

import { beforeAll, describe, expect, it, vi } from "vitest";

import { POST as createRoute } from "@/app/api/v1/generations/route";
import { GET as variantsRoute } from "@/app/api/v1/variants/route";
import { fetchVariants, type InferenceVariant } from "@/lib/api/inference";
import { FALLBACK_VARIANTS } from "@/lib/catalog";
import { isSellable, licenceOf } from "@/lib/licensing";
import { galleryModels } from "@/lib/models";
import { countSince } from "@/lib/repo/generations";
import { json, makeUser, request, type TestUser } from "./helpers";

vi.mock("@/lib/auth", () => ({ auth: vi.fn(async () => null) }));

const SDXL: InferenceVariant = {
  id: "int8-base",
  label: "INT8 - Base",
  precision: "INT8",
  style: "Base",
  base: "SDXL 1.0",
  sizeGB: 7,
  vramGB: 15.1,
  stepsPerSec: 12.6,
  quality: 96,
  defaultSteps: 30,
  blurb: "int8",
  licence: "CreativeML OpenRAIL++-M",
};

const FLUX2: InferenceVariant = {
  ...SDXL,
  id: "fp8-flux2-dev",
  label: "FP8 - Base",
  precision: "FP8",
  base: "FLUX.2 [dev]",
  licence: "FLUX Non-Commercial",
};

describe("the licence rule", () => {
  it("sells the commercially licensed families", () => {
    for (const licence of [
      "Apache-2.0",
      "CreativeML OpenRAIL++-M",
      "OpenRAIL++-M + LoRA (CC-BY)",
    ]) {
      expect(isSellable({ licence })).toBe(true);
    }
  });

  it("does not sell FLUX Non-Commercial", () => {
    expect(isSellable({ licence: "FLUX Non-Commercial" })).toBe(false);
  });

  it("ignores spacing and punctuation the service is inconsistent about", () => {
    expect(licenceOf("CreativeML Open RAIL++-M")?.name).toBe("CreativeML OpenRAIL++-M");
    expect(licenceOf("apache 2.0")?.commercial).toBe(true);
  });

  it("fails closed on a licence nobody has reviewed", () => {
    expect(isSellable({ licence: "Some New Licence v3" })).toBe(false);
    expect(isSellable({ licence: "" })).toBe(false);
    expect(isSellable({})).toBe(false);
  });

  it("covers every licence in the static catalog, so nothing drops silently", () => {
    for (const variant of FALLBACK_VARIANTS) {
      expect(licenceOf(variant.licence), variant.id).not.toBeNull();
    }
  });
});

describe("customer-facing doors", () => {
  let user: TestUser;

  beforeAll(async () => {
    user = await makeUser("licensing");
  });

  it("refuses a generation on a non-commercial variant before it costs quota", async () => {
    vi.mocked(fetchVariants).mockResolvedValueOnce([SDXL, FLUX2]);
    const before = await countSince(user.actor, new Date(0));

    const response = await createRoute(
      request("/v1/generations", {
        method: "POST",
        key: user.key,
        body: { prompt: "a lighthouse", variantId: "fp8-flux2-dev" },
      }),
      undefined,
    );

    expect(response.status).toBe(400);
    const body = await json<{ error: { code: string; details: { path: string }[] } }>(response);
    expect(body.error.code).toBe("invalid_request");
    expect(body.error.details.map((d) => d.path)).toContain("variantId");
    expect(await countSince(user.actor, new Date(0))).toBe(before);
  });

  it("still refuses it when every backend is asleep, from the snapshot", async () => {
    vi.mocked(fetchVariants).mockRejectedValueOnce(new Error("unreachable"));

    const response = await createRoute(
      request("/v1/generations", {
        method: "POST",
        key: user.key,
        body: { prompt: "a lighthouse", variantId: "fp8-flux2-dev" },
      }),
      undefined,
    );
    expect(response.status).toBe(400);
  });

  it("does not list it on GET /v1/variants", async () => {
    vi.mocked(fetchVariants).mockResolvedValueOnce([SDXL, FLUX2]);

    const response = await variantsRoute(
      request("/v1/variants", { key: user.key }),
      undefined,
    );
    const body = await json<{ data: { id: string }[] }>(response);
    expect(body.data.map((v) => v.id)).toEqual(["int8-base"]);
  });

  it("keeps it out of the gallery, even from the static snapshot", () => {
    const ids = galleryModels(FALLBACK_VARIANTS).map((model) => model.id);
    expect(ids.some((id) => id.includes("flux2"))).toBe(false);
    expect(ids).toContain("int8-base");
  });
});
