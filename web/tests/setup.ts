/**
 * Test bootstrap.
 *
 * Runs the real schema against PGlite -- Postgres compiled to WASM, in process.
 * That matters here: the queries under test use `date_trunc`, `to_char` and
 * aggregate FILTER clauses, so testing against SQLite or a mock would prove
 * nothing about whether they work. Same migrations as production, no container.
 *
 * Two things are stubbed, both because they reach outside the process:
 *   * `after()` from next/server, which throws outside a request scope;
 *   * the inference client, so tests never dial a GPU.
 */

import { PGlite } from "@electric-sql/pglite";
import { drizzle } from "drizzle-orm/pglite";
import { migrate } from "drizzle-orm/pglite/migrator";
import { afterAll, beforeAll, vi } from "vitest";

import { setDb } from "@/lib/db";
import * as schema from "@/lib/db/schema";

// Deferred `after()` work runs inline, so assertions can observe its effects.
// Failures propagate rather than vanishing, which is what we want in a test.
vi.mock("next/server", async (importOriginal) => {
  const actual = await importOriginal<typeof import("next/server")>();
  return { ...actual, after: (task: () => unknown) => task() };
});

vi.mock("@/lib/api/inference", () => ({
  fetchVariants: vi.fn(async () => [
    {
      id: "fp16-base",
      label: "FP16 · Base",
      precision: "FP16",
      style: "Base",
      base: "SDXL 1.0",
      sizeGB: 13,
      vramGB: 18.4,
      stepsPerSec: 7.8,
      quality: 98,
      defaultSteps: 30,
      blurb: "reference quality",
      licence: "CreativeML Open RAIL++-M",
    },
  ]),
  runGeneration: vi.fn(async () => ({
    imageUrl: "data:image/png;base64,iVBORw0KGgo=",
    metrics: {
      cold: false,
      latencyMs: { coldLoad: 0, denoise: 2640, vaeDecode: 290, total: 2930 },
      throughputStepsPerSec: 11.4,
      vramPeakGB: 18.4,
    },
  })),
}));

let client: PGlite;

beforeAll(async () => {
  client = new PGlite();
  const database = drizzle(client, { schema });
  await migrate(database, { migrationsFolder: "./drizzle" });
  // The app imports a Neon-typed handle; PGlite is wire-compatible for
  // everything these queries do.
  setDb(database as unknown as Parameters<typeof setDb>[0]);
});

afterAll(async () => {
  setDb(null);
  await client?.close();
});
