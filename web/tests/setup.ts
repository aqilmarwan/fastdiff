/**
 * Test bootstrap.
 *
 * Runs the real schema against PGlite -- Postgres compiled to WASM, in process.
 * That matters here: the queries under test use `date_trunc`, `to_char` and
 * aggregate FILTER clauses, so testing against SQLite or a mock would prove
 * nothing about whether they work. Same migrations as production, no container.
 *
 * Three things are stubbed, all because they reach outside the process:
 *   * `after()` from next/server, which throws outside a request scope;
 *   * the inference client, so tests never dial a GPU;
 *   * private storage, an in-memory store whose signed URLs fetch() answers
 *     (tests/memory-storage.ts), so presigned uploads run for real.
 */

import { PGlite } from "@electric-sql/pglite";
import { drizzle } from "drizzle-orm/pglite";
import { migrate } from "drizzle-orm/pglite/migrator";
import { afterAll, beforeAll, vi } from "vitest";

import { setDb } from "@/lib/db";
import * as schema from "@/lib/db/schema";
import { setStorage } from "@/lib/storage";

import { testStore } from "./memory-storage";

// Deferred `after()` work starts inline, so assertions can observe its effects,
// and is tracked: a test can end while it is still writing (a route queues a
// job, the test asserts on the 202 and returns), and closing the database under
// those writes left the worker hanging forever. afterAll drains them first.
const background = new Set<Promise<unknown>>();
vi.mock("next/server", async (importOriginal) => {
  const actual = await importOriginal<typeof import("next/server")>();
  return {
    ...actual,
    // Like the real after(): a callback, or a promise that is already running.
    after: (task: Promise<unknown> | (() => unknown)) => {
      // Started synchronously, as before; only now remembered.
      const running = Promise.resolve(typeof task === "function" ? task() : task);
      background.add(running);
      void running.finally(() => background.delete(running));
      return running;
    },
  };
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
  runUpscale: vi.fn(async () => ({
    imageUrl: "data:image/png;base64,iVBORw0KGgoUPSCALED",
    metrics: {
      cold: false,
      latencyMs: { coldLoad: 0, denoise: 185, vaeDecode: 0, total: 1470 },
      throughputStepsPerSec: 0,
      vramPeakGB: 0,
    },
  })),
}));

let client: PGlite;

setStorage(testStore);
globalThis.fetch = testStore.intercept(globalThis.fetch);

beforeAll(async () => {
  client = new PGlite();
  const database = drizzle(client, { schema });
  await migrate(database, { migrationsFolder: "./drizzle" });
  // The app imports a Neon-typed handle; PGlite is wire-compatible for
  // everything these queries do.
  setDb(database as unknown as Parameters<typeof setDb>[0]);
});

afterAll(async () => {
  // Rejections included: a failed background task must not keep the database
  // open, and the test that caused it has already reported.
  while (background.size > 0) await Promise.allSettled([...background]);
  setDb(null);
  await client?.close();
});
