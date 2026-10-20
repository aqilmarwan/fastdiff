import { fileURLToPath } from "node:url";
import { defineConfig } from "vitest/config";

export default defineConfig({
  resolve: {
    alias: {
      "@": fileURLToPath(new URL(".", import.meta.url)),
    },
  },
  test: {
    environment: "node",
    include: ["tests/**/*.test.ts"],
    setupFiles: ["./tests/setup.ts"],
    // PGlite compiles its Postgres WASM on first use, which comfortably exceeds
    // vitest's 10s default on a cold machine -- every CI run, and any local run
    // after a cache clear. The suite itself is fast; only the boot is slow.
    hookTimeout: 60_000,
    // PGlite instances are per-file; running files in parallel is fine, cases
    // within a file share one database and must not interleave.
    fileParallelism: true,
    // Shuffled, so a test that only passes after another fails now, not the day
    // the order changes. Three such tests were found this way (2026-10-20). A
    // failure's seed is printed ("Running tests with seed ..."); replay it with
    // `pnpm test --sequence.seed=<seed>`.
    sequence: { concurrent: false, shuffle: true },
  },
});
