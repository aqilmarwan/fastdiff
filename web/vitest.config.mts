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
    // PGlite instances are per-file; running files in parallel is fine, cases
    // within a file share one database and must not interleave.
    fileParallelism: true,
    sequence: { concurrent: false },
  },
});
