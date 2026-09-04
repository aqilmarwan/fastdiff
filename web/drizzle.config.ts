import { config } from "dotenv";
import { defineConfig } from "drizzle-kit";

// dotenv does not override variables already in the environment, so a one-off
// `DATABASE_URL=... pnpm db:migrate` still wins over .env.local. That is the
// usual way to point a migration at production without editing the file.
config({ path: ".env.local", quiet: true });

const url = process.env.DATABASE_URL;

if (!url) {
  // drizzle-kit's own failure here is "[x] url: undefined", which says nothing
  // about where the value was meant to come from. lib/db/index.ts throws a
  // pointed message for the same omission; match it.
  throw new Error(
    "DATABASE_URL is not set.\n\n" +
      "  Local:      cp .env.example .env.local, then fill in DATABASE_URL\n" +
      "  One-off:    DATABASE_URL=<url> pnpm db:migrate\n\n" +
      "The Neon connection string is under Connection Details -> Pooled connection.",
  );
}

export default defineConfig({
  schema: "./lib/db/schema.ts",
  out: "./drizzle",
  dialect: "postgresql",
  dbCredentials: { url },
  strict: true,
  verbose: true,
});
