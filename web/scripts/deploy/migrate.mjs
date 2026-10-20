/**
 * Apply pending database migrations on a production deploy, before the build.
 *
 * #43 shipped code that read columns its migrations add, and nothing applied
 * them: every image request failed until they were run by hand. So production
 * builds migrate first. The build finishes before Vercel promotes the new
 * deployment, so the schema is always ahead of the code that needs it -- which
 * holds only while migrations are additive (new tables, nullable or defaulted
 * columns, indexes); a destructive change ships in two deploys, the code that
 * stops using a thing first, its removal after.
 *
 * Previews and local builds never touch the schema.
 */

import { execFileSync } from "node:child_process";

const target = process.env.VERCEL_ENV;
if (target !== "production") {
  console.log(`migrations: not applied on a ${target ?? "local"} build`);
  process.exit(0);
}
if (!process.env.DATABASE_URL) {
  console.error("migrations: DATABASE_URL is not set for production builds; refusing to deploy code ahead of its schema");
  process.exit(1);
}
execFileSync("pnpm", ["exec", "drizzle-kit", "migrate"], { stdio: "inherit" });
