/**
 * Move finished images from Postgres to private storage (lib/storage/backfill.ts).
 *
 *   pnpm storage:backfill-images [--dry-run] [--batch 50]
 *
 * Run after IMAGE_STORAGE=r2 is live and verified. Safe to stop and run again.
 */

import { existsSync } from "node:fs";
import { join } from "node:path";
import { parseArgs } from "node:util";

const local = join(import.meta.dirname, "..", "..", ".env.local");
if (existsSync(local)) process.loadEnvFile(local);

const { backfillImages } = await import("../../lib/storage/backfill");

const { values } = parseArgs({ options: { "dry-run": { type: "boolean" }, batch: { type: "string", default: "50" } } });
const report = await backfillImages({ dryRun: values["dry-run"], batch: Number(values.batch) });
console.log(JSON.stringify(report, null, 2));
if (report.failed.length) process.exit(1);
