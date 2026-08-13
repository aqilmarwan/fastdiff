/**
 * Database handle.
 *
 * Neon's HTTP driver rather than a TCP pool: route handlers run as short-lived
 * serverless invocations, where a pool has nowhere to live between requests and
 * connection setup dominates a fast query.
 */

import { neon } from "@neondatabase/serverless";
import { drizzle } from "drizzle-orm/neon-http";

import * as schema from "./schema";

function connectionString(): string {
  const url = process.env.DATABASE_URL;
  if (!url) {
    throw new Error(
      "DATABASE_URL is not set. Copy .env.example to .env.local and fill it in.",
    );
  }
  return url;
}

export const db = drizzle(neon(connectionString()), { schema });

export { schema };
