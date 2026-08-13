/**
 * Database handle.
 *
 * Neon's HTTP driver rather than a TCP pool: route handlers run as short-lived
 * serverless invocations, where a pool has nowhere to live between requests and
 * connection setup dominates a fast query.
 *
 * Connected lazily, on first query rather than at import. Importing a module
 * that transitively reaches this one -- generating the OpenAPI document, say, or
 * loading a pure unit test -- should not require a database to exist.
 */

import { neon } from "@neondatabase/serverless";
import { drizzle, type NeonHttpDatabase } from "drizzle-orm/neon-http";

import * as schema from "./schema";

type Database = NeonHttpDatabase<typeof schema>;

let connection: Database | null = null;

export function getDb(): Database {
  if (connection) return connection;

  const url = process.env.DATABASE_URL;
  if (!url) {
    throw new Error(
      "DATABASE_URL is not set. Copy .env.example to .env.local and fill it in.",
    );
  }

  connection = drizzle(neon(url), { schema });
  return connection;
}

/** Test seam: point the app at a different database, or reset between cases. */
export function setDb(next: Database | null): void {
  connection = next;
}

export const db = new Proxy({} as Database, {
  get(_target, property, receiver) {
    const real = getDb();
    const value = Reflect.get(real, property, receiver);
    // Drizzle's builders rely on `this`; hand back a bound copy.
    return typeof value === "function" ? value.bind(real) : value;
  },
});

export { schema };
