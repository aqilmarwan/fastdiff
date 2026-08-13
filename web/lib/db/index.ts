/**
 * Database handle.
 *
 * Two drivers, chosen from the connection string:
 *
 *   * **Neon HTTP** for `*.neon.tech`. Route handlers are short-lived serverless
 *     invocations, where a TCP pool has nowhere to live between requests and
 *     connection setup dominates a fast query.
 *   * **node-postgres** for anything else, so `postgres://localhost/fastdiff`
 *     works. Local development shouldn't require a cloud account, and CI
 *     shouldn't need network access.
 *
 * Both are the same Drizzle API over the same schema, so nothing downstream
 * knows or cares which is in use.
 *
 * Connected lazily, on first query rather than at import: generating the OpenAPI
 * document or loading a unit test should not require a database to exist.
 */

import { neon } from "@neondatabase/serverless";
import { drizzle as drizzleNeon } from "drizzle-orm/neon-http";
import { drizzle as drizzlePg } from "drizzle-orm/node-postgres";

import * as schema from "./schema";

// Structurally compatible across drivers for everything this app does; the
// concrete Neon type is the one the rest of the code is written against.
type Database = ReturnType<typeof drizzleNeon<typeof schema>>;

let connection: Database | null = null;

const isNeon = (url: string) => url.includes(".neon.tech") || url.includes("neon.database");

export function getDb(): Database {
  if (connection) return connection;

  const url = process.env.DATABASE_URL;
  if (!url) {
    throw new Error(
      "DATABASE_URL is not set. Copy .env.example to .env.local and fill it in.",
    );
  }

  if (isNeon(url)) {
    connection = drizzleNeon(neon(url), { schema });
    return connection;
  }

  connection = drizzlePg(url, { schema }) as unknown as Database;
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
