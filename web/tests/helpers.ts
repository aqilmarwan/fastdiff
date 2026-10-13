/**
 * Fixtures for building real users, keys and requests against the test database.
 *
 * Deliberately goes through the production code paths (`createKey`, the actual
 * route handlers) rather than inserting rows by hand, so the tests exercise the
 * same logic that ships.
 */

import { db } from "@/lib/db";
import { accounts, users } from "@/lib/db/schema";
import { grantWelcomeBonus } from "@/lib/repo/credits";
import { createKey } from "@/lib/repo/keys";
import type { Actor } from "@/lib/repo/actor";

export type TestUser = {
  id: string;
  actor: Actor;
  sessionActor: Actor;
  key: string;
  keyId: string;
};

let counter = 0;

/**
 * A user with one live API key, plus actors for both auth paths.
 *
 * `providers` inserts `account` rows directly. Unlike the rest of this file that
 * is a fixture rather than a production path: linking really happens through the
 * Auth.js adapter during an OAuth callback, which these tests never run. They are
 * here so the read side (listConnections) has something to read.
 */
export async function makeUser(
  name = "user",
  { providers = [] as string[], credit = true } = {},
): Promise<TestUser> {
  counter += 1;
  const [row] = await db
    .insert(users)
    .values({ name, email: `${name}-${counter}@example.test` })
    .returning({ id: users.id });

  if (providers.length > 0) {
    await db.insert(accounts).values(
      providers.map((provider) => ({
        userId: row.id,
        type: "oidc" as const,
        provider,
        providerAccountId: `${provider}-${counter}`,
      })),
    );
  }

  // What a real sign-up gets (lib/auth.ts, events.createUser), so a fixture
  // user can spend like a new customer can.
  if (credit) await grantWelcomeBonus(row.id);

  const sessionActor: Actor = { userId: row.id, apiKeyId: null, via: "session" };
  const { key, plaintext } = await createKey(sessionActor, "test key");

  return {
    id: row.id,
    sessionActor,
    actor: { userId: row.id, apiKeyId: key.id, via: "api_key" },
    key: plaintext,
    keyId: key.id,
  };
}

type RequestInit_ = {
  method?: string;
  body?: unknown;
  key?: string;
  query?: Record<string, string>;
  headers?: Record<string, string>;
};

export function request(path: string, init: RequestInit_ = {}): Request {
  const url = new URL(path, "http://test.local");
  for (const [name, value] of Object.entries(init.query ?? {})) {
    url.searchParams.set(name, value);
  }

  return new Request(url, {
    method: init.method ?? "GET",
    headers: {
      "Content-Type": "application/json",
      ...(init.key ? { Authorization: `Bearer ${init.key}` } : {}),
      ...init.headers,
    },
    body: init.body === undefined ? undefined : JSON.stringify(init.body),
  });
}

/** Route context for dynamic segments, which App Router passes as a promise. */
export const params = <T extends Record<string, string>>(values: T) => ({
  params: Promise.resolve(values),
});

export async function json<T = Record<string, unknown>>(
  response: Response,
): Promise<T> {
  return (await response.json()) as T;
}
