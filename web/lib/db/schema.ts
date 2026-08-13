/**
 * Database schema.
 *
 * Two groups of tables:
 *
 *   * `users` / `accounts` / `sessions` / `verificationTokens` are the shape the
 *     Auth.js Drizzle adapter expects. Column names are camelCase because the
 *     adapter addresses them by those exact names; don't "tidy" them.
 *   * everything else is ours, and is snake_case.
 *
 * Every one of our tables carries `ownerId`. That column is the authorization
 * boundary: `lib/repo/*` refuses to build a query without it, so a route handler
 * has no way to express a read that crosses users. See lib/repo/README notes.
 */

import {
  index,
  integer,
  jsonb,
  pgEnum,
  pgTable,
  primaryKey,
  real,
  text,
  timestamp,
} from "drizzle-orm/pg-core";
import type { AdapterAccountType } from "next-auth/adapters";

const id = () =>
  text("id")
    .primaryKey()
    .$defaultFn(() => crypto.randomUUID());

/* -------------------------------------------------------------- Auth.js -- */

export const users = pgTable("user", {
  id: id(),
  name: text("name"),
  email: text("email").unique(),
  emailVerified: timestamp("emailVerified", { mode: "date" }),
  image: text("image"),
});

export const accounts = pgTable(
  "account",
  {
    userId: text("userId")
      .notNull()
      .references(() => users.id, { onDelete: "cascade" }),
    type: text("type").$type<AdapterAccountType>().notNull(),
    provider: text("provider").notNull(),
    providerAccountId: text("providerAccountId").notNull(),
    refresh_token: text("refresh_token"),
    access_token: text("access_token"),
    expires_at: integer("expires_at"),
    token_type: text("token_type"),
    scope: text("scope"),
    id_token: text("id_token"),
    session_state: text("session_state"),
  },
  (t) => [primaryKey({ columns: [t.provider, t.providerAccountId] })],
);

export const sessions = pgTable("session", {
  sessionToken: text("sessionToken").primaryKey(),
  userId: text("userId")
    .notNull()
    .references(() => users.id, { onDelete: "cascade" }),
  expires: timestamp("expires", { mode: "date" }).notNull(),
});

export const verificationTokens = pgTable(
  "verificationToken",
  {
    identifier: text("identifier").notNull(),
    token: text("token").notNull(),
    expires: timestamp("expires", { mode: "date" }).notNull(),
  },
  (t) => [primaryKey({ columns: [t.identifier, t.token] })],
);

/* ------------------------------------------------------------- API keys -- */

/**
 * Keys are stored as a SHA-256 hash of the plaintext, never the plaintext.
 *
 * SHA-256 rather than argon2/bcrypt on purpose: those exist to make *low
 * entropy* secrets (passwords) expensive to brute force. An API key here is 32
 * bytes from a CSPRNG, so there is nothing to brute force, and a slow KDF would
 * only add latency to every single authenticated request. This is the same
 * reasoning behind how GitHub and Stripe store tokens.
 *
 * `prefix` is the first few plaintext characters, kept so the console can show
 * users which key is which after the one-time reveal.
 */
export const apiKeys = pgTable(
  "api_keys",
  {
    id: id(),
    ownerId: text("owner_id")
      .notNull()
      .references(() => users.id, { onDelete: "cascade" }),
    name: text("name").notNull(),
    hash: text("hash").notNull().unique(),
    prefix: text("prefix").notNull(),
    createdAt: timestamp("created_at", { withTimezone: true }).notNull().defaultNow(),
    lastUsedAt: timestamp("last_used_at", { withTimezone: true }),
    revokedAt: timestamp("revoked_at", { withTimezone: true }),
  },
  (t) => [index("api_keys_owner_idx").on(t.ownerId)],
);

/* ---------------------------------------------------------- Generations -- */

export const generationStatus = pgEnum("generation_status", [
  "queued",
  "running",
  "succeeded",
  "failed",
  "canceled",
]);

/** Server-measured timings, mirroring the FastAPI `metrics` block. */
export type GenerationMetrics = {
  cold: boolean;
  latencyMs: { coldLoad: number; denoise: number; vaeDecode: number; total: number };
  throughputStepsPerSec: number;
  vramPeakGB: number;
};

export const generations = pgTable(
  "generations",
  {
    id: id(),
    ownerId: text("owner_id")
      .notNull()
      .references(() => users.id, { onDelete: "cascade" }),
    // Nullable so revoking a key doesn't delete the history it produced.
    apiKeyId: text("api_key_id").references(() => apiKeys.id, { onDelete: "set null" }),
    status: generationStatus("status").notNull().default("queued"),

    variantId: text("variant_id").notNull(),
    prompt: text("prompt").notNull(),
    negativePrompt: text("negative_prompt").notNull().default(""),
    steps: integer("steps").notNull(),
    guidance: real("guidance").notNull(),
    seed: integer("seed").notNull(),
    width: integer("width").notNull(),
    height: integer("height").notNull(),

    imageUrl: text("image_url"),
    metrics: jsonb("metrics").$type<GenerationMetrics>(),
    error: text("error"),

    createdAt: timestamp("created_at", { withTimezone: true }).notNull().defaultNow(),
    startedAt: timestamp("started_at", { withTimezone: true }),
    completedAt: timestamp("completed_at", { withTimezone: true }),
  },
  (t) => [
    // Serves the default list view (newest first, scoped to one owner).
    index("generations_owner_created_idx").on(t.ownerId, t.createdAt),
    index("generations_owner_status_idx").on(t.ownerId, t.status),
    // Lets the reconciler find jobs stranded by a function timeout.
    index("generations_status_created_idx").on(t.status, t.createdAt),
  ],
);

/* --------------------------------------------------------------- Usage -- */

/**
 * Append-only request log. Powers `/v1/usage`, the console's charts, and both
 * the rate limiter and the monthly quota -- counting rows in a time window is
 * enough at this scale and avoids standing up Redis for it.
 */
export const usageEvents = pgTable(
  "usage_events",
  {
    id: id(),
    ownerId: text("owner_id")
      .notNull()
      .references(() => users.id, { onDelete: "cascade" }),
    apiKeyId: text("api_key_id").references(() => apiKeys.id, { onDelete: "set null" }),
    generationId: text("generation_id"),
    route: text("route").notNull(),
    method: text("method").notNull(),
    status: integer("status").notNull(),
    durationMs: integer("duration_ms").notNull(),
    createdAt: timestamp("created_at", { withTimezone: true }).notNull().defaultNow(),
  },
  (t) => [
    index("usage_owner_created_idx").on(t.ownerId, t.createdAt),
    // The rate-limit window query: one key, recent rows.
    index("usage_key_created_idx").on(t.apiKeyId, t.createdAt),
  ],
);

export type User = typeof users.$inferSelect;
export type ApiKey = typeof apiKeys.$inferSelect;
export type Generation = typeof generations.$inferSelect;
export type UsageEvent = typeof usageEvents.$inferSelect;
