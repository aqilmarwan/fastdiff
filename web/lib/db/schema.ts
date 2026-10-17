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

import { sql } from "drizzle-orm";
import {
  bigint,
  check,
  date,
  index,
  integer,
  jsonb,
  pgEnum,
  pgTable,
  primaryKey,
  real,
  text,
  timestamp,
  type AnyPgColumn,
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

    /** Creator mode it was made in (lib/pricing/config.ts), when made through one. */
    mode: text("mode"),
    /**
     * What it cost, in micro-dollars, as debited from the credit ledger when it
     * was queued. Kept on the row so a refund returns exactly what was taken,
     * whatever the price list says by then. 0 for jobs from before credits.
     */
    priceMicros: integer("price_micros").notNull().default(0),
    /**
     * The image this one was made from, when it is an Upscale 2x of it (decision
     * 23) rather than a generation from a prompt. Kept if the source is deleted,
     * so the history and the ledger still say what was bought.
     */
    sourceId: text("source_id").references((): AnyPgColumn => generations.id, { onDelete: "set null" }),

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

/* ------------------------------------------------------------- Credits -- */

export const ledgerKind = pgEnum("ledger_kind", ["grant", "purchase", "debit", "refund", "adjustment"]);

/**
 * Every movement of money, append-only. Grants and purchases are positive,
 * debits negative, refunds give a debit back. The ledger is the truth; nothing
 * is ever updated or deleted here.
 *
 * `idempotencyKey` makes each external event land once: a Stripe webhook
 * retried five times is still one purchase, and a job that both fails and is
 * swept by the reconciler is still refunded once ("refund:<generation id>").
 */
export const creditLedger = pgTable(
  "credit_ledger",
  {
    id: id(),
    ownerId: text("owner_id")
      .notNull()
      .references(() => users.id, { onDelete: "cascade" }),
    kind: ledgerKind("kind").notNull(),
    amountMicros: bigint("amount_micros", { mode: "number" }).notNull(),
    /** Shown to the customer on the billing page, so written for them. */
    reason: text("reason").notNull(),
    generationId: text("generation_id").references(() => generations.id, { onDelete: "set null" }),
    idempotencyKey: text("idempotency_key").unique(),
    createdAt: timestamp("created_at", { withTimezone: true }).notNull().defaultNow(),
  },
  (t) => [index("credit_ledger_owner_created_idx").on(t.ownerId, t.createdAt)],
);

/**
 * The running balance, one row per owner: the ledger's sum, kept beside it.
 *
 * Always written in the same SQL statement as the ledger row it reflects, so
 * the two cannot disagree. It exists because the driver (neon-http) has no
 * interactive transactions: a conditional `UPDATE ... WHERE micros >= price`
 * on this row is what makes spending race-free, where summing the ledger and
 * then inserting would let two concurrent requests spend the same credit. The
 * CHECK is the backstop: a balance below zero is refused by the database.
 */
export const creditBalances = pgTable(
  "credit_balances",
  {
    ownerId: text("owner_id")
      .primaryKey()
      .references(() => users.id, { onDelete: "cascade" }),
    micros: bigint("micros", { mode: "number" }).notNull().default(0),
    updatedAt: timestamp("updated_at", { withTimezone: true }).notNull().defaultNow(),
  },
  (t) => [check("credit_balances_non_negative", sql`${t.micros} >= 0`)],
);

/* ------------------------------------------------------------- Billing -- */

/** The Stripe customer behind an account, created the first time it pays. */
export const billingCustomers = pgTable("billing_customers", {
  ownerId: text("owner_id")
    .primaryKey()
    .references(() => users.id, { onDelete: "cascade" }),
  stripeCustomerId: text("stripe_customer_id").notNull().unique(),
  createdAt: timestamp("created_at", { withTimezone: true }).notNull().defaultNow(),
});

/**
 * A plan subscription, mirrored from Stripe's webhooks. Stripe is the truth;
 * this is what the billing page reads so it does not call Stripe per render.
 * Credit itself never comes from here -- only paid invoices grant it, through
 * the ledger.
 */
export const subscriptions = pgTable(
  "subscriptions",
  {
    stripeSubscriptionId: text("stripe_subscription_id").primaryKey(),
    ownerId: text("owner_id")
      .notNull()
      .references(() => users.id, { onDelete: "cascade" }),
    plan: text("plan").notNull(),
    period: text("period").notNull(),
    /** Stripe's status: active, past_due, canceled, ... */
    status: text("status").notNull(),
    currentPeriodEnd: timestamp("current_period_end", { withTimezone: true }),
    cancelAtPeriodEnd: integer("cancel_at_period_end").notNull().default(0),
    updatedAt: timestamp("updated_at", { withTimezone: true }).notNull().defaultNow(),
  },
  (t) => [index("subscriptions_owner_idx").on(t.ownerId)],
);

/* ----------------------------------------------------------- Anonymous -- */

/**
 * A visitor generating without an account (the no-signup playground).
 *
 * Each one is backed by a "shadow" row in `user` -- no name, no email, never
 * signed in -- so every generation still has an owner, and the authorization
 * boundary (every query scoped by owner) needs no anonymous special case. The
 * browser holds a random token in a cookie; only its SHA-256 lives here, the
 * same reasoning as API keys.
 *
 * `ipHash` is an HMAC of the client address under AUTH_SECRET: enough to cap
 * how many free images one address takes per day across cleared cookies, not
 * enough to recover the address. Claiming on sign-in moves the shadow user's
 * generations to the real account and retires the token.
 */
export const anonymousSessions = pgTable(
  "anonymous_sessions",
  {
    tokenHash: text("token_hash").primaryKey(),
    userId: text("user_id")
      .notNull()
      .references(() => users.id, { onDelete: "cascade" }),
    ipHash: text("ip_hash").notNull(),
    /**
     * Today's free images, as a counter rather than a count of rows: a
     * conditional UPDATE on this row, in the same statement that creates the
     * jobs, is what keeps parallel requests from taking the allowance twice
     * (counting then inserting would let two requests both see "0 used").
     */
    allowanceDay: date("allowance_day", { mode: "string" }),
    allowanceUsed: integer("allowance_used").notNull().default(0),
    createdAt: timestamp("created_at", { withTimezone: true }).notNull().defaultNow(),
    claimedAt: timestamp("claimed_at", { withTimezone: true }),
    claimedBy: text("claimed_by").references(() => users.id, { onDelete: "set null" }),
  },
  (t) => [index("anonymous_sessions_ip_created_idx").on(t.ipHash, t.createdAt)],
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
export type LedgerEntry = typeof creditLedger.$inferSelect;
export type AnonymousSession = typeof anonymousSessions.$inferSelect;
export type Subscription = typeof subscriptions.$inferSelect;
