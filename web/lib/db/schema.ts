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
  boolean,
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
  uniqueIndex,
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

/** What a job makes. Video jobs are asynchronous and their media lives in private storage. */
export const generationKind = pgEnum("generation_kind", ["image", "video"]);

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

/**
 * What a video job reports when it finishes, from the GPU app's callback.
 * `gpuSeconds` is what the clip held the GPU, which is what it cost us; the
 * daily spend breaker sums it. A cold start is reported apart, so a receipt can
 * say what was waiting and what was rendering.
 */
export type VideoMetrics = {
  cold: boolean;
  coldStartSeconds: number;
  gpuSeconds: number;
  renderSeconds: number;
  vramPeakGB?: number;
};

/** The part of a start image a clip was made from, as fractions of its width and height. */
export type CropBox = { x: number; y: number; width: number; height: number };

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

    kind: generationKind("kind").notNull().default("image"),
    /** Where the output lives in private storage (lib/storage), when it is not in `imageUrl`. */
    mediaKey: text("media_key"),
    posterKey: text("poster_key"),
    /** Video only: "16:9" or "9:16", and the clip's frames and rate as rendered. */
    format: text("format"),
    frames: integer("frames"),
    fps: integer("fps"),
    /** The camera preset the prompt was given (lib/video/presets.ts), if any. */
    presetId: text("preset_id"),
    /** An uploaded start image (image-to-video), when it did not come from the library (`sourceId`). */
    uploadId: text("upload_id").references((): AnyPgColumn => uploads.id, { onDelete: "set null" }),
    /** The part of the start image the clip was made from, when it was cropped to the format. */
    startCrop: jsonb("start_crop").$type<CropBox>(),
    /** The GPU provider's id for the running call, so the reconciler can ask after it. */
    providerCallId: text("provider_call_id"),
    /** Past this, a job still in flight is asked after and then settled (video only). */
    deadlineAt: timestamp("deadline_at", { withTimezone: true }),
    videoMetrics: jsonb("video_metrics").$type<VideoMetrics>(),
    /**
     * The client's Idempotency-Key, when it sent one: a retried request finds
     * the job it already paid for instead of paying again. Unique per owner.
     */
    idempotencyKey: text("idempotency_key"),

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
    // The spend breaker's and the free cap's window: one kind, recent rows.
    index("generations_kind_created_idx").on(t.kind, t.createdAt),
    uniqueIndex("generations_owner_idempotency_idx").on(t.ownerId, t.idempotencyKey),
  ],
);

/* -------------------------------------------------------------- Uploads -- */

export const uploadStatus = pgEnum("upload_status", ["pending", "approved", "blocked"]);

/**
 * An image a user uploaded to animate (docs/video-launch-prompt.md, 10.2). It
 * is stored privately, checked before it can be used, and never served
 * publicly. `sha256` lets a blocked image be refused again on sight.
 */
export const uploads = pgTable(
  "uploads",
  {
    id: id(),
    ownerId: text("owner_id")
      .notNull()
      .references(() => users.id, { onDelete: "cascade" }),
    key: text("key").notNull(),
    contentType: text("content_type").notNull(),
    bytes: integer("bytes").notNull(),
    width: integer("width").notNull(),
    height: integer("height").notNull(),
    sha256: text("sha256").notNull(),
    status: uploadStatus("status").notNull().default("pending"),
    createdAt: timestamp("created_at", { withTimezone: true }).notNull().defaultNow(),
  },
  (t) => [index("uploads_owner_created_idx").on(t.ownerId, t.createdAt), index("uploads_sha256_idx").on(t.sha256)],
);

/* ----------------------------------------------------------- Moderation -- */

export const moderationSubject = pgEnum("moderation_subject", ["prompt", "upload", "output"]);
export const moderationVerdict = pgEnum("moderation_verdict", ["allow", "block", "review"]);

/**
 * Every moderation check and what it decided, append-only (10.1 to 10.3). The
 * classifier and its version are recorded with the scores, so a threshold
 * changed later can be judged against what it would have done.
 */
export const moderationEvents = pgTable(
  "moderation_events",
  {
    id: id(),
    // Nullable: a check can run before there is an owner to file it under.
    ownerId: text("owner_id").references(() => users.id, { onDelete: "cascade" }),
    subject: moderationSubject("subject").notNull(),
    verdict: moderationVerdict("verdict").notNull(),
    classifier: text("classifier").notNull(),
    version: text("version").notNull(),
    scores: jsonb("scores").$type<Record<string, number>>().notNull(),
    /** Which rule decided it, in words a reviewer reads. */
    reason: text("reason"),
    generationId: text("generation_id").references(() => generations.id, { onDelete: "set null" }),
    uploadId: text("upload_id").references(() => uploads.id, { onDelete: "set null" }),
    createdAt: timestamp("created_at", { withTimezone: true }).notNull().defaultNow(),
  },
  (t) => [index("moderation_events_owner_created_idx").on(t.ownerId, t.createdAt)],
);

/* -------------------------------------------------------------- Reports -- */

export const reportReason = pgEnum("report_reason", ["likeness", "minor", "sexual", "violence", "other"]);
export const reportStatus = pgEnum("report_status", ["open", "actioned", "dismissed"]);

/**
 * A report against a clip or image (10.5). A report alleging likeness or a
 * minor hides the target until it is resolved; the resolution is kept.
 */
export const reports = pgTable(
  "reports",
  {
    id: id(),
    generationId: text("generation_id").references(() => generations.id, { onDelete: "set null" }),
    reporterId: text("reporter_id").references(() => users.id, { onDelete: "set null" }),
    reporterEmail: text("reporter_email"),
    reason: reportReason("reason").notNull(),
    details: text("details").notNull().default(""),
    status: reportStatus("status").notNull().default("open"),
    resolution: text("resolution"),
    createdAt: timestamp("created_at", { withTimezone: true }).notNull().defaultNow(),
    resolvedAt: timestamp("resolved_at", { withTimezone: true }),
  },
  (t) => [index("reports_status_created_idx").on(t.status, t.createdAt)],
);

/* -------------------------------------------------------------- Settings -- */

/**
 * A user's preferences, beside the Auth.js `user` table rather than in it, so
 * the adapter's table stays the shape the adapter expects.
 */
export const userSettings = pgTable("user_settings", {
  ownerId: text("owner_id")
    .primaryKey()
    .references(() => users.id, { onDelete: "cascade" }),
  /** Email me when a clip is ready (opt-in, decision 9). */
  notifyVideoEmail: boolean("notify_video_email").notNull().default(false),
  updatedAt: timestamp("updated_at", { withTimezone: true }).notNull().defaultNow(),
});

/* ----------------------------------------------------------- Operations -- */

/**
 * Alerts sent to the admins (docs/video-launch-prompt.md, V5): one row per
 * kind per UTC day, so an hourly check that keeps finding the same trouble
 * emails about it once.
 */
export const opsAlerts = pgTable(
  "ops_alerts",
  {
    id: id(),
    kind: text("kind").notNull(),
    day: text("day").notNull(),
    detail: jsonb("detail").$type<Record<string, number | string>>().notNull(),
    sentAt: timestamp("sent_at", { withTimezone: true }).notNull().defaultNow(),
  },
  (t) => [uniqueIndex("ops_alerts_kind_day_idx").on(t.kind, t.day)],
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
export type Upload = typeof uploads.$inferSelect;
export type ModerationEvent = typeof moderationEvents.$inferSelect;
export type Report = typeof reports.$inferSelect;
