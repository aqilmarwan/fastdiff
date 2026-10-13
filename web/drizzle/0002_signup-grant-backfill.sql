-- Existing users get the signup bonus they would have had if credits had
-- existed when they signed up: 100 Fast images, valued at the draft Fast price
-- ($0.0014 x 100 = $0.14 = 140000 micro-dollars). Written as a literal because
-- a migration is a point in time; the live value is lib/pricing/config.ts.
--
-- Idempotent on the same key the sign-up path uses ('signup:<user id>'), so a
-- user who signs up between this running and the code shipping is not paid
-- twice.
INSERT INTO "credit_ledger" ("id", "owner_id", "kind", "amount_micros", "reason", "idempotency_key")
SELECT gen_random_uuid()::text, u."id", 'grant', 140000, 'Welcome bonus: 100 free images', 'signup:' || u."id"
FROM "user" u
ON CONFLICT ("idempotency_key") DO NOTHING;
--> statement-breakpoint
INSERT INTO "credit_balances" ("owner_id", "micros")
SELECT l."owner_id", SUM(l."amount_micros")
FROM "credit_ledger" l
GROUP BY l."owner_id"
ON CONFLICT ("owner_id") DO UPDATE SET "micros" = EXCLUDED."micros", "updated_at" = now();
