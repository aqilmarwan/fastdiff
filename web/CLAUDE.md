# web: rules for this track

Next.js 16, Tailwind v4, Drizzle on Neon, Auth.js v5, Stripe, Vitest on PGlite, Vercel.
`web/` imports nothing outside itself, which is why `ci-web.yml` is path-filtered.
Root `CLAUDE.md` has the cross-repo rules. Several below read as bugs; **do not "fix" them.**

## Authorization (`lib/repo/**`)
- This is the authorization boundary. Every function takes an `Actor`
  (`lib/repo/actor.ts`) as its first argument and scopes its query by
  `actor.userId`, so no repository function can express a cross-user read.
- Every update and delete scopes by owner, even when the primary key would match:
  the account table's PK is `(provider, providerAccountId)`, so a delete on those
  alone is a cross-user write.
- Route handlers inherit the boundary and must not reimplement scoping.
- A new repository function gets a case in `tests/authorization.test.ts`.

## Auth (`lib/auth.ts`, `lib/auth/**`)
- `allowDangerousEmailAccountLinking` is deliberately unset. The Auth.js linking
  branch checks only that flag, never `email_verified`, and the GitHub provider
  ignores each address's verified field. One account per email; a second provider
  is connected explicitly from Settings while signed in.
- API keys are hashed with SHA-256, not argon2 or bcrypt. A key is 256 bits from a
  CSPRNG, so there is nothing to brute force, and a slow KDF would tax every
  authenticated request.
- API keys cannot mint or revoke keys; that needs a console session, or one leaked
  key becomes permanent access that survives rotation.

## API (`app/api/**`, `/v1`)
- Errors use the `{ error: { code, message, details } }` envelope from
  `lib/api/errors.ts`.
- Unknown and other users' resources both return **404**, by design: a
  distinguishable 403 confirms the row exists.
- The `/v1` contract and the OpenAPI document (`lib/api/openapi.ts`) stay backward
  compatible. Additions are fine, breaking changes are not.
- `vercel.json` has 24 identical reconcile cron entries on purpose: on Vercel Hobby
  a single cron may run only daily, so 24 daily crons make it hourly.

## UI (`**/*.tsx`)
- Tailwind v4, configured CSS-first: tokens live in the `@theme` block in
  `app/globals.css`. There is no `tailwind.config.ts`; do not create one.
- Tailwind v4 silently drops unknown utilities, so `tests/design-system.test.ts`
  token guards are load-bearing. Keep and extend them.
- Every data view has real loading, empty and error states. A bare spinner or an
  unhandled empty array is a bug.
- WCAG 2.2 AA contrast, full keyboard operability, `prefers-reduced-motion`
  honoured globally. Keep the global reduced-motion block's `0.01ms` approach:
  Radix waits on `animationend`.
- Motion: posters first, playback cap, "Pause motion", Save-Data. No audio anywhere.

## Money and truth
- Every price is computed from `lib/pricing/config.ts`, never typed into copy.
  Market prices in `lib/pricing/market.ts` are sourced and dated.
- Credits run on one ledger with refunds. The ledger, pricing, plans and Stripe
  are ask-first.
- Never publish a number nobody measured: "not benchmarked yet", never a
  placeholder. Every receipt, savings claim and comparison is real.
- Only commercially licensed models are sellable (`lib/api/sellable.ts`,
  `lib/licensing.ts`). FLUX.2-dev stays off sale.
- Image attribution obligations (CC BY sources, LoRA CC-BY) are honoured.

## Data
- Migrations in `drizzle/` are generated (`pnpm db:generate`), never hand-edited,
  and **a migration merged to `main` runs against production** on the next Vercel
  build (`scripts/deploy/migrate.mjs`). Ask first.
- Generated images and clips live in R2 (`lib/storage`), served by short-lived
  signed URLs; never the public media domain.

## Tests and CI
- Vitest against PGlite (Postgres in WASM, same migrations as production). Only
  `after()` and the inference client are stubbed; tests never dial a GPU.
- `pnpm build` uses placeholder env (see `ci-web.yml`): the database is connected
  lazily and no page is prerendered against it. Keep it that way.
- The pnpm store is resolved from `web/`, not the repo root, which is not a pnpm
  project: caching from the root saved nothing and reddened every run (`ci-web.yml`).

## Verify
`pnpm install --frozen-lockfile && pnpm lint && pnpm typecheck && pnpm test && pnpm build`,
then `BASE=<preview url> node scripts/smoke.mjs`, and screenshots of every changed
page in each state at 1440 and 390 px. `/verify-web` runs them.
