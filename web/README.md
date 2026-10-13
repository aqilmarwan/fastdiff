# web — fastdiff API + frontend

The public API and the Next.js app that fronts it. The GPU work happens
elsewhere: this talks to the FastAPI inference service (`inference/main.py`),
usually running on Modal, and never bundles model code.

| Surface | Path | Auth |
| ------- | ---- | ---- |
| Public API | `/v1/*` | API key (`Authorization: Bearer fd_live_…`) |
| API reference | `/docs` | none |
| Getting started | `/docs/getting-started` | none |
| OpenAPI 3.1 document | `/openapi.json` | none |
| Liveness | `/health` | none |
| Landing | `/` | none |
| Console | `/console/*` | session (GitHub or Google) |
| Playground | `/studio`, `/studio/compare` | none |

Handlers live under `app/api/**` by convention; rewrites in `next.config.ts`
publish them at `/v1/*` so the URLs match the spec.

## How it fits together

```
browser ──▶ Next.js ──▶ Postgres (Neon)     users, keys, jobs, usage
                │
                └─────▶ FastAPI on Modal    the GPU, one warm L40S
```

**Generation is asynchronous.** `POST /v1/generations` returns `202` with a
queued job and dispatches in an `after()` continuation. One warm L40S serializes
generations at several seconds each, so a synchronous contract would queue
callers inside their own request and time them out under any real concurrency.
Poll `GET /v1/generations/{id}` until it settles. A cron sweeps jobs whose
continuation died.

**Authorization lives in the data layer.** Every function in `lib/repo/*` takes
an `Actor` first and scopes its query by `actor.userId`, so no repository
function can express a cross-user read. Route handlers inherit the boundary
rather than reimplementing it. `tests/authorization.test.ts` asserts this at both
levels.

## Local setup

Requires Node 20+, pnpm, and a Postgres database. Neon is what this deploys
against, but any Postgres works locally -- the driver is chosen from the
connection string, so `postgres://localhost/fastdiff` needs no cloud account.

```bash
pnpm install
cp .env.example .env.local     # then fill it in, see below
pnpm db:migrate                # apply migrations to your database
pnpm dev                       # http://localhost:3000
```

For the GPU-backed endpoints you also need the inference service reachable at
`INFERENCE_URL`. Without it, everything except `/v1/generations` and
`/v1/variants` still works, and `/health` reports `inference: "down"` while
staying `200`.

```bash
cd ../inference && STUDIO_DEMO=1 uvicorn main:app --port 8000
```

## Environment

Full annotated list in [`.env.example`](.env.example).

| Variable | Required | Purpose |
| -------- | :------: | ------- |
| `DATABASE_URL` | yes | Neon Postgres connection string |
| `AUTH_SECRET` | yes | Session signing. `openssl rand -base64 32` |
| `AUTH_GITHUB_ID` / `AUTH_GITHUB_SECRET` | yes | GitHub OAuth app for console sign-in |
| `AUTH_GOOGLE_ID` / `AUTH_GOOGLE_SECRET` | yes | Google OAuth client for console sign-in |
| `AUTH_URL` | prod | Public origin, so OAuth callbacks resolve |
| `INFERENCE_URL` | yes | FastAPI service. **Server-side only** — it has no auth of its own |
| `INFERENCE_TOKEN` | no | Shared secret, if you put one in front of the backend |
| `RATE_LIMIT_PER_MINUTE` | no | Per-key sliding window. Default 60 |
| `MONTHLY_GENERATION_QUOTA` | no | Monthly safety cap per user; credits gate spend. Default 100000 |
| `STRIPE_SECRET_KEY` / `STRIPE_WEBHOOK_SECRET` | for payments | Both on, or plans show "open soon". Webhook at `/api/stripe/webhook` |
| `AUTH_RESEND_KEY` / `AUTH_EMAIL_FROM` | for email sign-in | Magic links through Resend; from-address on a verified domain |
| `CRON_SECRET` | prod | Bearer token guarding the reconcile cron |
| `API_CORS_ORIGINS` | no | Comma-separated browser origins. Empty = same-origin only |

Each OAuth app needs a callback URL per origin, `/api/auth/callback/github` and
`/api/auth/callback/google` respectively, on both `http://localhost:3000` and
your deployed origin. Google accepts no wildcards, so list each literally, and
publish the consent screen or only your listed test users can sign in.

## Tests

```bash
pnpm test          # once
pnpm test:watch
```

67 tests over three areas the brief calls out: authentication, validation
failures, and authorization boundaries.

They run against **PGlite** — Postgres compiled to WASM, in process — using the
same migrations as production. That matters: the usage queries use `date_trunc`,
`to_char`, and aggregate `FILTER` clauses, so testing against SQLite or a mock
would prove nothing about whether they work. No container, no test database to
provision.

Only two things are stubbed, both because they leave the process: `after()` from
`next/server`, which throws outside a request scope, and the inference client, so
tests never dial a GPU.

## Deploying

Vercel, with the project root set to `web/`.

1. **Database.** Create a Neon project, then `pnpm db:migrate` against it.
2. **OAuth apps.** GitHub and Google, callbacks
   `https://<your-domain>/api/auth/callback/{github,google}`. Google's consent
   screen must be Published.
3. **Environment.** Set every variable from the table above in the Vercel
   project. `AUTH_URL` must be the real origin.
4. **Deploy.** `vercel --prod`, or push to the connected branch.

`vercel.json` registers the reconcile cron and raises `maxDuration` on the
generation route, which waits on the GPU. Pin `AUTH_URL` to the production
origin: preview deployments get generated URLs that Google will reject.

Verify with:

```bash
curl -s https://<your-domain>/health | jq
curl -s https://<your-domain>/openapi.json | jq '.info.title, (.paths | keys)'
```

## Layout

```
app/
  api/v1/…            route handlers (published at /v1/* via rewrites)
  api/auth/…          Auth.js
  api/cron/reconcile  sweeps stranded jobs
  (site)/             public: landing, docs, playground
  (console)/          signed-in console
  signin/             OAuth sign-in
  proxy.ts            preserves the requested URL through sign-in
lib/
  api/                handler pipeline, errors, schemas, OpenAPI, CORS, limits
  repo/               data access — the authorization boundary
  db/                 Drizzle schema and connection
  auth.ts             Auth.js configuration
tests/                PGlite-backed API tests
drizzle/              generated migrations
```

## Notes

- **API keys are hashed with SHA-256, not argon2.** Slow KDFs exist to make
  guessing low-entropy secrets expensive. A key here is 256 bits from a CSPRNG,
  so there is nothing to guess, and a deliberately slow hash would tax every
  authenticated request. Same reasoning behind how GitHub and Stripe store
  tokens.
- **Rate limits and quotas are different tools.** The limit shapes bursts; only
  the quota bounds GPU spend. Sixty requests a minute, sustained, is a large bill.
- **Unknown and other-users' IDs both return 404.** A distinguishable 403 would
  confirm the row exists.
- **Keys cannot mint or revoke keys.** Those need a console session, otherwise
  one leaked key becomes permanent access that survives rotating it.
- **One account per email address.** A second provider on an address that
  already has an account is refused, not silently linked: Auth.js's
  `allowDangerousEmailAccountLinking` checks only the flag, never
  `email_verified`, and a console session can mint API keys. Users connect the
  second provider deliberately from Settings while signed in.
- **The playground is not the API.** `/studio` talks to the inference service
  directly over SSE and needs no key, which is why it can fall back to an
  in-browser mock. It is a demo surface; `/v1` is the product. `/compare`
  permanently redirects to `/studio/compare`.
