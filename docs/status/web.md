# Status: web

Owner: web track. Rewritten at the end of every owner session. Last: 2026-12-17 (bootstrap, built from code and git log).

## Shipped
- P0, 2026-10-13: Centshot named only in `lib/brand.ts`; design system `components/ui/`, `/_brand`, token guards `tests/design-system.test.ts`.
- P1, 2026-10-13: studio, anonymous 4/day + claim (`lib/repo/anonymous.ts`), credit ledger with refunds (`lib/repo/credits.ts`), Stripe plans/top-ups/portal (`app/(app)/billing`, `app/api/stripe/webhook`), Resend magic links, library/developers/settings, `/console/*` redirects (`next.config.ts`).
- Images, 2026-10-16/17: Draft/Fast/Max/Sharp + Upscale 2x (`lib/pricing/config.ts`), four shapes (`lib/aspects.ts`), live denoise previews (`app/api/studio/generations/route.ts`), scale-to-zero backends with CPU catalogs (`lib/api/inference.ts`).
- Phase M surfaces, 2026-10-16..27 (#33-#41, #55, #57): `components/media`, `lib/motion.ts`, home stage reel and story, pricing/models/OG; site media on R2.
- Video V0/V1 (#43, 2026-10-19): `drizzle/0006_video.sql`, `0007`, async jobs + demo backend (`lib/video/*`), HMAC callback `app/api/internal/video-jobs/[id]`, reconcile cron, private R2 + presigned uploads (`lib/storage`), `IMAGE_STORAGE` flag + `scripts/storage/backfill-images.mts`, `lib/moderation`, reports, `/admin/moderation`, `/v1/videos`, `/v1/uploads`, `/docs/video`, clip email opt-in.
- Video V4/V5 tooling (#44, #49, #50, #53, 2026-10-20..26): site video behind `VIDEO_ROLLOUT=all`, `/video`, `/admin/spend`, alerts (`0008_ops-alerts.sql`), $50/day breaker, 2 free clips/day (`lib/repo/videos.ts`), staged rollout off/allowlist+plans/all (`lib/video/service.ts`), migrations on deploy (`scripts/deploy/migrate.mjs`), `prompt_too_long` refusal.
- Health on origin/main 1d6735b, 2026-12-17 (CPU, clean copy): `pnpm lint` and `pnpm typecheck` clean, `pnpm test` 1378/1378 in 32 files (shuffled, #51). `pnpm build` not run.

## In progress
- Nothing on `web/`: last web commit f9c371a (2026-10-27); no open PR or unmerged branch touches `web/`.
- Engines PR #58 (`feat/video-phase0`, last push 2026-10-29) is the only video work in flight; no `web/` files.
- `origin/pr-29` (PR #29, closed 2026-08-16) holds 2 stale web commits, superseded; safe to delete.

## Blocked (on whom)
- V2 integration - engines track: #58 serves Cinema T2V 1280x720 only, as Modal functions `submit`/`status` with variant `cinema-t2v-720p`; web expects `POST /submit`, `GET /calls/{id}`, signed callback, presigned R2 and `inference/video_delivery.py` (`lib/video/backend.ts`, `docs/video-serving.md`) and ids `wan22-a14b-{t2v,i2v}-lightning` (`lib/pricing/video.ts`). No I2V, no 9:16, Quick (TI2V-5B) never exported.
- Founder: motion band + by-eye review of the gate clips (`inference/video.yaml` header on #58); video prices (ASK 1) and stage headline (ASK 2); GPU green-light for V2 end-to-end and V3 snippets ($100 cap).
- Founder: legal text for terms/privacy/refunds (frontend ASK 10; only `app/(site)/acceptable-use` exists); `ABUSE_EMAIL` before `VIDEO_ROLLOUT=all`.
- Secrets: R2 keys and `VIDEO_CALLBACK_SECRET` on the Modal side ("none of those credentials exist yet", #58), then `VIDEO_BACKENDS` in Vercel.

## Next three
1. Sell a mode per (task, format), not per mode: `provisional` is mode-wide (`lib/pricing/video.ts`), so Cinema T2V 16:9 cannot launch alone; map it to `cinema-t2v-720p` and refresh wake/render/cost from #58's measured 47.8 s, $0.0531 a clip.
2. Account closing: nothing calls `deletePrefix` (`lib/storage/index.ts`) and there is no delete-account flow, yet `app/(site)/acceptable-use/page.tsx:32` promises uploads are "deleted with your account" (video prompt 9.2).
3. Video flows in `scripts/smoke.mjs` on the demo plane (0 video checks today): submit, poll, download, refund; bootstrap step 7 runs smoke on every web PR.

## Drift: docs vs code
- web/README.md:1 says "fastdiff API + frontend"; code: the product is Centshot (`lib/brand.ts`).
- web/README.md:15-16 says Console at `/console/*`, Playground at `/studio/compare`; code: both redirect to `/studio`, `/library`, `/developers`, `/settings` (`next.config.ts`).
- web/README.md:26 says "one warm L40S"; code: one scale-to-zero app per architecture via `INFERENCE_URLS` with `|catalog` (`lib/api/inference.ts`).
- web/README.md:68-82 env table lacks `INFERENCE_URLS`, R2_*, `IMAGE_STORAGE`, 8 VIDEO_*, MODERATION_*, `ADMIN_EMAILS`, `ABUSE_EMAIL`, `NEXT_PUBLIC_MEDIA_ORIGIN`, and marks GitHub and Google both required; code: `.env.example` (either provider alone is enough, line 26).
- web/README.md:96 says 67 tests over three areas; code: 1378 tests in 32 files (`tests/`).
- web/README.md:105 says only two things are stubbed; code: also storage and fetch via `tests/memory-storage.ts` (`tests/setup.ts:86-87`).
- web/README.md:113 says run `pnpm db:migrate` by hand; code: `vercel-build` applies migrations (`scripts/deploy/migrate.mjs`, `vercel.json`).
- web/README.md:139-142 layout says `(site)/` has the playground, `(console)/`, `signin/`, `app/proxy.ts`; code: `app/(app)/studio`, no `(console)`, `app/(site)/signin`, `proxy.ts` at web root.
- web/README.md:170-173 says the studio calls inference directly over SSE with no key, falls back to a mock, `/compare` -> `/studio/compare`; code: server route `app/api/studio/generations`, credit-debited, no mock, `/compare` -> `/studio`.
- README.md:90 says "studio + compare pages"; code: no compare page (`next.config.ts` redirect).
- README.md:337 says the studio falls back to in-browser demo data; code: no fallback in `components/studio/useStudio.ts`.
- README.md:344 says web tests are `pnpm lint && pnpm build`; code: CI also runs `tsc` and `pnpm test` (`.github/workflows/ci-web.yml:61-69`).
- frontend-rebuild-prompt.md:7 says the current phase is M; code: M5 verified 2026-10-17 (`docs/media/verification.md`), web work since 2026-10-19 is video (#43-#53).
- frontend-rebuild-prompt.md:27,45 say FLUX.1-schnell is not on sale and modes are Draft/Fast/Max; code: Sharp $0.0019 and Upscale (`lib/pricing/config.ts`).
- frontend-rebuild-prompt.md:28-29,56-58 say 1024x1024 only, no previews, no upscale; code: `lib/aspects.ts`, `tests/studio-stream.test.ts`, `app/api/studio/generations/[id]/upscale`.
- frontend-rebuild-prompt.md:34 says no animation library; code: `motion` 14.3.0 (`package.json`).
- frontend-rebuild-prompt.md:47-50 cite `scripts/showcase/*`, `lib/showcase/manifest.json`, `public/showcase`, `tests/showcase.test.ts`; code: none exist; `scripts/media`, `lib/media/manifest.json`, `tests/media.test.ts`.
- frontend-rebuild-prompt.md:60 and video-launch-prompt.md:67-69 say images are base64 in Postgres; code: `IMAGE_STORAGE=r2` + backfill (`lib/storage/images.ts`), default still database.
- frontend-rebuild-prompt.md:500,563 require `lib/capabilities.ts` (P0, "shipped" per line 7); code: no such file, no capability module.
- frontend-rebuild-prompt.md:532 names `docs/brand/backend-dependencies.md`; code: does not exist.
- frontend-rebuild-prompt.md:570 P1 ("shipped") includes model pages and legal scaffolds; code: no `/models/[slug]`, only `/acceptable-use`.
- video-launch-prompt.md:20 says "Not started"; code: V0/V1 (#43), V4/V5 tooling (#44, #50) merged 2026-10-19..20.
- video-launch-prompt.md:62-63 says 100 images' credit on referral; code: `referralImages` (`lib/pricing/config.ts:185`) is never granted, no referral flow.
- video-launch-prompt.md:524 says no moderation in the codebase; code: `lib/moderation`, `moderation_events`, `/admin/moderation`.
- video-launch-prompt.md:577 says `estimate: { seconds, coldStartSeconds }`; code: `{ renderSeconds, coldStartSeconds }` (`lib/api/serialize.ts:71`).
- video-launch-prompt.md:582 says `POST /v1/uploads` is multipart, answered after moderation; code: presigned PUT, then `POST /v1/uploads/{id}/complete`.
- Code comments: `lib/pricing/video.ts:13` cites missing `lib/video/access.ts` (it is `service.ts`); `proxy.ts:4` cites missing `app/(console)/layout.tsx`.
