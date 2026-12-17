# Status: media

Owner: media track. Rewritten at the end of every owner session. Last: 2026-12-17 (bootstrap, built from code and git log).

## Shipped
- The mix on the site (PR #57, merged 2026-10-27): `web/lib/media/manifest.json` holds 63 items, all dated 2026-10-27; no media commit since.
- Items: 8 stage Resolves (A1-A4 wide and tall, wides Upscale 2x), 3 studio Resolves, 40 stills (B 6, C 8, D 4, E 22), 2 seed loops, 3 morphs, 7 social cuts.
- Icon share: 15 of 56 site items (27%; social cuts excluded) carry `icon`; 44 shots in `web/scripts/media/shots.json` (icons 10, animals 12, products 11, miniatures 7, food 4).
- R2: all 441 manifest renditions return 200 on media.centshot.ai (HEAD, 2026-12-17), `immutable` cache, CORS `*`; 19 depth maps (8 stage, 11 feed).
- Pipeline: `web/scripts/media/` stills, resolve, loop, encode, social, shot-list, swatches, r2-setup, upload, remove; GPU side `serverless/modal_media.py`.
- Guards: `web/tests/media.test.ts` (people, prices, budgets, content-addressed paths), `shots.test.ts`, `video-shots.test.ts`; CI web green at 7a5c78f.
- Gates: first pass gate 1 2026-10-16, gate 2 2026-10-17 (retired); icon round gates 1 and 2 2026-10-27; mix gate 1 2026-10-27 ("approve and execute").
- Spend: first pass $19.37 billed of $50; Reimagined pass about $7.87 of its $50 (last $0.30 an estimate); video snippets $0 of $100 (`docs/media/production-log.md`).
- Video snippet shot list: `web/scripts/media/video-shots.json`, 34 shots, 103 candidates; VC1-VC5 point at mix selects. 0 clips rendered.
- M5 verification (`docs/media/verification.md`): run 2026-10-17 on the first-pass media only.

## In progress
- Nothing. No open PR or unmerged branch touches media paths (PR #58 is engines; #59 is bootstrap).

## Blocked (on whom)
- Snippet renders (V3), on the engines track: Cinema T2V 16:9 exists only on unmerged PR #58 (`feat/video-phase0`), quality review pending; no I2V, no 720x1280, no Quick engine. That blocks VC1-VC5, every 9:16 clip and VE*-quick.
- Snippet shot list gate, on the founder: `docs/video-launch-prompt.md:877` requires approval; none recorded in the repo.
- R2 cleanup, on the founder: 983 retired files still live (see Drift); `pnpm media:remove` needs `CLOUDFLARE_API_TOKEN` and confirmation that no live deployment uses them.

## Next three
1. Redraft V-A, V-B, V-D and V-E in `video-shots.json` into the five lines (the V-A reel should be the image stage: Napoleon, perfume, corgi, pocket city), then take it to the founder for its gate. CPU only.
2. Build the snippet path against PR #58's API, CPU first: a `video` entry in `serverless/modal_media.py`, a clip encoder (AV1 and H.264, first-frame posters, flash check, 12.5 budgets, RIFE 32 fps post), and `clip` records. Then a written estimate for batch 1 (20 Cinema T2V 16:9 shots, 57 candidates, about $3 at the $0.0531 a clip measured on #58, plus cold starts).
3. Rerun M5 on the mix (LCP, CLS, INP, first-two-screen bytes, 5 widths, Chromium and WebKit), and add a CI or verify-media check that HEADs every manifest rendition (18.9).

## Drift: docs vs code
- `docs/frontend-rebuild-prompt.md:47-50` says showcase lives in `scripts/showcase/` and `lib/showcase/manifest.json`, with 11 MB in git under `web/public/showcase/`, guarded by `tests/showcase.test.ts`; code: none of these exist. Media is in `web/scripts/media/` and `web/lib/media/manifest.json` on R2, `web/public/` holds only `favicon.svg`, the guards are `tests/media.test.ts`, `shots.test.ts` and `video-shots.test.ts`, and the 142 stills were retired 2026-10-27.
- `docs/frontend-rebuild-prompt.md:40` says the home page has a `HeroDemo` loop; code: no `HeroDemo`. The stage is `web/components/marketing/Stage.tsx` on `ResolveReel`.
- `docs/frontend-rebuild-prompt.md:773` says `tests/media-budget.test.ts` checks each surface's media list, plus a Playwright LCP check; code: per-rendition budgets only (`web/lib/media/budget.ts`, `web/tests/media.test.ts:92`), no per-surface test and no Playwright in `web/package.json`.
- `docs/frontend-rebuild-prompt.md:767,778` says 720p, 1080p and 1440p stage renditions; code: `pickSources` takes the smallest width covering the box (`web/components/media/MotionMedia.tsx:58`), and the stage's widest video is 1536x640.
- `docs/frontend-rebuild-prompt.md:789` says CORS for `https://centshot.ai`; code: origins `*`, GET and HEAD (`web/scripts/media/r2-setup.mts:51`), which is what is served live.
- `docs/frontend-rebuild-prompt.md:790` says `scripts/media/upload.mjs`; code: `web/scripts/media/upload.mts`.
- `docs/frontend-rebuild-prompt.md:1101` says replaced files leave storage; code: 983 retired `/m/` files (708 first pass, 275 icon round) still return 200 on media.centshot.ai.
- `docs/frontend-rebuild-prompt.md:1081-1082` lists "every URL on media.centshot.ai" and a HEAD smoke as tests; code: the test only matches `/m/<id>/<sha8>/` (`web/tests/media.test.ts:99`), and HEADs run only in manual `pnpm media:upload --verify-only`.
- `docs/video-launch-prompt.md:639` says V-A is "the image stage's four worlds" (lighthouse, raincoat, salt flat, ramen); code: the image stage is A1-A4 (Napoleon, perfume, corgi, pocket city), and VA1-VA4 in `video-shots.json` still use the retired subjects.
- `docs/video-launch-prompt.md:781` says new kinds `clip` and `animate` with `sourceId`; code: one kind, `clip` (`web/lib/media/types.ts:15`), with I2V as `shot.task: "i2v"` plus `shot.source`.
- `docs/frontend-rebuild-prompt.md:1027` says social overlays are SVG rendered with sharp; code: ffmpeg `drawtext` (`web/scripts/media/social.mts:140-158`).
- `docs/frontend-rebuild-prompt.md:1015` says depth maps for 8 feed stills; code: 11 (e2, e3, e7, e10, e11, e12, e15, e16, e17, e19, e20).
- `docs/frontend-rebuild-prompt.md:801` says a 16-bit PNG depth map; code: 8-bit greyscale at half resolution (live PNG header; matches `:938`).
- `docs/frontend-rebuild-prompt.md:729` says `components/marketing/ScrollStory.tsx`; code: `web/components/media/ScrollStory.tsx`.
- `docs/video-launch-prompt.md:633` says 3 candidates per shot, 4 with people; code: VB-* have 2 each and VE1-* have 4 with no people (`video-shots.json`); the test only requires 2 or more.
- `docs/frontend-rebuild-prompt.md:1112` budgets video clips at $10 inside the $50 image pass; `docs/video-launch-prompt.md:212,785` sets a separate $100 cap; the production log has no video section yet.
- `docs/media/verification.md` reads as the M5 sign-off, but it covers the first-pass media of 2026-10-17. The mix on the site since 2026-10-27 has no recorded rerun.
- `web/README.md:117` says to set "every variable from the table above"; that table (`:66-82`) leaves out `NEXT_PUBLIC_MEDIA_ORIGIN`, and without it every `/m/` item is dropped (`web/lib/media/origin.ts`).
- The decision (52c0306) is no originals on the site; code comments still say "whose original is shown beside it" (`web/scripts/media/loop.mts:40`, `resolve.mts:56`).
- `docs/frontend-rebuild-prompt.md:34` says "No animation library yet"; code: `motion` 14.3.0 in `web/package.json`.
