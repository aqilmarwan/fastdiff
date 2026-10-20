# Video operations

How video is launched, watched and stopped. The product decisions are in
`docs/video-launch-prompt.md`; the GPU apps' contract is `docs/video-serving.md`;
moderation is `docs/moderation.md`.

## What runs where

| Piece | Where | Notes |
|---|---|---|
| Web app: studio, API, jobs, refunds | Vercel (`web/`) | Applies pending migrations on each production build (`scripts/deploy/migrate.mjs`). |
| GPU apps, one per mode | Modal | Listed in `VIDEO_BACKENDS`; scale to zero. |
| Moderation | Modal CPU (`fastdiff-moderation`) | Prompts are checked in the web app; images and output frames here. |
| What users make and upload | R2, private bucket (`R2_USER_BUCKET`) | Only signed URLs; never the media domain. |
| Emails (clip ready, alerts) | Resend | `AUTH_RESEND_KEY`, `AUTH_EMAIL_FROM`. |

## Settings (Vercel, production)

Every change needs a redeploy to take effect: the marketing pages are static.

| Variable | At launch | What it does |
|---|---|---|
| `VIDEO_ROLLOUT` | `off`, then `allowlist`, then `all` | Who may make clips. The public site shows video only at `all`. |
| `VIDEO_ALLOWLIST` | the founder's email | Emails or user ids let in during `allowlist`. |
| `VIDEO_ROLLOUT_PLANS` | empty, then `plus,studio` | Subscribers to these plans let in during `allowlist`. |
| `VIDEO_BACKENDS` | `quick=https://...,cinema=https://...` | The GPU app per mode. Empty means none: set `VIDEO_BACKEND=demo` only off production. |
| `VIDEO_BACKEND_TOKEN` | shared with the GPU apps | Bearer on `/submit` and `/calls`. |
| `VIDEO_CALLBACK_SECRET` | shared with the GPU apps | Signs callbacks; a mismatch shows as 401s on `/api/internal/video-jobs`. |
| `VIDEO_DAILY_BREAKER_USD` | `50` | GPU spend per UTC day past which new clips are refused. |
| `MODERATION_URL`, `MODERATION_TOKEN` | the Modal app | Upload checks; without them uploads are refused. |
| `ADMIN_EMAILS` | the founder | `/admin/spend`, `/admin/moderation`, and who alerts go to. |
| `ABUSE_EMAIL` | a monitored inbox | Shown on `/acceptable-use` for reports. |
| `R2_*` | a bucket-scoped token | Private storage. |

## The staged launch (V5)

A mode is sold on a real engine only once its price is no longer provisional
(`provisional: false` in `web/lib/pricing/video.ts`, with the measurement cited):
until then the API refuses it on anything but the demo backend.

1. **Founder.** `VIDEO_ROLLOUT=allowlist`, `VIDEO_ALLOWLIST=<founder>`,
   `VIDEO_BACKENDS` set. Make a clip in each mode, both formats, from a prompt
   and from an image. Check each receipt, the download, and that the file
   carries its credentials (`c2patool clip.mp4` shows the manifest).
2. **Plus and Studio.** Add `VIDEO_ROLLOUT_PLANS=plus,studio`. Watch
   `/admin/spend` for a few days: failure rate, GPU cost per clip against
   price, refunds.
3. **Everyone signed in.** `VIDEO_ROLLOUT=all`. This also turns on video across
   the public site (the headline, pricing, models, the nav, `/video`), so the
   headline needs its sign-off first (decision 23).

### Before each stage

- [ ] The engine gate (launch prompt, section 13) passed for the modes on sale.
- [ ] Prices verified that day: every row in `VIDEO_MARKET_PRICES`
      (`web/lib/pricing/market.ts`) re-checked and its `verifiedOn` updated.
      A row older than 30 days stops counting, and a saving with no fresh
      reference is not shown.
- [ ] `/acceptable-use` live, with `ABUSE_EMAIL` set and someone reading it.
- [ ] The breaker set, and `ADMIN_EMAILS` receiving alerts (Resend configured).
- [ ] The C2PA signing secret in Modal (`docs/video-serving.md`, Secrets).
- [ ] Receipts correct on a real clip: price, GPU time, model, mode.

## Every day

- `/admin/spend`: today against the breaker; clips made, failed and withheld by
  mode; GPU cost against revenue; refunds.
- `/admin/moderation`: open reports, and images flagged for review (a face that
  may be a minor's).

## When something is wrong

Alerts come from the hourly cron to `ADMIN_EMAILS`, each kind at most once a
day; `/admin/spend` lists the ones sent.

**"Video spend is at 80% of today's breaker."** Nothing is refused yet. Look
at GPU cost per clip on `/admin/spend`: if it is above the mode's estimate, an
engine is slower than measured (cold starts, a bad container).

**"Video is paused: the daily spend breaker tripped."** New clips are refused
with a 503 until midnight UTC; clips already rendering finish. To resume
sooner, raise `VIDEO_DAILY_BREAKER_USD` and redeploy, once the cause is known.

**"N of the last hour's M clips failed."** Every one was refunded. Check the GPU
app's logs on Modal and the failures' errors in the Vercel logs (`clip failed`,
`clip dispatch failed`). Common causes: a GPU app that cannot reach storage or
the callback URL, a bad `VIDEO_BACKEND_TOKEN`, a cold start past its deadline.

**A clip stuck rendering.** Its deadline (the mode's wake time twice, its render
three times, plus five minutes) settles it: on the next poll, or the hourly
cron. A call the GPU app no longer knows is failed and refunded.

**Callbacks refused with 401.** `VIDEO_CALLBACK_SECRET` differs between Vercel
and the GPU apps, or the GPU app's clock is more than five minutes off.

**A takedown.** `/admin/moderation`: record the report and take the clip down.
Its files are deleted at once; a takedown is not refunded. A report alleging a
minor or a real person's likeness comes down as soon as it is recorded.

## Turning video off

`VIDEO_ROLLOUT=off` and redeploy. Nobody can start a clip; clips in flight
still finish or settle and are refunded if they fail; the library keeps what
people made; `/video` and the video docs return 404.
