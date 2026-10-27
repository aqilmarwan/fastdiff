# Video launch: master prompt

> Hand this whole file to Claude Code at the repo root. It is written to be executed, not
> skimmed. Section 2 is locked and must not be re-litigated. Every phase in section 14 has
> an acceptance gate you must meet before moving on, and a stop-and-report condition.
>
> Drafted 2026-10-19 from seven rounds of direction-setting with the founder, the video
> engine track's measurements (`docs/video-phase2-results.md` on the engine branch), a
> survey of the October 2026 market, and a study of how Higgsfield presents video.
>
> **This prompt owns the product and the site. It does not own the engines.** The video
> engines are a separate track (`docs/video-engines-prompt.md`, branch
> `feat/video-phase0`, being worked in another session). Everything here that needs a real
> engine waits behind the hard gate in section 13. Everything that does not, starts now.

---

## Status

**Not started.** Drafted and approved for V0 and V1 (no GPU). V2 onwards waits for the
engine gate (section 13); V3's snippet renders need a written estimate within the
$100 snippet cap before each batch.

---

## 0. Your role and the mission

You are taking Centshot from images to **images and video, both priced in cents**.

Centshot sells open models on engines we built ourselves, at prices set from what the GPU
actually costs us, with a receipt on everything. Video has to keep every one of those
promises, and video is where they are hardest to keep: a five-second clip costs hundreds of
times what an image does, takes a minute instead of two seconds, is the main deepfake risk
on the internet, and does not fit in the database row an image lives in today.

The mission is a launch where:

1. A signed-in creator can make a five-second clip from a prompt or from an image, in
   16:9 or 9:16, in the studio or over the API, and pay less for it than anywhere else
   sells the same model at the same size.
2. The site shows what our video engines make, everywhere it shows images today, with
   short real clips in the style of the best video sites, without becoming slow, noisy
   or dishonest.
3. Nothing about the image product gets worse.

Not a demo. The site's credibility rests on every price being computed from a
measurement and every piece of media being a real output. Hold that standard for video.

---

## 1. What exists today (read this before touching anything)

### 1.1 The product

- **Image modes** (`web/lib/pricing/config.ts`): Draft ($0.0009), Fast ($0.0014, the
  default), Max ($0.0019) on SDXL with our INT8/FP16 TensorRT engines; Sharp ($0.0019)
  on FLUX.1-schnell; Upscale 2x ($0.0009) as a post step. Every mode names its model and
  carries `comparable` (a market reference in `lib/pricing/market.ts`) and `wakeSeconds`
  (measured cold start, shown while a request waits).
- **Plans**: Starter $8 ($9 credit), Plus $20 ($25), Studio $60 ($80). Credit is shared
  across everything. Plans set queue priority and `parallel`.
- **Free**: 4 images a day for anonymous visitors; 100 Fast images' credit (about $0.14)
  on signup; the same on referral.
- **Serving**: Modal apps per model, scale-to-zero, each with a CPU catalog function
  (`...-catalog.us-east.modal.run`) so health and variant probes never wake a GPU.
  Web backends are listed as `generate-url|catalog-url` in `INFERENCE_URLS`.
- **Image jobs are synchronous streams**: the web app calls the GPU over SSE inside one
  request (`GENERATE_TIMEOUT_MS = 240 s`) and stores the result as a **base64 data URL in
  Postgres** (`generations.image_url`). That does not scale to video and must not be copied.
- **Media**: every image and clip on the site is a real output, recorded in
  `web/lib/media/manifest.json`, encoded within byte budgets (`lib/media/budget.ts`),
  content-addressed (`/m/<id>/<sha8>/...`) and served from R2 at
  `https://media.centshot.ai` with `Cache-Control: immutable` and CORS on every response.
  `pnpm media:upload` verifies every file through the domain.
- **Motion system** (`docs/frontend-rebuild-prompt.md`, sections 17 and 18): posters
  first, a playback cap (4 players on desktop, 2 on phones, the stage always wins),
  reduced motion and "Pause motion" and Save-Data all fall back to stills, and the
  receipt as the signature component.
- **The home stage** is `ResolveReel`: real denoise clips that melt into each other, one
  ticker and receipt. **The story** below it wipes between four chapters on scroll.

### 1.2 The video engine track (not yours, but your dependency)

On branch `feat/video-phase0`, in another session, under
`docs/video-engines-prompt.md`:

- Models chosen: **Wan 2.2 T2V-A14B** (Apache-2.0, a mixture of two 14B experts) and
  **HunyuanVideo 1.5** (8.3B, Tencent Community licence, under 100M MAU).
- Measured on one H200, bf16, 720p, 5 s, full steps with CFG:

  | | HunyuanVideo 1.5 | Wan 2.2 A14B |
  |---|---|---|
  | frames / fps | 121 / 24 | 81 / 16 |
  | steps | 50 | 40 |
  | transformer per call | 36.2 s | 12.1 s |
  | **total per clip** | **3,636 s** | **984 s** |
  | peak VRAM | 88.4 GB | 77.9 GB |

- Its brief was **benchmark first, serve later**, T2V only. The founder has now decided
  to serve (this prompt), with I2V, so that track needs the amendment in Appendix A.

### 1.3 What a clip costs, and what the market charges

At about $4 an hour for an H200, Wan 2.2 A14B's full-quality clip is about **$1.09 of
GPU** (984 s, measured on the engine track). The market, read off each seller's own model
page on 2026-10-19 and recorded in `web/lib/pricing/market.ts` (re-verify before any price
ships, 11.3 of the frontend prompt):

| Seller | Product | 480p | 720p |
|---|---|---|---|
| Replicate | `wan-2.2-t2v-fast` (A14B, distilled) | $0.05 | **$0.10** a clip |
| Replicate | `wan-2.2-i2v-fast` (A14B, distilled, base) | $0.05 | **$0.11** a clip |
| Replicate | `wan-2.2-5b-fast` (TI2V-5B, distilled) | $0.0125 | **$0.025** a clip |
| fal | `wan/v2.2-a14b/text-to-video` | $0.04/s | $0.08/s (about $0.40 a clip) |
| fal | `wan/v2.2-5b/text-to-video` | | $0.15 a clip |

So the lines to beat are **$0.10 for Cinema T2V, $0.11 for Cinema I2V, and $0.025 for
Quick**. Quick's is the hard one: under two and a half cents for a 720p clip is about **22
GPU-seconds in total** at $4 an H200-hour, and A14B's VAE decode alone takes 11.7 s. If
TI2V-5B's decode is anywhere near that, no step count rescues the price. So the **first**
measurement of TI2V-5B's Phase 0 is one timed VAE decode at 1280 x 704 x 121 (about two
minutes of H200), before anything else is spent on it; if it fails, Quick does not launch
under decision 4, and the founder decides what Quick becomes.

The cheap sellers run **distilled** models. So do we, or video is the one thing on
Centshot that is not cheap. That is why decision 4 exists.

**Wan2.2-Lightning** (lightx2v, **Apache-2.0**): 4-step distillation LoRAs for the A14B
T2V and I2V models, one per expert, run **without CFG**, at 480p and 720p. From the
measured run (984 s for 80 transformer calls), the engine track projects **62 s and $0.068
a clip at 4 steps** and 110 s and $0.122 at 8 steps. So **Cinema's price stands or falls on
Lightning's 4-step quality**: 8 steps is over the line before storage, moderation and idle
time are added. Lightning 4-step passing the temporal harness against the bf16 reference is
a hard gate on the Cinema launch, not a quality nice-to-have. These are projections, scaled
by call count; the engine gate must replace them with a measurement.

Two more engine-track findings shape the product:

- **Cold start**: 642 s for the first pull of about 70 GB of A14B weights, then 102 s to load
  them from a Modal cache volume inside a running container. Scheduling, image pull and
  CUDA init add about 30 to 40 s, so Cinema's `wakeSeconds` is provisionally 140 s and must
  be measured end to end from spawn. The cache volume is a precondition of the serving app.
- **Wan is not reproducible across containers**: one container in four diverges by about
  10/255. A seed makes a clip *again*, not *identically*; copy must not promise a
  bit-identical re-render, and the temporal gate for Wan is coarse (about ±24% on flicker,
  against ±0.17% for Hunyuan), which gate reviewers must be told.

### 1.4 How Higgsfield presents video, and what to take from it

What it does: model- and tool-forward cards ("Wan 3.0 Unlimited", "Seedance 2.5"); a
**preset library** of named camera moves (Dolly In, Crane Up, Whip Pan, Bullet Time,
Snorricam, FPV) each shown as a looping preview; a community gallery of projects; vertical
clips everywhere; "Start generating" and "View all presets" as the calls to action.

What to take:

- **Presets as looping preview cards.** The preview *is* the explanation: you see the
  move before you spend anything.
- **Video everywhere media is**, short and silent, playing where the eye already is.
- **Vertical first-class**, because that is where short video is posted.
- **The image-to-video loop**: any picture is one click from moving.

What not to take:

- Discount banners, countdowns, "unlimited" claims, credit opacity. Our receipts show
  dollars and seconds; keep them.
- Density for its own sake. The site stays editorial and calm: one strong idea per
  section, generous negative space, the Centshot grade (18.2 of the frontend prompt).
- A public gallery at launch (decision 12).

---

## 2. Locked decisions

Decided with the founder on 2026-10-19 across seven rounds. Do not reopen these.

1. **Scope: studio and API, sold.** Video generation in the studio and over `/v1`, priced
   per clip, saved to the library.
2. **Models at launch: Wan 2.2 A14B and Wan 2.2 TI2V-5B.** HunyuanVideo 1.5 is a
   **fast-follow**, not launch: its only official distilled checkpoint is 480p I2V, and its
   720p path is about 50x a distilled Wan clip. It ships when it can be priced under
   market at 720p (its own gate, section 14, phase H).
3. **Modes, model named underneath**, as Sharp shows FLUX.1 schnell:
   - **Quick**: Wan 2.2 TI2V-5B. Cheapest and fastest. Text-to-video and image-to-video.
   - **Cinema**: Wan 2.2 A14B, Lightning-distilled. Best motion and detail. Text-to-video
     and image-to-video (the I2V-A14B model).
4. **Distilled first, priced under market.** No video mode launches at a price that is
   not below the cheapest comparable seller (same model family, resolution and length),
   verified. The engines are distilled before launch.
5. **Text-to-video and image-to-video at launch.** "Animate this image" is a core loop.
6. **Formats: 16:9 and 9:16, 5 seconds.** No 1:1, no 10 s at launch.
7. **Silent clips.** These models make no sound; the site says "silent" where it matters.
8. **Free video: signed-in only, from credit.** No free video for anonymous visitors. The
   signup credit covers a clip or two; after that it is paid like everything else.
9. **Scale to zero, async jobs.** No idle GPU cost. A job is queued, the studio says when
   the GPU is starting and for about how long, and the clip lands in the library, with an
   optional email when it is done.
10. **Uploads allowed, with safeguards.** Centshot images animate freely. Uploaded images
    pass NSFW and minor checks; real-person likeness is banned in the terms; every clip
    carries provenance; there is a report and takedown flow.
11. **Storage: a private R2 bucket**, clips kept while the account lives, served by
    short-lived signed URLs. Images move off Postgres into the same store (phase V1).
12. **Launch features: "Animate this image" and camera-motion presets.** Not at launch:
    style presets, a public explore gallery.
13. **Positioning: images and video, both in cents.** The home stage becomes a reel of our
    own clips with live receipts; the headline widens; image sections stay. Video gets
    its own `/video` page.
14. **A separate prompt from the engine track, gated on it.** This prompt starts with
    the work that needs no engine and stops at the engine gate.
15. **Engine GPU spend: per-phase approval**, with a written estimate first, as the engine
    track already requires.
16. **Snippet GPU budget: $100 cap**, with an estimate before each batch.
17. **Snippet subjects:** products and ads, cinematic places and nature, fictional people.
    Any person on screen is fictional and the prompt says so (the founder's rule).
18. **Moderation: self-hosted open classifiers** for prompts, uploads and output frames.
    User images never leave our infrastructure; we own the thresholds.
19. **A daily GPU spend breaker at $50** for video: past it, new video jobs are refused
    with a clear message and the founder is alerted. Raised as revenue arrives.
20. **Free-credit video is capped at 2 clips per user per day.** Paid and plan credit are
    never capped.
21. **Frame interpolation (RIFE, MIT) for the site's snippets now**, Cinema 16 to 32 fps;
    for customers after launch, as a priced option once measured.
22. **API: polling and idempotency at launch; signed webhooks as a fast-follow.**
23. **Headline lead candidate: "Images and video, priced in cents."** Confirmed on the
    real stage before it ships.
24. **Square sources for "Animate" are cropped** to 16:9 or 9:16, centred on the most
    salient region, with a crop frame the user can drag before generating.
25. **C2PA manifests unsigned at launch,** signed in a fast-follow once a certificate is
    bought.

---

## 3. Who this is for

### 3.1 Primary: creators who post short video

Social managers, small brands, UGC and ad makers, YouTubers making b-roll and shorts. They
already pay per clip somewhere, they think in vertical, and they judge in two seconds of
autoplay. What they want to know, in order: does it look good, is it cheap, how long does
it take, can I make it move the way I want.

### 3.2 Secondary: developers

Building video into an app or a pipeline. They want an async API that is boring in the
right ways: job ids, idempotency, polling or webhooks, signed download URLs, the price in
the response, and numbers they can trust.

### 3.3 Existing image customers

The fastest growth path is the image library they already have. Every image should be one
click from moving.

---

## 4. Positioning and messaging

### 4.1 The positioning, internally

Same open video models, on engines we distilled and compiled ourselves, priced from what a
clip actually costs us: below anyone selling the same model at the same size, with a
receipt on every clip.

### 4.2 Messaging hierarchy

1. **Images and video, priced in cents.** A five-second clip for under a dime.
2. **Real receipts.** Every clip shows its GPU time and its price, measured.
3. **Make it move.** Any image, one click from a clip. Camera moves by name.
4. **Open models, named.** Wan 2.2, Apache-2.0, on our engines.

### 4.3 Headline

The current headline is "The cheapest image you'll make today." The lead candidate is
**"Images and video, priced in cents."** (decision 23), with "The cheapest clip you'll make
today." and "Make it. Make it move. Pay cents." as alternates. Show the lead on the real
stage, on desktop and phone, before it ships.

### 4.4 Words

- "Clip", not "video generation". "Five seconds", not "5s duration". "Silent" where sound
  might be expected.
- Camera moves by their film names (push in, orbit, crane up), with a one-line plain
  description under each.
- Never "unlimited", never "free video" (decision 8), never a price that is not computed.

---

## 5. Information architecture

### 5.1 New and changed public routes

| Route | What changes |
|---|---|
| `/` | The stage becomes a video reel (8.1). A "Make it move" section: presets and an image-to-video before/after. The feed gains a Video tab. Modes show Quick and Cinema with per-clip prices. |
| `/video` (new) | The video landing page: reel, presets library, image-to-video, modes and prices, API teaser, FAQ. SEO entry point for "AI video generator". |
| `/video#presets` | All camera presets as looping cards with their plain descriptions: a section of `/video` with its own anchor, not a separate page (default). |
| `/pricing` | Quick and Cinema rows, per clip, with the sourced market comparison. Plans show clips per month as well as images. |
| `/models`, `/models/[slug]` | Wan 2.2 A14B and TI2V-5B entries: licence, distillation credit (Lightning, Apache-2.0), measured numbers from the engine catalog. |
| `/api` and docs | `/v1/videos`, uploads, async guide, webhooks if shipped (decision in 16). |
| `/terms`, `/acceptable-use` | Video and upload rules, likeness ban, takedown process (section 10). |

### 5.2 Signed-in routes

| Route | What changes |
|---|---|
| `/studio` | An Image / Video switch. Video adds modes, format, presets, a start-image slot, and async job cards (8.3). |
| `/library` | Clips beside images, filterable; play, download, delete, animate again. |
| `/settings` | Email me when a clip is ready (opt-in). |

---

## 6. UX principles for video

1. **Price and time before you press.** The button reads "Make clip · $0.07 · about 1 min".
   If the GPU is asleep, the estimate says so ("starting up, up to 3 min the first time").
2. **Never a dead wait.** Queued, starting up, rendering, done: each state is shown with
   elapsed time against the estimate. Leaving the page is safe; the clip lands in the
   library and, if asked, in an email.
3. **Failure is free.** A failed or blocked clip is refunded in full, automatically, and
   the card says so.
4. **The preview is the explanation.** Every preset and mode is shown moving, not
   described.
5. **Video is quiet by default.** Muted, short, looping only where a loop is honest,
   paused under reduced motion, "Pause motion" and Save-Data, and never more players than
   the cap.
6. **Image to video is one click.** "Animate" sits on every image card, in the studio and
   the library, and prefills a motion prompt suggestion.

---

## 7. Surface specifications

### 7.1 Home `/`

- **Stage**: the reel plays real Cinema clips, 16:9 from 1024 px up, 9:16 below, each
  with its live receipt (GPU seconds and price, from the manifest). Reuse `ResolveReel`'s
  handoff: preload the next clip, dissolve over the stage crossfade, one receipt. A video
  clip is not a denoise capture, so the receipt counts the clip's real render time over
  the dissolve and prints as it lands; it must not pretend the picture forms on screen.
  The poster (first frame) stays the LCP element.
- **Headline and prompt box** as today; the prompt box's placeholder types the playing
  clip's real prompt. The form gains an Image / Video toggle; Video sends a signed-out
  visitor to sign up (decision 8), with the clip's prompt carried through.
- **"Make it move"** (new section, after the receipt comparison): left, an image-to-video
  before/after (the still, then the clip it became, with both receipts); right, a strip of
  four preset cards and "All camera moves".
- **Feed**: a Video tab of real clips (V-D below), first among the tabs (default).
- **Modes**: two rows, images then video (default); video cards show per-clip price and
  "about N s".
- **Story**: unchanged (default). It is about why images are cheap; video's case is made on
  `/video`. Do not add a fifth chapter.

### 7.2 Video landing `/video`

In order: a 16:9 reel (V-A and V-D clips) with receipts; one line and a primary button
(Make a clip); the presets library (V-B); image-to-video (V-C before/afters); Quick vs
Cinema (V-E, the same prompt and seed side by side, with prices and times); pricing per
clip against the market, sourced; the API in one snippet; FAQ (silent, length, formats,
what happens to my uploads, refunds, licence of outputs). `VideoObject` structured data for
each clip shown.

### 7.3 Studio `/studio`

- **Image / Video switch** at the top of the composer. Video remembers its own settings.
- **Mode**: Quick or Cinema cards, each with model, price per clip and expected time.
- **Format**: 16:9 or 9:16, drawn as shapes.
- **Camera**: a row of preset chips; hovering or focusing one plays its loop in a small
  preview; "None" is the default and lets the prompt decide.
- **Start image (optional)**: drop zone, or pick from the library or the current batch.
  With an image, the prompt field's hint becomes "Describe the motion" and the job is I2V.
- **Prompt helper**: three motion suggestions for the chosen image or prompt (static
  templates at launch, no LLM call).
- **Job card**: state, elapsed against estimate, then the player (muted, controls, loop
  toggle), the receipt (mode, model, GPU seconds, price, cold start noted separately if
  any), Download MP4, Animate again (same image, new seed), Delete.
- **Cold start**: from `wakeSeconds` per video mode, measured at the engine gate.
- **Parallel limits**: a plan's `parallel` counts video jobs too; a job beyond it queues
  visibly ("starts when your current clip finishes").

### 7.4 Library

Clips and images in one grid, filter by kind. Clip tiles show the poster and play on hover
(desktop) or tap (phone), never more than the playback cap at once. Download uses a fresh
signed URL. Delete removes the R2 objects and the row's media keys.

### 7.5 "Animate this image"

On every image tile in studio and library: Animate opens the video composer with the image
as the start image, Cinema preselected, the format nearest the image's shape, and a motion
suggestion in the prompt. A square or otherwise mismatched image shows a crop frame centred
on its most salient region (sharp's attention strategy, as the story's filmstrip crop uses),
which the user can drag before generating (decision 24); the crop is recorded with the job.

### 7.6 Pricing, models, API pages

As 5.1. The market comparison for video must normalise to "per 5 s clip at the same
resolution", name the seller and model, link the source and show the verified date. The
claim "under market" is shown only when it is true on the verified date.

---

## 8. Camera-motion presets

### 8.1 What a preset is

A named, tested sentence that the composer puts at the start of the prompt. Nothing the
model does not understand from plain language: Wan 2.2 was trained with cinematic camera
labels, so the move is described in film terms, with a direction, a speed and an end
framing. The same templates work on Quick and Cinema, T2V and I2V, and are tested on both
(8.3).

### 8.2 Launch set (eight)

| Id | Name | Plain line (UI) | Template (prepended) |
|---|---|---|---|
| `push-in` | Push in | Moves closer, slowly | "The camera slowly pushes in toward the subject, ending in a medium close-up." |
| `pull-back` | Pull back | Reveals the wider scene | "The camera slowly pulls back from the subject, revealing the wider scene around it." |
| `orbit` | Orbit | Circles the subject | "The camera arcs halfway around the subject from left to right at a constant distance, keeping it centred." |
| `crane-up` | Crane up | Rises above | "The camera rises smoothly on a crane from ground level to a high angle, looking down at the subject." |
| `track` | Track | Slides alongside | "The camera tracks sideways alongside the subject at a constant distance, with foreground passing between." |
| `handheld` | Handheld | Natural, human sway | "Handheld camera with a gentle, natural sway, slowly approaching the subject." |
| `fpv` | FPV fly-through | Fast drone swoop | "A fast FPV drone shot swooping low toward the subject and rising up over it." |
| `locked` | Locked off | Camera still, world moves | "Static locked-off camera on a tripod; only the scene moves." |

`locked` matters for I2V: it is the safest way to animate a picture without the camera
inventing parallax the image does not have.

### 8.3 The preset gate (automated, then by eye)

A preset ships only if it produces its named move. Test each preset on four scenes (an
object on a plinth, a street at night, a landscape, a fictional person walking), two seeds,
both modes: 64 clips per mode. Classify the global motion of each with the engine track's
optical flow (`inference/video_backends.py`):

- push-in: positive mean divergence; pull-back: negative;
- orbit and track: dominant horizontal translation of the background with the subject
  near centre (orbit) or moving across (track);
- crane-up: dominant vertical translation of the background, downward in frame;
- locked: background flow below a threshold set from the `locked` runs themselves.

Pass bar: the intended class in at least 6 of 8 clips per mode, and no flicker or morph
failure by the harness's warp residual. A preset that fails on one mode is hidden on that
mode, not shipped broken. Then the founder reviews the preview loops by eye (gate).

### 8.4 Preview cards

One shared scene for every preset preview, so the move is the only thing that changes
between cards (prompt in V-B). 16:9 cards in a grid; on phones a horizontal scroller. Each
card: the loop (plays in view on phones within the cap, on hover or focus on desktop), the
name, the plain line, and "Use" which drops it into the composer.

---

## 9. Platform architecture

### 9.1 Async jobs (the core change)

Video must not run inside a web request. The flow:

1. **Submit** (`POST /api/studio/videos`, `POST /v1/videos`): validate; moderate the prompt
   and any start image (section 10); compute the price from the mode; **debit credit and
   insert the job atomically** (the existing `createGeneration` pattern); return 202 with
   the job id, the price and the estimate.
2. **Dispatch**: call the video app's async submit endpoint with the job id, the inputs,
   **presigned R2 PUT URLs** for the clip and its poster, and a callback URL signed with an
   HMAC secret. The GPU app returns at once (Modal `spawn`) with its call id, stored on the
   job.
3. **Render** on the GPU; sample frames through the output moderation check (10.3); write
   the MP4 and the poster straight to R2 with the presigned URLs. The video never passes
   through Vercel (whose body and duration limits it would exceed).
4. **Callback** (`POST /api/internal/video-jobs/[id]`): verify the HMAC; idempotent; mark
   succeeded with metrics (GPU seconds, cold or warm, frames, fps), or failed with a reason;
   on failure or an output block, **refund in full** with a ledger line.
5. **Reconcile**: the existing cron sweeps jobs past their deadline, asks Modal for the
   call's status, and finalises or refunds. No job stays "running" for ever, and no credit
   is held by a lost callback.
6. **Client**: the studio polls the job (2 s, backing off to 10 s) and renders the states.
   No websockets at launch.

### 9.2 Storage

- A **private** bucket, `centshot-user` (default), separate from the public
  `centshot-media`: never served from `media.centshot.ai`.
- Keys: `u/<userId>/<jobId>/clip.mp4`, `poster.webp`, and `uploads/<uploadId>.<ext>`.
- Reads by **signed GET URLs** with short expiry (15 min), minted per request by the API.
- Deleting a clip deletes its objects. Closing an account deletes the user's prefix (a job,
  logged).
- **Images move here too** (decision 11): new image jobs write PNG/WebP to the bucket and
  store a key; a backfill moves existing base64 rows and then the column is dropped. Behind a
  flag, reversible until the backfill is verified.

### 9.3 Data model (Drizzle migrations, actor-scoped repos, tests)

- `generations` gains `kind` (`image` | `video`), `media_key`, `poster_key`, `format`,
  `frames`, `fps`, `duration_ms`, `preset_id`, `upload_id`, `provider_call_id`,
  `deadline_at`. `source_id` (already there for upscales) carries the start image for
  I2V from the library. One table keeps the ledger, repos and actor scoping uniform.
- `uploads`: owner, key, size, dimensions, sha256, moderation status and scores.
- `moderation_events`: subject (prompt, upload, output), verdict, classifier and version,
  scores, job or upload id. Append-only.
- `reports`: reporter (optional), target job, reason, status, resolution, timestamps.
- `users.notify_video_email` (boolean, default off).

### 9.4 Spend guards

- Per-plan `parallel` applies to video.
- Each video app has `max_containers` set from a written budget.
- **A daily GPU spend breaker at $50** (decision 19): when the day's metered video GPU cost
  passes it, new video jobs are refused with a clear message and the founder is alerted.
  Reset at UTC midnight. Metered from the callbacks' GPU seconds, not estimated.
- **Free-credit video capped at 2 clips per user per day** (decision 20); a job is paid from
  free credit first, and the cap applies only to that part.

### 9.5 The demo plane

`STUDIO_DEMO` today makes fake images for tests and local work. Extend it with a demo
video backend that "renders" a fixed local clip after a short delay, exercises the
presigned upload and the signed callback, and can be told to fail or to be blocked, so
every state, refund and race is testable without a GPU.

---

## 10. Trust, safety and provenance (launch-blocking)

There is **no moderation in the codebase today.** Video and uploads make it mandatory.

### 10.1 Prompts

A blocklist for sexual content, minors, and named real people (a list of public figures
plus a rule for "photo of <Name>" patterns), and an open classifier on the prompt text.
Blocked before any charge, with a short reason and a link to the acceptable-use page.

All checks in this section run on **self-hosted open classifiers** (decision 18): choose
each model in V0 with its licence, accuracy on a labelled sample, and CPU latency written
down; thresholds live in config with the sample that set them. Prompts and images never go
to a third party.

### 10.2 Uploads (I2V start images)

- Type, size and dimension limits; strip metadata; store the sha256.
- An NSFW image classifier; block above threshold.
- Minor safety: a face is detected and an apparent-age classifier runs; if any face is
  estimated under 18, block. Accept that age estimation is imperfect; err toward blocking.
- A face in an upload is allowed (people animate their own photos), but the upload page
  and the terms say real-person likeness without consent is prohibited, and the job is
  marked as from an upload for review and reports.

### 10.3 Outputs

Sample at least 8 frames of every clip through the NSFW classifier before it is
delivered; block and refund above threshold; log the event.

### 10.4 Provenance

- **C2PA content credentials** on every MP4 (generator, model, mode, date, "AI-generated"),
  **unsigned at launch** and signed in a fast-follow once a certificate is bought
  (decision 25).
- The download filename and metadata say Centshot and AI-generated.

### 10.5 Reports and takedowns

A "Report" action on any clip shared by link (and an email address on the acceptable-use
page). A report hides the clip pending review when it alleges likeness or a minor. An
admin view (founder only) to resolve, with an audit trail.

### 10.6 Terms

New acceptable-use clauses for video and uploads; a likeness and consent clause; output
ownership as for images; Apache-2.0 attribution for Wan 2.2 and Lightning on the models
page.

---

## 11. The API (`/v1`)

- `POST /v1/videos` `{ prompt, mode: "quick" | "cinema", format: "16:9" | "9:16",
  preset?, image?: { generationId } | { uploadId }, seed? }` returns 202
  `{ id, status: "queued", priceMicros, estimate: { seconds, coldStartSeconds } }`.
  Supports `Idempotency-Key`.
- `GET /v1/videos/{id}`: status; when done, `video: { url, expiresAt, width, height, fps,
  frames, seconds }`, `poster`, `metrics: { gpuSeconds, cold }`, `receipt`.
- `GET /v1/videos` (paged), `DELETE /v1/videos/{id}`.
- `POST /v1/uploads` (multipart image) returns `{ id, status }` after moderation.
- Webhooks: `video.succeeded`, `video.failed`, signed: a **fast-follow** (decision 22).
  Launch is polling with idempotency; design the job states so webhooks add no new ones.
- OpenAPI updated, error envelope as everywhere else, docs with curl, JavaScript and
  Python, and an "async in 30 lines" guide.

---

## 12. Media: video snippets on the site

### 12.1 What we are making

About 33 shipped clips, all real renders by our own engines through the inference code (as
phase M did for stills), in the Centshot grade: deep black shadows, a single cobalt-blue or
mint-green accent, 35 mm grain, negative space where the copy sits. Every clip records how
it was made and what it cost, exactly as stills do.

### 12.2 How a snippet prompt is written

Wan 2.2 responds to a prompt that reads like a shot description. Every prompt below
follows one structure, in this order, and every new one must too:

1. **The camera**: shot size and the move, with direction and speed ("a slow push-in",
   "a static locked-off shot").
2. **The subject**, with two or three concrete, visual details (colour, material, one
   distinguishing feature). Brand accents named as colours.
3. **One action that fits in five seconds.** One. Physically plausible, continuous, no
   cuts, nothing that needs a sixth second to finish.
4. **The setting**, briefly.
5. **Light and time**: one dominant light source and a time of day.
6. **Lens and look**: focal length, depth of field, "35mm film grain", "deep black
   shadows".
7. **Composition**: where the subject sits ("on the right third") and what stays empty,
   so the copy has room and the 21:9 crop of a 16:9 clip loses nothing that matters.

Rules that come from how video models fail:

- **No on-screen text.** Lettering warps across frames. Products have no legible labels.
- **People are fictional, and the prompt says "fictional".** Prefer people seen from
  behind, in profile, or at mid distance; slow, simple movement; hands out of frame or
  doing one simple thing. Faces close up get the strictest pass bar.
- **Motion in the scene, not just the camera:** mist, steam, water, light, fabric, hair.
  These are what video models do best and what reads as alive in two seconds.
- **One continuous shot.** "One continuous shot" is in every prompt.
- **No negative prompts with Cinema.** Lightning runs without CFG, so a negative prompt
  does nothing; Cinema is prompt-only, like Sharp. Quick's negative prompt, if its engine
  uses CFG, is recorded with the job.
- **Seeds are fixed and recorded**, so every clip can be made again through `/v1`.

### 12.3 The shot list

Mode, task, format(s), slot, and the exact prompt. Candidates: 3 per shot, 4 for shots
with people. Every shot is rendered at its final format natively; nothing is cropped from
another aspect, except the stage's 21:9 desktop crop of its 16:9 clip.

#### V-A: the home stage reel (Cinema, T2V, 16:9 and 9:16, 4 shots, 8 clips)

The image stage's four worlds, now moving. Each is rendered twice, once per format, with
the composition line changed for the format.

- **VA1 Lighthouse.** 16:9: "A slow push-in toward a lone lighthouse on a black basalt sea
  stack at blue hour, its single cobalt-blue beam sweeping slowly across the dark sky, sea
  mist drifting low over gently heaving water, waves breaking softly on the rocks,
  lighthouse on the right third, empty dark sky on the left, one continuous shot,
  anamorphic wide, 35mm film grain, deep black shadows, calm and cinematic." 9:16: the same,
  with "a slow crane up" and "lighthouse in the lower third, the beam crossing the dark sky
  above, vertical frame".
- **VA2 Cobalt raincoat.** 16:9: "A steady tracking shot following a fictional young woman
  in a bright cobalt-blue raincoat as she walks away from the camera through a rain-soaked
  Tokyo alley at night, an even unhurried pace, raindrops falling through neon light,
  reflections rippling on the wet asphalt, the woman on the right third, the camera keeping
  a constant distance behind her, one continuous shot, 50mm, shallow depth of field, deep
  black shadows, 35mm film grain." 9:16: "...the woman in the lower third, the dark alley
  and falling rain above, vertical frame".
- **VA3 Salt flat.** 16:9: "An aerial drone shot slowly orbiting a single mint green vintage
  convertible parked on a white salt flat at deep dusk, a thin sheet of water mirroring the
  indigo sky and the car, faint ripples spreading across it, a vast empty horizon, the car
  on the right third, one continuous shot, minimal, cinematic, deep black shadows, 35mm film
  grain." 9:16: "...a slow crane up from the car, the car in the lower third, the indigo
  sky above, vertical frame".
- **VA4 Ramen.** 16:9: "A static close shot of a steaming bowl of black sesame ramen on a dark
  walnut counter, steam curling up through a single shaft of cool blue window light, one
  drop of chili oil falling into the broth and sending slow rings across its surface, the
  bowl on the right third, the left half in deep shadow, one continuous shot, cinematic food
  film, 85mm, shallow depth of field, deep black shadows." 9:16: "...the bowl in the lower
  third, rising steam and darkness above, vertical frame".

Pass bar: no morphing of the subject, no flicker, the move reads in the first two seconds,
the safe zone stays calm, and the 21:9 crop of the 16:9 clip keeps the subject whole.

#### V-B: camera preset previews (Cinema, T2V, 16:9, 8 clips)

One scene for all eight, chosen for parallax and motion in the scene, no people, no text:

> "[preset template] A mint green vintage scooter parked on a wet cobblestone street at blue
> hour, warm light from shop windows, a single cobalt-blue neon glow, a light drizzle
> falling, puddles reflecting the lights, one continuous shot, 35mm, deep black shadows,
> 35mm film grain."

Each preset's template (8.2) replaces `[preset template]`. Same seed for all eight, so the
scene is as constant as the model allows. The preset gate (8.3) runs separately on its own
four test scenes and does not ship.

#### V-C: image to video, before and after (Cinema I2V, 5 clips)

Approved stills animated; the prompt describes **only the motion and the camera**, because
the image already says what is there. Revised 2026-10-27: the first round's stills were
retired for the Reimagined set (docs/frontend-rebuild-prompt.md, 18.16), so these animate
its picks. Faces stay small or still, and a statue or a painted figure does not move while
its world does.

- **VC1, from E19 Beethoven DJing (9:16):** "A slow push-in. His hands work the mixer, the
  cobalt stage light sweeps through the haze, the crowd silhouettes sway to the beat."
- **VC2, from E20 Lincoln's morning run (9:16):** "The camera tracks backward as he runs
  along the misty path toward it, coat tails swinging, low sun flaring through the trees."
- **VC3, from E22 The Thinker on the train (16:9):** "Static locked-off shot. The carriage
  rocks gently, commuters scroll their phones, lights streak past the windows; the bronze
  statue does not move."
- **VC4, from E21 The Scream's video call (16:9):** "Static locked-off shot. Rain runs down
  the window, the small faces on the laptop screen shift and nod, the screaming figure stays
  frozen."
- **VC5, from B2 Beethoven's crate dig (16:9):** "A slow push-in. Records tip forward one by
  one under his fingers, the cobalt sleeve slides into view, warm light glints across the
  vinyl."

Pass bar: the first frame matches the still; nothing the still did not have appears; the
statue in VC3 and the figure in VC4 stay still; VC5's records move one at a time (the
hardest test of the set, cut if it fails twice).

#### V-D: the feed's Video tab (Cinema, T2V, 8 clips, plus 1 stretch)

Products and ads:

- **VD1 Perfume (16:9):** "A slow orbit around a matte black glass perfume bottle on wet
  black slate, a thin cobalt-blue rim light sliding along its edges as the camera moves,
  fine mist drifting past, water droplets beading on the glass, a pitch-black background,
  one continuous shot, luxury product film, 100mm macro, shallow depth of field."
- **VD2 Can (9:16):** "A slow push-in on a matte black aluminium can with no label, standing
  on wet black stone, cold droplets running down the metal, a sharp cobalt-blue light
  sweeping across it from left to right, one continuous shot, product commercial, deep
  black shadows, vertical frame."
- **VD3 Sneaker (16:9):** "A low-angle slow-motion shot of a single white sneaker landing on
  wet black asphalt, a crown of water splashing up around the sole in cobalt-blue
  backlight, droplets hanging in the air, one continuous shot, product commercial, deep
  black shadows."

Places and nature:

- **VD4 Whale (16:9):** "A telephoto shot of a humpback whale surfacing at blue hour and
  exhaling a tall plume of mist, dark ocean swells rolling past, a single distant boat on
  the horizon, one continuous shot, slow and calm, wildlife film, deep black shadows."
- **VD5 Iceland (16:9):** "An aerial shot gliding over a lone road winding through black
  volcanic hills in Iceland, low clouds rolling across the ridges, a mint green camper van
  driving along the road, one continuous shot, moody drone film, deep black shadows."
- **VD6 Snow (9:16):** "A static locked-off shot of an empty park at night, snow falling
  through the cone of a single streetlamp in cool blue light, a wooden bench slowly
  gathering snow, one continuous shot, quiet and cinematic, deep black shadows, vertical
  frame."

Fictional people:

- **VD7 Dancer (9:16):** "A fictional ballet dancer in a white leotard turning slowly on the
  spot in an empty concrete studio, full body in frame, smooth controlled movement, a single
  shaft of cool blue light, dust motes drifting, one continuous shot, 35mm, editorial dance
  film, deep black shadows, vertical frame."
- **VD8 Fisherman (16:9):** "A close-up of a fictional elderly fisherman in a cobalt-blue
  knit scarf looking out to sea, the wind moving his scarf and grey hair, he blinks slowly
  and the corner of his mouth lifts, soft overcast light, one continuous shot, 85mm,
  documentary film, deep black shadows." Strictest pass bar: eyes, teeth and skin must
  hold across all frames.
- **VD9 Barista, stretch (16:9):** "A fictional barista pouring steamed milk from a
  cobalt-blue enamel jug into a cup, a rosetta forming in the latte, close on the hands and
  the cup, warm tungsten light, one continuous shot, shallow depth of field." Hands are the
  classic failure; ship only if a candidate is clean.

#### V-E: Quick vs Cinema (T2V, 16:9, 2 prompts x 2 modes, 4 clips)

Same prompt, same seed, both modes, chosen by the **median rule** (the frontend prompt,
18.5 B): never the pair that flatters the cheaper mode.

- **VE1:** "A slow push-in from a low angle on waves rolling onto a black sand beach at
  sunset, white foam sliding over the sand and retreating, one continuous shot, 35mm, deep
  black shadows."
- **VE2:** "A static wide shot of a tram crossing a rainy city intersection at night,
  headlights reflecting on the wet street, fictional pedestrians with umbrellas in the
  background, one continuous shot, 35mm film grain, deep black shadows."

#### V-F: social cuts (9:16, no new renders)

From V-A and V-D 9:16 clips: the existing social-cut pipeline, with the receipt burned in
and the end-card lockup, as phase M did.

### 12.4 Production

- **Render** through the served engines via the inference code (a `video` entry point in
  `serverless/modal_media.py`), not a separate path, so the snippets are what customers get.
- **Review**: a contact page of every candidate (looping, side by side, with prompt, seed,
  mode, GPU seconds, cost) published as a private artifact, as round 1 was. Recommendations
  first, the founder selects (gate).
- **Encode**: AV1 first, H.264 fallback, posters from the first frame (the LCP) in AVIF and
  WebP, byte budgets enforced (12.5), the flash check (WCAG 2.3.1), content-addressed,
  `pnpm media:upload` verifies on the domain.
- **Manifest**: new kinds `clip` (T2V) and `animate` (I2V, `sourceId` pointing at the still);
  fields for mode, model, task, format, frames, fps, seconds, seed, prompt, preset, GPU
  seconds, price.
- **Spend**: a written estimate before each batch, a running total in
  `docs/media/production-log.md`, hard stop at $100.

### 12.5 Budgets (proposed, enforced in `lib/media/budget.ts`)

| Clip | Budget |
|---|---|
| Stage 16:9, 720p, 5 s | 2.5 MB |
| Stage 9:16, 720 x 1280, 5 s | 1.5 MB (default; the Resolve phone budget was 900 KB and real motion costs more; lower it at the snippet gate if the clips allow) |
| Feed clip, 720p | 1.2 MB |
| Preset preview, 480 px wide, 4 s loop | 350 KB |
| Before/after clip, 720p | 1.2 MB |

Preset previews loop with a 0.4 s crossfade baked at the seam; a camera move never plays
backwards.

### 12.6 Frame rate

Cinema renders at 16 fps (Wan 2.2's native rate); Quick at 24. 16 fps reads as slightly
stepped on fast moves, so **the site's Cinema snippets are interpolated to 32 fps with RIFE
(MIT)** as a post step (decision 21), recorded in each clip's `post` like Upscale 2x, and
the receipt says "interpolated to 32 fps". Customers get native 16 fps at launch; the
option comes after launch, measured and priced.

---

## 13. The engine gate (hard stop)

Nothing in V2 onwards starts until the engine track delivers, for **each** of Quick and
Cinema, for **T2V and I2V**, at **1280 x 720 and 720 x 1280** (Quick: 1280 x 704 and
704 x 1280, its native sizes):

1. A **served** Modal app, scale-to-zero, with a CPU catalog entry listing the variant, its
   sizes, tasks and frame count.
2. The **async contract** in 9.1: submit returns at once with a call id; inputs include
   presigned PUT URLs and a signed callback; output moderation hook; status endpoint.
3. **Measured** warm render time (p50 and p95 over at least 10 clips), cold start time,
   peak VRAM, and GPU cost per clip, in the catalog, the way image variants carry metrics.
4. A **quality gate pass** against the bf16 full-step reference with the temporal
   harness, and a by-eye review of the gate clips. **Motion energy is scored, not just
   reported.** Dropping classifier-free guidance, which Lightning does, cost HunyuanVideo
   1.5 about half its on-screen motion (motion energy -49.7%, t = -7.3 over four paired
   seeds; engine track, 2026-10-19), and a calmer clip then scores *better* on warp
   residual and jerk because it has less to get wrong. So a distilled engine passes only
   if its motion energy is within a stated band of the reference (set from the reference
   runs' own spread, like every other tolerance), and the by-eye review asks "does it move
   as much as the reference?" for every gate clip. Motion energy also counts the scene
   (water, mist), so a shortfall is an upper bound on lost animation; a reviewer judges the
   subject's motion separately. **This is not a Lightning-specific risk**: on the engine
   track, every lever that skips computation in the denoising loop cost motion roughly in
   proportion to what it skipped (caching at 1.43x: -31.9%; CFG distillation at 1.96x:
   -49.7%), while an arithmetic-exact speed-up cost none. Assume any lever that makes the
   model do less work makes the clip calmer until measured otherwise. **Every gate
   comparison uses at least four paired seeds per arm**: single pairs have been wrong in
   both directions (a 14.6% drop that was noise, a 42-52% drop that was really 31.9%).
   **Precision.** The reference is the released model in bf16, and every engine is
   gated against those same reference clips, whatever it runs in. An FP8 engine built
   through the ONNX route has an fp16 base, not bf16 (ModelOpt's ONNX path is
   numpy-based and numpy has no bfloat16; engine track, 2026-10-20). So: gate it
   against the bf16 reference, never against its own fp16 export; and treat no
   Phase 2/3 number as evidence about an FP8 engine, since those runs were bf16.
   That route stacks two changes, and only the second is quantisation: report
   **bf16 to fp16** (the fp16 base against the bf16 reference) and **fp16 to FP8**
   as two numbers, never folded into one, so neither is charged to the other or
   hidden by it.

   **Tolerances are per model and per precision, measured, never inherited.** Each
   band comes from that model's own noise floor at that precision. Hunyuan's bf16
   floor measured exactly zero (byte-identical over four runs), so its tolerance
   came from VAE tiling instead; its fp16 floor must be measured before it bounds
   anything. Wan's floor has not been measured at any precision, and it does not
   inherit Hunyuan's: it runs an fp32 VAE and a second-order multistep solver.
   Until a model's floor at a precision is measured, an engine at that precision
   cannot pass the gate.
5. Licence records: Wan 2.2 Apache-2.0; Lightning Apache-2.0; any other distilled
   checkpoint's licence verified and recorded.

If the measured cost cannot be priced under the cheapest comparable (decision 4), that mode
**does not launch**; report and stop, with the numbers.

---

## 14. Phases and acceptance criteria

### V0: plan and contracts (no GPU, starts now)

- The data model, async flow, storage layout and API as migrations, types and an OpenAPI
  draft; the moderation design, with each self-hosted classifier chosen and measured
  (decision 18).
- Market table for video in `lib/pricing/market.ts`, sourced and dated, with the cheapest
  comparable per mode.
- Studio, `/video`, preset cards and the job card as real components on the demo plane,
  screenshotted at phone and desktop, reviewed by the founder (gate).
- The snippet shot list (12.3) as `web/scripts/media/video-shots.json`; founder approves
  (gate).

### V1: the platform, no engines (no GPU)

- Private R2 bucket, signed URLs, presigned uploads; image storage moved off Postgres
  behind a flag with a verified backfill.
- Async jobs end to end on the demo plane: submit, debit, dispatch, callback, refund,
  reconcile, polling UI, email (Resend, opt-in).
- Moderation: prompt checks, upload checks, output checks wired with real classifiers on
  CPU, events logged; report and takedown flow; terms pages.
- `/v1/videos`, `/v1/uploads`, docs.
- Tests: every state and every failure (lost callback, duplicate callback, deadline
  passed, moderation block at each stage, insufficient credit, parallel limit, deleted
  account), E2E in Chrome and WebKit on the demo plane.
- Gate: all of the above green; nothing user-visible ships yet (feature flag off).

### Engine gate (section 13)

### V2: integration (GPU, estimate first)

- Catalog entries wired; prices **computed** from measured cost and checked against the
  market (founder approves the prices, gate); `wakeSeconds` from measurement.
- The preset gate (8.3) on both modes.
- Real end-to-end clips through the studio and the API on production infrastructure,
  behind the flag, for the founder.

### V3: snippet production ($100 cap, estimate per batch)

- Render, review, select (gate), encode, upload, manifest, as 12.4.

### V4: the site

- Home stage reel, "Make it move", Video feed tab, modes, `/video`, pricing, models, API
  pages, OG cards, structured data.
- Every page verified as phase M did: widths, Chrome and WebKit, reduced motion, Save-Data,
  slow 4G; LCP, CLS and INP within the frontend prompt's targets; no more players than the
  cap.

### V5: launch

- Staged: flag on for the founder, then Plus and Studio plans, then everyone signed in.
- A spend dashboard (daily GPU cost per mode, refunds, blocks) and alerts.
- Launch checklist: terms live, takedown address monitored, breaker set, prices verified
  that day, receipts correct on real clips.

### H: HunyuanVideo 1.5 (fast-follow, its own gate)

Ships when a 720p path (our own distillation, caching, or a later official checkpoint) can
be priced under market for the same format, measured and gated as in section 13. Its
licence (Tencent Community, under 100M MAU) is recorded and shown on its model page.

---

## 15. Invariants (from the frontend prompt, unchanged)

- Every price on the site is computed from the pricing config, never typed into copy.
- Every piece of media is a real output, recorded with how it was made and what it cost.
- Any person on screen is fictional, and the prompt says so.
- Motion rules: posters first, the playback cap, reduced motion, "Pause motion", Save-Data.
- Media is content-addressed on R2 and verified on the domain.
- No dark patterns: no countdowns, no fake scarcity, no "unlimited".
- Image flows, prices and the API do not regress; their tests stay green.

---

## 16. Open questions to batch to the founder (the **[ASK]** list)

Settled in seven rounds on 2026-10-19 (section 2). What remains:

1. **Prices,** once measured at the engine gate (V2). Computed, checked against the market
   on the day, approved by the founder.
2. **The headline on the real stage** (decision 23), before it ships.

Defaults taken without asking, each stated where it applies and open to override at any
gate: `/video#presets` as a section rather than a page; the Video feed tab first; modes in
two rows; the story unchanged; the private bucket named `centshot-user`; a 1.5 MB phone
stage clip budget.

---

## 17. How you work

- Commit and push as you go; never add an agent name as co-author; no em dashes anywhere.
- Reproduce a bug end to end before fixing it; be picky about every pixel; fix lint, test
  failures and flakiness you see even if they are not yours.
- Prefer quality, simplicity and long-term maintainability over development cost.
- Do not touch the engine track's branch or working tree; coordinate through the founder.
- Stop and report at every gate with what was done, what it cost, and the decision needed.

---

## Appendix A: amendment to `docs/video-engines-prompt.md` (for the engine track)

For the founder to hand to the engine session. It reflects decisions 2 to 6 and 9 above.

1. **Serving is green-lit**, after the benchmark result, for Wan 2.2 only at launch. (The
   engine session applies this only on the founder's confirmation in that session, which
   is right: a peer session's relay is not authorisation.)
2. **Add Wan 2.2 TI2V-5B** (Apache-2.0, 1280 x 704 and 704 x 1280, 121 frames at 24 fps,
   the 4x16x16 VAE): a bring-up with its own Phase 0, a distilled path (verify the
   licence of any third-party distilled checkpoint before use), engines and measurements.
3. **Add I2V**: Wan 2.2 I2V-A14B with Lightning's I2V LoRAs, and TI2V-5B's image mode. This
   brings forward the engine brief's decision 8 ("T2V first, I2V after"): a reordering,
   not a reversal.
4. **Distillation first** for A14B: Lightning 4-step, no CFG, both experts, T2V and I2V,
   measured against the bf16 full-step reference with the temporal harness, before any
   FP8 work on these paths.
5. **Profiles**: 1280 x 720 and 720 x 1280 for A14B; TI2V-5B's native sizes.
6. **Serving apps** that meet section 13 of this prompt: scale-to-zero, CPU catalog, async
   submit with presigned R2 uploads and a signed callback, output moderation hook,
   measured warm, p95 and cold times.
7. **HunyuanVideo 1.5** continues as a measured track and becomes a fast-follow product
   only through its own gate.
8. Each phase still needs a written estimate and the founder's approval before GPU spend.
