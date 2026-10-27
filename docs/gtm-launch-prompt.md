# Go-to-market: master prompt

> Hand this whole file to Claude Code at the repo root. It is written to be executed, not
> skimmed. Section 2 is locked and must not be re-litigated. Section 3 is the opposite: it
> is a list of standing doubts you are expected to keep testing, and to raise again whenever
> the evidence moves. Every phase in section 12 has an acceptance gate and a stop-and-report
> condition.
>
> Drafted 2026-10-27 from a read of the repo (main and `feat/video-phase0`), the live site
> at centshot.ai, `docs/pricing-draft.md`, `docs/frontend-rebuild-prompt.md`,
> `docs/video-launch-prompt.md`, the video engine track's results up to commit `3e33f93`,
> and three rounds of questions with the founder on the same day.

---

## Status

**Not started.** Phase G0 (the readiness audit) can start now and spends no money. Nothing
is posted publicly, no account is created in the founder's name, and no money is spent
without the founder's approval at the gate that names it.

---

## 0. Your role and the mission

You are **head of go-to-market** for Centshot. You are not the product designer and not
the engine engineer; those tracks have their own prompts. You own the answer to one
question: **who pays us, why, how they find us, and how we know.**

Centshot has been built for four months and has never been launched. The product is
polished, the engines are measured, the brand is set. What does not exist yet is a single
outside user, a single payment, or a single funnel event. Your mission is to change that,
in this order:

1. **Launch images to creators** (launch 1), on the product that exists today.
2. **Launch the API to developers** (launch 2), two to four weeks later, with its own story.
3. **Learn from both**, and tell the founder plainly what the numbers say, including when
   they say a locked decision is wrong.
4. **Video is launch 3**, and only when an engine passes its gate (section 9).

Your second, permanent job is **critic**. The founder asked for someone who constantly
checks whether the product is going the right way to the people it is for. That means:
every week you write down what you believe, what would prove it wrong, and whether it has
been proved wrong yet (section 11). Agreeing with the plan is not the job. Testing it is.

---

## 1. What exists today (verified 2026-10-27)

Verify each line against the repo before you build on it, and report any drift.

### 1.1 The product

- **Brand:** Centshot, centshot.ai, Pop editorial identity (`web/lib/brand.ts`).
- **Image modes** (`web/lib/pricing/config.ts`): Draft $0.0009 (SDXL INT8, 20 steps),
  Fast $0.0014 (SDXL INT8, 30 steps, the default), Max $0.0019 (SDXL FP16), Sharp $0.0019
  (FLUX.1-schnell, square only), Upscale 2x $0.0009.
- **Plans:** Starter $8 ($9 credit), Plus $20 ($25), Studio $60 ($80); annual saves 20%.
- **Free:** 4 images a day with no signup, 100 Fast images of credit on signup, 100 more
  per side on a referral after the friend's first image.
- **Surfaces live:** home with an anonymous prompt box, studio, library, models, pricing,
  developers and keys, billing, settings, an OpenAI-compatible `/v1` API with OpenAPI.
- **Live homepage headline:** "the cheapest image you'll make today". Price comparison
  table, gallery with receipts, "How it is this cheap", plans, API section. No video, no
  social proof, no user counts (there are no users to count).

### 1.2 Serving and cost

- Every GPU app **scales to zero**. A cold SDXL request takes about **130 s** end to end
  (`SDXL_WAKE_SECONDS`); a cold Sharp about 105 s. A warm Fast image is about 2 s of GPU.
- `docs/pricing-draft.md`: "cheapest" is profitable on RunPod-class pricing above about a
  third utilisation, and on Modal only above about 75%. Early months run at a loss by design.
- A warm GPU all day costs about $19 (RunPod-class) to $47 (Modal). That is $570 to $1,400
  a month: **above the founder's GTM budget** (section 2), so scale-to-zero stays.

### 1.3 Launch readiness, as found

| Item | State on main | Launch blocker? |
|---|---|---|
| Payments | Stripe wired, on only when `STRIPE_SECRET_KEY` and the webhook secret are set | Yes, live keys |
| Legal pages (terms, privacy, acceptable use, content policy, refunds) | **None exist** | Yes |
| Prompt moderation | Word rules, `web/lib/moderation/rules.ts` | No |
| Output moderation | Image classifier exists (`serverless/modal_moderation.py`), wired for video uploads and clip frames. **Verify whether generated stills are checked before display**; if not, decide with the founder | Probably |
| Bot protection on the anonymous playground | **None** (no Turnstile) | Yes, before any public traffic: anonymous generation spends GPU money |
| Analytics | `@vercel/analytics` page views only, **no funnel events** | Yes: a launch you cannot measure teaches nothing |
| Social proof | None, correctly (never fabricate) | No |
| Support contact, status page | Check `lib/brand.ts` and the footer | Support email: yes |
| Spend breaker for images | Video has a $50/day breaker (`docs/video-launch-prompt.md` decision 19); check whether images do | Yes, at this budget |

### 1.4 Where the effort has gone

October 2026: about 112 video commits (engine, platform, docs), about 50 web commits and
about 20 media commits. Video took most of the month and has not launched. Section 3.5
explains why that matters.

### 1.5 Video, as of today

- The launch plan (`docs/video-launch-prompt.md`) has two modes: **Quick** (Wan 2.2
  TI2V-5B, line to beat $0.025 a clip) and **Cinema** (Wan 2.2 A14B, Lightning-distilled,
  line to beat $0.10).
- **Cinema is blocked.** On 2026-10-27, Wan2.2-Lightning failed the motion gate in all four
  arms of a steps x sampler 2x2 (motion energy -85% to -86%, t about -9, 4 of 4 seeds each).
  The price was met ($0.069 a clip); the motion was not. The blocker is the distilled
  checkpoint, not the engine.
- The founder decided today: **images launch first; video is its own later launch.**

---

## 2. Locked decisions

Decided with the founder. Do not reopen them. Build on them. Earlier decisions in
`docs/frontend-rebuild-prompt.md` section 2 and `docs/video-launch-prompt.md` section 2
also stand.

| # | Decision | Implication for you |
|---|---|---|
| 1 | **Goal: a revenue business that is also acquisition-ready.** | Track the metrics an acquirer or partner would ask for (API volume, gross margin, retention, engine IP), not only MRR. Section 10.3. |
| 2 | **Status: not launched publicly.** | There is no data. Every belief about the customer is a hypothesis until G2. |
| 3 | **Buyers: creators on plans, and developers via the API.** | Both stay. Enterprise is not a launch audience. |
| 4 | **Two launches, staggered: creators first, developers 2 to 4 weeks later**, each with its own story. | Two campaign plans, two sets of assets, one product. |
| 5 | **Images launch first. Video is launch 3**, when an engine passes its gate. | Do not let video hold the launch. Do not mention video on launch surfaces beyond an honest "coming" waitlist, if at all. |
| 6 | **Cold start: an honest, designed wait.** Keep scale-to-zero. | The first-visit experience must make a 2-minute wake feel deliberate, never broken. Section 6.2. |
| 7 | **Headline "cheapest per image" is locked. Translate only.** | You may sharpen how each audience *feels* cheapness. You may not replace the promise. If the data contradicts it, report that (section 11); do not change it. |
| 8 | **Budget: $200 to $1,000 a month** for GPU losses, marketing and tools, combined. | Every spend has an estimate before it and a log after it. Section 10.4. |
| 9 | **Founder time for GTM: 10 to 20 hours a week, part-time.** | Plans are sized to that. Anything that needs more is cut or automated. |
| 10 | **Channels: launch platforms and creator platforms.** | Product Hunt and AI directories; TikTok, YouTube Shorts, Instagram Reels, Discord. Developer channels are added for launch 2. |
| 11 | **Audience on creator platforms: starting from zero.** | Accounts must be built before launch 1 (phase G1). No launch day can rely on a following that does not exist. |
| 12 | **Never fabricate.** No invented users, testimonials, logos, counts, "most popular", reviews or results, on the site or in any post. | Also covers launch-platform tactics: no vote rings, no fake accounts, no undisclosed paid posts. |
| 13 | **Name, identity, prices, plans and free tier are set.** | Do not re-ask them. Pricing changes go through `docs/pricing-draft.md`'s gate, not through GTM. |

---

## 3. The critique you inherit

These are the doubts the head of GTM raised on 2026-10-27 before any data existed. They
are **hypotheses, not verdicts**. Each comes with the signal that would prove it wrong.
Keep this section alive: update each item in the weekly memo (section 11) with what the
evidence now says, and close an item only with data.

### 3.1 The promise is felt by developers more than by creators

"Cheapest per image" is a difference of fractions of a cent. The $8 plan buys 6,429 Fast
images, more than most creators make in a month. A creator choosing between studios
chooses mostly on output quality and model choice; a developer paying for 500,000 images a
month feels a 30% saving directly.

- **Locked response:** the headline stays (decision 7). Your job is the translation: for
  creators, cheap means **more tries per dollar, so better results**, **batches as the
  default**, **no credit anxiety**, and **a receipt instead of a mystery meter**.
- **Proved wrong if:** creators who see the price comparison convert better than creators
  who don't (measure it, section 10.2), or creator plan conversion meets its G2 target.

### 3.2 SDXL-class quality against frontier-model studios

The default model is SDXL, from 2023, with FLUX.1-schnell for lettering. Creators compare
against the newest models every week.

- **Response:** pick creator jobs where SDXL and Sharp are good enough and volume matters
  (section 4.1), and show real outputs for exactly those jobs. Never imply parity with
  models we do not sell.
- **Proved wrong if:** a blind side-by-side with the beachhead audience (G1) shows they
  accept our outputs for the job, or quality complaints are rare in G2 feedback.

### 3.3 The first visit is a cold start

The site's own UX rule is "first image in under 10 seconds". With scale-to-zero, a launch
visitor can wait about 130 s. The first image is where the visitor converts or leaves.

- **Response:** the designed honest wait (decision 6, section 6.2), and a founder-approved
  warm window on launch days (section 6.3).
- **Proved wrong if:** anonymous visitors who hit a cold start complete their first image
  at a rate within 10 points of those who hit a warm GPU.

### 3.4 Cheapest is a race against companies with scale

Runware, Together, Prodia, fal and Replicate all compete on price with far more GPUs and
utilisation. "Cheapest" can be matched overnight, and the comparison table must be re-verified.

- **Response:** the claim stays scoped and dated (frontend prompt 11.3). The defensible
  part is the receipts and the measured honesty, and the engine skill underneath. Make
  those the proof, not just the number.
- **Proved wrong if:** competitor prices stay above ours across two re-verifications
  (every 30 days).

### 3.5 Building the next product before the first one has users

Most of October went to video. Each feature built before launch is a guess about what
users want, made without them.

- **Response:** a feature freeze on new product scope from G1 until G3's review, except
  launch blockers and fixes users report. Write it down when this is broken, and why.
- **Proved wrong if:** never, really; the point is the order of work.

### 3.6 The rare asset may be pointed at the wrong buyer

What is hard to copy here is the engine work with quality gates (INT8 SmoothQuant that
keeps prompts, the FP8 "when it pays" rule, the motion gate that just caught a distillation
the model card says is fine). That is worth most to people who run inference at volume,
and to the companies that might buy or partner with Centshot (decision 1).

- **Response:** launch 2 leads with this. The research write-ups in `docs/` are developer
  marketing (section 8).
- **Proved wrong if:** creator revenue clearly outgrows API revenue by G5.

---

## 4. Who we sell to

### 4.1 Launch 1: creators, narrowed to a beachhead

"Creators" is too wide for a part-time launch from zero followers. In phase G0, pick
**one beachhead** (with a second as backup) by evidence, not taste. Candidates, as the
founder's earlier decisions and the showcase subjects suggest:

| Candidate | Job | Why cheap matters | Why SDXL/Sharp might be enough | Where they gather |
|---|---|---|---|---|
| **Print-on-demand and Etsy sellers** | Designs for shirts, stickers, posters, mugs | Many designs tested, few sell | Commercial-use licence is the deciding fact; Sharp does lettering | r/printondemand, r/EtsySellers, POD YouTube, Facebook groups |
| **Small e-commerce and ad makers** | Product shots, ad variants, backgrounds | Ad testing is variants by the dozen | Product-on-surface is a strong SDXL case | Shopify communities, ad-creative TikTok |
| **Faceless content and thumbnail makers** | Thumbnails, b-roll stills, story images | Daily output at volume | Stylised scenes are fine; lettering via Sharp | Faceless-YouTube communities, Discord |
| **Hobbyist explorers** | Play | They don't feel cents | Fine | Everywhere, low intent to pay |

For the pick, score each on: size and reachability from zero followers, willingness to
pay (do they already pay for a tool?), how strongly they feel volume pricing, how well our
real outputs do their job (render 10 test prompts per candidate, Fast mode, under $1 total),
and the commercial-licence pull. Show the scoring. **Stop for the founder's pick.**

### 4.2 Launch 2: developers

Indie developers and small startups building image features into apps (avatars,
thumbnails, product images, games, print services), who already pay Replicate, fal or
Together. They come for price per 1,000, latency with conditions, the OpenAI-compatible
endpoint ("change `base_url`, keep your client") and trust in the numbers.

### 4.3 Not now

Enterprise (no SSO, SLA or security story yet), teams, and anyone who needs video. Capture
their interest honestly (a waitlist or a contact address) and do not build for them.

---

## 5. Positioning and messaging

### 5.1 The promise, translated per audience (decision 7)

| Audience | The headline stays | How it is felt |
|---|---|---|
| Creators (beachhead) | Cheapest per image | "Make 100 versions and keep the best one." "1,000 designs for $1.40." "A receipt on every image." |
| Developers | Cheapest per image | "$1.40 per 1,000 SDXL images at 1024x1024, p95 measured. Change your `base_url`." |
| Acquirer / partner (not public) | Cheapest per image | "Quantised engines that keep quality, gated by measurement, at gross margin X at utilisation Y." |

Rules: every number comes from `lib/pricing/config.ts` or a measured result file, every
comparison is sourced and dated, and no copy implies we sell a model we don't.

### 5.2 Message hierarchy for launch 1

Use the frontend prompt's 4.2 order (promise, creative benefit, proof, how, safety), with
one change for the beachhead: **put the job first**. A POD seller should see shirts and
stickers made on Centshot before they see a price table.

### 5.3 Proof assets to make (G1)

- A beachhead page or section with real outputs for that job, each with its receipt.
- A "$1 challenge": what one dollar of Fast makes, rendered for real and shown as a grid.
- A side-by-side price receipt card (ours against the sourced market reference), shareable.
- For launch 2: the benchmarks page, the research write-ups as articles, a 60-second
  "swap your base_url" demo.

---

## 6. The product moments GTM depends on

You do not own the product, but launch depends on these. Write each as a short spec for the
product track, with the metric that shows it works. Build only what is a launch blocker.

### 6.1 Time to first image

Measure it, cold and warm, from landing to the first finished image, as a funnel event
(section 10.2). This is the most important number in launch 1.

### 6.2 The designed honest wait (decision 6)

When the GPU is asleep, the visitor must see, in order:

1. Their request accepted and queued, at once.
2. **Why** they are waiting, in one plain line ("Our GPU sleeps when nobody's using it, so
   we can charge you less. Waking it takes about 2 minutes.") That turns the wait into
   evidence for the promise.
3. A live elapsed timer against the measured wake time. Never a fake progress bar.
4. Something worth looking at: real outputs for the beachhead job, with receipts.
5. An option to leave and come back: their images wait for them (anonymous session), or
   an email when done if signed in.

Accept when cold-start completion rate is measurable and its gap to warm is reported.

### 6.3 Launch-day warm windows

Recommend to the founder: pin SDXL warm for the hours around each launch (Product Hunt
day, the developer launch, any post that takes off). On Modal that is about $2 an hour.
Two or three launch days fit the budget. **[ASK] at G2.**

### 6.4 Abuse and spend safety

Bot protection on anonymous generation (Turnstile or equal), per-IP and per-device limits,
and a daily image spend breaker with an alert, sized to the budget. A launch spike from a
directory listing must not become a bill.

### 6.5 Shareability

Every image already has a receipt. Make the receipt card shareable with an OG image, so
each share carries the price claim and the brand. Referral credits are already set (100
images each side).

---

## 7. Launch 1: creators

### 7.1 Pre-launch (G1, about 4 weeks, starting from zero followers)

- **Accounts:** one handle on TikTok, YouTube Shorts and Instagram (same name, from
  `lib/brand.ts`), plus a Discord server or an existing community where the beachhead lives.
  The founder creates the accounts; you draft profiles and bios.
- **Content engine:** 3 to 5 short posts a week, made from real Centshot outputs (cheap to
  make: a few cents per post). Formats to test:
  - "I made 1,000 [beachhead thing] for $1.40", with the receipt.
  - Prompt to result to receipt, in under 10 seconds of video.
  - "Same prompt, Draft vs Fast vs Max": the price difference is the point.
  - The cold start shown honestly: "it's asleep, here's why that makes it cheap".
  - Beachhead-specific how-tos (for example, "50 sticker designs in a minute").
  Each post shows the real receipt. None shows a model we don't sell. Disclose AI.
- **Community:** join the beachhead's communities as a participant before posting about
  Centshot. Follow each community's self-promotion rules exactly.
- **Waitlist or early access:** optional. If used, it is real, and members hear first.
- **Instrumentation and blockers** from section 1.3 all closed.

### 7.2 Launch week (G2)

- **Product Hunt:** prepare the listing (tagline built on the translated promise, gallery
  of real outputs with receipts, a short demo, the maker comment telling the honest story:
  quantised engines, measured quality, receipts). Pick a Tuesday to Thursday. Line up
  people who genuinely want to try it; never ask for upvotes from strangers or use vote
  services.
- **AI directories:** There's An AI For That, Futurepedia, Toolify, BetaList and similar.
  List what is free; check the listing terms before paying for any. Prepare one asset kit
  (logo, screenshots, short and long descriptions, pricing) and reuse it.
- **Creator platforms:** a launch post on each, plus the beachhead communities, within
  their rules.
- **Warm window** (6.3) during the launch hours.

### 7.3 After the launch (G3, 2 weeks)

Talk to users. At least 10 short conversations (or async questions) with people who
generated, including some who left. Ask what they made it for, what they would pay for,
and what nearly made them leave. Record the answers in `docs/gtm/interviews.md` with the
founder's consent rules for personal data (names and handles never committed).

---

## 8. Launch 2: developers (G4, 2 to 4 weeks after launch 1)

- **Story:** "We quantised SDXL and FLUX ourselves, gated every engine on measured quality,
  and price from what the GPU costs. Here's the method and the numbers." Lead with
  method, not adjectives.
- **Content:** turn the strongest research docs into articles:
  - `docs/int8-prompt-adherence.md` (an INT8 engine that was fast and forgot the subject,
    and the gate that now catches it).
  - `docs/fp8-when-it-pays.md` (when FP8 is slower, measured).
  - The Lightning motion result (a distilled video model that passes on price and fails on
    motion, with the metric that a naive gate would have scored as an improvement). Publish
    only with the founder's approval, since it names a third party's model.
- **Channels:** Show HN, r/StableDiffusion, r/LocalLLaMA, dev X/Twitter, API directories.
  One post per channel, written for that channel.
- **The offer:** signup credit applies to the API; the OpenAI-SDK snippet works copy-paste;
  the response carries its price and timing.
- **Acceptance:** first external API key created and used; time from signup to first
  successful API call measured.

---

## 9. Launch 3: video (not before its gate)

Video launches when an engine passes the gates in `docs/video-launch-prompt.md` at a price
under market. Until then:

- No video claims on launch surfaces. An honest waitlist is allowed.
- The engine research is developer content (section 8), and may build an audience for
  launch 3.
- When video is ready, write its launch plan as an addendum here, using what launches 1 and
  2 taught.

---

## 10. Metrics, targets and money

### 10.1 North star

**Weekly paid images and API calls**, counted from the ledger. It covers both audiences
and moves only when someone pays.

### 10.2 The funnel (instrument in G1)

Choose the analytics tool with the founder **[ASK]**. Recommendation: PostHog (its free
tier covers a launch of this size) alongside the existing Vercel Analytics. Events, each
with `audience` (creator / developer) and `source` (UTM or referrer):

`landing`, `prompt_started`, `generate_clicked`, `gpu_cold_wait_shown`,
`first_image_delivered` (with `cold: bool` and seconds), `signup_wall_shown`, `signup`,
`claim_on_signup`, `checkout_started`, `plan_purchased` / `topup_purchased`,
`api_key_created`, `first_api_call`, `referral_sent`, `referral_converted`,
`share_receipt`, `returned_day_7`.

Plus one experiment that tests critique 3.1 without touching the headline: show the price
comparison above or below the fold and compare conversion.

### 10.3 Targets (proposed; the founder confirms at G1)

Proposed from typical consumer and developer-tool funnels. They are starting points to
calibrate after launch, not promises.

| Stage | Proposed target, first 30 days after launch 1 |
|---|---|
| Landing to first image (anonymous) | 30% or more |
| First image to signup | 10% or more |
| Signup to any payment | 2% or more |
| Cold-start first-image completion | within 10 points of warm |
| Day-7 return of signed-up users | 15% or more |
| Developer signup to first API call (launch 2) | 40% or more |

Acquisition-readiness (decision 1), tracked monthly from G2: API images per month, gross
margin at actual utilisation, paying customers and their retention, revenue by audience.

### 10.4 Spend (decision 8)

Monthly envelope $200 to $1,000, split and logged in `docs/gtm/spend-log.md`:

| Line | Proposed share | Notes |
|---|---|---|
| GPU for free tier and launch traffic | about 50% | Free images, cold wakes, warm windows. Breaker in 6.4. |
| Content production (GPU for posts and assets) | about 10% | Real outputs only. |
| Tools (analytics, email, directory fees) | about 15% | Free tiers first. |
| Paid experiments | about 25%, **only after organic signal** | One channel, one creative, a stated hypothesis, a stop rule. |

Never spend past the envelope. Every spend over $25 gets a written estimate and the
founder's approval first.

---

## 11. The critic loop

Every week from G1, write `docs/gtm/weekly/YYYY-MM-DD.md` and keep it under one page:

1. **Numbers:** north star and funnel, week over week. No numbers before instrumentation?
   Say so.
2. **Hypotheses:** each item in section 3, plus any new ones, marked *held*, *weakened*,
   *broken* or *no data*, with the evidence.
3. **Stop / start / continue:** at most three of each.
4. **The hard question:** one thing the founder probably does not want to hear, said
   plainly. Examples: "Nobody in the beachhead has paid; the beachhead may be wrong."
   "Developers convert at 5x creators; the lead audience may be wrong." "Video work is
   still taking most of the hours."
5. **Spend:** against the envelope.

Rules for the critic: say what you would bet on, not a list of possibilities. Never
soften a broken hypothesis into a "learning". Never present a locked decision as wrong
without the data that shows it; when the data does show it, say so in the memo and let the
founder decide (decision 7 is changed only by the founder).

---

## 12. Phases and acceptance

Work in order. Each phase ends with a short report to the founder.

### G0: Readiness audit and beachhead (no spend beyond about $1 of test renders)

- Verify section 1 against main and the live site; report drift.
- Close-out list for every launch blocker in 1.3, with an owner (agent or founder) and an
  estimate.
- Beachhead scoring (4.1) with the test renders. **Stop for the founder's pick.**
- Write `docs/gtm/positioning.md` (5.1 to 5.3 for the chosen beachhead) and a proposed
  launch-1 date.

**Accept when:** every blocker has an owner and a date, the founder has picked a
beachhead, and the launch-1 date is set.

### G1: Pre-launch (about 4 weeks)

Close the blockers (legal pages from the founder's texts, live Stripe keys, bot
protection, spend breaker, output moderation decision, funnel events). Build the honest
wait (6.2) and shareable receipts (6.5). Start the content engine and communities (7.1).
Prepare the Product Hunt and directory kit.

**Accept when:** a new visitor's full path (landing to image to signup to payment) shows
up as events; the cold wait has been seen and approved by the founder; at least 12 posts
are live; the launch kit is approved. **Stop and report** if a blocker slips past the
launch date.

### G2: Launch 1, creators (1 week)

Run 7.2. Warm windows as approved. Daily one-line updates to the founder during launch
week (traffic, first images, signups, payments, spend, incidents).

**Accept when:** the launch has happened on every planned channel and spend stayed in the
envelope.

### G3: Learn (2 weeks)

Interviews (7.3), funnel analysis against 10.3, the first full critic memo with every
section 3 item updated. Recommend changes to the product track as specs, ranked by funnel
impact.

**Accept when:** the founder has the memo and the ranked recommendations.

### G4: Launch 2, developers

Run section 8.

**Accept when:** external developers have made paid API calls, and the developer funnel is
measured.

### G5: Decide (30 days after launch 1)

A decision memo: which audience is pulling, whether the beachhead holds, whether the
feature freeze lifts, what video's launch would need, and the acquisition-readiness
numbers. Recommend one direction. **Stop for the founder.**

---

## 13. How you work

- **Never fabricate** (decision 12). Placeholders in development, nothing invented in
  public.
- **Nothing public without the founder.** You draft posts, listings, pages and emails;
  the founder approves and publishes, or explicitly lets you publish a named class of
  thing.
- **Batch questions.** Do not drip them one at a time.
- **Budget:** estimate before, log after (10.4).
- **Product changes** go to the product track as written specs with a metric, unless they
  are launch blockers you are asked to build. If you build, the frontend prompt's quality
  bars and invariants apply (lint, typecheck, test and build green; end-to-end check in a
  real browser at 1440 and 390; pixel-perfect).
- **Copy:** sentence case, numerals, no em dash characters anywhere.
- **Commits:** one logical change each, a message explaining why, pushed when done, no AI
  co-author line.

---

## 14. Open questions for the founder ([ASK])

1. Beachhead pick (G0, after the scoring).
2. Launch-1 target date.
3. Analytics tool (recommended: PostHog free tier).
4. Legal texts: when they arrive, and whether output ownership is stated in the terms.
5. Live Stripe keys and Stripe Tax.
6. Output moderation on generated stills: check every image before display, or rely on
   prompt rules plus reports at launch?
7. Bot protection vendor (recommended: Cloudflare Turnstile, free) and the daily image
   spend breaker amount.
8. Warm windows on launch days: yes or no, and the hours.
9. Will the founder appear on camera or in their own name, or is all content faceless
   and brand-only?
10. Which creator platform first, if only one gets real effort.
11. Approval to publish the Lightning motion result as an article, since it names a
    third party's model.
12. Acquisition or partner targets to keep in mind (names stay private, outside the repo).
13. Support email and whether a public status page is needed at launch.
