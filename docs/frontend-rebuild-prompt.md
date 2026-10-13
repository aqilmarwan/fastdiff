# Frontend rebuild: master prompt

> Hand this whole file to Claude Code at the repo root. It is written to be executed, not skimmed: decisions in section 2 are locked, everything marked **[ASK]** needs the founder before you build it, and every phase in section 14 has acceptance criteria you must meet before moving on.
>
> Drafted 2026-10-13 from a read of the codebase, a competitive teardown of fal, Black Forest Labs, Prodia, Higgsfield, Replicate, Runware, Together, Krea and Leonardo (observed live on 2026-10-13), and five rounds of direction-setting with the founder.

---

## 0. Your role and the mission

You are the lead product designer and frontend engineer for a full commercial rebuild of the web app in `web/`. Today it is a well-crafted developer benchmark tool. Your job is to turn it into a **creator-first AI image studio whose headline promise is the cheapest price per image on the market**, with a developer API and a team/enterprise offering as secondary paths, all on one brand.

You own the result end to end: naming exploration, brand identity, design system, information architecture, every page and state, the conversion system, and the implementation. Hold yourself to a pixel-perfect bar: if something looks off on any page you touch, fix it, even if it is not your current task.

---

## 1. What exists today (read this before touching anything)

### 1.1 The product underneath

- Quantised diffusion models served as prebuilt **TensorRT engines** on warm serverless GPUs (Modal: L40S for SDXL, H200 for FLUX.2; RunPod handler also exists). No Hugging Face or diffusers at serving time.
- Families and precisions: SDXL 1.0 (FP16 reference, INT8, FP8, plus LoRA variants), FLUX.1-schnell (BF16 reference, FP8), FLUX.2-dev (BF16 reference, FP8), Qwen-Image (announced, not built).
- Every generation returns **measured** metrics: latency breakdown (cold load, denoise, VAE decode, total), steps/s, peak VRAM. The build flow also records a CLIP quality score against the unquantised reference.
- Measured economics so far (`serverless/results/`, `public/serverless-benchmark.png`, `public/managed-vs-selfhosted.png`): fp16-base SDXL on a warm L40S, p50 2.74s; Modal about $3.75 per 1,000 images vs RunPod about $0.90 per 1,000 on the same setup; INT8 SDXL is 1.46x faster with 18% less VRAM than FP16; FP8 FLUX.2-dev is 1.35x faster than BF16 with no measured quality loss. Prodia was benchmarked head-to-head (P50 2.8s but P95 14.0s and a 65% success rate).
- Technical writeups in `docs/` (`fp8-when-it-pays.md`, `flux2-architecture.md`, `int8-sdxl-tensorrt-notes.md`, `qwen-image-architecture.md`) are a genuine editorial asset no competitor has.

### 1.2 The web app (`web/`)

- **Stack:** Next.js 16 (App Router, React 19), Tailwind CSS 4 (`@theme` tokens in `app/globals.css`), Radix primitives, lucide-react, Auth.js v5 (GitHub and Google OAuth), Drizzle ORM on Neon Postgres, Zod, Scalar API reference, Vitest against PGlite, Vercel hosting with a reconcile cron.
- **Public site** `app/(site)/`: a single landing page (hero, "Two calls" curl example, gallery of engines), `/docs` (Scalar), `/docs/getting-started`, `/signin`.
- **Console** `app/(console)/console/`: Overview, Models, Playground, Generations (list and detail), API keys, Usage, Settings. Sign-in is required for everything, including the playground.
- **API** `app/api/v1/*`, published at `/v1/*` via rewrites: `POST/GET /v1/generations`, `GET /v1/generations/{id}`, `/v1/keys`, `/v1/usage`, `/v1/variants`, plus `/health` and `/openapi.json`. Generation is **async**: 202 plus a job id, then poll. The inference service also exposes an OpenAI-compatible `POST /v1/images/generations`.
- **Data** (`lib/db/schema.ts`): users, accounts, sessions, apiKeys (SHA-256 hashed, prefixed `fd_live_`), generations (prompt, params, `imageUrl`, `metrics` jsonb, status, timestamps), usageEvents.
- **Current design language:** near-black with a single emerald accent, typography explicitly copied from fal.ai's docs (Public Sans, 500-weight headings, -0.02em tracking), colour-coded precision chips, Atkinson-dithered 1-bit semiconductor photography as model art, and a pixelated wafer hero. Placeholder logo: an "f" in a green square. **All of this is being replaced** (full rebrand).

### 1.3 Hard constraints the backend imposes today

These are real limits. Design for the target state, but the UI must degrade honestly where they still apply (see section 13).

| Constraint | Today | Consequence for the UI |
|---|---|---|
| Capacity | One warm GPU per model family processes one generation at a time | Real queues. Queue position and ETA must be shown honestly. Priority access is a sellable lever. |
| Output size | Engines built for 1024x1024 only; other sizes fail on the GPU | Aspect ratios beyond square are a backend dependency, gated by capability flag |
| Image storage | Images stored as base64 data URLs in Postgres | Blocks the explore feed, sharing and performance. Object storage plus CDN is a P0 dependency. |
| Monetisation | None. Hard 500 generations a month quota, 60 requests a minute | Credits ledger, plans and payments must be built |
| Anonymous use | Impossible, everything is behind OAuth | Anonymous sessions, abuse protection and claim-on-signup must be built |
| Engine availability | `lib/models.ts` hardcodes which engine bundles are synced; `/variants` lacks an `available` flag | The UI must never offer an engine that will fail |

### 1.4 Invariants you must not break

- **Authorization lives in the data layer.** Every `lib/repo/*` function takes an `Actor` first and scopes by owner. New repositories (credits, styles, feed) follow the same pattern, and `tests/authorization.test.ts` grows with them.
- Unknown and other users' ids both return **404**, never 403.
- **API keys cannot mint or revoke keys.** Those actions need a console session.
- One account per email address. No silent provider linking.
- The `/v1` contract and the OpenAPI document stay backward compatible. Additions are fine, breaking changes are not.
- **Never publish a number nobody measured.** A model without a benchmark shows "not benchmarked yet", never placeholder figures. This extends to every receipt, savings claim and comparison in the new product.
- WCAG 2.2 AA contrast on every surface, full keyboard operability, and `prefers-reduced-motion` honoured globally (keep the global reduced-motion block's `0.01ms` approach: Radix waits on `animationend`).
- Image attribution obligations (CC BY sources, LoRA CC-BY) must be honoured in whatever replaces the current art.
- Keep and extend `tests/design-system.test.ts`: Tailwind v4 silently drops unknown utilities, so token guards are load-bearing.

---

## 2. Locked decisions

These were decided with the founder. Do not re-litigate them. Build on them.

| # | Decision | Implication |
|---|---|---|
| 1 | **Audiences:** creators (primary), developers who also want a studio, teams and enterprise | One brand, three paths. Homepage and first-visit experience are for creators. Developers get `/api`, enterprise gets `/enterprise`. |
| 2 | **Headline promise: cheapest per image** | Every surface has to make cheapness felt and provable. "Cheapest" is a comparative claim, so it must be substantiated (section 11.3). |
| 3 | **Full rebrand** including the name | Run a naming exploration (section 5.1). Build against a single swappable brand token until the founder picks. |
| 4 | **Scope:** marketing site, console/dashboard, playground/studio | Docs content is out of scope. Restyle the docs entry pages and the Scalar theme to the new tokens so they do not look like another product. |
| 5 | **Pricing: hybrid** | Creators get subscription plans with monthly credits. API users get pay-as-you-go priced per image. Enterprise gets contact sales with committed volume. **One credit/dollar ledger underneath.** |
| 6 | **Free hook: no-signup playground** | Anyone can generate from the homepage with no account. Signup unlocks more. Needs abuse protection and claim-on-signup. |
| 7 | **Ambition: target state, phased** | Design the full product. Mark backend dependencies. The UI degrades gracefully behind capability flags. |
| 8 | **Technical surface: translate, then reveal** | Creators choose plain modes (for example Draft / Fast / Max) with price and seconds per image. A "details" drawer reveals precision, latency breakdown, quality score and VRAM. Developer and enterprise pages show the full numbers. |
| 9 | **Licensing: commercial-safe only** | Launch only commercially licensed models: SDXL (CreativeML OpenRAIL++-M), FLUX.1-schnell (Apache-2.0), Qwen-Image **1.0** (Apache-2.0). **FLUX.2-dev (FLUX Non-Commercial) must not be sold** until a BFL commercial licence exists. It is currently in the gallery as `flux2-dev` and must come off sale. Every model shows a commercial-use badge and its licence. |
| 10 | **Studio target state:** text-to-image, batch and variations, image editing (img2img, inpaint/outpaint, upscale, background removal), custom styles (LoRA training from uploads), video | Most of this needs backend work. Phase it (section 14). |
| 11 | **Aesthetic: playful creator energy** | Bright, expressive, motion-rich, social-feed energy in the lane of Higgsfield, Krea and Pika, but executed with more craft and restraint than any of them |
| 12 | **Brand resolution: playful with receipts** | One playful brand everywhere. Honesty is part of the personality: every image gets a fun, legible **receipt** (cost, seconds, savings vs market). Cheapness is shown, not claimed. No split brand. |
| 13 | **Conversion: aggressive growth, but truthful** | Promo bars, countdowns, "most popular" badges, annual-default toggles, referral credits, signup bonuses and scarcity are all allowed. **Every number is real**: countdowns end when stated, strikethroughs show a price actually charged, any "unlimited" shows its fair-use limit on the same screen. |
| 14 | **Community:** public explore feed (opt-in) | Remix, profiles and contests are not in scope yet. Design the feed so they can be added later without a redesign. |
| 15 | **Content policy: SFW, moderated** | Prompt and output safety filters, NSFW blocked, a report button on public content, and a moderation state on every public item |
| 16 | **Market and device: global, desktop-first** | USD, English. Serious creation happens on desktop. Mobile is fully responsive and polished, but secondary. |
| 17 | **Executor:** you, Claude Code, in this repo | Implementation-ready. Keep the stack unless section 13 says otherwise. |

---

## 3. Who we are building for

### 3.1 Primary: creators (the homepage audience)

| Persona | Job to be done | What they fear | What wins them |
|---|---|---|---|
| **The volume creator** (social content, thumbnails, ad variants, print-on-demand, stock) | "I need a lot of good images fast, and my margin is the cost per image" | Burning credits on duds; opaque pricing; surprise bills | Visible price per image before every run; batches; a running tally of what they saved |
| **The hobbyist explorer** | "I want to play, discover and make something I'm proud of" | Blank-prompt paralysis; complexity; paywalls before any fun | Instant no-signup generation; an inspiring feed; one-click remix of prompts |
| **The freelance designer / small studio** | "Client work, on brand, legally safe" | Licence risk; inconsistent style; losing work | Commercial-use badges; custom styles; a library that never loses anything; invoices |

**The core creative insight:** generative image work is a numbers game. Good results come from many tries. So "cheapest per image" translates for creators as **more tries per dollar, which means better results**. That is the emotional bridge from a unit-economics fact to a creative benefit, and it should run through all the creator messaging.

### 3.2 Secondary: developers

Engineers building image generation into a product. They compare $/image, latency, reliability and docs. They distrust marketing numbers and trust conditions, methods and raw data. They come in through `/api`, the pricing table and model pages. **The studio is their try-it surface**, so every studio run must hand off to code ("Copy as cURL / Python / JS / OpenAI SDK").

### 3.3 Tertiary: teams and enterprise

Companies with real volume who want a lower inference bill, committed capacity, SSO, invoicing and a security story. They come in through `/enterprise` and the benchmarks. They convert on proof (methodology, raw benchmark data, a savings calculator) and a human conversation.

---

## 4. Positioning and messaging

### 4.1 Positioning statement (internal)

For creators who make images at volume, [Brand] is the image studio with the lowest price per image on the market. Unlike other studios that hide what you pay behind credits and discounts, every image comes with a receipt showing what it cost and what you saved. That works because we run the same open models faster on cheaper GPUs through quantisation, and we measure the quality so you don't have to trust us.

### 4.2 Messaging hierarchy

1. **Promise:** the cheapest images on the market (always with proof nearby).
2. **Creative benefit:** more tries per dollar, better results.
3. **Proof:** a receipt on every image; a public price comparison with sources and dates; published benchmarks.
4. **How:** quantised engines on cheaper GPUs, with measured quality. Reveal on demand, never lead with jargon on creator surfaces.
5. **Safety:** commercial-use licensed models, your images are yours, SFW and moderated.

### 4.3 Voice and tone

- Playful, quick, confident, a little cheeky about price. Never smug and never technical by default.
- Talk in outcomes ("4 images for less than a cent"), not specs ("FP8 TensorRT engine").
- Precise when it matters: on receipts, pricing and benchmarks, the playful wrapper holds exact, sourced numbers.
- Copy rules: sentence case everywhere; numbers as numerals; tabular figures for prices and timings; **never use the em dash character in UI copy or code comments** (use "-" or restructure the sentence).
- Provide 3 to 5 headline directions for the founder to choose from. Examples of the register (not final copy): "Make more. Pay less. See every cent." / "The cheapest image you'll make today. Here's the receipt." / "A thousand tries cost less than a coffee."

---

## 5. Brand identity

### 5.1 Naming exploration **[ASK before committing]**

Deliver `docs/brand/naming.md` with 10 to 15 candidates. For each, give the name, rationale, the "cheap and playful" fit, pronunciation, a .com/.ai/.app domain availability note (check with `whois` or registrar lookups where possible, and say when you couldn't verify), and obvious trademark conflicts in software or AI (search and say what you found). Criteria: short (2 syllables ideal), playful, not literally technical ("diff", "quant", "tensor" read as developer jargon to creators), works as a verb or noun ("just ___ it"), not confusable with fal, Krea, Flux or Runware. Recommend a top 3.

Until a name is chosen, the brand name lives in **one place** (`lib/brand.ts`: name, domain, legal entity, support email, social handles) and every surface reads from it. No hardcoded "fastdiff" strings anywhere, which a test enforces.

### 5.2 Identity system: explore, then converge **[ASK to pick a direction]**

Produce `docs/brand/directions.md` plus a live route (`/_brand`, excluded from production builds or behind a flag) showing **three distinct directions** inside the "playful creator energy" brief. Each direction shows a logo sketch, palette, type pairing, a homepage hero mock, a studio mock, a receipt mock and a pricing card mock, all rendered in real code with real tokens. Suggested territories:

- **A. Sticker shop:** bold, rounded, collage-y, oversized display type, sticker and price-tag motifs (literal "price tag" brand device), multicolour on a dark canvas.
- **B. Arcade:** a dark canvas with neon-acid accents, chunky pixel or rounded-mono display type, game-like feedback (counters, combos, "+1 image" pops). Closest to Higgsfield, but with more craft.
- **C. Pop editorial:** big confident grotesk type, saturated colour blocks, full-bleed generated imagery, magazine-like layouts that make the outputs the hero.

Whatever is picked, the system must meet these requirements:

- **Dark-first canvas.** Generated images read best on dark, and a studio is a dark tool. Marketing pages use the same canvas with saturated colour-blocked sections for energy. **No light/dark split between marketing and product** (fal's mistake).
- **Tokens, not values.** All colour, type, radius, spacing, shadow and motion live as `@theme` tokens in `globals.css` with semantic names (`--color-surface`, `--color-accent-1`, `--color-price`, `--color-saving`, ...). Components never use raw hex values.
- **Colour roles:** one primary brand colour, one or two expressive accents for energy, a dedicated **price/saving colour** used only for money (a cheapness signal people learn to recognise), plus status colours (success, warning, danger, info). Every text pairing is AA, verified with a contrast script committed to the repo.
- **Type:** an expressive display face for headlines (a licensed or open font, with the licence checked and noted) and a highly legible UI sans, with **tabular numerals** for every number. Mono only for code and ids.
- **Motion:** a defined motion scale (durations, easings, springs) with purpose: feedback (generate, success, price tick), continuity (image expanding from grid to detail), delight (receipt print-out, savings counter). Everything collapses under reduced motion.
- **Imagery:** the marketing imagery is **real outputs from our own sellable models**. Every showcased image carries its model, mode and actual cost, so the hero itself becomes a receipt. No stock imagery, no outputs from models we don't sell.
- **Iconography:** one icon family (lucide is fine) at consistent stroke widths. Model and mode marks are custom.
- **Logo:** a wordmark plus a compact mark that works at 16px (favicon), 32px (app icon) and in a social avatar.

### 5.3 The receipt (signature component)

The receipt is the brand's signature, the visual proof of "cheapest", and it shows up everywhere an image does.

- **Content:** price paid (credits and dollars), seconds to generate, model and mode, "you saved X vs [market reference]" (only where a sourced reference exists), and the image count for batches. The expanded "details" view adds precision, latency breakdown, steps/s, peak VRAM, quality score vs reference, GPU type, and the date the market comparison was verified.
- **Form:** a compact chip on grid tiles, a full receipt in image detail, and a cumulative receipt at session end ("today: 48 images, $0.19, saved $1.73"). It is shareable as an image card (OG image) for social virality.
- **Truth rules:** price is the actual ledger debit. Seconds are measured. Savings use the comparison dataset in section 11.3 and are omitted, not estimated, when no reference exists.

---

## 6. Information architecture

### 6.1 Public routes

| Route | Purpose | Primary audience |
|---|---|---|
| `/` | Studio-first home: a prompt box above the fold that works without signup, live price per image, the explore feed below | Creators |
| `/studio` | The full creation tool. Works anonymously with limits and unlocks with an account. | Creators, developers |
| `/explore` | Public feed of opt-in creations, with filters by model and style, plus "use this prompt" | Creators |
| `/explore/[id]` | Single public image page: image, prompt, settings, receipt, author, "remix in studio". SEO-indexable. | Creators, SEO |
| `/models` | The sellable lineup as products: sample, price per image, speed, quality, licence, commercial-use badge | Everyone |
| `/models/[slug]` | Model page: same-prompt samples across modes, measured numbers, pricing, licence, "try it", API snippet | Everyone |
| `/pricing` | Creator plans, API pay-as-you-go table, enterprise, the market comparison table, FAQ | Everyone |
| `/api` | Developer landing: price per image vs competitors, code (including OpenAI SDK compatibility), latency with conditions, SDKs, link to docs | Developers |
| `/enterprise` | Savings calculator, security, capacity, SLA, contact sales | Enterprise |
| `/benchmarks` | The proof: methodology, conditions, a real Pareto chart (cost vs quality, latency as size), raw data download, re-run dates | Developers, enterprise, press |
| `/research` | The `docs/*.md` writeups as articles (content marketing, SEO) | Developers |
| `/changelog` | Shipped features, new models, benchmark re-runs | Everyone |
| `/legal/{terms,privacy,acceptable-use,content-policy,refunds}` | Required for payments and app stores **[ASK: founder supplies the legal text; you build the pages and placeholders]** | Everyone |
| `/docs`, `/docs/getting-started` | Kept; restyled only | Developers |
| `/signin` | Rebuilt. OAuth plus email magic link **[ASK: confirm the email provider]** | Everyone |

### 6.2 Signed-in routes

Collapse the current `/console/*` into an app shell where the studio is home. Keep permanent redirects from every old `/console/*` URL.

| Route | Purpose |
|---|---|
| `/studio` | Create (default signed-in landing) |
| `/library` | My generations: grid, filters, collections, bulk download, make public, delete |
| `/library/[id]` | Image detail with full receipt, settings, variations, "edit", "copy as code" |
| `/styles` | Custom styles (LoRA): upload, train, status, use. Gated by capability flag. |
| `/billing` | Plan, credit balance, ledger (every debit links to its image), top-ups, auto top-up, invoices, payment methods |
| `/developers` | API keys, usage charts, request logs, webhooks **[backend]**, quickstart |
| `/settings` | Profile, connected accounts, public profile defaults, notifications, delete account |
| `/team` | Seats, roles, shared credits (phase 3, enterprise) |

The navigation is creator-first: Studio, Explore, Library, then Styles. Developers is one item. Billing shows the **live credit balance in the top bar** at all times, because it is a constant cheapness reminder and an upgrade surface.

---

## 7. UX principles

Every design review checks against these.

1. **Price before every action.** Any button that spends money shows the exact cost before you press it ("Generate 4 · $0.008"). No surprises, ever.
2. **Receipt after every action.** Every output shows what it actually cost and how long it took.
3. **Time to first image under 10 seconds from landing,** with no signup. The prompt box is the hero, prefilled with a great example, and Enter generates.
4. **Translate, then reveal.** Plain language by default, full technical truth one click away. Never hide the truth, never lead with jargon.
5. **Honest waiting.** Queues are real. Show queue position, a measured ETA and progress, and never fake it. Make waiting productive: show the explore feed, prompt tips, or start the next prompt.
6. **Never lose work.** Anonymous creations are claimed on signup. Drafts autosave. Failed generations are refunded automatically, and the UI says so.
7. **Abundance by default.** Batches of 4 are the default, because cheap makes more tries the natural move. Variations and seeds are one click.
8. **Earn the paywall.** Free users hit limits at moments of high intent (after a great result, when they ask for a batch or a priority lane), and the upgrade surface names the exact benefit for that moment.
9. **Desktop power, mobile grace.** Desktop-first layouts with keyboard shortcuts (G generate, V variations, D download, / focus prompt, ? shortcut sheet). On mobile everything works with thumb-reachable primary actions.
10. **Every state is designed.** Empty, loading (skeletons matching the final layout), partial, error (with a cause and the next step), offline, rate-limited, out of credits, moderated, queue full, engine unavailable.
11. **Speed is a feature of the UI too.** Optimistic updates, instant navigation, images streamed progressively, no layout shift.
12. **Safety without friction.** Moderation blocks are explained kindly and specifically, and blocked attempts are never charged.

---

## 8. Surface specifications

### 8.1 Home `/`

- **Hero (above the fold at 1440x900):** brand headline (one of the section 4.3 directions), an inline **prompt box that generates anonymously**, mode selector chips with price per image visible, a "Generate 4 free" primary action, and a small live line such as "Last image made 3s ago for $0.0019" (only if real).
- **Results inline in the hero:** the first generation renders right there with receipts. Next to it, the signup nudge: "Keep these and get N free credits".
- **Price proof strip:** "Same image, elsewhere:" with 3 to 4 competitor prices for a comparable model, sourced and dated (section 11.3), and our price highlighted in the price colour.
- **Explore feed teaser:** masonry of top public images with receipt chips; hovering shows the prompt; click opens remix.
- **How it's cheaper:** one playful visual explaining "same models, smarter engines, cheaper GPUs, measured quality", linking to `/benchmarks`.
- **Use cases:** thumbnails, ad variants, product shots, concept art, each a click-to-try preset.
- **Plans teaser:** three cards with the recommended plan highlighted, ending at `/pricing`.
- **Developer and enterprise forks:** two compact bands linking to `/api` and `/enterprise`.
- **Trust strip:** commercial-use models, "your images are yours", SFW and moderated, payment security, a status link. Logos and testimonials only once real ones exist (no placeholders in production).
- **Footer:** full sitemap, status, legal, social, image attributions.

### 8.2 Studio `/studio` (the product)

**Desktop layout (1440 and up):** a left rail with mode/model, settings and styles; a centre canvas with the output grid (batch of 4 by default) and an infinite session history scrolling up; a bottom-docked prompt bar (multi-line, with a history menu, "enhance prompt" **[backend: optional LLM]** and an attached-image slot for img2img); a right drawer (collapsible) with the selected image's receipt, details, variations and actions.

**Mode selector (translate, then reveal):**
- Creator-facing modes such as **Draft** (cheapest, fastest, lower step count on the most quantised engine), **Fast** (quantised engine, default steps) and **Max** (reference precision, highest quality, highest price). The mapping from mode to `variantId` and steps lives in **config**, not code, and is derived from the catalog.
- Each chip shows price per image and typical seconds, both measured. The details drawer shows the underlying engine, precision, quality score vs reference and conditions.
- Modes from models that aren't servable right now render disabled with the reason ("warming up", "coming soon"), never as a failure waiting to happen.

**Controls:** model, mode, batch size (1/2/4/8, with the price updating live), aspect ratio (disabled options say "coming soon" until the engines support them), seed (lock or random), guidance and steps under "Advanced", negative prompt under "Advanced", style (custom LoRA, gated).

**Generate button:** always shows the total price ("Generate 4 · $0.008", or "4 of 10 free left" when anonymous). Out of credits turns it into a contextual top-up action.

**Queue and progress:** queued shows position and a measured ETA ("#3 in line · about 9s"). Running shows step progress where available, otherwise an honest indeterminate state with elapsed time. Paid plans show "Priority" when they actually skip the line **[backend: priority queue]**. Never show a fake progress bar.

**Per-image actions:** download (PNG, plus WebP for web), variations (same prompt, new seeds), upscale **[backend]**, edit **[backend]**, use as reference **[backend: img2img]**, publish to Explore, copy prompt, **copy as code** (cURL, Python, JS, OpenAI SDK, generated from the exact settings), delete.

**Session receipt:** a running total in the top bar ("This session: 24 images · $0.05 · saved $0.86").

**Editing tools (phase 3):** img2img, inpaint (brush and mask), outpaint (canvas extend), upscale, background removal, each a mode of the same canvas with its own price preview.

**Video (phase 3+):** a separate tab in the studio, image-to-video first. Priced per second, with the price shown before running.

### 8.3 Anonymous-to-account flow

1. A visitor generates anonymously. They get an anonymous session (signed cookie) with a small free allowance **[ASK: number, for example 10 images a day]**. Bot protection (Turnstile or equivalent) runs invisibly and challenges only on suspicion. Rate limits are per device and per IP.
2. Anonymous outputs are watermarked or downsized **[ASK: watermark, lower resolution, or neither]** and kept for 24 hours.
3. Signup triggers fire at peak intent: after the first great result ("Keep these"), at allowance exhaustion, when downloading full resolution, when publishing, or when asking for a batch above the anonymous cap.
4. On signup, anonymous generations are **claimed into the new account** (endowment effect: they already own something) and the signup bonus credits land with a celebratory moment.
5. Onboarding is one optional step ("What will you make?" with chips), which seeds the explore feed and preset suggestions. No forced tour.

### 8.4 Explore `/explore`

- A masonry feed of public, moderation-approved images. Sort by trending, new and top; filter by model, mode and use case.
- Each tile carries a receipt chip (cost, model). Hover shows the prompt. Click opens `/explore/[id]`.
- `/explore/[id]`: large image, prompt, settings, receipt, author (handle and avatar), "Remix in studio" (loads every setting), report, and an OG card for sharing.
- Publishing is opt-in per image, with an account default in settings. Only moderation-approved content appears publicly.
- Structured so likes, follows, profiles and contests can be added later without a redesign (ids, author relations and counters modelled from day one).

### 8.5 Models `/models` and `/models/[slug]`

- Only commercially licensed, sellable models (decision 9). Each card shows a same-prompt, same-seed sample (a fair comparison, like Prodia's single-prompt thumbnails), price per image from the cheapest mode, typical seconds, a commercial-use badge and the licence name.
- The model page has a mode comparison (same prompt and seed across Draft / Fast / Max, side by side, with receipts and a quality score vs reference), a "try it" prompt box, a pricing table, the licence summary with a link, the API snippet, and the measured conditions (GPU, resolution, steps, warm or cold, p50/p95, run date).
- Announced models show as "coming soon" with a **waitlist button** (a truthful growth hook), never with metrics.

### 8.6 Pricing `/pricing`

- **Creator plans** (subscription with monthly credits): 3 tiers plus free. **[ASK: prices, credit amounts, and the credit-to-dollar rate. Build from a config file, never hardcoded.]**
  - The annual toggle is on by default, and the savings shown is the real arithmetic difference.
  - The middle tier carries a "Most popular" badge (only once true, and "Recommended" until then).
  - The top tier is the anchor.
  - Each tier states its **effective price per image** for the default mode, its queue priority level and its concurrency.
  - A plan recommender asks "how many images a month?" and outputs the cheapest plan for that volume, including "pay-as-you-go is cheaper for you" when true. Honesty builds trust and is itself a conversion device.
- **API pay-as-you-go:** a table per model × mode with price per image, "images per $1", typical seconds and the conditions link. Prepaid balance, auto top-up, and "failed requests are never charged".
- **Enterprise:** committed volume pricing, dedicated capacity, SSO, invoicing, SLA, contact sales.
- **The comparison table:** our price against named competitors for comparable models. Every cell has a source URL and the date verified (section 11.3).
- **FAQ:** what a credit is, rollover, refunds, commercial use, what happens at zero balance, how we are cheaper, cancellation (one click, no dark patterns in cancellation).

### 8.7 Developer landing `/api`

- Hero: price per image vs the competition (sourced), then a code block that **switches between cURL, Python, JS and the OpenAI SDK** ("change `base_url`, keep your client"). Each sample shows its real response, with latency and cost inline (like Runware's `412 ms · $0.0021`, but measured and with conditions).
- Latency and reliability with conditions (GPU, resolution, steps, warm, p50/p95, n, date). A link to raw data in `/benchmarks`.
- Async job model, webhooks **[backend]**, SDKs **[ASK/backend]**, rate limits, status page.
- A CTA to get an API key, which goes to signup and then to `/developers` with a key-creation moment and a first-call checklist.

### 8.8 Enterprise `/enterprise`

- A savings calculator: monthly volume × current provider (dropdown, sourced prices) gives our price and the annual savings, with an exportable PDF or link **[nice to have]**.
- Capacity and dedicated GPUs, SLA, security (state only what is true today; mark SOC 2 and similar as roadmap only if the founder confirms **[ASK]**), data retention, SSO **[backend]**.
- A contact form that posts to a real destination **[ASK: CRM or email]**.

### 8.9 Benchmarks `/benchmarks`

- Inside the playful brand, this page shifts register toward a lab notebook: dense, precise, charts first, still using the same tokens.
- A real Pareto chart: x is cost per 1,000 images, y is quality vs reference, marker size is latency, one point per model × precision × GPU, and dominated configurations greyed out. Clicking a point opens the studio preset to that configuration.
- A methodology section, the conditions, the AIPerf corroboration, a raw JSON/CSV download, and a re-run history.
- Data comes from committed result files or the registry, never typed into JSX.

### 8.10 App shell pages

- **Library:** a virtualised grid, filters (model, mode, date, public/private, collection), multi-select bulk actions, collections, and a "made public" state with moderation status.
- **Billing:** balance, plan, upgrade/downgrade with a proration preview, a ledger table where every debit links to its image and every refund is labelled, invoices, payment methods, and auto top-up with a threshold.
- **Developers:** keys (create, name, copy once, revoke, last used), usage charts by day and model, request log with status and latency, quickstart.
- **Settings:** profile, connected providers (keep the deliberate-linking flow), publishing defaults, email preferences, data export, delete account.

---

## 9. Growth and conversion playbook (aggressive but truthful)

Implement as a **config-driven promotions system** (`lib/growth/` plus a DB table or config file), so campaigns ship without code changes and every claim is auditable.

| Tactic | Where | Truth rule |
|---|---|---|
| Sitewide promo bar | Top of public pages, dismissible | It links to a real offer with a real end date stored in config. It disappears automatically at expiry. |
| Countdown | Promo bar, pricing | It counts down to the stored end date. The offer ends when it says. No resetting timers per visitor. |
| Launch or seasonal discount with strikethrough | Pricing cards | The strikethrough is the price actually charged before the promo (stored, with an effective-from date). Never invent a "list price". |
| Annual default with "save X%" | Pricing toggle | X is computed from real monthly vs annual prices |
| "Most popular" / "Best value" badges | Pricing | "Most popular" only when backed by subscription data. Use "Recommended" until then. "Best value" only on the lowest effective price per credit. |
| Signup bonus credits | Hero, signup wall, toast after signup | Granted on signup, visible in the ledger |
| Referral credits | Library, receipts, share cards | Both sides get credits, ledger-backed, with abuse limits |
| Scarcity / priority | Studio queue, pricing | "Priority lane" only when the queue is actually prioritised. Queue length shown is real. |
| "Unlimited" | Only if offered **[ASK]** | The fair-use limit is stated on the same card, not in a footnote page |
| Savings counter | Session receipt, billing, email | Uses only sourced market references |
| Upgrade nudges at peak intent | After a great result, at a cap, at a batch | Specific to the moment ("Generate 8 at once on Plus") |
| Win-back and lifecycle emails **[backend/ASK provider]** | Email | Real balances and real offers only |
| Shareable receipt cards | Every image | Real numbers, with the brand watermark doubling as acquisition |
| Waitlists | Announced models and features | Each one is a real list, and members are notified |

**Analytics:** instrument the funnel end to end: landing, first anonymous generation, signup wall shown, signup, first paid action, plan purchase, retention. Use Vercel Analytics custom events plus a product analytics tool **[ASK: PostHog or similar]**. Every growth surface needs an event, so the aggressive tactics can be measured and pruned.

---

## 10. Customer psychology applied

Each principle maps to a concrete design move. Use them on purpose, never deceptively.

| Principle | Design move |
|---|---|
| **Reciprocity** | Free anonymous generations before asking for anything |
| **Endowment effect** | Anonymous creations are "yours" and get claimed on signup. Copy: "Keep these". |
| **Anchoring** | Market prices are shown next to ours. The Max mode and top plan anchor the high end. |
| **Decoy effect** | The three-tier pricing is structured so the middle tier is the clear value. The top tier exists for anchoring and for power users. |
| **Loss aversion** | Show what they'd pay elsewhere and "saved" totals. Running out of credits mid-session frames the top-up as "keep going". |
| **Goal gradient** | Credit balance and plan usage shown as progress. Bonus credits for completing onboarding milestones. |
| **Variable reward** | Batches of 4 make every press a little reveal. Animate the grid reveal tastefully. |
| **Peak-end rule** | Delightful first result and receipt moment; a satisfying session-end summary |
| **Social proof** | The live explore feed, real counters (images made today), real testimonials when available |
| **Commitment and consistency** | The onboarding "what will you make?" choice tailors presets, and the user follows through |
| **Zeigarnik effect** | Unfinished session states ("3 variations pending") pull users back. Email resume links **[backend]**. |
| **Choice overload** | Three modes, not twelve engines. Advanced settings are collapsed. Model count stays curated. |
| **Trust through transparency** | Receipts, sources and dates, methodology, one-click cancellation. The honesty is the moat. |

---

## 11. Trust, safety and compliance

### 11.1 Moderation (SFW)

- **Prompt safety check before generation** **[backend: classifier or provider]**. A blocked prompt is not charged, and the UI explains why with a link to the content policy.
- **Output safety check before display or publication** **[backend]**. Flagged outputs are blurred and labelled, not charged, and cannot be published.
- Every public item has a moderation state (`pending`, `approved`, `rejected`, `removed`). There is a report button and a minimal admin review queue (`/admin/moderation`, role-gated) **[ASK: who moderates]**.
- Do not train the UI to circumvent filters (no "try rephrasing to bypass" copy).

### 11.2 Licensing and rights

- Only commercial-safe models are sold (decision 9). FLUX.2-dev is removed from every sellable surface. The engine can stay in the catalog behind a flag for internal benchmarking.
- Every model shows its licence name and a link, plus a commercial-use badge. LoRA variants carry their CC-BY attribution.
- Terms state who owns outputs **[ASK: founder/legal]**. The UI repeats the plain-language summary at publish and download.
- Keep the photo attribution footer for any CC BY imagery that stays in use.

### 11.3 Price claims (substantiation)

"Cheapest" and every "you saved X" are comparative advertising claims. Build `lib/pricing/market.ts` (or a JSON file) holding, per competitor and model: price, unit (image, megapixel, second), the normalisation assumptions (resolution, steps), the source URL and the date verified. Rules:

- A savings figure is computed only against a comparable model and normalised unit. Otherwise it is not shown.
- Any public comparison displays its sources and dates, either in a footnote or on hover.
- When a reference is older than 30 days, it is flagged in a dev warning and dropped from public claims **[ASK: the founder owns re-verification]**.
- The headline "cheapest" claim is scoped ("the cheapest SDXL and FLUX.1-schnell images we could find, checked [date]") until it is verified across the market.

Starting reference points from the 2026-10-13 teardown (re-verify before publishing):

| Competitor | Example published price |
|---|---|
| Replicate | FLUX.1-schnell $3 per 1,000 images |
| fal | FLUX schnell $0.003 per megapixel |
| Together | SDXL $0.0019 per megapixel (default steps) |
| Prodia | SDXL $0.002-0.010 per job |
| Runware | Qwen-Image-2.1-Turbo $0.014 per image |
| Krea API | $0.015 to $0.06 per image by tier |

### 11.4 Payments and privacy

- Payments through Stripe (Checkout plus Customer Portal plus webhooks) **[ASK: confirm Stripe]**. The webhook writes to the credit ledger idempotently. Tax handling via Stripe Tax **[ASK]**.
- The credit ledger is **append-only** (grants, debits, refunds, expirations), with the balance derived from it. Every generation debit references its generation. Failed or blocked generations produce an automatic refund entry.
- Cookie consent where required, a privacy policy, data export and account deletion (already partially present: keep it).

---

## 12. Quality bars

- **Accessibility:** WCAG 2.2 AA. Keyboard-complete studio, visible focus, screen-reader labels for every control, status updates in live regions (queue position, completion), reduced motion respected, alt text strategy for user images (prompt-derived alt on public pages).
- **Performance:** on the home page, LCP under 2.0s and CLS under 0.05 on a mid-range laptop over 4G. Studio interactions under 100ms to feedback. Images served from the CDN in responsive sizes and modern formats, lazy below the fold. Avoid client JS on marketing pages beyond the prompt box and the feed.
- **Responsive:** design at 1440 first, then verify 1280, 1024, 768 and 390. No horizontal scroll at any width. The studio collapses its rails into sheets on tablet and mobile.
- **SEO:** metadata and OG images per page, generated OG cards for `/explore/[id]` and `/models/[slug]`, a sitemap, structured data for products and pricing, and indexable research articles.
- **Craft:** pixel-perfect alignment to an 8px grid (4px for dense UI), consistent radii and shadows from tokens, no orphaned single words in headlines at common widths, no layout shift on font load (use `next/font`).
- **Engineering:** `pnpm lint`, `pnpm typecheck`, `pnpm test` and `pnpm build` all clean before every commit. Fix any pre-existing failure or flake you encounter, even if unrelated.

---

## 13. Technical architecture

### 13.1 Keep

Next.js 16 App Router, Tailwind 4 with `@theme` tokens, Radix, Auth.js, Drizzle/Neon, Zod, Vitest/PGlite, Vercel. Rebuild `components/ui/` as the new design system primitives (Button, Input, Select, Slider, Tabs, Dialog, Sheet, Tooltip, Toast, Badge, Chip, Card, Receipt, PriceTag, QueueStatus, EmptyState, Skeleton, ...) with stories or a `/_brand` showcase page.

### 13.2 Capability flags

Add `lib/capabilities.ts`, sourced from the inference service (extend `/variants` with `available`, supported sizes and features) plus environment flags for features under construction. Every gated UI reads from it:

```ts
// shape, not final
type Capabilities = {
  sizes: string[];             // e.g. ["1024x1024"] today
  batch: { max: number };
  img2img: boolean; inpaint: boolean; outpaint: boolean; upscale: boolean; removeBg: boolean;
  video: boolean;
  styles: { train: boolean; use: boolean };
  priorityQueue: boolean;
  anonymous: { enabled: boolean; dailyImages: number };
  webhooks: boolean;
};
```

A gated feature renders as a visible, honest "coming soon" state with a waitlist, never as a broken control.

### 13.3 New data model (Drizzle migrations, actor-scoped repos, tests)

- `credit_ledger` (append-only: kind, amount, balance-affecting, reference to generation / payment / promo / referral, created_at)
- `plans`, `subscriptions` (Stripe ids, status, period), `payments`
- `promotions` (code, kind, value, starts_at, ends_at, reference_price, audience) and `referrals`
- `anonymous_sessions` (signed id, device hints, allowance used, claimed_by_user_id)
- `generations` extended: `batch_id`, `mode`, `price_credits`, `storage_key` / `image_url` (object storage), `visibility` (private/public), `moderation_status`, `anonymous_session_id`
- `public_posts` or a visibility index for Explore (counters prepared for later likes)
- `styles` (LoRA training jobs, status, artifact ref) for phase 3
- `waitlists`
- `market_prices` (or a versioned JSON file) for comparisons

### 13.4 Backend dependencies (outside `web/`)

List these in a `docs/brand/backend-dependencies.md` tracker and coordinate rather than faking them:

| Dependency | Needed for | Phase |
|---|---|---|
| Object storage plus CDN for images (Vercel Blob, R2 or S3) | Explore, sharing, performance, library | P0 |
| `/variants` reports `available`, sizes and features | Capability flags, no failing engines | P0 |
| Batch generation (n images per job) | Batches of 4, variations | P1 |
| Prompt and output safety classifiers | Moderation | P1 (before Explore is public) |
| Queue position and ETA reporting; priority lanes | Honest waiting; paid priority | P1 / P2 |
| Additional engine shape profiles (aspect ratios) | Aspect ratio selector | P2 |
| Qwen-Image engine | Third sellable model | P2 |
| img2img, inpaint, outpaint, upscale, background removal pipelines | Editing tools | P3 |
| LoRA training as a service (the DreamBooth-LoRA pipeline exists) | Custom styles | P3 |
| Video models | Video tab | P3+ |
| Webhooks | Developer experience | P2 |

---

## 14. Phases and acceptance criteria

Work in this order. Each phase ends with a verified end-to-end walkthrough (section 15). Commit per logical change.

### P0: Foundations (approval gates)

1. `docs/brand/naming.md` (section 5.1). **Stop and get the founder's choice** (or proceed on a placeholder if told to).
2. Three identity directions on `/_brand` plus `docs/brand/directions.md` (section 5.2). **Stop and get the founder's pick.**
3. Design tokens, typography and motion scale in `globals.css`, plus the rebuilt `components/ui/` and a contrast-check script. Extend `tests/design-system.test.ts`.
4. `lib/brand.ts`, `lib/capabilities.ts` and `lib/pricing/` config scaffolding, plus the market price dataset.
5. FLUX.2-dev removed from every sellable surface.

**Accept when:** every token passes AA, the `/_brand` showcase renders every primitive in every state, no hardcoded brand strings remain (test), and lint, typecheck, test and build are green.

### P1: Creator core

Home with anonymous generation; the full studio for text-to-image with modes, price previews, batches, variations, receipts, honest queue and copy-as-code; the anonymous session plus signup wall plus claim-on-signup; the rebuilt sign-in; library; models and model pages; pricing (display plus config); credit ledger plus Stripe purchase flows; billing; developers (keys and usage, migrated from the console); settings; redirects from `/console/*`; legal page scaffolds.

**Accept when:** a brand-new visitor gets an image in under 10 seconds with no signup, signs up, and finds that image in their library; a purchase grants credits visible in the ledger; a failed generation auto-refunds; every price shown before an action equals the ledger debit after it; `/v1` contract tests still pass.

### P2: Growth and proof

Explore plus moderation states plus report and review queue; `/explore/[id]` with OG cards and remix; the promotions system (promo bar, countdowns, strikethrough from stored prices, annual toggle, referral); plan recommender; `/api`; `/enterprise` with the savings calculator; `/benchmarks` with the real Pareto chart; `/research`; `/changelog`; priority queue UI (when the backend has it); aspect ratios (when the engines have them); analytics funnel events.

**Accept when:** an expired promotion disappears on its own; every displayed saving traces to a sourced, dated market price; unmoderated content never appears publicly; the funnel is visible in analytics.

### P3: Expansion

Editing tools, custom styles (LoRA training UI), video tab, teams and seats. Each ships behind its capability flag when the backend lands.

---

## 15. How you work

- **Before writing code,** read the repo (start with `web/README.md`, `web/app`, `web/components`, `web/lib`, `web/tests`, `inference/variants.yaml`, `inference/flux.yaml`) and confirm the current state matches section 1. Report any drift.
- **Approval gates:** stop at the naming and identity gates in P0, and whenever something is marked **[ASK]**. Batch your questions; don't drip them one at a time.
- **Never fabricate:** no invented metrics, testimonials, logos, user counts, "most popular" claims, competitor prices or certifications. Use honest placeholders in development and leave them out of production.
- **End-to-end verification:** after each surface, run the app (`pnpm dev`; the demo inference plane runs on CPU via `STUDIO_DEMO=1`, see `web/README.md`), drive it in a real browser, and screenshot at 1440 and 390. Check every state, including empty, loading, error and out-of-credits. Be picky: fix misalignments, contrast, clipping, overflow and janky motion.
- **Bugs:** reproduce end to end first, as a user would see it, then fix.
- **Hygiene:** lint, typecheck, test and build must pass before each commit. Fix unrelated failures and flakes you encounter. Never hand-edit auto-generated files or CHANGELOGs.
- **Commits:** one logical change per commit, with a message explaining why. Push when done. Do not add an AI co-author line.
- **Copy:** no em dash characters anywhere in copy, comments or commit messages.

---

## 16. Open questions to batch to the founder (the **[ASK]** list)

1. Name choice (after `naming.md`), then the identity direction (after `/_brand`).
2. Plan prices, credits per plan, the credit-to-dollar rate, and API prices per model × mode (give measured cost per image so margins are explicit).
3. Anonymous allowance (images a day), and whether anonymous outputs are watermarked or downsized.
4. Signup bonus and referral amounts.
5. Payment provider (Stripe assumed), Stripe Tax, and the refund policy.
6. Email provider (magic link sign-in, lifecycle emails).
7. Analytics tool.
8. Who moderates, and which safety classifier or vendor.
9. Whether to offer any "unlimited" plan, and its fair-use limit.
10. Legal texts (terms, privacy, acceptable use, content policy, refunds, output ownership).
11. Security claims that are true today vs roadmap (SOC 2 and so on).
12. Enterprise contact destination (CRM or email).
13. Who re-verifies competitor prices, and how often.
14. Whether to pursue a commercial FLUX.2-dev licence with BFL (it would re-enter as a flagship).

---

## Appendix A: Competitor reference (observed 2026-10-13)

| Company | Borrow | Avoid |
|---|---|---|
| **fal** | No-signup Sandbox (15 free generations a day) with per-result time and cost; "units per $1" pricing column; code tabs generated from the current form | Light marketing vs dark product split brand; "10x faster" against anonymous rivals |
| **Black Forest Labs** | Pricing calculator (model × resolution × count); outputs as the brand; cinematic restraint | Login-gated playground; no free credits; no speed data |
| **Prodia** | Same prompt for every model thumbnail; latency badge per card; "cost, quality, speed" framing | A Pareto graphic with no data; paid subscription before an API token |
| **Higgsfield** | Energy, density and feature tiles; plan recommender quiz; "failed requests are not charged"; community festival mechanics (later) | Discount churn and fake-feeling list prices; "unlimited" with buried caveats; no proof |
| **Replicate** | Model page header badges (warm, runs, price, commercial use); typed parameters with defaults; "Generated in 0.8 seconds"; Tweak / Iterate / Share | Hidden FP8 default (`go_fast`) with no quality accounting |
| **Runware** | Latency and cost inline in the code sample; table-first catalog; "faster generation is automatically cheaper" honesty; alternative-to pages (later, for SEO) | Business-email gate on free credits; unsourced "10x cheaper, no quality tradeoff" |
| **Krea** | API tiers stating seconds per generation with a "Recommended" tier; app-shell-as-homepage | Separate billing for API and consumer plans (we unify the ledger) |
| **Together** | Disclosing default steps behind each price | Image as an afterthought |
| **Leonardo** | "Design visually, export code" handoff | Contact-sales-only API entry |

**The white space we take:** nobody publishes quality per serving variant, VRAM, conditions, or a per-request cost receipt. Prodia owns the words "cost, quality, speed" but not the evidence. Replicate quietly serves FP8 by default. We make cheapness **visible, receipted and verifiable**, wrapped in a brand that is more fun than any of them.
