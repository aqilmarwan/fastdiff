# Frontend rebuild: master prompt

> Hand this whole file to Claude Code at the repo root. It is written to be executed, not skimmed: decisions in section 2 are locked, everything marked **[ASK]** needs the founder before you build it, and every phase in section 14 has acceptance criteria you must meet before moving on.
>
> Drafted 2026-10-13 from a read of the codebase, a competitive teardown of fal, Black Forest Labs, Prodia, Higgsfield, Replicate, Runware, Together, Krea and Leonardo (observed live on 2026-10-13), and five rounds of direction-setting with the founder.
>
> **Revised 2026-10-16 for the media and motion pass.** P0 and P1 have shipped (section 1). The current phase is **M: Media and motion** (section 14): make every image, clip and interaction on the site top tier, in the lane of Black Forest Labs and Higgsfield, without breaking the receipts. Read sections 17 (the motion system) and 18 (the media production bible, including every prompt to run on the GPU) before anything else in this revision. Decisions 18 to 31 in section 2 were made with the founder on 2026-10-16.

---

## 0. Your role and the mission

You are the lead product designer and frontend engineer for a full commercial rebuild of the web app in `web/`. Today it is a well-crafted developer benchmark tool. Your job is to turn it into a **creator-first AI image studio whose headline promise is the cheapest price per image on the market**, with a developer API and a team/enterprise offering as secondary paths, all on one brand.

You own the result end to end: naming exploration, brand identity, design system, information architecture, every page and state, the conversion system, and the implementation. Hold yourself to a pixel-perfect bar: if something looks off on any page you touch, fix it, even if it is not your current task.

---

## 1. What exists today (read this before touching anything)

State as of 2026-10-16, after P0 and P1. Verify it against the repo before you build on it, and report any drift.

### 1.1 The product underneath

- Quantised diffusion models served as prebuilt **TensorRT engines** on warm serverless GPUs (Modal, L40S). Two separate Modal apps: SDXL (`serverless/modal_app.py`, endpoint `https://mrwndevs--fastdiff-inference-inference-serve.us-east.modal.run`) and FLUX.1-schnell (`serverless/modal_flux_app.py`). A bf16 FLUX.1 bundle needs about 36 GB, so it cannot share a card with SDXL. No Hugging Face or diffusers at serving time.
- **SDXL engines:** `fp16-base` (the reference) and `int8-base`. INT8 is built with ModelOpt **SmoothQuant** and has to pass an adherence gate before it is promoted (`serverless/modal_build.py::gate_variant`, `pipelines/adherence.py`). The gate requires CLIP within 1 point of fp16 on 16 held-out prompts and a faster engine than fp16. The first INT8 engine lost the subject of most prompts; read `docs/int8-prompt-adherence.md` to see why the gate exists. Measured on 2026-10-16 with the per-shape engines: INT8 is 1.40x faster than fp16 (1763 vs 2468 ms denoise) at CLIP 29.26 vs 29.42 at 1024x1024, and 28.57 vs 28.91 across all four shapes.
- **FLUX.1-schnell engines** (Apache-2.0): `bf16-schnell-1024` (1602 ms denoise at 4 steps, CLIP 32.95) and an FP8 engine that is slower on an L40S (`docs/fp8-when-it-pays.md`). They are built and served, but **not on sale**. FLUX.2-dev is off sale (non-commercial licence).
- **Every engine is 1024x1024 only.** FLUX packs latents into a token sequence, so its engines are built per resolution.
- There is no VAE encoder engine (so no img2img or upscale yet) and no intermediate preview output (so no live denoise preview).
- Every generation returns **measured** metrics: latency breakdown (cold load, denoise, VAE decode, total), steps/s and peak VRAM.

### 1.2 The web app (`web/`)

- **Stack:** Next.js 16 (App Router, React 19), Tailwind CSS 4 (`@theme` tokens in `app/globals.css`), Radix primitives, lucide-react, Auth.js v5 (GitHub, Google, and email magic links through Resend), Drizzle ORM on Neon Postgres, Stripe, Zod, Vitest against PGlite, Vercel. No animation library yet.
- **Brand:** **Centshot** (`lib/brand.ts`, domain centshot.ai) in the **Pop editorial** identity:
  - Colours: ink #0f0f0f, panel #1a1a1a, primary cobalt #3d63ff, link #8ea6ff, money-only mint #7df0a0, cyan #5cd6e0.
  - Square corners and a big grotesk display face.
  - Motion tokens `--animate-print/resolve/pop/caret` on `--ease-editorial`.
- **Shipped surfaces:**
  - **Home** (`app/(site)/page.tsx`): hero with an anonymous prompt box; a `HeroDemo` loop (a prompt types itself, four real images resolve, the receipt prints); "Same image, elsewhere" comparison; a tabbed gallery; modes; plans; developer fork.
  - **Pricing** and **Models**.
  - **Studio** (batches, receipts, honest progress).
  - **Library, developers, settings, billing**.
  - **Anonymous use:** 4 images a day, then a 100-image signup bonus.
- **Modes** (`lib/pricing/config.ts`): Draft (INT8, 20 steps, $0.0009), Fast (INT8, 30 steps, $0.0014), Max (fp16, 30 steps, $0.0019). Plans are $8, $20 and $60. Credits run on a ledger with refunds. Market prices are sourced and dated (`lib/pricing/market.ts`).
- **Showcase pipeline:**
  - Scripts: `scripts/showcase/prompts.json`, `render.mts` and `candidates.mts`.
  - Manifest: `lib/showcase/manifest.json`, read by `lib/showcase/index.ts`.
  - Content: 142 curated 1:1 stills plus a 4-image hero batch, rendered 2026-10-14 on the fixed INT8 engine. They sit in `web/public/showcase/` (11 MB **in git**, which has to move to R2, section 17.9).
  - Guards: `tests/showcase.test.ts` (fictional-people rule, prices match modes, files exist).

### 1.3 Hard constraints the backend imposes today

| Constraint | Today | Consequence |
|---|---|---|
| Output size | 1024x1024 engines only | Wide and vertical media need new engine profiles (M1) |
| Live progress | Step counts only, no previews | Live denoise previews need a backend change (M1) |
| Editing | No VAE encoder | Upscale needs one (M1) |
| Capacity | One warm GPU per model family, one generation at a time | Real queues, shown honestly |
| Image storage | Generated images are base64 data URLs in Postgres; showcase files are in git | R2 object storage (M0) |
| Engine availability | Hardcoded per app | The UI never offers an engine that will fail |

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
- **Every frame of marketing media comes from a model we sell, through the serving engines.** Production scripts drive the TensorRT engines through `inference/` code, never diffusers. Post-processing is disclosed, and media is never passed off as something it isn't (section 18.8).
- **No quantized engine reaches serving without passing the adherence gate,** wide profiles included.

---

## 2. Locked decisions

These were decided with the founder. Do not re-litigate them. Build on them.

| # | Decision | Implication |
|---|---|---|
| 1 | **Audiences:** creators (primary), developers who also want a studio, teams and enterprise | One brand, three paths. Homepage and first-visit experience are for creators. Developers get `/api`, enterprise gets `/enterprise`. |
| 2 | **Headline promise: cheapest per image** | Every surface has to make cheapness felt and provable. "Cheapest" is a comparative claim, so it must be substantiated (section 11.3). |
| 3 | **Full rebrand** including the name | Done: **Centshot**, Pop editorial identity. The name still lives only in `lib/brand.ts`. |
| 4 | **Scope:** marketing site, console/dashboard, playground/studio | Docs content is out of scope. Restyle the docs entry pages and the Scalar theme to the new tokens so they do not look like another product. |
| 5 | **Pricing: hybrid** | Creators get subscription plans with monthly credits. API users get pay-as-you-go priced per image. Enterprise gets contact sales with committed volume. **One credit/dollar ledger underneath.** |
| 6 | **Free hook: no-signup playground** | Anyone can generate from the homepage with no account. Signup unlocks more. Needs abuse protection and claim-on-signup. |
| 7 | **Ambition: target state, phased** | Design the full product. Mark backend dependencies. The UI degrades gracefully behind capability flags. |
| 8 | **Technical surface: translate, then reveal** | Creators choose plain modes (for example Draft / Fast / Max) with price and seconds per image. A "details" drawer reveals precision, latency breakdown, quality score and VRAM. Developer and enterprise pages show the full numbers. |
| 9 | **Licensing: commercial-safe only** | Sell only commercially licensed models: SDXL (CreativeML OpenRAIL++-M), FLUX.1-schnell (Apache-2.0), Qwen-Image **1.0** (Apache-2.0). **FLUX.2-dev (FLUX Non-Commercial) stays off sale** until a BFL commercial licence exists. Every model shows a commercial-use badge and its licence. Third-party tools used in media production must be commercial-safe too (section 18.7). |
| 10 | **Studio target state:** text-to-image, batch and variations, image editing (img2img, inpaint/outpaint, upscale, background removal), custom styles (LoRA training from uploads), video | Most of this needs backend work. Phase it (section 14). |
| 11 | **Aesthetic: playful creator energy, staged like cinema** | Revised 2026-10-16: **BFL cinema up top, Higgsfield feed below.** Heroes and storytelling sections are cinematic and restrained (big media, slow eases, lots of black). The living feed lower down is dense and abundant, because "cheap means more tries". The energy comes from the media and the receipts, not from loud UI. |
| 12 | **Brand resolution: playful with receipts** | One playful brand everywhere. Honesty is part of the personality: every image gets a fun, legible **receipt** (cost, seconds, savings vs market). Cheapness is shown, not claimed. No split brand. |
| 13 | **Conversion: aggressive growth, but truthful** | Promo bars, countdowns, "most popular" badges, annual-default toggles, referral credits, signup bonuses and scarcity are all allowed. **Every number is real**: countdowns end when stated, strikethroughs show a price actually charged, any "unlimited" shows its fair-use limit on the same screen. |
| 14 | **Community:** public explore feed (opt-in) | Remix, profiles and contests are not in scope yet. Design the feed so they can be added later without a redesign. |
| 15 | **Content policy: SFW, moderated** | Prompt and output safety filters, NSFW blocked, a report button on public content, and a moderation state on every public item |
| 16 | **Market and device: global, desktop-first** | USD, English. Serious creation happens on desktop. Mobile is fully responsive and polished, but secondary. |
| 17 | **Executor:** you, Claude Code, in this repo | Implementation-ready. Keep the stack unless section 13 or 17 says otherwise. |
| 18 | **Motion media comes from our own image models** (2026-10-16) | No video model in this pass. Motion is made from SDXL and FLUX.1-schnell outputs: real denoise-step captures ("Resolve" clips), latent morph loops and depth-parallax camera moves (section 18.4). A sellable video model stays P3+. |
| 19 | **Signature moment: noise to image, receipt prints** | A full-bleed wide shot resolves from pure noise through the engine's real denoise steps at real speed. A timer and price accrue as it forms, and the receipt prints when it lands. The studio repeats it live (decision 22). Spec in section 17.4. |
| 20 | **FLUX.1-schnell goes on sale** as a fourth mode | Working name "Sharp" **[ASK: name and price, section 16]**. The showcase uses it for what SDXL can't do: legible short text, hands, skin. |
| 21 | **Wide and vertical engine profiles** | Build 21:9 (1536x640), 16:9 (1344x768) and 9:16 (768x1344) for SDXL INT8 and SDXL fp16. They are real product aspect ratios, gated like any engine, so wide showcase stills stay reproducible through `/v1`. One dynamic SDXL engine serves every shape. **FLUX stays square** (decided 2026-10-16): its engines are pinned to one resolution each (24 GB per shape), so serving more shapes means a cold load whenever Sharp changes shape. |
| 22 | **Live denoise previews in the studio** | The backend streams small real previews (TAESD) during generation. Never a fake progress animation. |
| 23 | **Upscale is our own product feature** | SDXL tiled img2img at 2x, low denoise strength, priced and receipted. Hero media uses it, and its receipt shows both steps' costs. Pulls the planned P3 upscale forward. |
| 24 | **Art direction: range, unified by grade** | Wide subject range under one house light-and-colour language, "the Centshot grade" (section 18.2) |
| 25 | **Identity stays Pop editorial, plus cinema** | Same tokens and type. Add true-black stage sections, frame and viewfinder devices, glow treatments on media and a motion token scale. No palette reopening. |
| 26 | **Motion tech: video + Motion + a few shaders** | Pre-rendered AV1 and H.264 video with posters, the Motion library (motion.dev) for UI motion, and at most three WebGL2 moments. Native scrolling; no scroll-jacking and no smooth-scroll library. |
| 27 | **Media hosting: Cloudflare R2 at media.centshot.ai** | Free egress for video-heavy pages. It also becomes the object store for user images (the old P0 dependency). |
| 28 | **Media surfaces in this pass:** home, studio, pricing and models, social and OG cards | Explore and other pages adopt the components later |
| 29 | **Adaptive delivery** | Small muted loops play on phones. Posters only under Save-Data, reduced motion or slow connections. Only on-screen media plays. The LCP element is always a poster image. |
| 30 | **Silent everywhere** | No audio tracks, no unmute controls, no UI sounds |
| 31 | **GPU budget for this pass: $50; two founder gates** | Shot list approval before any shot is rendered, and selects approval before anything ships (section 18.10). Log spend as you go. |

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
- **Motion:** a defined motion scale (durations, easings, springs) with purpose: feedback (generate, success, price tick), continuity (image expanding from grid to detail), delight (receipt print-out, savings counter). Everything collapses under reduced motion. **The full system is section 17.**
- **Imagery:** the marketing imagery is **real outputs from our own sellable models**. Every showcased image carries its model, mode and actual cost, so the hero itself becomes a receipt. No stock imagery, no outputs from models we don't sell. Motion media follows the same rule, and its receipt counts every frame. **Art direction, prompts and production are section 18.**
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

Two registers, in this order: **cinema** (stage, proof, story), then **abundance** (the feed). The page reads as one film that ends in a busy, happy feed. Motion specs are in section 17; media assets are in section 18.

1. **The stage (hero).**
   - **Wide (1280 and up):** a full-bleed 21:9 "Resolve" (section 17.4) of the current hero shot, on true black, inside a thin viewfinder frame. The headline and the anonymous prompt box sit in the shot's left safe zone (section 18.2).
   - **Phones:** the same shot's 9:16 version, with the headline in its top safe zone.
   - **Cycling:** the stage cycles through 4 hero shots. For each one, the prompt box types that shot's real prompt while the shot resolves, so "this is the prompt, this is what it made, this is what it cost" reads in one glance.
   - **Generating:** pressing Generate turns the stage into the visitor's own live Resolve, with real previews streamed from the GPU (decision 22). It runs at the stage's size, then their batch lands in a 2x2 grid with receipts and the "Keep these" signup nudge.
   - **Reduced motion and Save-Data:** the final frame plus a static receipt.
2. **Price proof strip:** "Same image, elsewhere" (exists). Numbers roll up once when they enter the viewport. Our price lands last, in the money colour.
3. **"How it's cheaper", a pinned scroll story** (section 17.5). Four chapters on a sticky stage, driven by native scroll progress:
   1. Same models: model badges and licences.
   2. Smarter engines: the hero's real denoise frames as a filmstrip, and "INT8 with SmoothQuant, 1.37x faster than fp16, measured".
   3. Same quality: a compare slider between Fast and Max at the same seed, with the gate's measured CLIP numbers.
   4. Cheaper GPUs: cost per 1,000 images, sourced.

   Each chapter links to its evidence (`/benchmarks`, the research docs).
4. **Modes:** the same prompt in Draft, Fast, Sharp and Max (section 18.5 C). Hovering or tabbing switches the stage image with a noise-reveal. Each mode shows its receipt, and the price difference is the point.
5. **The living feed:** a dense masonry of real outputs in mixed aspect ratios, with tabs: Products & ads, Photoreal, Thumbnails & social, and Motion.
   - **Motion in the feed:** morph loops play while on screen, within the concurrency cap (section 17.7). Stills get a subtle depth-parallax response to the cursor on desktop.
   - **Tiles:** every tile carries its receipt chip; hover shows the prompt and "Make this".
   - **Scale:** at least 36 tiles visible before "See more".
6. **What a dollar makes:** a slow horizontal river of real thumbnails (CSS, pausable) under a counter, "$1 = 714 Fast images". All arithmetic comes from `lib/pricing/config.ts`.
7. **Plans teaser, developer and enterprise forks, trust strip, footer** (as before). The footer carries the global "Pause motion" control (section 17.6).

### 8.2 Studio `/studio` (the product)

**Desktop layout (1440 and up):** a left rail with mode/model, settings and styles; a centre canvas with the output grid (batch of 4 by default) and an infinite session history scrolling up; a bottom-docked prompt bar (multi-line, with a history menu, "enhance prompt" **[backend: optional LLM]** and an attached-image slot for img2img); a right drawer (collapsible) with the selected image's receipt, details, variations and actions.

**Mode selector (translate, then reveal):**
- Creator-facing modes such as **Draft** (cheapest, fastest, lower step count on the most quantised engine), **Fast** (quantised engine, default steps) and **Max** (reference precision, highest quality, highest price). The mapping from mode to `variantId` and steps lives in **config**, not code, and is derived from the catalog.
- Each chip shows price per image and typical seconds, both measured. The details drawer shows the underlying engine, precision, quality score vs reference and conditions.
- Modes from models that aren't servable right now render disabled with the reason ("warming up", "coming soon"), never as a failure waiting to happen.

**Controls:** model, mode, batch size (1/2/4/8, with the price updating live), aspect ratio (disabled options say "coming soon" until the engines support them), seed (lock or random), guidance and steps under "Advanced", negative prompt under "Advanced", style (custom LoRA, gated).

**Generate button:** always shows the total price ("Generate 4 · $0.008", or "4 of 10 free left" when anonymous). Out of credits turns it into a contextual top-up action.

**Queue and progress:** queued shows position and a measured ETA ("#3 in line · about 9s"). Running shows **live denoise previews** (decision 22):
- each tile resolves from noise as real previews stream in (blurred up from 128px, sharpening as steps advance), with a step counter ("12/30") and an elapsed timer;
- on completion the full image noise-reveals over the last preview (section 17.3) and the receipt prints;
- the batch total ticks up per image.

Where previews are unavailable (capability flag off), fall back to the honest state with elapsed time. Paid plans show "Priority" when they actually skip the line **[backend: priority queue]**. Never show a fake progress bar.

**Continuity:** opening an image is a shared-element transition from its grid tile to the detail view (Motion `layoutId`, the `layout` spring in section 17.2), and Esc reverses it. The session history keeps its scroll position.

**Empty state:** a muted, real-speed Resolve loop (section 18.5 H) with three prompt starters. Clicking a starter fills the prompt bar.

**Aspect ratio picker:** 1:1, 16:9, 21:9 and 9:16, enabled per mode when the wide engines are live (capability flag). The tile placeholders take the chosen shape before generation, so nothing shifts.

**Per-image actions:** download (PNG, plus WebP for web), variations (same prompt, new seeds), **Upscale 2x** with its price on the button ("Upscale 2x · $0.00xx") and tile-by-tile honest progress **[backend, M1]**, edit **[backend]**, use as reference **[backend: img2img]**, publish to Explore, copy prompt, **copy as code** (cURL, Python, JS, OpenAI SDK, generated from the exact settings), delete.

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
- **Media (this pass):** each model page opens on a reel: a morph loop made by that model (section 18.5 F), then six stills that show what it's best at, chosen from the production set. FLUX.1-schnell's page has a typography strip (section 18.5 D), because legible text is the reason to pick it. The mode comparison uses the section 18.5 C renders. Model cards on `/models` play their loop on hover (desktop) and show their poster otherwise.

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
- **Media (this pass):** each plan card shows what its credit buys as a quantity: a faint wall of real thumbnails behind the card, sized in proportion to the plan's Fast images. The number ("$20 = 17,857 Fast images") rolls up once on view, and every figure is computed from config. The plan recommender's slider grows a live thumbnail wall as volume rises (capped, cheap to render: CSS grid of posters, no video).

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
- **Performance:** on the home page, LCP under 2.0s, CLS under 0.05 and INP under 200ms on a mid-range laptop over 4G, with the motion pass included. The LCP element is a poster image, never a video. Studio interactions give feedback in under 100ms. Images come from the CDN in responsive sizes and modern formats, lazy below the fold. The marketing JavaScript and media byte budgets are in section 17.8 and are enforced by a test, not by good intentions.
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
| Object storage plus CDN: **Cloudflare R2 at media.centshot.ai** (decided 2026-10-16) | Media pass first, then user images, explore, sharing | M0 |
| Wide and vertical engine profiles (SDXL INT8 and fp16), each through the adherence gate. FLUX stays 1024x1024 (decision 21). | Aspect ratios, cinematic media | M1 |
| FLUX.1-schnell on sale (mode, pricing, dispatch to the FLUX app) | Sharp mode, typography media | M1 |
| Step previews (TAESD for SDXL, TAEF1 for FLUX) streamed as events | Live studio, live home generation | M1 |
| VAE encoder engine plus tiled img2img (Upscale 2x) | Upscale feature, hero media | M1 |
| Media production functions on Modal (`serverless/modal_media.py`): stills, denoise capture, morphs, depth maps | Section 18 | M2 |
| `/variants` reports `available`, sizes and features | Capability flags, no failing engines | P0 |
| Batch generation (n images per job) | Batches of 4, variations | P1 |
| Prompt and output safety classifiers | Moderation | P1 (before Explore is public) |
| Queue position and ETA reporting; priority lanes | Honest waiting; paid priority | P1 / P2 |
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

### M: Media and motion (current phase, added 2026-10-16)

Sections 17 and 18 are the spec. Work through M0 to M5 in order. Infrastructure (M0, M1) does not wait for the shot list, because it builds product features the founder has already approved. **No shot is rendered before the shot list is approved (M2).**

- **M0, foundations:**
  - R2 bucket, media.centshot.ai, and an upload script with content-hashed immutable paths.
  - Manifest v2 (section 18.9) and the motion tokens and `lib/motion.ts` (section 17.2).
  - The media components (`MotionMedia`, `Resolve`, `NoiseReveal`, `Parallax`, `CompareSlider`, `Feed`, `ScrollStory`), with a showcase route that renders every component in every state, including reduced motion, Save-Data and poster-only.
  - Move the existing showcase out of git into R2.
- **M1, backend:**
  - Wide and vertical profiles for SDXL INT8 and SDXL fp16, gated (FLUX stays square, decision 21).
  - FLUX.1-schnell on sale.
  - Step previews streaming.
  - VAE encoder and Upscale 2x.

  Each lands behind a capability flag, with measured latency and price.
- **M2, shot list gate:** turn section 18.5 into `docs/media/shot-list.md`. The agent may refine prompts, but must say which ones changed and why. Run the **prompt lab** (section 18.6) on at most 3 shots to prove the grade. **Stop for the founder's approval.**
- **M3, production:**
  - Render candidates, contact sheets and curation (section 18.10).
  - **Stop for the founder's selects.**
  - Encode, upload, manifest.
- **M4, surfaces:** home, studio, pricing and models, social and OG, per sections 8 and 17.
- **M5, verification:**
  - Every surface at 1440, 1280, 1024, 768 and 390 in Chromium and WebKit (Safari plays AV1 only on recent hardware).
  - Reduced motion, Save-Data, throttled 4G with LCP, CLS and INP measured.
  - The pause control and keyboard paths.
  - The flash check (section 17.6).

**Accept when:**
- Every media item on the site traces to a manifest record (model, mode, engine, seeds, prompts, frames, cost, post-processing), and its receipt shows exactly that.
- Home LCP is under 2.0s on throttled 4G with the hero poster as the LCP element.
- No surface exceeds its byte budget.
- Reduced motion and Save-Data render complete, attractive pages with no autoplay.
- Every quantized engine on sale passed the gate at every served shape.
- Total GPU spend for the pass is at or under $50, logged.
- Lint, typecheck, test and build are green.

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
15. **FLUX.1-schnell mode name and price.** Working name "Sharp". Measure its total GPU time per image on the L40S first; draft at the Max price ($0.0019) if cost allows. The market reference is $0.003 (Replicate and fal, `lib/pricing/market.ts`). Note that FLUX needs its own warm GPU, which raises idle cost (`docs/pricing-draft.md`).
16. **Upscale 2x price,** from measured GPU time.
17. **R2 setup (founder action):** Cloudflare account, bucket, API token for uploads, and the `media` CNAME on centshot.ai.
18. **Shot list approval** (M2) and **selects approval** (M3).
19. Whether the hero cycle may include fictional people (default: yes, one of four shots).

---

## 17. The motion system (added 2026-10-16)

The bar: a visitor who has seen Black Forest Labs and Higgsfield this week should find Centshot at least as alive, and more coherent. Coherence comes from one idea used everywhere: **an image is something that resolves out of noise, and it always arrives with its receipt.**

### 17.1 Principles

1. **One idiom.** Media arrives by resolving out of noise (17.3), echoing what the engine does. No slides, wipes, flips or zooms as entrance effects. Supporting motion (UI, text, counters) is quiet: fades, short rises and number rolls.
2. **Cinema up top, abundance below** (decision 11). In stage sections, one thing moves at a time, slowly. In the feed, many things move, each small.
3. **Motion is evidence.** The most important motion on the site (Resolve, live previews, the filmstrip, counters) shows real engine behaviour at real speed. Decoration never imitates a measurement.
4. **Transform and opacity only.** Layout changes go through Motion's layout animations. Never animate width, height, top or left directly.
5. **Once, not on every pass.** Entrances play the first time something enters the viewport, not again on scroll-back. Loops are the only repeating motion.
6. **Every motion has a still state** that is a complete, beautiful design (reduced motion, Save-Data, print, screenshots). Design the still state first.

### 17.2 Tokens

Add to `app/globals.css` beside the existing `--ease-editorial` and `--animate-*` tokens, and mirror them in `lib/motion.ts` for Motion. `tests/design-system.test.ts` guards that components use the tokens rather than literal durations, easings or springs.

| Token | Value | Use |
|---|---|---|
| `--duration-instant` | 90ms | Press feedback, toggles |
| `--duration-fast` | 160ms | Hover, chips, tooltips |
| `--duration-base` | 240ms | Entrances of UI, panels |
| `--duration-slow` | 420ms | Section entrances, receipt print |
| `--duration-cinematic` | 900ms | Media reveals, stage changes |
| `--duration-epic` | 1600ms | Stage crossfades between hero shots |
| `--ease-editorial` (exists) | cubic-bezier(0.2, 0.8, 0.2, 1) | Default out-ease |
| `--ease-cinema` | cubic-bezier(0.65, 0, 0.35, 1) | Stage and media transitions (in-out) |
| `--ease-exit` | cubic-bezier(0.4, 0, 1, 1) | Things leaving |
| `--stagger-grid` | 45ms | Grid items, capped at 8 then batched |
| `--stagger-list` | 80ms | Text lines, list items |

Springs in `lib/motion.ts`:
- `ui`: stiffness 520, damping 38 (buttons, toggles);
- `layout`: stiffness 380, damping 34 (grid to detail);
- `gentle`: stiffness 200, damping 30 (cards settling).

Distances: rise entrances move 12px, never more than 24px.

### 17.3 The transition idiom: NoiseReveal

`components/media/NoiseReveal.tsx`: an image or video frame appears through a dissolving field of noise. It's like a diffusion step in reverse: coarse noise first, finer as it resolves.

- **Implementation:**
  - A WebGL2 fragment shader thresholds animated value noise (two octaves) against progress, with a soft edge (smoothstep width 0.08).
  - About 60 lines of GLSL, with no library: a raw WebGL2 context. `three.js` is not allowed.
  - Duration `--duration-cinematic`, easing `--ease-cinema`.
- **Fallback:** a CSS mask animating a pre-rendered noise PNG, for no WebGL2, context loss, or more than 6 simultaneous reveals.
- **Reduced motion:** instant.
- **Used for:** feed tiles entering, studio results landing, mode switches on the home modes section, and stage changes between hero shots.

### 17.4 The signature: Resolve

`components/media/Resolve.tsx`, the brand's signature moment (decision 19).

- **Media:** a "Resolve clip" (section 18.4.1): every real denoise step of one generation, decoded to frames and timed to the engine's measured per-step time. It plays at **real speed**. A Fast 1536x640 image is about 2 seconds from noise to image, and that speed is the point.
- **Timeline (one cycle):**
  1. Hold pure noise for 600ms while the prompt finishes typing in the prompt box.
  2. The clip plays at real speed.
  3. The ticker counts real elapsed time in tabular mono ("0.00s" up to the measured total, for example "1.98s").
  4. A price counter accrues in step with elapsed time and lands exactly on the mode price ("$0.0014"). Cost scales with GPU time, so the accrual is honest; the final number is the actual price.
  5. On the last frame, the receipt prints (`--animate-print`): mode, model, seconds, price, and the saving vs the sourced market price.
  6. Hold 4.5s with a slow 1.03 push-in on the final frame (transform only).
  7. Crossfade to the next hero shot (`--duration-epic`, `--ease-cinema`).
- **Captions:** the ticker and receipt are live DOM, not burned into the video, so they stay crisp, translatable and accessible. The `aria-live` text once per cycle: "Generated in 1.98 seconds for $0.0014."
- **Still state:** the final frame plus the printed receipt (reduced motion, Save-Data, poster-only).
- **Live variant:** on the home stage and in the studio, the same component renders a visitor's own generation from streamed previews (decision 22) instead of a clip, with the same ticker, accrual and print.

### 17.5 The scroll story

`components/marketing/ScrollStory.tsx`: a sticky stage (`position: sticky`) inside a tall section (about 320vh on desktop). Chapter progress comes from Motion's `useScroll` on native scroll: no scroll-jacking and no smooth-scroll library.

- **Chapters cross-dissolve on the stage.** Text enters with `--stagger-list`.
- **The filmstrip chapter** scrubs the hero Resolve's real frames by scroll progress. That's legitimate scrubbing, because the frames are discrete evidence, not a video being hijacked.
- **The compare slider chapter** is interactive: drag or arrow keys, with an accessible `role="slider"`.
- **On phones**, chapters stack vertically with no sticking, each with its media inline.

### 17.6 Accessibility

- **Reduced motion:** no autoplay, no parallax, no shader reveals (instant), Resolve shows its still state, and counters render their final values. Keep the global reduced-motion block (`0.01ms`).
- **Pause, stop, hide (WCAG 2.2.2):** a global **"Pause motion"** toggle, in the footer and as a small control on the hero stage.
  - It pauses every loop and freezes Resolve on its still state.
  - It's keyboard reachable and announces its state.
  - It persists in `localStorage` (try/catch; motion is on by default).
- **Flashes (WCAG 2.3.1):** no clip may contain more than 3 large-area luminance flashes per second.
  - The production pipeline runs a flash check on every encoded clip: frame-to-frame mean luminance in a 341x256-equivalent area, rejecting any clip with more than 3 swings of more than 10% luminance within one second.
  - Early noise frames are high-frequency, not luminance flashes, but the check still has to pass on them.
- **Semantics:**
  - Decorative loops are `aria-hidden` with no tab stop.
  - Meaningful media (Resolve, compare pairs, typography samples) has text alternatives built from the manifest (prompt-derived alt plus the receipt).
  - Feed tiles are links with names: "Make this: [prompt]".
- **Focus:** shared-element transitions move focus to the detail view and back, and Esc closes.

### 17.7 Playback orchestration

`components/media/MotionMedia.tsx` is the only way video appears on the site.

- **Poster first:** a responsive `<picture>` (AVIF, then WebP) is always rendered and sized by aspect ratio. Video mounts over it only when allowed, then fades in on its first `playing` event. No layout shift, ever.
- **Allowed to play when:**
  - in the viewport (an IntersectionObserver at 35% visibility);
  - the tab is visible;
  - not reduced-motion, not Save-Data;
  - `navigator.connection.effectiveType` is not `2g` or `slow-2g`;
  - "Pause motion" is off;
  - and a concurrency slot is free.
- **Concurrency:** a small registry allows **4 simultaneous players on desktop, 2 on phones**, ranked by visible area. The stage always wins. Players beyond the cap show their poster and swap in as others leave.
- **Sources:**
  - AV1 first (`type='video/mp4; codecs="av01.0.08M.08"'`), H.264 second (`type='video/mp4; codecs="avc1.640028"'`).
  - Rendition by rendered width: 720p up to 800 CSS px, 1080p above, 1440p for the 21:9 stage on 1600px and wider screens.
  - `muted playsinline loop preload="none"`, with `preload="metadata"` only for the stage.
- **Starting:** no video starts before the window `load` event plus one idle callback, so the LCP poster always wins.

### 17.8 Budgets (enforced)

A test (`tests/media-budget.test.ts`) reads the manifest and each surface's media list and fails the build if a budget is exceeded. A Playwright check measures LCP, CLS and INP on throttled 4G in M5.

| Item | Budget |
|---|---|
| Home LCP poster (1920w AVIF, `fetchpriority="high"`, preloaded) | 140 KB |
| Stage Resolve clip, desktop AV1 1440p | 2.5 MB |
| Stage Resolve clip, phone AV1 720p | 900 KB |
| Feed loop (4s, AV1 720p) | 350 KB |
| Feed poster (AVIF 640w) | 45 KB |
| Media transferred in the first two viewports | 6 MB desktop, 2.5 MB phone |
| Marketing JavaScript, gzip, initial | 110 KB, including Motion via `LazyMotion` with `domAnimation` |
| WebGL modules (NoiseReveal, Parallax) | 12 KB gzip combined, loaded after idle |

### 17.9 Hosting and delivery

- **Bucket and paths:** Cloudflare R2 bucket `centshot-media`, served at `https://media.centshot.ai`. Content-hashed immutable paths: `/m/<item-id>/<sha8>/<rendition>.<ext>`.
- **Headers:** `Cache-Control: public, max-age=31536000, immutable`, plus CORS for `https://centshot.ai` (the WebGL textures need it).
- **Upload:** `scripts/media/upload.mjs` (S3 API) uploads whatever the manifest lists, skips what is already present by hash, and never deletes. Removal is a separate, explicit command.
- **Moving existing files:** the existing `web/public/showcase/` moves to R2 in M0, and the repo stops carrying media.
- **Images on Vercel:** posters are pre-rendered responsive files served directly (`srcset`), so Vercel image optimisation is not used for media. Add `media.centshot.ai` to `next.config.ts` `images.remotePatterns` for any `next/image` use, plus `<link rel="preconnect">` on pages with media.

### 17.10 Component map

| Component | Where |
|---|---|
| `MotionMedia` | Every video on the site |
| `Resolve` | Home stage, studio results, studio empty state, social cuts (rendered offline) |
| `NoiseReveal` | Feed tiles, studio landing images, modes switcher, stage changes |
| `Parallax` (WebGL2 depth displacement from a 16-bit PNG depth map, pointer-driven, at most 1.5% shift, desktop only) | Hero posters, feed stills on hover |
| `CompareSlider` | Scroll story chapter 3, models page mode comparison |
| `Feed` (masonry with aspect boxes from the manifest; no JS layout measurement) | Home feed, models pages |
| `ScrollStory` | Home "How it's cheaper" |
| `Counter` (tabular numerals, rolls once on view) | Proof strip, pricing, "what a dollar makes" |

---

## 18. Media production bible (added 2026-10-16; revised 2026-10-27: five creative lines)

This section is the plan for every pixel of media on the site: the idea, the lines, the look, the prompt grammar, the techniques, the **shot list with every prompt to run on the GPU**, the rules that keep it truthful, and the budget. `web/scripts/media/shots.json` is the shot list, and `docs/media/shot-list.md` is generated from it for the founder's approval. Do not render a shot before that approval.

**What changed on 2026-10-27.** The first pass (gate 2, 2026-10-17) proved the models with generic subjects: lighthouses, perfume, ramen. A first revision the same day built the whole site on public-domain icons; the founder then asked for **a mix of creative lines, with the icons one of them**, and for no original-against-ours feature on the site. The decisions, from five rounds of questions on 2026-10-27:

| Question | Decision |
|---|---|
| The idea | Deadpan absurd images, built to entertain and to sell: one house grade, five creative lines (18.1). |
| The lines | Icons, impossible products, animals with jobs, miniature worlds, food as something else. |
| The icon share | About a quarter of the site. The other four lines carry the rest. |
| The look | One house grade for every line (18.2): the site feels authored while the subjects vary. |
| Icons: whose faces | Public-domain icons only: famous artworks and long-dead historical figures. No living people, no celebrities, no studio characters. |
| How a real image is used | For icons, as research, rebuilt in words. Text-to-image only, so "Make this" reproduces every frame. |
| Originals | Not shown on the site. A real source image is research, recorded in `icons.json`; the site shows only what our models made. |
| The punchline | The image plus its prompt, written to read as the caption. No UI change for it. |
| Use cases | Every image is also something a paying customer makes (an ad, a product shot, a portrait, a poster, a menu). |
| Guardrails | No religious figures; no tyrants or atrocities; never about a death; nothing sexual or demeaning. |
| Order | A lab for every line before the shot list (done: docs/media/reimagined/lab.md), then gate 1, then renders, then gate 2. |
| Scale | About 40 shots plus loops, a $50 cap for the pass. The 142 first-pass stills are retired. |

### 18.1 What we are making: five lines, one grade

**Deadpan absurd images: something impossible, or someone in the wrong place, shot completely straight.** Each line is a different way into the same joke, and each shows a different thing customers make.

| Line | The joke | Examples | Customer use case | Share |
|---|---|---|---|---|
| **Icons** | A public-domain icon in an unrelated modern scene | Napoleon on an e-scooter, The Thinker in a laundromat, the Mona Lisa at a drive-thru | Ads, portraits, posters | about a quarter |
| **Impossible products** | An everyday product made of the wrong material | A perfume bottle carved from glacier ice, a sneaker made of cloud, a chair of cobalt jelly | Product shots and ads | about a quarter |
| **Animals with jobs** | An animal doing a human job, dead serious | A corgi airline pilot, an owl accountant, a capybara pulling espresso shots | Social posts, mascots, thumbnails | about a quarter |
| **Miniature worlds** | A tiny world on or in something everyday | A ski resort on a croissant, a harbour in a teacup, a tilt-shift village | Editorial, social, desktop art | about a sixth |
| **Food as something else** | Food built into a landscape or a city | A sushi skyline, a pancake mountain range, a cake that changes flavour | Menus, food ads, posters | about a tenth |

- **Why it works.** A thing in the wrong place stops the scroll; the deadpan grade makes it look expensive; a visitor who laughs taps "Make this", and the studio opens with the exact prompt. Variety across lines shows range; one grade keeps it one brand.
- **Every image is also a use case.** The ice perfume is a product shot, the corgi pilot is a social post, the sushi skyline is a menu poster. The joke entertains; the format shows what the tool is for.
- **Text-to-image only.** Nothing on the site was made from an input image: the studio sells no image-to-image for stills, and the showcase never shows what a visitor cannot do. For icons, a real image is research: we study it and name its cues in the prompt.
- **Lines mix on every surface** (18.15): no surface is one line, so a visitor sees the range wherever they land.
- **What the site gets:**
  - a cinematic stage of four wide scenes, one per line SDXL draws wide (A);
  - honest comparisons (B, C) where the image is constant and only the mode changes;
  - a FLUX typography showcase of posters and packaging (D);
  - a feed of 22 images in mixed aspects, four per mode for the model rows (E);
  - motion loops (F), Resolve clips (A, H), and social and OG cuts (K);
  - video clips once the Wan modes are live (18.16).

### 18.2 The Centshot grade

Every prompt carries this house look unless the shot list says otherwise, in every line. **It is the straight man of every joke**: the more seriously an absurd image is shot, the funnier it is, and the more premium the product looks.

- **Light:** one motivated key light (window, rim, practical, sun, spotlight), hard or soft. No flat, even lighting.
- **Blacks:** deep, true blacks with detail kept in the midtones. The site's ink #0f0f0f should feel continuous with the frame's shadows.
- **Colour:** a neutral or warm-neutral base with **one saturated accent per frame**, either cobalt (the brand primary, an electric blue) or mint (the money colour). A subject's own colours count as true colours (a fox's red fur, a strawberry, Mansa Musa's gold), never alongside a second invented accent.
- **Lens language:** 35mm and 50mm for scenes, 85mm for portraits, macro and tilt-shift for miniatures and products, "anamorphic wide" for 21:9. Shallow depth of field when there is a hero object.
- **Texture:** fine 35mm grain allowed. No HDR halos, no oversharpening, no lens-flare cliches. **No cartoon or painterly styles**, except where an icon is a painted figure SDXL can only draw as one (The Scream, 18.13).
- **Safe zones:** they are part of the composition.
  - 21:9 and 16:9 stage shots keep the **left 40%** calm and dark for the headline and prompt box, with the subject on the right third.
  - 9:16 stage shots keep the **top 45%** calm, with the subject in the lower third.
  - Feed shots centre their subject with breathing room for the receipt chip at the bottom left.
- **People:** either fictional, and the prompt says "fictional", **or a cleared icon (18.13), named in the prompt**. Nobody else: no living or recently dead person, no celebrity, no resemblance to a real person outside the icon line. Natural skin, no beauty-filter look. Generated text names only fictional brands.
- **Animals:** real animals, real proportions, in costume or uniform; never anthropomorphised into cartoons. The prompt names the job without a person word ("a capybara in a tiny apron pulling an espresso shot", not "a capybara barista"), so the people rule reads it right.

### 18.3 Prompt grammar per model

**Which model draws which image** (measured over three lab rounds, docs/media/reimagined/lab.md):

- **Draft, Fast and Max draw the same picture at the same seed.** What an image can be depends on the model family, not on the mode.
- **SDXL (Draft, Fast, Max) draws a subject in a scene:** an icon in costume (Lincoln, Napoleon, Beethoven, The Thinker, Cleopatra), an animal at work (the corgi pilot, the capybara, the owl), a product made of a wrong material (the ice bottle, the cloud sneaker, the jelly chair), a tilt-shift miniature scene.
- **SDXL loses the transformation when the joke is a relation between two things:** the prop that makes an icon gag (the earbud, the coupon), a world on or in an object (the croissant, the teacup, the keyboard), food built into something else (sushi into a skyline). It draws one of the two things and drops the other, or paints the scene onto the object. **Those go to Sharp (FLUX).**
- **Sharp is square only (decision 21)**, so every wide or tall shot is an SDXL subject-in-a-scene image.

**By line:**

- **Icons:** name it, then two or three visual cues from `icons.json` ("Napoleon Bonaparte in his black bicorne hat and dark military coat"). A painted person is a person ("a real woman dressed and posed exactly like the Mona Lisa"); a sculpture is a statue ("Rodin's bronze statue The Thinker"). Lead with the scene when the icon would swallow it. Dress the scene for the guardrails.
- **Impossible products:** the product, then its one impossible material, then how it behaves ("a perfume bottle carved from clear glacier ice, meltwater beading down its sides"). One material per product. Lit and framed like a real ad.
- **Animals with jobs:** the animal, then the uniform, then the task, in a real workplace ("a corgi airline pilot in a captain's hat and white shirt with epaulettes, at the controls in a dark cockpit"). No person words (18.2). Props that need to be on the animal (the owl's glasses) are not asked of SDXL.
- **Miniature worlds:** for SDXL, "a tilt-shift miniature [place]" alone, which it draws well; for Sharp, "a miniature [place] on/inside [object]", which only Sharp keeps.
- **Food as something else:** Sharp only: "[a landscape or city] made of [food]", one food per frame. SDXL drew a pattern of food or a real landscape in every lab candidate.
- **Every line:** the prompt is the caption. Each tile shows its prompt, so write it to be read: the subject and the twist first, in plain words a visitor enjoys; lens and grade words last.

**SDXL (Draft, Fast, Max):**
- **Length:** the CLIP text encoders read **77 tokens**, and the rest is silently dropped. Keep every SDXL prompt **at or under 55 words and 75 tokens** (77 positions with the start and end tokens). `web/tests/shots.test.ts` counts them in CI with a port of CLIP's tokenizer (`tests/clip-tokens.ts`); `pipelines/tests/test_shot_prompts.py` makes the same check with transformers, locally only: CI skips `pipelines/tests`, whose other tests need torch. Words are no proxy: 53 words came to 78 prompt tokens in this pass.
- **Order matters**, because early tokens weigh most: subject and twist, then setting, then accent and light, then placement, then lens, then grade words.
- **Negative prompt:** the shared one ("text, letters, watermark, logo, signature, blurry, low quality, deformed, extra fingers, distorted face, oversaturated").
- **Settings:** guidance 6.5. Steps follow the mode.
- **Never ask SDXL for legible text.** Signs, labels and posters go to FLUX.

**FLUX.1-schnell (Sharp):**
- **Length:** the T5 encoder reads **256 tokens** (CLIP still 77 for the pooled vector). Typography shots use **natural-language sentences, 60 to 150 words**: what is in the frame, where, made of what, lit how, shot how. Feed images may use the SDXL form, which the lab proved works on FLUX too. Put the most important clause first; CLIP sees only the start.
- **No guidance and no negative prompt** (guidance-distilled, 4 steps). Steer only by describing what you want.
- **Text:** at most 3 short words per element, each in double quotes, with the typeface style and placement described. Curation requires letter-perfect text, and FLUX misspells often: give typography 9 candidates (25 of 36 misspelled in round 1).

**Grade suffix (SDXL short form):** "deep black shadows, muted palette, 35mm film grain". The FLUX form is a sentence: "Cinematic grade with deep, true blacks and a single [cobalt/mint] accent; fine 35mm film grain."

### 18.4 Motion techniques

All of these run in `serverless/modal_media.py`, using the **serving engines through `inference/` code**. Stills for review run there too (`::stills`, one container per engine, all at once), or through `/v1` with `pnpm media:stills`; both write the same files.

#### 18.4.1 Resolve clips (denoise capture)

- Render the shot at its approved seed in its mode (Fast for the stage: 30 steps).
- At every step, decode one frame with the **full VAE decoder engine** at full resolution. Two candidate looks, both real states of the computation, chosen at curation:
  - **noise**: decode the scaled model input `x_t / sqrt(sigma^2 + 1)`. It literally starts as noise.
  - **forming**: decode the predicted clean image `x_t - sigma * eps_hat` (with CFG). It reads as an image sharpening out of blur, and is the same look as the TAESD live previews. The stage plays this look; its filmstrips use noise.
- **Timing:**
  - Run the shot once more without instrumentation and record its real total denoise time. Steps on Euler are uniform cost, so frame `i` sits at `total * i / steps`.
  - Render to a 60fps timeline by holding each frame until the next one's real timestamp.
  - Append a 3s hold on the final frame. Prepend a 600ms hold on frame 0.
- **The ticker and price** are live DOM (17.4), never burned in, except in the offline social cuts.
- A Resolve is the reveal: noise, then the corgi at the controls. On the stage it plays before the caption appears.

#### 18.4.2 Seed loops (variation breathing)

- Fixed prompt, fixed mode. Initial noise travels a small circle around one seed's noise: `z(θ) = √(1−r²)·z_a + r·(cos θ·z_b + sin θ·z_c)` for θ from 0 to 2π. The loop is seamless by construction and every frame's noise stays unit variance.
- **Radius 0.12 on SDXL, 0.35 on FLUX** (round 1, 2026-10-17).
- 96 frames at 24fps (4s), one full generation per frame.
- **Faces flicker; water, spray, smoke, cloud and fabric breathe.** Loop the world, not a face: the wave in the cup and the melting ice bottle, never Lincoln's beard.
- Reject loops with visible popping. The flash check (17.6) also applies.

#### 18.4.3 Concept morphs (prompt interpolation)

- Fixed initial noise. Interpolate the text conditioning (sequence embeddings and the pooled vector) linearly between 2 to 4 keyframe prompts that differ in one slot only.
- **Evenly paced** (round 1): render up to twice the frames kept, the extra ones where consecutive frames differ most, and keep frames at equal visual distance (`inference/morph.py`). Every render is charged and shown on the receipt.
- 24 frames per transition and a 12-frame hold on each key, then back to the first key, giving a seamless loop.
- The keyframe prompts are shot-list entries, so each key image is also a reproducible still.
- **Morph a material, a flavour or a season, never a face:** the jelly chair through four colours, the cake through four flavours, the miniature village through four seasons.
- **Grain costs bytes:** a morph whose every frame carries film grain may not fit the 350 KB feed budget at 720 px; encode it narrower (480 or 540 px, enough for a feed tile of 288 CSS px) rather than drop the grade.

#### 18.4.4 Depth parallax

- Depth maps from **Depth Anything V2 Small** (Apache-2.0; the Base and Large checkpoints are non-commercial and are not allowed), as 8-bit greyscale PNG at half resolution.
- `Parallax` displaces the image in WebGL2 by depth times pointer offset, at most 1.5% of width, eased with the `gentle` spring.
- It is a camera move, not new pixels, and is labelled as such (18.8).

#### 18.4.5 Upscale 2x (product feature, decision 23)

- Real-ESRGAN x2plus served as a TensorRT engine, strength 0 (super-resolution alone), as gate 2 settled; its own price and receipt line.
- Used for the 21:9 stage selects. Never upscale text-bearing FLUX shots, which would drift letters; show them at native resolution.

### 18.5 The shot list (for gate 1)

**The data is `web/scripts/media/shots.json`; the document is `docs/media/shot-list.md`**, generated by `pnpm media:shot-list` with every prompt, its line, and what the lab showed for it. 44 shots, 1,200 new generations, $1.70 at customer prices: icons 10, animals 12, products 11, miniatures 7, food 4. Each shot records:

- `line`: icons, products, animals, miniatures or food (18.1);
- `icon`: for the icon line, the cast member it depicts (18.13);
- `category` for feed shots (product, photoreal, social);
- `lab`: what the lab showed, or "new" where only the line's formula was proven.

**The icon quarter reuses picks gate 2 already approved** (round reimagined-1): A1, B1, C1, D1, E10, E13, E16, E19 and F1 keep their ids and prompts and are not rendered again. Every other id is new, and its first-pass candidates are moved aside before rendering.

Seeds are derived, as before, from a crc32 of the shot id plus a candidate index, and recorded. Candidates default to 4 for SDXL and 3 for Sharp; typography gets 9.

#### A. Stage: hero Resolve shots (SDXL Fast; 21:9 at 1536x640 and 9:16 at 768x1344; 4 candidates; Upscale 2x on the 21:9 select)

One wide scene per line SDXL draws wide, subject on the right third (wide) or lower third (tall). The stage cycles all four.

- **A1 Napoleon's commute** (icons, approved pick): Napoleon on an electric kick scooter down an empty Paris street at blue hour.
- **A2 Glacier perfume** (products): a perfume bottle carved from clear glacier ice on wet black slate, a thin cobalt rim light.
- **A3 Captain Corgi** (animals): a corgi airline pilot at the controls of a dark cockpit at dusk, cobalt instrument glow.
- **A4 Pocket city** (miniatures): a tilt-shift miniature city at night, tiny glowing towers, cobalt street lights.

#### B. Same-quality pairs (SDXL Fast **and** Max at the same seed, 16:9 at 1344x768, 4 seeds each)

The compare slider pairs Fast against Max at the same seed. **Selection rule, unchanged:** of the 4 seeds, show the pair with the **median** pixel difference, never the closest one, labelled with the gate's measured average CLIP.

- **B1 Lincoln's headshot** (icons, approved pick): portrait detail.
- **B2 The night audit** (animals): a barn owl accountant at a cluttered desk at night, feather and paper detail.
- **B3 Jelly chair** (products): a lounge chair of translucent cobalt jelly in a dark gallery, refraction and gloss.

#### C. Modes: one prompt, every mode (1:1)

Pick the seed from 4 Fast candidates, then render that seed in Draft and Max. Sharp gets the **same prompt text** with its own candidates, and the UI says that FLUX is a different model, so a shared seed means nothing.

- **C1 The Thinker's laundry** (icons, approved pick).
- **C2 Cloud sneaker** (products): proven in all four modes.

#### D. Typography (Sharp only; 1:1; 9 candidates; letter-perfect or rejected)

Posters and packaging: the lettering is a product a customer would make, not a caption.

- **D1 Ludwig Live** (icons, approved pick): "LUDWIG LIVE", "ONE NIGHT ONLY".
- **D2 Cloud Soda** (products): a can with clouds spilling from it, "CLOUD SODA".
- **D3 Sushi City** (food): a restaurant poster of the sushi skyline, "SUSHI CITY".
- **D4 Now Boarding** (animals): a travel poster of the corgi pilot, "NOW BOARDING", "WOOF AIR".

#### E. Feed and model rows (22 shots)

Eighteen squares, **four or more per mode, from at least two categories each**, so every mode's row on /models (lib/media `modeStills`) shows four different images made in that mode (tests/shots.test.ts holds this). Four more in 9:16 and 16:9 break the grid. Every line is in the feed; no mode's row is one line.

| Mode | Shots |
|---|---|
| Draft | E1 Morning shift (capybara), E2 Moss bag, E3 Harbour town (tilt-shift), E4 Night swim (retriever lifeguard) |
| Fast | E5 Galaxy watch, E6 Slow flow (sloth yoga), E7 Ski village (tilt-shift), E8 The sommelier (cat) |
| Max | E9 Lobby (penguin bellhop), E10 Leg day (The Thinker, approved pick), E11 Ice chess, E12 Fox on the case |
| Sharp | E13 Drive-thru (Mona Lisa, approved pick), E14 Croissant slopes, E15 Teacup harbour, E16 Coupon (Mansa Musa, approved pick), E17 Sushi skyline, E18 Pancake range |
| Fast, 9:16 and 16:9 | E19 Headliner (Beethoven, approved pick), E20 High rise (giraffe window cleaner), E21 Dessert pass (hedgehog), E22 Cloud sofa |

#### F. Motion loops (24fps)

- **F1 Wave in a cup** (icons, approved pick; Sharp seed loop).
- **F2 Glacier perfume, melting** (products; SDXL seed loop, 1:1): meltwater breathes.
- **F3 Cake flavours** (food; concept morph, 1:1): strawberry, matcha, dark chocolate, blueberry.
- **F4 Jelly colourways** (products; concept morph, 1:1): cobalt, mint, amber, clear.
- **F5 Village seasons** (miniatures; concept morph, 16:9): spring blossom, summer, golden autumn, snow at night.

#### G. Depth maps

For every A select (both aspects) and the 8 strongest feed stills. No new renders.

#### H. Studio empty-state Resolves (1:1, real speed)

Three picks from three lines, reproduced from their recorded seeds: C1 (The Thinker, icons), C2 (the cloud sneaker, products) and E8 (the cat sommelier, animals). The first thing a new visitor sees the studio make.

#### K. Social and OG

- **Social:** 9:16 at 1080x1920 and 1:1 at 1080x1080, H.264, 6 to 8 seconds:
  - three Resolve cuts from the A selects (9:16), from three different lines;
  - two morph loops (one square, one letterboxed in 9:16);
  - one typography reveal (square, letterboxed for 9:16).
  - Each has the receipt and the Centshot wordmark burned in as an end card, with platform UI safe areas respected (top 12%, bottom 20%). Overlays are SVG rendered with sharp; no stock fonts beyond the brand fonts.
- **OG:** one `next/og` card per page (home, pricing, models, each model page) built from the selects across lines, with the receipt chip.

### 18.6 Prompt lab (done, 2026-10-27)

Three rounds, every candidate on the serving engines, in every mode: the icons (round 1), the icon misses rewritten (round 2), and three prompts for each of the four other lines (round 3). 234 images. Results, sheets and the rules they produced: `docs/media/reimagined/lab.md`. The grammar in 18.3 is what the lab measured. **A new icon, or a new line, joins only after a lab row of its own** (every mode, 2 seeds).

### 18.7 Tools and licences

- **Generation:** our own engines only.
- **Icon research:** Wikimedia Commons, public-domain or CC0 files only (18.13), fetched through the Commons API and recorded in `icons.json` with file, page, licence and credit. Used to write prompts and to judge likeness at review; never shown on the site, never an input.
- **Depth:** Depth Anything V2 **Small** (Apache-2.0).
- **Previews:** TAESD for SDXL and TAEF1 for FLUX (MIT).
- **Upscale:** Real-ESRGAN x2plus (BSD-3-Clause).
- **Encoding:** ffmpeg with libsvtav1 (BSD) and libx264, run on our machines (not distributed).
- **Images:** sharp (Apache-2.0) for posters and overlays.

Record each tool, version and licence in `docs/media/production-log.md`. Anything else needs approval.

### 18.8 Truth and labelling

The receipt rules (5.3, 11.3) extend to media:

- Every frame on the site was made by a model we sell, through the serving engines, and the manifest says which. Nothing on the site is a source image.
- **Still receipts:** the mode price, GPU seconds, model, mode and seed. Upscaled stills add "Upscaled 2x" with its price.
- **Clip receipts count every frame:** "96 frames · Fast · $0.134 · 3m 07s of GPU". Resolve clips say "real speed". Anything retimed says so ("shown at 1/2 speed").
- **Camera moves** (parallax) are labelled "camera move added" in the details drawer.
- **Comparisons are never cherry-picked:** the median rule (18.5 B), the same prompt for every mode, and published averages, not best cases.
- **No implied endorsement.** Icons are shown as what they are, famous works and historical figures reimagined; no copy says or suggests that anyone, or any museum, uses or recommends Centshot. Products and brands in frame are fictional.
- **Reproducibility:**
  - Stills are reproducible through `/v1`.
  - Clips are reproducible with `modal_media.py` and the recorded seeds and prompts.
  - The "Make this" link opens the studio with the exact settings, and **every shot's prompt passes the studio's own prompt check** (tests/moderation.test.ts), so it runs.

### 18.9 Manifest v2

`lib/media/manifest.json`, one record per item:

- **Identity:** `id`, `kind` (`still | resolve | seed-loop | concept-morph | social-cut | clip`), `category`.
- **Generation:** `aspect`, `width`, `height`, `model`, `mode`, `variantId`, `steps`, `guidance`, `seeds[]`, `prompts[]`, `negativePrompt`.
- **Clips:** `frames`, `fps`, `timing` (`real-speed | frame-sequence | retimed:<factor>`).
- **Cost:** `priceMicros` (the sum over frames) and `gpuSeconds`.
- **Post-processing:** `post[]` (each `{op: "upscale-2x" | "camera-move" | "overlay", priceMicros?, tool}`).
- **Files:** `posters[]`, `videos[]`, `filmstrip[]`, `depthMap?`, each a content-addressed rendition on media.centshot.ai.
- **The icon:** `icon?`, for the icon line: the cleared cast member the item depicts, which the people rule checks against.

Tests:
- prices equal frames times the mode price;
- **every person prompt says "fictional" or names the cleared icon its item depicts** (one rule, `tests/people.ts`, for the shot list and the manifest);
- every icon's research source is public domain or CC0 on Wikimedia Commons, credited, and outside the guardrail list;
- every shot prompt passes the studio's prompt check;
- four square stills per mode, from two categories or more;
- SDXL prompts are at or under 75 CLIP tokens;
- budgets (17.8);
- every URL is on media.centshot.ai;
- a smoke check that HEADs every rendition.

### 18.10 Curation and the two gates

- **Contact sheets** (`docs/media/review/<round>/`): one sheet per shot group, candidates side by side, labelled with seed and CLIP score against the prompt; an icon shot's row starts with its research image, to judge likeness against the real thing (review only, never the site). Recommended picks are marked with a one-line reason each.
- **Rubric.** Reject for any of:
  - **the subject or the twist is missing:** the icon does not read as itself at feed size, the product is not made of its material, the animal is not at its job, the miniature is not on its object, the food is not the landscape;
  - a guardrail broken in the pixels: a slipped robe, a religious symbol, anything that mocks a body;
  - an animal turned cartoon, or drawn with human hands;
  - anatomy errors (hands, eyes, teeth, paws);
  - garbled text (any, for typography shots);
  - grade violations (a second invented accent, lifted blacks, a cartoon style);
  - a cluttered safe zone;
  - upscale hallucinations;
  - a resemblance to a real person outside the icon line, a real brand or a logo;
  - flicker or popping in loops;
  - flash-check failures.
- **Gate 1: the shot list.** The founder approves prompts, lines, aspects, modes and treatments.
- **Gate 2: the selects.** The founder approves the sheets before encoding and upload.
- **Retiring what is replaced.** When the gate-2 selects are uploaded, what they replace leaves the manifest in the same change, and its files leave storage (`pnpm media:remove`) once no live deployment uses them, so no surface ever mixes sets.
- **Dropped shots** leave the shot list, the manifest and storage.

### 18.11 Budget ($50 cap for the pass)

| Item | Estimate |
|---|---|
| Labs, three rounds (done) | $0.80 |
| Icon round: stills, loops, captures, Upscale (done) | $4.60 |
| The four new lines: about 160 still candidates, 8 loop candidates (morph extras), stage captures and Upscale | $5 |
| Warm-container overhead across sessions | $6 |
| Video clips (18.16), when the Wan modes are live | $10 |
| Reserve (re-renders after review) | $23 |

- Log every GPU job (images or minutes, cost, purpose) in `docs/media/production-log.md`, under the pass. Stop and report at $40 spent.
- Stop every Modal app as soon as its batch finishes (`modal run` apps stop on their own).

### 18.12 Encoding recipes

- **AV1:** `ffmpeg -framerate 24 -i f_%04d.png -c:v libsvtav1 -preset 5 -crf 34 -pix_fmt yuv420p -g 96 -movflags +faststart out.av1.mp4`. Use crf 30 for the stage; raise crf until the budget holds.
- **H.264:** `-c:v libx264 -preset slow -crf 21 -profile:v high -pix_fmt yuv420p -movflags +faststart`.
- **Resolve clips:** render a 60fps timeline from the step frames with real-time holds (18.4.1), then encode as above.
- **Posters:** AVIF at quality 55 (effort 6) plus WebP at quality 78, at 640, 1080, 1920 and 2880 widths. The first frame for loops, the final frame for Resolve.
- **Verify every encode:** duration, dimensions, loop seam (first and last frames within a PSNR threshold for seed loops), the flash check, and the budget, before upload.

### 18.13 The icon line

The cast is `web/scripts/media/icons.json`: one record per icon with its `work`, its visual `cues`, and its research `source` (Commons file and page, licence, credit). A shot may depict a real person only by naming an icon from that file. The cast is larger than the line uses: icons are about a quarter of the site, so most appear once or twice, and the rest are cleared for later.

| Icon | Source | SDXL | Sharp |
|---|---|---|---|
| Mona Lisa | Leonardo, 1503-1506 | weak | yes |
| Girl with a Pearl Earring | Vermeer, c. 1665 | costume only | yes |
| American Gothic | Grant Wood, 1930 | weak | yes |
| The Scream | Munch, 1893 | as a painted figure | yes |
| The Great Wave off Kanagawa | Hokusai, c. 1831 | as a print | yes |
| The Thinker | Rodin, 1904 cast | yes | yes |
| Napoleon Bonaparte | Jacques-Louis David, 1812 | yes | yes |
| Abraham Lincoln | Alexander Gardner, 1863 | yes | weaker |
| Cleopatra | portrait head, Altes Museum, 40-30 BC | by costume | by costume |
| Nefertiti | Thutmose's bust, c. 1345 BC | the bust only | yes |
| Mansa Musa | Catalan Atlas, 1375 | not in a scene | yes |
| Ludwig van Beethoven | Joseph Karl Stieler, 1820 | yes | yes |

**Who qualifies.** Every one of these, checked and recorded per icon before it joins:

- **Artworks** whose creator died more than 70 years ago **and** that are public domain in the US (published before 1931, as of 2026: American Gothic qualified on 1 January 2026).
- **Historical figures** dead for more than 70 years whose likeness no estate or company still licenses. Out for that reason: Einstein, Marilyn Monroe, Elvis, Frida Kahlo, Charlie Chaplin.
- **No heritage-code works.** Italy's Cultural Heritage Code makes commercial use of images of state-held works subject to the museum's permission, enforced for Michelangelo's David against GQ Italia (Florence, 2023). No David, no Birth of Venus, no Uffizi or Accademia works. The Thinker took David's place.
- **A free research image.** The Commons file is public domain or CC0, so the record of what a shot was rebuilt from is clean. A photograph of a sculpture carries the photographer's licence: use one released as public domain or CC0 (Nefertiti: CC0, not the better-known CC BY-SA photo).
- **Not on the prompt check's list** of real people (`lib/moderation/real-people.ts`), or "Make this" would be refused.
- **A lab row first** (18.6).
- **A global cast.** Not only Western icons: Hokusai, Nefertiti, Cleopatra and Mansa Musa sit beside the Mona Lisa and Lincoln. Add from Asia, Africa and the Americas first when the cast grows.

**Guardrails.** Reject any icon, image or pixel that breaks one, in every line:

- **No religious figures:** no Jesus, Muhammad, Buddha, saints, or deities still worshipped, and no religious symbols in frame.
- **No tyrants or atrocities:** no Hitler, Stalin or their like, and no jokes about wars, battles lost, genocides or slavery. Conquerors whose name stands for mass killing (Genghis Khan) are out.
- **Never about a death:** nothing that references how a figure died (Lincoln's theatre, Cleopatra's asp).
- **Nothing sexual or demeaning:** no suggestive scenes or wardrobe, no ridicule of bodies, height, disability or ethnicity. The joke is the situation, never the person or the animal. Nude statues are clothed or framed from the chest up.
- **No living brands or logos** in frame; invented brands only.

`tests/shots.test.ts` holds the mechanical part: every shot's icon is in the cast, named in its prompt; every source is public domain or CC0 on Commons and credited; no prompt or icon matches the guardrail name list. The rest is the rubric's (18.10).

### 18.14 The formula, line by line

- **Icons:** `icon + its cues + one ordinary modern situation that is a customer use case`. Ordinary beats fantastical (a laundromat, a drive-thru); the use case is visible (a headshot, a product in hand).
- **Impossible products:** `real product + one impossible material + how it behaves + an ad's lighting`. The product stays sellable-looking; the material is the joke.
- **Animals with jobs:** `animal + uniform + task + a real workplace`. Dead serious, real anatomy; the uniform makes the job read at feed size.
- **Miniature worlds:** `a whole place + toy scale + the everyday object it sits on or in` (Sharp), or `a tilt-shift miniature place` (SDXL). The object is what makes it a joke; tilt-shift alone is craft.
- **Food as something else:** `a landscape or city + made of one food + light of a time of day`. Appetising first, absurd second.
- **Every line:** deadpan, never wacky; one accent, and it is often the product; one joke per frame. If it needs explaining, it fails the rubric.

### 18.15 The mix, surface by surface

No surface is one line. The approved icon picks hold the icon quarter; the other lines fill the rest.

| Surface | Icons | Products | Animals | Miniatures | Food |
|---|---|---|---|---|---|
| Stage (A) | A1 | A2 | A3 | A4 | (Sharp only; in the feed) |
| Comparisons (B, C) | B1, C1 | B3, C2 | B2 | | |
| Typography (D) | D1 | D2 | D4 | | D3 |
| Feed (E) | E10, E13, E16, E19 | E2, E5, E11, E22 | E1, E4, E6, E8, E9, E12, E20, E21 | E3, E7, E14, E15 | E17, E18 |
| Loops (F) | F1 | F2, F4 | | F5 | F3 |

- **The model rows** each show four squares from at least two lines: Draft (animals, products, miniatures), Fast (products, animals, miniatures), Max (animals, icons, products), Sharp (icons, miniatures, food).
- **The home page's feed tabs** stay by use (Products & ads, Photoreal, Thumbnails & social, Motion); each tab mixes lines.
- **Starters** under the prompt box come from three lines, each one SDXL draws in the default mode, so a starter lands as its tile does.

### 18.16 Video (when the Wan modes are live)

Clips follow the same lines, grade and guardrails, made on the served Wan engines so their receipts are real prices and times (`scripts/media/video-shots.json`, docs/video-launch-prompt.md 12). The first set, for its own gate, one per line:

- **Captain Corgi** (animals; Cinema, image to video from A3's tall select): instruments flicker, dusk clouds slide past the windscreen; the corgi barely moves.
- **Glacier perfume, melting** (products; Cinema, image to video from A2's tall select): meltwater runs down and drips onto the slate.
- **Pocket city** (miniatures; Cinema, image to video from A4's wide select): tiny traffic moves through the streets, windows flicker on.
- **Sushi skyline** (food; Cinema, image to video from E17's select): the soy river ripples under the bridge, lights come on in the towers.
- **Drive-thru** (icons; Cinema, image to video from E13's select): the Mona Lisa hands over the bag, faint smile.

Image to video starts from our own selects, never from a source image, so every clip stays reproducible and ours. Motion keeps faces small or still: video flickers faces as loops do. `scripts/media/video-shots.json` (V-C, docs/video-launch-prompt.md) names these selects as its image-to-video sources (VC1 to VC5).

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

### A.2 Motion and media teardown (observed 2026-10-16)

Measured in a real browser (Playwright, 1440x900), not from screenshots alone.

| Site | What they actually ship | Borrow | Avoid |
|---|---|---|---|
| **Black Forest Labs** (bfl.ai) | A full-bleed hero video at 2560x1440. Muted MP4s that play when they scroll into view (10 on the home page). No WebGL canvas; UI motion via Framer Motion. Instrument Sans with IBM Plex Mono labels. Scroll-pinned stacking cards (API, Open Weights, Enterprise). A modality carousel with a thumbnail rail. Viewfinder corner brackets framing media. | Cinematic restraint, the viewfinder device, pinned storytelling, mono labels as the "technical truth" voice | Muted heroes that ask you to press Play to see the point; enterprise-cold copy |
| **Higgsfield** (higgsfield.ai) | A 12,700px-long dense page. Every feature tile is a muted 1080x608 MP4 loop (no autoplay attribute; played on view). Inter throughout, a lime accent, festival and promo energy, preset galleries and "View all presets" rails. No WebGL. | Abundance and density in the feed, a loop per tile, presets as the call to action | Discount churn, a wall-to-wall promo bar, cookie and notice clutter, inconsistent media grades |

**Takeaway:** neither uses WebGL for its wow; both use well-made **video**, framed and paced. Centshot's edge: our motion is evidence (real denoise steps, real prices), and it all comes from models we sell.
