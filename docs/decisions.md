# Locked decisions

Decided with the founder. One line each, worded as the source words it, with a
link to the reasoning. **Agents do not reopen these.** A brief that conflicts with
one stops and asks the founder (`docs/agents/README.md`, autonomy ladder).

Changing a decision is the founder's call: edit the source prompt first, then this
line, in the same PR. Ids are stable: `F` frontend, `V` video launch, `E` video
engines.

## Frontend rebuild (`docs/frontend-rebuild-prompt.md`, section 2; F1-F17 on 2026-10-13, F18-F31 on 2026-10-16)

[F]: frontend-rebuild-prompt.md#2-locked-decisions

- **F1** Audiences: creators (primary), developers who also want a studio, teams and enterprise; one brand, three paths. [why](frontend-rebuild-prompt.md#3-who-we-are-building-for)
- **F2** Headline promise: cheapest per image, made felt and provable, and substantiated. [why](frontend-rebuild-prompt.md#113-price-claims-substantiation)
- **F3** Full rebrand including the name: Centshot, Pop editorial; the name lives only in `web/lib/brand.ts`. [why][F]
- **F4** Scope: marketing site, console/dashboard, playground/studio; docs content out of scope, docs entry pages and Scalar restyled. [why][F]
- **F5** Pricing is hybrid: plans with monthly credits, pay-as-you-go API per image, enterprise contact sales; one credit/dollar ledger underneath. [why][F]
- **F6** Free hook: a no-signup playground, with abuse protection and claim-on-signup. [why][F]
- **F7** Ambition: design the full target state, phase it, degrade behind capability flags. [why](frontend-rebuild-prompt.md#132-capability-flags)
- **F8** Technical surface: translate (plain modes with price and seconds), then reveal (a details drawer; full numbers on developer and enterprise pages). [why][F]
- **F9** Licensing: sell only commercially licensed models (SDXL, FLUX.1-schnell, Qwen-Image 1.0); FLUX.2-dev off sale; media tools commercial-safe too. [why](frontend-rebuild-prompt.md#112-licensing-and-rights)
- **F10** Studio target state: text-to-image, batch and variations, editing, custom styles, video; phased. [why](frontend-rebuild-prompt.md#14-phases-and-acceptance-criteria)
- **F11** Aesthetic: playful creator energy staged like cinema; BFL cinema up top, Higgsfield feed below. [why](frontend-rebuild-prompt.md#171-principles)
- **F12** Brand resolution: one playful brand with receipts on every image; cheapness shown, not claimed. [why](frontend-rebuild-prompt.md#53-the-receipt-signature-component)
- **F13** Conversion: aggressive growth, but truthful; every number is real. [why](frontend-rebuild-prompt.md#9-growth-and-conversion-playbook-aggressive-but-truthful)
- **F14** Community: a public opt-in explore feed; remix, profiles and contests later without a redesign. [why][F]
- **F15** Content policy: SFW and moderated, with a report button and a moderation state on every public item. [why](frontend-rebuild-prompt.md#111-moderation-sfw)
- **F16** Market and device: global, USD, English, desktop-first, mobile polished but secondary. [why][F]
- **F17** Executor: Claude Code in this repo; keep the stack unless sections 13 or 17 say otherwise. [why](frontend-rebuild-prompt.md#13-technical-architecture)
- **F18** Motion media comes from our own image models: Resolve clips, latent morphs, depth parallax; a sellable video model stays P3+. [why](frontend-rebuild-prompt.md#184-motion-techniques)
- **F19** Signature moment: noise to image at real speed, timer and price accrue, the receipt prints. [why](frontend-rebuild-prompt.md#174-the-signature-resolve)
- **F20** FLUX.1-schnell goes on sale as a fourth mode, working name "Sharp" (name and price were an ASK). [why](frontend-rebuild-prompt.md#16-open-questions-to-batch-to-the-founder-the-ask-list)
- **F21** Wide and vertical SDXL profiles (21:9, 16:9, 9:16), gated like any engine, one dynamic SDXL engine; FLUX stays square. [why](frontend-rebuild-prompt.md#134-backend-dependencies-outside-web)
- **F22** Live denoise previews in the studio, streamed from the backend (TAESD); never a fake progress animation. [why][F]
- **F23** Upscale is our own product feature: SDXL tiled img2img at 2x, priced and receipted. [why](frontend-rebuild-prompt.md#1845-upscale-2x-product-feature-decision-23)
- **F24** Art direction: range, unified by one house grade. [why](frontend-rebuild-prompt.md#182-the-centshot-grade)
- **F25** Identity stays Pop editorial plus cinema: no palette reopening. [why][F]
- **F26** Motion tech: pre-rendered AV1/H.264 video with posters, Motion for UI, at most three WebGL2 moments; native scrolling. [why](frontend-rebuild-prompt.md#17-the-motion-system-added-2026-10-16)
- **F27** Media hosting: Cloudflare R2 at media.centshot.ai, also the store for user images. [why](frontend-rebuild-prompt.md#179-hosting-and-delivery)
- **F28** Media surfaces this pass: home, studio, pricing and models, social and OG cards. [why][F]
- **F29** Adaptive delivery: small loops on phones, posters only under Save-Data, reduced motion or slow connections; the LCP element is always a poster. [why](frontend-rebuild-prompt.md#177-playback-orchestration)
- **F30** Silent everywhere: no audio, no unmute controls, no UI sounds. [why][F]
- **F31** GPU budget for the media pass: $50, with two founder gates (shot list, selects). [why](frontend-rebuild-prompt.md#1810-curation-and-the-two-gates)

## Video launch (`docs/video-launch-prompt.md`, section 2; 2026-10-19)

[V]: video-launch-prompt.md#2-locked-decisions

- **V1** Scope: video in the studio and over `/v1`, priced per clip, saved to the library. [why][V]
- **V2** Models at launch: Wan 2.2 A14B and Wan 2.2 TI2V-5B; HunyuanVideo 1.5 is a fast-follow through its own gate. [why](video-launch-prompt.md#13-what-a-clip-costs-and-what-the-market-charges)
- **V3** Modes with the model named underneath: Quick (TI2V-5B) and Cinema (A14B, Lightning-distilled), each T2V and I2V. [why][V]
- **V4** Distilled first, priced under market: no video mode launches at a price that is not below the cheapest comparable seller (same model family, resolution and length), verified; the engines are distilled before launch. [why](video-launch-prompt.md#13-what-a-clip-costs-and-what-the-market-charges)
- **V5** Text-to-video and image-to-video at launch; "Animate this image" is a core loop. [why][V]
- **V6** Formats: 16:9 and 9:16, 5 seconds; no 1:1, no 10 s at launch. [why][V]
- **V7** Silent clips, and the site says "silent" where it matters. [why][V]
- **V8** Free video is signed-in only, from credit; none for anonymous visitors. [why][V]
- **V9** Scale to zero, async jobs: no idle GPU cost, an honest start-up wait, the clip lands in the library. [why](video-launch-prompt.md#91-async-jobs-the-core-change)
- **V10** Uploads allowed with safeguards: NSFW and minor checks, likeness banned in the terms, provenance, report and takedown. [why](video-launch-prompt.md#102-uploads-i2v-start-images)
- **V11** Storage: a private R2 bucket, clips kept while the account lives, short-lived signed URLs; images move off Postgres too. [why](video-launch-prompt.md#92-storage)
- **V12** Launch features: "Animate this image" and camera-motion presets; no style presets or public gallery at launch. [why](video-launch-prompt.md#8-camera-motion-presets)
- **V13** Positioning: images and video, both in cents; a reel of our own clips on the home stage; video gets `/video`. [why](video-launch-prompt.md#4-positioning-and-messaging)
- **V14** A separate prompt from the engine track, gated on it. [why](video-launch-prompt.md#13-the-engine-gate-hard-stop)
- **V15** Engine GPU spend: per-phase approval with a written estimate first. [why][V]
- **V16** Snippet GPU budget: $100 cap, with an estimate before each batch. [why](video-launch-prompt.md#125-budgets-proposed-enforced-in-libmediabudgetts)
- **V17** Snippet subjects: products and ads, places and nature, fictional people only, and the prompt says so. [why](video-launch-prompt.md#122-how-a-snippet-prompt-is-written)
- **V18** Moderation: self-hosted open classifiers for prompts, uploads and output frames; user images never leave our infrastructure. [why](moderation.md)
- **V19** A daily video GPU spend breaker at $50: new jobs refused with a clear message, founder alerted. [why](video-launch-prompt.md#94-spend-guards)
- **V20** Free-credit video capped at 2 clips per user per day; paid and plan credit never capped. [why](video-launch-prompt.md#94-spend-guards)
- **V21** Frame interpolation (RIFE, MIT) for site snippets now (Cinema 16 to 32 fps); for customers later as a priced option. [why](video-launch-prompt.md#126-frame-rate)
- **V22** API: polling and idempotency at launch; signed webhooks a fast-follow. [why](video-launch-prompt.md#11-the-api-v1)
- **V23** Headline lead candidate: "Images and video, priced in cents.", confirmed on the real stage before it ships. [why](video-launch-prompt.md#43-headline)
- **V24** Square "Animate" sources are cropped to 16:9 or 9:16 on the salient region, with a draggable crop frame. [why](video-launch-prompt.md#75-animate-this-image)
- **V25** C2PA manifests unsigned at launch; signed once a certificate is bought. [why](video-launch-prompt.md#104-provenance)

## Video engines (`docs/video-engines-prompt.md`, section 2; 2026-10-19)

[E]: video-engines-prompt.md#2-locked-decisions

- **E1** Models: Wan 2.2 T2V-A14B and HunyuanVideo 1.5. [why](video-engines-prompt.md#1-the-two-models-and-why-these-two)
- **E2** Deliverable: benchmark first, serve later; serving is a separate green-light. [why][E]
- **E3** Quantisation scope: transformer and 3D VAE decoder; the text encoder stays bf16. [why][E]
- **E4** Target envelope: 720p, 5 seconds, single H200; tiling and offload allowed, dropping to 480p not. [why][E]
- **E5** The temporal quality harness is a prerequisite: no FP8 engine before it exists and its noise floor is measured. [why](video-engines-prompt.md#5-phase-1-the-quality-harness-before-any-quantisation-cpu-work-gpu-for-the-noise-floor)
- **E6** The cheap wins (step distillation, caching) are measured on bf16 before PTQ. [why](video-engines-prompt.md#7-phase-3-the-cheap-wins-measured-before-ptq-needs-green-light)
- **E7** T2V only for now; I2V after the quantisation result is known. [why][E]
- **E8** No GPU spend without an explicit green-light, per phase, with an estimate first. [why](video-engines-prompt.md#13-guardrails)

## Recorded changes and open conflicts

These are recorded by the source documents themselves, or are contradictions
between them. They are listed for the founder, not resolved here.

- **E2, E7** amended by `video-launch-prompt.md` Appendix A: serving green-lit for Wan 2.2 after the benchmark; I2V brought forward ("a reordering, not a reversal"); TI2V-5B added. Each applies only on the founder's confirmation in the engine session. [source](video-launch-prompt.md#appendix-a-amendment-to-docsvideo-engines-promptmd-for-the-engine-track)
- **E3** Phase 2 measured the 3D VAE decoder at 0.6% of wall clock at 720p, "not worth an engine", but it needs tiling to fit. The decision stands until the founder changes it. [source](video-engines-prompt.md#status)
- **F18** "No video model in this pass" was scoped to the media pass; V1-V25 add a sold video product. Not a conflict, but read F18 with that in mind.
- **Conflict: F13 vs video launch section 15.** F13 allows countdowns, scarcity and "unlimited" with a fair-use limit. `video-launch-prompt.md` section 15, titled "from the frontend prompt, unchanged", says "No dark patterns: no countdowns, no fake scarcity, no 'unlimited'". Founder to say which holds. [source](video-launch-prompt.md#15-invariants-from-the-frontend-prompt-unchanged)
