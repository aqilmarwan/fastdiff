# Media production log

Every GPU job in phase M (docs/frontend-rebuild-prompt.md, 18.11): what ran,
for how long, why, and what it cost. The cap for the pass is $50; stop and
report at $40. Early rows estimate cost from wall-clock container time at
Modal's L40S rate ($1.95/hour); Modal's hourly billing, below the table, is the
record.

| Date | Job | Container time | Est. cost | Running total |
|---|---|---|---|---|
| 2026-10-16 | measure_previews, first cadence (every 3 steps, 512px decode): 9.8% overhead | ~10 min | $0.33 | $0.33 |
| 2026-10-16 | measure_previews, second cadence (every 4 steps, 256px decode): 3.5% | ~6 min | $0.20 | $0.53 |
| 2026-10-16 | serving app redeploy with previews; three live studio batches | ~25 min warm | $0.81 | $1.34 |
| 2026-10-16 | resolve_frames: hero-1 Resolve capture (lab fixture) | ~4 min | $0.13 | $1.47 |
| 2026-10-16 | wide engines, first try: fp16 and INT8 rebuilt with one dynamic profile, in parallel | ~2 x 50 min | $3.25 | $4.72 |
| 2026-10-16 | fp16 rebuild gate: FAIL, the dynamic profile was 4.4% slower than the old engine | ~20 min | $0.65 | $5.37 |
| 2026-10-16 | wide engines, second try: one static profile per shape, fp16 and INT8 | ~2 x 45 min | $2.93 | $8.30 |
| 2026-10-16 | fp16 rebuild gate: PASS (0.98x, CLIP 29.42 vs 29.37), promoted | ~20 min | $0.65 | $8.95 |
| 2026-10-16 | INT8 gate, first run: the client lost its connection mid-run | ~15 min | $0.49 | $9.44 |
| 2026-10-16 | INT8 gate, detached: PASS (1.40x, CLIP 28.57 vs 28.91, all shapes), promoted | ~35 min | $1.14 | $10.58 |
| 2026-10-16 | SDXL and FLUX deploys, warm: prompt lab (A1 wide and tall, D1, E7), Sharp cost, VRAM and steps/s | ~20 min, two GPUs | $0.65 | $11.23 |
| 2026-10-16 | measure_upscale: strengths 0.25 to 0.35 with the shot's prompt, then 0.1 and 0.3 neutral | ~2 x 6 min | $0.39 | $11.62 |
| 2026-10-16 | VAE round-trip check for Upscale (includes a crash-looping first launch, stopped) | ~6 min | $0.20 | $11.82 |

| 2026-10-16 | gate 1 approved. SDXL and FLUX deploys; FLUX cold start measured (48 s at least) | ~10 min, two GPUs | | |
| 2026-10-16 | loops, round 1: F1-F9, two candidates each, 18 containers at once (1,488 SDXL + 192 FLUX frames) | ~52 GPU-min | | |
| 2026-10-16 | stills, round 1: A-E, 164 candidates through the live endpoints | ~25 min warm, two GPUs | | |
| 2026-10-16 | live SDXL app wedged by a cancelled request (fixed in inference/main.py); redeploy | ~15 min | | |
| 2026-10-16 | Upscale v2: Real-ESRGAN engine build (three tries: exporter, image), then the gate on six renders | ~25 min | | |
| 2026-10-16 | stage re-renders: four refined A prompts, then four more seeds for five shots | ~5 min warm | | |
| 2026-10-16 | seed-loop radius tests (0.35, 0.12) on F3 and F4 | ~12 GPU-min | | |
| 2026-10-16 | seed loops re-rendered at radius 0.12: F1-F4 (F9's result download failed with a 403) | ~30 GPU-min | | |
| 2026-10-17 | F9 re-rendered at radius 0.12 (barely moved: FLUX follows its noise far less than SDXL) | ~8 GPU-min | | |
| 2026-10-17 | concept morphs F5-F8 re-rendered with even pacing, 1,349 renders for 720 kept frames | ~48 GPU-min | | |
| 2026-10-17 | F9 re-rendered at FLUX's own radius, 0.35 | ~8 GPU-min | | |
| 2026-10-17 | gate 2 approved. Resolve captures: 8 stage picks and 3 studio empty states, in parallel | ~11 x 4 min | | |
| 2026-10-17 | FLUX app redeployed to scale to zero, with a CPU catalog; E10 re-rendered (11 seeds, one cold start of 102.5 s) | ~15 min | | |
| 2026-10-17 | Upscale 2x on the four stage wides (Real-ESRGAN, 185 ms of GPU each) | ~4 min | | |
| 2026-10-17 | D1's Resolve on Sharp: FLUX.1-schnell's four real steps, for the typography reveal | ~6 min | | |

Rows from gate 1 on carry no per-row estimate: Modal's hourly billing below is
the record, and it replaced the estimates, which ran high.

### Billed by Modal

`modal billing report --start 2026-10-15 -r h --json`, summed by window:

| Window (UTC) | What ran | Billed |
|---|---|---|
| 2026-10-16 09:00-12:00 | previews, the wide-engine builds and gates | $4.68 |
| 2026-10-16 17:00-18:00 | deploys, prompt lab, Sharp and VRAM measurements, Upscale v1 tests, VAE check | $0.72 |
| 2026-10-16 19:00-21:00 | round 1: cold start, loops, stills, the wedged-app redeploy, Upscale v2 build and gate, stage re-renders, radius tests, seed loops at 0.12 | $9.99 |
| 2026-10-17 09:00-11:00 | F9 twice, the morph re-render, gate-2 Resolve captures, the FLUX redeploy and E10, Upscale on the stage wides, D1's Resolve | $3.97 |
| **Phase M, billed** | | **$19.37** |

The cap is $50 and the stop-and-report line is $40; phase M closed at $19.37
billed. Nothing is left running: the SDXL serving app is stopped, the FLUX
app is deployed but scales to zero (gate 2), its catalog is a quarter-CPU
function that also scales to zero, and every media job is an ephemeral app
that stops when its entrypoint returns.

## The Reimagined pass (2026-10-27 on)

A new pass with its own $50 cap (section 18.11 as revised); stop and report at
$40. Billed figures are Modal's hourly report for the `centshot-media` app;
an estimate (est.) is warm GPU time at the L40S rate plus cold starts, until
the hour is billed.

| Date | Job | GPU | Billed | Running total |
|---|---|---|---|---|
| 2026-10-27 | icon lab, round 1: 12 icons x 4 modes x 2 seeds (docs/media/reimagined/lab.md), three engines in parallel | 96 images, 3.0 warm GPU-min | $0.31 | $0.31 |
| 2026-10-27 | icon lab, round 2: 7 rewritten prompts, Fast and Sharp x 3 seeds | 42 images, 1.3 warm GPU-min | $0.12 | $0.44 |
| 2026-10-27 | gate 1 approved. Round 1: stills A-E (183 candidates, three engines in parallel) and loops F1-F5 (10 candidates, one container each) | 8.0 + 44.6 warm GPU-min, 17 containers | $3.56, with the row below (04:00 UTC hour) | $4.00 |
| 2026-10-27 | round 2: six prompts revised and nine shots given more seeds after review, then E5 rewritten | 68 + 4 images, in the 8.0 above | (in the row above) | $4.00 |
| 2026-10-27 | gate 2 approved. Resolve captures: 7 stage picks, 3 studio empty states and D1 for the typography cut (11 containers in parallel); Upscale 2x on the three wide stage picks | 12 one-shot containers | $0.13 (05:00 UTC hour) | $4.13 |
| 2026-10-27 | lab, round 3: the four other lines (products, animals, miniatures, food), 3 prompts each x 4 modes x 2 seeds | 96 images, 3.0 warm GPU-min | $3.45 with the two rows below (06:00 UTC hour) | $7.57 |
| 2026-10-27 | the mix approved at gate 1. Stills for the 34 new shots (three engines in parallel) and loops F2-F5 (8 containers) | 6.2 + 37.7 warm GPU-min | (in the row above) | $7.57 |
| 2026-10-27 | review: three prompts rewritten (E6, E9 twice, E22) and four more seeds for A3-wide | in the 6.2 above | (in the row above) | $7.57 |
| 2026-10-27 | gate 2. Resolve captures: 6 stage picks and 2 studio empty states (8 containers); Upscale 2x on the three new wide stage picks | 9 one-shot containers | about $0.30 (est., 07:00 UTC hour) | about $7.87 |

## Tools and licences (18.7)

| Tool | Version | Licence | Used for |
|---|---|---|---|
| TAESD decoder (madebyollin/taesd @027d3ef) | taesdxl_decoder.pth, sha256 a3956b8a... | MIT | Live previews |
| Depth Anything V2 Small (depth-anything/Depth-Anything-V2-Small-hf) | HF, 2026-10-16 | Apache-2.0 | Lab depth maps (parallax) |
| ffmpeg | 8.0 (Homebrew) with SVT-AV1 3.1.2 and x264 | LGPL/GPL build, run locally, not distributed | Encoding |
| sharp | 0.34.5 | Apache-2.0 | Posters |
| Depth Anything V2 Small, production (pipelines/media_depth.py) | HF, 2026-10-17 | Apache-2.0 | Depth maps for the stage and feed picks |
| Real-ESRGAN x2plus (xinntao/Real-ESRGAN v0.2.1) | RealESRGAN_x2plus.pth, sha256 49fafd45... | BSD-3-Clause | Upscale 2x (product feature, approved at gate 1) |
| CLIP ViT-L/14 (openai/clip-vit-large-patch14) | HF | MIT | Scoring candidates for review |
