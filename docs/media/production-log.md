# Media production log

Every GPU job in phase M (docs/frontend-rebuild-prompt.md, 18.11): what ran,
for how long, why, and what it cost. The cap for the pass is $50; stop and
report at $40. Costs are Modal L40S at $1.95/hour of container time, which
includes image builds and warm-up, so they are estimates from wall-clock
time; Modal's billing page is the record.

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

### Against Modal's billing

The estimates above are wall-clock container time, which counts image builds,
queueing and cold starts, so they run high. Modal's billing report
(`modal billing report --start 2026-10-15 -r h --json`) had billed **$4.69**
for all of phase M through 2026-10-16 12:00 UTC, the last full hour it had
published when this was written (fastdiff-build $4.50, fastdiff-inference
$0.15, centshot-media $0.03); the later jobs had not reached it yet. Phase M
has spent at most **$11.82** of the $50 cap, and the stop-and-report line
is $40. Re-run the report to replace the estimates with billed figures.

Nothing is left running: both serving apps (fastdiff-inference,
fastdiff-flux-inference) were stopped on 2026-10-16 after the session's
measurements.

## Tools and licences (18.7)

| Tool | Version | Licence | Used for |
|---|---|---|---|
| TAESD decoder (madebyollin/taesd @027d3ef) | taesdxl_decoder.pth, sha256 a3956b8a... | MIT | Live previews |
| Depth Anything V2 Small (depth-anything/Depth-Anything-V2-Small-hf) | HF, 2026-10-16 | Apache-2.0 | Lab depth maps (parallax) |
| ffmpeg | 8.0 (Homebrew) with SVT-AV1 3.1.2 and x264 | LGPL/GPL build, run locally, not distributed | Encoding |
| sharp | 0.34.5 | Apache-2.0 | Posters |
