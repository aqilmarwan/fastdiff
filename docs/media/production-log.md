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

## Tools and licences (18.7)

| Tool | Version | Licence | Used for |
|---|---|---|---|
| TAESD decoder (madebyollin/taesd @027d3ef) | taesdxl_decoder.pth, sha256 a3956b8a... | MIT | Live previews |
| Depth Anything V2 Small (depth-anything/Depth-Anything-V2-Small-hf) | HF, 2026-10-16 | Apache-2.0 | Lab depth maps (parallax) |
| ffmpeg | 8.0 (Homebrew) with SVT-AV1 3.1.2 and x264 | LGPL/GPL build, run locally, not distributed | Encoding |
| sharp | 0.34.5 | Apache-2.0 | Posters |
