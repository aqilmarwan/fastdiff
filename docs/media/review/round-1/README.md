# Round 1: candidates for gate 2

Phase M stops here (docs/frontend-rebuild-prompt.md, M3): nothing below is encoded, upscaled or uploaded until the founder approves the selects. Each sheet shows every candidate with its seed and CLIP score against its prompt; picks are outlined in blue and starred. `picks.json` holds each pick and its reason, and `pipelines/media_review.py sheets --round 1` redraws the sheets from it.

| Sheet | What | Candidates |
|---|---|---|
| `A.jpg` | Stage shots, 21:9 and 9:16 | 4 per shot; 8 for A1, A2-wide, A4-wide and A5-wide |
| `B.jpg` | Fast against Max at the same seed | 4 seeds per shot, both modes |
| `C.jpg` | One prompt in every mode | 4 seeds per mode |
| `D.jpg` | Typography on Sharp | 3 per shot |
| `E.jpg` | Feed additions | 4 per shot (3 on Sharp) |
| `F.jpg` | Motion loops: three frames of each candidate | 2 per shot |
| `upscale/` | Upscale v2's gate: Lanczos, then super-resolution at strength 0, 0.15 and 0.25 | 6 renders |

## The picks

| Shot | Pick | Why |
|---|---|---|
| A1-wide | 717879009 | lighthouse on the right third, the quietest safe zone |
| A1-vert | 1016724944 | the only one carrying the cobalt accent |
| A2-wide | none | every candidate is a blue bottle in a light grey studio |
| A2-vert | 1115426470 | dark studio, clean rim light; for the feed |
| A3-wide | 1760358814 | figure on the right third walking into depth |
| A3-vert | 2043756204 | cobalt umbrella and coat read at phone size |
| A4-wide | 306383884 | one small car on the right third, as asked |
| A4-vert | 68355877 | car in the lower third under a deep sky |
| A5-wide | 703478790 | the best of a weak set |
| A5-vert | 649553559 | steam rising into black |
| B1, B2, B3 | 1485721591, 1523118512, 889518775 | the median Fast/Max difference of four seeds (rule 18.5 B) |
| C1 | 238832064; Sharp 2033940782 | best Fast seed, then Draft and Max at it; Sharp's best-graded |
| C2 | 2071840629; Sharp 209385447 | the plating moment as written |
| D1-D4 | 2112163883, 296603486, 275752299, 354464752 | letter-perfect; D1's and D4's other candidates are misspelled |
| E1-E12 | see `picks.json` | E10 has no pick: every candidate misspells OPEN or adds a red second accent |
| F1-F9 | c0, c0, c1, c1, c0, c1, c0, c0, c0 (F1, F2, F3, F4, F5, F6, F7, F8, F9) | see `picks.json` |

**The stage.** The stage cycles the best four of five shots (18.5 A). The recommendation is A1, A3, A4 and A5, leaving A2 off: no A2-wide candidate has the black studio the grade needs, across eight seeds and a refined prompt. A2's tall pick still works as a feed still.

## What changed in this round, and why

- **Four stage prompts refined** (A1 both aspects, A2-wide, A4-wide, A5-wide), recorded in `shots.json` under `revised`. The first renders kept their compositions because the seed decides the layout more than the wording, so those shots got four more seeds each. SDXL never drew A1's beam in sixteen tries: the cobalt arrives as the blue hour and, in the tall pick, a glow along the shore.
- **Seed loops orbit one image.** The first loops travelled a full circle between two seeds' noises and visited unrelated pictures, so the composition itself changed. They now orbit seed 0's noise at radius 0.12 on SDXL and 0.35 on FLUX, whose four steps follow the noise far less. The largest frame-to-frame jump fell from up to 11 times a typical step to at most 3.6.
- **Concept morphs are evenly paced.** SDXL swings from one prompt to the next over a few percent of the blend, which made jump cuts. Morphs now render extra frames where the picture jumps and keep frames at equal visual distance (`inference/morph.py`); the worst jump fell from 10 times a typical step to 3.9. Every extra render is in the price and on the receipt.
- **A live-serving bug, fixed.** A client that timed out mid-generation released the GPU lock while the generation was still running, and the next request wedged the SDXL app (`tests/test_cancellation.py`).
- **Upscale v2 passed its gate as super-resolution alone.** Real-ESRGAN x2plus is 40-72% sharper than Lanczos at 35-40 dB fidelity, in about 150 ms of GPU; adding SDXL tiles made it softer and less faithful every time.

## Decisions for the founder

**Approved on 2026-10-17: all five, as recommended.**

1. **The picks.** Approve, or swap any by naming the shot and seed (or `c0`/`c1` for a loop).
2. **The stage.** A1, A3, A4 and A5, with A2 off the stage.
3. **E10.** Three more Sharp seeds in round 2 (about $0.01, plus a FLUX cold start).
4. **Upscale's price.** A 2048x2048 upscale holds the GPU for about 1.4 s, image coding included: $0.00076 at full use. Proposed: **$0.0009**, Draft's price.
5. **Sharp's GPU.** Its cold start is at least 48 s, and a warm Sharp is a second L40S at about $47 a day. Recommended while traffic is low: scale to zero after 10 idle minutes, and have the studio say "Sharp is starting up, about a minute" on a cold request; keep it warm once Sharp sells enough to pay for it.

After approval: Resolve captures of the A picks, the studio's empty-state Resolves (H), depth maps (G), Upscale on the A wides, encoding and the manifest. Upload waits on R2 (docs/media/gate-1.md, section 5).
