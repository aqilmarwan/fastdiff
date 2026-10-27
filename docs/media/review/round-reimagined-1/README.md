# Reimagined, round 1: candidates for gate 2

The shot list was approved at gate 1 on 2026-10-27 (docs/media/shot-list.md). Nothing below is encoded, upscaled or uploaded until the founder approves the selects. Each sheet starts every row with the icon's original (public domain or CC0, Wikimedia Commons), then every candidate with its seed and CLIP score against its prompt; picks are outlined in blue and labelled PICK. `picks.json` holds each pick and its reason, and `python pipelines/media_review.py sheets --round reimagined-1` redraws the sheets from it.

| Sheet | What | Candidates |
|---|---|---|
| `A.jpg` | Stage shots, 21:9 and 9:16 | 4 per shot; 8 for A2 |
| `B.jpg` | Fast against Max at the same seed | 4 seeds per shot, both modes |
| `C.jpg` | One prompt in every mode | 4 seeds per mode |
| `D.jpg` | Typography on Sharp | 9 per shot |
| `E.jpg` | Feed and model rows | 4 per shot (3 to 8 on Sharp) |
| `F.jpg` | Motion loops: three frames of each candidate | 2 per shot |

## The recommendation

**43 picks, 3 drops.** Every pick and its reason is in `picks.json`. What needs your eye:

- **The stage runs three shots wide and four on phones.** A4-wide (Cleopatra on the salt flat) failed in all eight candidates: SDXL keeps the white salt flat in daylight and loses Cleopatra. A4's tall version works. The recommendation is A1, A2 and A3 on the wide stage, all four on phones, which is how round 1 of the first pass treated its weakest stage shot.
- **Drop B3 (The Scream at the till).** Its median-rule seed draws a shopkeeper, not the Scream figure, and Fast and Max disagree on every seed. Picking another seed would be cherry-picking (rule 18.5 B), so the compare slider runs B1 and B2.
- **Drop F2 (the Great Wave at dusk),** as the shot list said it would be if SDXL drew a print: it did, with garbled calligraphy in one candidate.
- **Typography is letter-perfect in all four picks,** at a cost: 9 candidates each, because FLUX misspelled at least one word in 25 of the 36.
- **Three weaker picks, kept to fill their mode's row:**
  - E9 (The Scream on a rollercoaster, Max): the likeness is the weakest on the list.
  - E14 (the Pearl Earring's earbud): the earbud sits beside the pearl, not in its place; no candidate in eight swapped them.
  - E11 (Napoleon's puffer jacket): the bicorne and the jacket read, the face is a young stand-in.
  Each could be swapped for another gag in a later round.

## The model rows

Each mode's row on /models shows four of the picks, from at least two categories (tests/shots.test.ts):

| Mode | Picks |
|---|---|
| Draft | E1 Flat-pack, E2 House blend, E3 Snack break, E4 Beard trim |
| Fast | E5 Escalator, E6 Headshot, E7 Espresso orchestra, E8 Skincare |
| Max | E9 Front row, E10 Leg day, E11 Lookbook, E12 Unboxing |
| Sharp | E13 Drive-thru, E14 Earbud, E15 Headset, E16 Coupon, E17 Espresso wave, E18 Listing photo |

## What changed between the first renders and these sheets

Recorded in `shots.json` under `revised`, and in `docs/media/shot-list.md`:

- **Six prompts rewritten**, by the lab's rule (lead with the scene and the prop): A4-wide, E1, E9, E11 and E20, and E5 rewritten twice. The photo booth failed twice, because Napoleon reads as himself only as a full figure in a place, so E5 became the escalator. Their first candidates are kept in `.media-work/<shot>/superseded/`.
- **More seeds for nine shots** whose prompts were right but whose seeds missed: A2 (both), D1 to D4, E13, E14 and E17.

## After approval

M3, as in the first pass:
- Resolve captures of the A and H picks, and Upscale 2x on the wide stage picks.
- Encoding: posters, loops, and the originals (18.12).
- The manifest, with each item's `original`.
- The "Reimagined" strip and the feed's "Original" toggle (18.15).
- Upload, then retiring the 142 old stills in the same change.
