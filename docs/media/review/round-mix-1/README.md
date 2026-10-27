# The mix, round 1: candidates and picks

The shot list (five creative lines, docs/frontend-rebuild-prompt.md, section 18) was approved at gate 1 on 2026-10-27, with "approve and execute": render, pick, and put the mix on the site. These sheets are the record of the picks; any pick can still be swapped for another candidate on its row before the branch merges. Each sheet shows every candidate with its seed and CLIP score against its prompt; picks are outlined in blue and labelled PICK, and `picks.json` holds each pick and its reason. `python pipelines/media_review.py sheets --round mix-1` redraws them.

The icon shots (A1, B1, C1, D1, E10, E13, E16, E19, F1) keep the picks approved at gate 2 of round reimagined-1 and were not rendered again; their rows here show those candidates.

| Sheet | What |
|---|---|
| `A.jpg` | Stage, 21:9 and 9:16: Napoleon (icons), the glacier perfume (products), the corgi pilot (animals), the pocket city (miniatures) |
| `B.jpg` | Fast against Max at the same seed: Lincoln, the owl accountant, the jelly chair |
| `C.jpg` | One prompt in every mode: The Thinker, the cloud sneaker |
| `D.jpg` | Typography on Sharp, 9 candidates each: LUDWIG LIVE, CLOUD SODA, SUSHI CITY, NOW BOARDING |
| `E.jpg` | Feed and model rows, every line |
| `F.jpg` | Motion loops: three frames of each candidate |

## What needs your eye

- **A3-wide (Captain Corgi, wide):** in eight candidates, the corgis wearing a captain's cap sit left of centre, where the headline goes, or share the cockpit with a human pilot. The pick is the only corgi on the right third, and it wears a collar, not the cap. The tall cut (A3-vert) has the cap.
- **A2 and A4 on the stage:** the glacier perfume's backdrop runs grey and the pocket city fills the frame; the stage's left scrim keeps the headline legible on both (checked in Chrome).
- **Three prompts rewritten after review:**
  - E6 and E9: "sloth yoga instructor" and "penguin bellhop" drew human instructors and bellhops, because the job word beat the animal. The animal now leads and the job is described rather than named.
  - E22: "a sofa made of cloud" drew a cloud beside an ordinary sofa.
  - Their first candidates are in `.media-work/<shot>/superseded*/`.
- **B3 (jelly chair) and F4 (its colourways)** read as glossy cobalt plastic more than jelly; the median rule picks B3's pair regardless.
- **E11 (ice chess):** the king carries the usual cross finial, chess iconography rather than a religious symbol; noted against the rubric.
- **D4 (NOW BOARDING):** letter-perfect in two candidates; 354464752's cap badge reads as a cross, so 307066871 is the pick.

## What was made of it

- **The manifest is the mix:** 56 items plus 7 social cuts. The icon items stay (their files were already on R2); everything the icon round put elsewhere is replaced.
- **Stage:** A1 (icon) plus six new Resolves (forming look, noise filmstrips), the wides upscaled 2x, all with depth maps.
- **Studio empty states:** The Thinker (icons), the cloud sneaker (products), the cat sommelier (animals).
- **Loops:** F1 (icon), F2 and F5 at 720 px, F3 and F4 at 540 px (grain-heavy morphs, within the 350 KB budget).
- **Social:** Resolve cuts of Napoleon, the perfume and the corgi; the cake and village morphs; LUDWIG LIVE.
- **Uploaded:** 318 new files; all 441 the manifest lists are verified through media.centshot.ai.
