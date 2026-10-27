# The lab: what our models can draw, line by line

Before each shot list (docs/frontend-rebuild-prompt.md, section 18), every
line was rendered in every mode on the serving engines, 2026-10-27: the icons
in `web/scripts/media/icons.json` (rounds 1 and 2, 138 images), then the four
other creative lines (round 3, 96 images). The prompts are
`web/scripts/media/lab.json`, rendered with

```
modal run serverless/modal_media.py::stills --file web/scripts/media/lab.json
```

In rounds 1 and 2 each row starts with the icon's research image (public
domain or CC0, Wikimedia Commons), then the candidates, labelled with mode and
seed; round 3's rows are candidates only.

## Round 1: 12 icons, every mode, 2 seeds

![Mona Lisa, Girl with a Pearl Earring, American Gothic](round1-a.jpg)
![The Scream, The Great Wave, The Thinker](round1-b.jpg)
![Napoleon, Lincoln, Cleopatra](round1-c.jpg)
![Nefertiti, Mansa Musa, Beethoven](round1-d.jpg)

## Round 2: the misses, rewritten (Fast and Sharp, 3 seeds)

![Mona Lisa, Pearl Earring, American Gothic, Great Wave](round2-a.jpg)
![Cleopatra, Nefertiti, Mansa Musa](round2-b.jpg)

## What it showed

**Draft, Fast and Max draw the same picture at the same seed.** The INT8 and
fp16 engines agree closely enough that recognition is a question of the model
family (SDXL against FLUX), not of the mode. The comparison groups (B, C) stay
honest: the difference between modes is time and price, not the joke.

| Icon | SDXL (Draft, Fast, Max) | Sharp (FLUX) | In the shot list |
|---|---|---|---|
| The Thinker | Yes, every candidate | Yes | Every mode |
| Napoleon | Yes, every candidate | Yes | Every SDXL mode, stage |
| Beethoven | Yes, every candidate | Yes | Every mode, stage |
| Lincoln | Yes, the strongest likeness | Weaker: younger, generic | SDXL only |
| Cleopatra | By costume, with the robe (round 2) | By costume; one candidate lost the robe | Every mode; the rubric rejects a slipped robe |
| The Scream | As a painted figure, not a photo | As a man in the pose, beside the painting | SDXL; Sharp for typography |
| American Gothic | Round 2 only, weakly | Yes: pitchfork, glasses, the pose | Sharp |
| Mona Lisa | Round 1 drew the framed painting; round 2 a woman in a veil, weakly | Yes | Sharp |
| Girl with a Pearl Earring | The costume, never the earbud | Yes, and the earbud in 1 of 3 | Sharp, 4 candidates |
| Nefertiti | The crown dominates: blue-skinned bust, never the headset | Yes, headset in 3 of 3 | Sharp; the bust in a morph (F4) |
| Mansa Musa | Stays on his throne, or fills the store with gold | Yes, in the aisle with the coupon | Sharp |
| The Great Wave | Prints the wave on the cup | Raises the wave out of the cup, 2 of 3 | Sharp |

**The rule the shot list follows:** SDXL draws an icon it knows as a
figure in a costume, and it keeps the scene. It drops **the prop the joke
depends on** (the earbud, the headset, the coupon, the wave leaving the cup)
and, when the icon is a painting, it paints the painting. So prop gags go to
Sharp, figure gags to SDXL, and the wide stage (SDXL only, since Sharp serves
square) uses figure gags.

**Prompt grammar learned:**

- Name a painted person as a person: "a real woman dressed and posed exactly
  like the Mona Lisa", "Vermeer's Girl with a Pearl Earring come to life".
  "The Mona Lisa from Leonardo da Vinci's painting" gets the painting.
- Lead with the scene when the icon is strong enough to swallow it: "a
  discount store aisle under fluorescent light, where Mansa Musa..." kept FLUX
  in the store; SDXL still drifted.
- Name the costume cues from the source (`cues` in icons.json): they carry
  recognition where there is no face to copy (Cleopatra, Nefertiti).
- Dress the scene for the guardrails: Cleopatra "in a white linen robe", not
  in a bath. One Sharp candidate still let the robe slip; the curation rubric
  rejects it.

**Curation catches for gate 2:**

- Sharp sometimes draws Nefertiti's crown ornament as a cross; reject it
  (no religious symbols).
- SDXL's lettering is garbled where a sign appears (Mona Lisa, round 2); the
  SDXL negative prompt already asks for no text, and text-bearing shots go to
  Sharp.

## Round 3: the other lines, every mode, 2 seeds

![Impossible products: glacier perfume, cloud sneaker, jelly chair](round3-products.jpg)
![Animals with jobs: capybara at the espresso machine, owl accountant, corgi pilot](round3-animals.jpg)
![Miniature worlds: croissant ski resort, teacup harbour, keyboard city](round3-miniatures.jpg)
![Food as something else: sushi skyline, cake planet, lasagne canyon](round3-food.jpg)

| Line | SDXL (Draft, Fast, Max) | Sharp (FLUX) |
|---|---|---|
| Impossible products | Yes: the ice-filled bottle, the cloud-soled sneaker, the cobalt jelly chair (backgrounds run light; the grade words need to lead) | Yes, darker and closer to the grade; one bottle grew a garbled label |
| Animals with jobs | Yes, every one: the corgi pilot, the capybara at the espresso machine, the owl at his desk (without the glasses asked for) | Yes, the owl with his glasses |
| Miniature worlds | The tilt-shift scene alone: a life-size cabin instead of the croissant, the harbour painted onto the cup, the city without its keyboard | Yes: the resort on the croissant, the harbour in the tea, the city rising from the keys |
| Food as something else | No: a pattern of sushi or a real city, a layer cake rather than a planet, a real canyon | The sushi skyline, yes; the cake planet comes out tiny; the lasagne canyon becomes a real canyon at sunset |

**The rule, extended:** SDXL draws a subject in a scene, and that covers
animals at work and products made of a wrong material. When the joke is a
relation between two things (a world on an object, a food built into a
place), SDXL keeps one and loses the other, as it lost the icons' props. So
miniatures-on-objects and food go to Sharp, and the shot list's tilt-shift
scenes for SDXL leave the object out. The lasagne canyon is dropped; the cake
is used as a floating layer cake (F3), which SDXL draws.

## Cost

| Run | Images | Warm GPU (summed) |
|---|---|---|
| Round 1 | 96 | about 3 min |
| Round 2 | 42 | about 1.3 min |
| Round 3 | 96 | about 3.0 min |

Modal billed $0.44 for rounds 1 and 2 (`centshot-media`, 2026-10-27 03:00
UTC hour); round 3 is about $0.30 more (96 images, 3.0 warm GPU-min), logged
in docs/media/production-log.md. Median warm GPU per image: Draft
1.27 s, Fast 1.84 s, Max 2.56 s, Sharp 1.82 s.
