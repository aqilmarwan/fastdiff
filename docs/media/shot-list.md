# Shot list

Generated from `web/scripts/media/shots.json` by `pnpm media:shot-list`; do not edit by hand.
The plan these shots serve is docs/frontend-rebuild-prompt.md, section 18: five creative lines,
the icons one of them. Approved at gate 1 (2026-10-27); the renders come back as contact sheets. The
lab behind it is docs/media/reimagined/lab.md. Shots marked "approved pick" keep a select that
gate 2 already approved and are not rendered again.

Every SDXL shot uses the negative prompt: "text, letters, watermark, logo, signature, blurry, low quality, deformed, extra fingers, distorted face, oversaturated". FLUX (Sharp) takes none.

| Group | Shots | Generations to render | At customer prices |
|---|---|---|---|
| A. Stage: hero Resolve shots | 8 | 28 | $0.04 |
| B. Same-quality pairs (Fast against Max, same seed) | 3 | 16 | $0.03 |
| C. Modes: one prompt, every mode | 2 | 9 | $0.01 |
| D. Typography (Sharp, FLUX) | 4 | 27 | $0.05 |
| E. Feed and model rows | 22 | 68 | $0.10 |
| F. Motion loops | 5 | 1,056 | $1.48 |
| **Total** | **44** | **1,204** | **$1.71** |

Customer prices are what the renders would cost a customer; the GPU cost is the container
time in docs/media/production-log.md, against the pass's $50 cap.

## A. Stage: hero Resolve shots

### A1-vert Napoleon's commute

9:16 at 768x1344 · fast · 4 candidates · resolve + depth · for: home stage (phones)

> Napoleon Bonaparte in his black bicorne hat and dark military coat, riding an electric kick scooter down an empty Paris street at blue hour, cobalt-blue headlight, wet cobblestones, Napoleon in the lower third, dark sky above, vertical cinematic shot, deep black shadows, muted palette, 35mm film grain

Line: icons.

Reimagines: Jacques-Louis David, The Emperor Napoleon in His Study at the Tuileries, 1812 ([source](https://commons.wikimedia.org/wiki/File:Jacques-Louis_David_-_The_Emperor_Napoleon_in_His_Study_at_the_Tuileries_-_Google_Art_Project.jpg), Public domain). Approved pick from round reimagined-1, not rendered again.

Lab: L07: recognisable in every mode; new framing.

### A1-wide Napoleon's commute

21:9 at 1536x640 · fast · 4 candidates · resolve + upscale 2x + depth · for: home stage

> Napoleon Bonaparte in his black bicorne hat and dark military coat, riding an electric kick scooter down an empty Paris street at blue hour, cobalt-blue headlight, wet cobblestones, Napoleon on the right third, dark empty street on the left, anamorphic wide shot, deep black shadows, muted palette, 35mm film grain

Line: icons.

Reimagines: Jacques-Louis David, The Emperor Napoleon in His Study at the Tuileries, 1812 ([source](https://commons.wikimedia.org/wiki/File:Jacques-Louis_David_-_The_Emperor_Napoleon_in_His_Study_at_the_Tuileries_-_Google_Art_Project.jpg), Public domain). Approved pick from round reimagined-1, not rendered again.

Lab: L07: recognisable in every mode; new framing.

### A2-vert Glacier perfume

9:16 at 768x1344 · fast · 4 candidates · resolve + depth · for: home stage (phones)

> a perfume bottle carved from clear glacier ice on wet black slate, meltwater beading down its sides, thin cobalt-blue rim light, luxury product photography, bottle in the lower third, empty black space above, vertical cinematic shot, deep black shadows, muted palette, 35mm film grain

Line: products.

Lab: LP1: SDXL draws the ice-filled bottle in every mode.

### A2-wide Glacier perfume

21:9 at 1536x640 · fast · 4 candidates · resolve + upscale 2x + depth · for: home stage

> a perfume bottle carved from clear glacier ice on wet black slate, meltwater beading down its sides, thin cobalt-blue rim light, luxury product photography, bottle on the right third, empty black space on the left, anamorphic wide shot, deep black shadows, muted palette, 35mm film grain

Line: products.

Lab: LP1: SDXL draws the ice-filled bottle in every mode.

### A3-vert Captain Corgi

9:16 at 768x1344 · fast · 4 candidates · resolve + depth · for: home stage (phones)

> a corgi airline pilot in a captain's hat and white shirt with epaulettes, at the controls in a dark cockpit at dusk, cobalt-blue instrument glow, corgi in the lower third, dusk sky through the windscreen above, vertical cinematic shot, deep black shadows, muted palette, 35mm film grain

Line: animals.

Lab: LA3: recognisable and funny in every mode.

### A3-wide Captain Corgi

21:9 at 1536x640 · fast · 8 candidates · resolve + upscale 2x + depth · for: home stage

> a corgi airline pilot in a captain's hat and white shirt with epaulettes, at the controls in a dark cockpit at dusk, cobalt-blue instrument glow, corgi on the right third, dark cockpit on the left, anamorphic wide shot, deep black shadows, muted palette, 35mm film grain

Line: animals.

Lab: LA3: recognisable and funny in every mode.

Revised: 8 candidates: round 1's corgis sat left of centre, or shared the cockpit with a human pilot (gate 2 prep).

### A4-vert Pocket city

9:16 at 768x1344 · fast · 4 candidates · resolve + depth · for: home stage (phones)

> a tilt-shift miniature city at night, tiny glowing towers and streets, cobalt-blue street lights, toy-like scale, shallow depth of field, the city in the lower third, dark haze above, vertical cinematic shot, deep black shadows, muted palette, 35mm film grain

Line: miniatures.

Lab: LM3: SDXL draws the tilt-shift city well and drops the keyboard, so the stage uses the city alone.

### A4-wide Pocket city

21:9 at 1536x640 · fast · 4 candidates · resolve + upscale 2x + depth · for: home stage

> a tilt-shift miniature city at night, tiny glowing towers and streets, cobalt-blue street lights, toy-like scale, shallow depth of field, the city on the right third, dark haze on the left, anamorphic wide shot, deep black shadows, muted palette, 35mm film grain

Line: miniatures.

Lab: LM3: SDXL draws the tilt-shift city well and drops the keyboard, so the stage uses the city alone.

## B. Same-quality pairs (Fast against Max, same seed)

### B1 Lincoln's headshot

16:9 at 1344x768 · fast+max · 4 candidates · pair · for: compare slider

> Abraham Lincoln with his chin beard, black frock coat and bow tie, smiling for a corporate headshot in a glass-walled startup office, soft window key light, cobalt-blue lanyard, 85mm portrait, shallow depth of field, deep black shadows, muted palette, 35mm film grain

Line: icons.

Reimagines: Alexander Gardner, portrait of Abraham Lincoln, 8 November 1863 ([source](https://commons.wikimedia.org/wiki/File:Abraham_Lincoln_O-77_matte_collodion_print.jpg), Public domain). Approved pick from round reimagined-1, not rendered again.

Lab: L08 at 1:1: recognisable in every SDXL mode.

### B2 The night audit

16:9 at 1344x768 · fast+max · 4 candidates · pair · for: compare slider

> a serious barn owl accountant at a cluttered wooden desk at night, calculator, ledgers and paper receipts, one mint green desk lamp, 50mm, shallow depth of field, deep black shadows, muted palette, 35mm film grain

Line: animals.

Lab: LA2: SDXL draws the owl at his desk in every mode (the glasses dropped, so not asked for).

### B3 Jelly chair

16:9 at 1344x768 · fast+max · 4 candidates · pair · for: compare slider

> a mid-century lounge chair made of wobbling translucent cobalt-blue jelly in an empty dark gallery, a single spotlight, furniture product photography, 35mm, deep black shadows, muted palette, 35mm film grain

Line: products.

Lab: LP3: SDXL draws the jelly chair in every mode.

## C. Modes: one prompt, every mode

### C1 The Thinker's laundry

1:1 at 1024x1024 · draft+fast+max+sharp · 4 candidates · every mode · for: modes

> Rodin's bronze statue The Thinker, chin resting on his hand, seated on a bench in an empty laundromat at night, watching one washing machine spin, cold fluorescent light, one mint green machine door, centered, 35mm, deep black shadows, muted palette, 35mm film grain

Line: icons.

Reimagines: Auguste Rodin, The Thinker, 1904 cast ([source](https://commons.wikimedia.org/wiki/File:The_Thinker,_Rodin.jpg), Public domain). Approved pick from round reimagined-1, not rendered again.

Lab: L06: recognisable in all four modes.

### C2 Cloud sneaker

1:1 at 1024x1024 · draft+fast+max+sharp · 4 candidates · every mode · for: modes

> a white running sneaker made of soft cumulus cloud, wisps drifting off its laces, floating above a black studio floor, one mint green sole, hard rim light, sneaker advertisement, centered, 50mm, deep black shadows, muted palette, 35mm film grain

Line: products.

Lab: LP2: lands in all four modes.

## D. Typography (Sharp, FLUX)

### D1 Ludwig Live

1:1 at 1024x1024 · sharp · 9 candidates · typography · for: typography reveal, feed

> A concert poster on a matte black background. Ludwig van Beethoven, wild swept grey hair, stern frown, dark coat and white cravat, stands behind DJ decks under a single cobalt blue spotlight. Large bold condensed sans-serif capitals across the top read "LUDWIG LIVE". Small white capitals at the bottom read "ONE NIGHT ONLY". Clean grid layout, generous margins, high contrast, subtle print texture, professional graphic design.

Line: icons. Category: social.

Reimagines: Joseph Karl Stieler, Portrait of Ludwig van Beethoven, 1820 ([source](https://commons.wikimedia.org/wiki/File:Beethoven.jpg), Public domain). Approved pick from round reimagined-1, not rendered again.

Lab: new; Beethoven proven in Sharp (L12).

Revised: 9 candidates: round 1's letters were misspelled in every one (gate 2 prep).

### D2 Cloud Soda

1:1 at 1024x1024 · sharp · 9 candidates · typography · for: feed

> Studio product photograph of a matte white aluminium can standing on wet black stone, soft white clouds spilling out of its open top and drifting upward. The label reads "CLOUD SODA" in bold black sans-serif capitals. A sharp cobalt rim light outlines the can against a pure black background. Advertising photography, crisp, shallow depth of field.

Line: products. Category: product.

Lab: new; the can and its lettering proven on Sharp (D3, round 1); 9 candidates, as letters need them.

### D3 Sushi City

1:1 at 1024x1024 · sharp · 9 candidates · typography · for: feed

> A restaurant poster on a matte black background. A city skyline built from sushi rolls and nigiri towers glows at blue hour above a soy sauce river with a tiny bridge. Large bold condensed sans-serif capitals across the top read "SUSHI CITY". Clean grid layout, generous margins, high contrast, subtle print texture. Cinematic grade with deep, true blacks and a single cobalt accent; fine 35mm film grain.

Line: food. Category: product.

Lab: LF1: Sharp builds the sushi skyline; 9 candidates for the lettering.

### D4 Now Boarding

1:1 at 1024x1024 · sharp · 9 candidates · typography · for: feed

> A travel poster on a matte black background. A corgi airline pilot in a captain's hat and white shirt with epaulettes smiles from a cockpit window at dusk. Large bold condensed sans-serif capitals across the top read "NOW BOARDING". Small white capitals at the bottom read "WOOF AIR". Clean grid layout, high contrast, subtle print texture, cobalt and white only.

Line: animals. Category: social.

Lab: LA3 on Sharp; 9 candidates for the lettering.

## E. Feed and model rows

### E1 Morning shift

1:1 at 1024x1024 · draft · 4 candidates · still · for: feed, model rows

> a capybara in a tiny cobalt-blue apron pulling an espresso shot at a dark marble cafe bar, steam rising, warm practical light, centered, 50mm, shallow depth of field, deep black shadows, muted palette, 35mm film grain

Line: animals. Category: social.

Lab: LA1: every mode.

### E2 Moss bag

1:1 at 1024x1024 · draft · 4 candidates · still · for: feed, model rows

> a structured handbag made of soft living green moss with a polished brass clasp, on a black marble plinth, hard side light, luxury product photography, centered, 85mm, deep black shadows, muted palette, 35mm film grain

Line: products. Category: product.

Lab: new; the material-twist formula proven (LP1-LP3).

### E3 Harbour town

1:1 at 1024x1024 · draft · 4 candidates · still · for: feed, model rows

> a tilt-shift miniature harbour town at dusk, tiny fishing boats, glowing windows, toy-like scale, one mint green lighthouse, shallow depth of field, centered, deep black shadows, muted palette, 35mm film grain

Line: miniatures. Category: photoreal.

Lab: new; SDXL draws tilt-shift scenes (LM3).

### E4 Night swim

1:1 at 1024x1024 · draft · 4 candidates · still · for: feed, model rows

> a golden retriever lifeguard in a red cap sitting high in a lifeguard chair beside an empty floodlit pool at night, whistle around his neck, cobalt-blue water, centered, 35mm, deep black shadows, muted palette, 35mm film grain

Line: animals. Category: social.

Lab: new; the animals formula proven (LA1-LA3).

### E5 Galaxy watch

1:1 at 1024x1024 · fast · 4 candidates · still · for: feed, model rows

> a luxury wristwatch whose dial is a swirling spiral galaxy, on black velvet, a single hard cobalt-blue rim light, macro product photography, crisp detail, centered, deep black shadows, muted palette, 35mm film grain

Line: products. Category: product.

Lab: new; the material-twist formula proven (LP1-LP3).

### E6 Slow flow

1:1 at 1024x1024 · fast · 4 candidates · still · for: feed, model rows

> a real three-toed sloth, furry and slow, balancing in a calm tree pose on a mint green yoga mat in a dark wooden studio, its long claws raised, soft window light, centered, 50mm, deep black shadows, muted palette, 35mm film grain

Line: animals. Category: social.

Lab: new; the animals formula proven (LA1-LA3).

Revised: the sloth leads, the job described, not named: 'sloth yoga instructor' drew human instructors in all four (gate 2 prep).

### E7 Ski village

1:1 at 1024x1024 · fast · 4 candidates · still · for: feed, model rows

> a tilt-shift miniature ski village at night, tiny chalets with glowing windows, a little chairlift, snow-dusted pines, one mint green gondola, toy-like scale, centered, deep black shadows, muted palette, 35mm film grain

Line: miniatures. Category: photoreal.

Lab: new; SDXL draws the village, not the croissant (LM1), so the village alone.

### E8 The sommelier

1:1 at 1024x1024 · fast · 4 candidates · still · for: feed, model rows

> a grey cat sommelier in a tiny black waistcoat sniffing a glass of red wine in a candlelit stone cellar, wine racks behind, warm light, centered, 85mm, deep black shadows, muted palette, 35mm film grain

Line: animals. Category: photoreal.

Lab: new; the animals formula proven (LA1-LA3).

### E9 Lobby

1:1 at 1024x1024 · max · 4 candidates · still · for: feed, model rows

> a small emperor penguin alone in an empty dark marble hotel lobby at night, wearing a tiny cobalt-blue bellhop jacket and pillbox hat, standing beside a brass luggage cart, warm chandelier light, centered, 35mm, deep black shadows, muted palette, 35mm film grain

Line: animals. Category: social.

Lab: new; the animals formula proven (LA1-LA3).

Revised: the penguin alone, in an empty lobby: 'penguin bellhop' drew human bellhops, and 'a penguin wearing a bellhop jacket' drew one beside a human (gate 2 prep).

### E10 Leg day

1:1 at 1024x1024 · max · 4 candidates · still · for: feed, model rows

> Rodin's bronze statue The Thinker, chin resting on his hand, seated on a gym bench between sets, dumbbells at his feet, dark gym, one mint green dumbbell rack, hard overhead light, centered, 35mm, deep black shadows, muted palette, 35mm film grain

Line: icons. Category: photoreal.

Reimagines: Auguste Rodin, The Thinker, 1904 cast ([source](https://commons.wikimedia.org/wiki/File:The_Thinker,_Rodin.jpg), Public domain). Approved pick from round reimagined-1, not rendered again.

Lab: new gag; The Thinker proven (L06).

### E11 Ice chess

1:1 at 1024x1024 · max · 4 candidates · still · for: feed, model rows

> a chess set carved from clear blue ice on a black board, pieces melting slightly, droplets on the squares, hard rim light, luxury product photography, centered, macro, deep black shadows, muted palette, 35mm film grain

Line: products. Category: product.

Lab: new; the ice material proven (LP1).

### E12 Fox on the case

1:1 at 1024x1024 · max · 4 candidates · still · for: feed, model rows

> a red fox detective in a trench coat and fedora under a streetlamp in a rain-soaked alley at night, cobalt-blue neon reflections, centered, 50mm, deep black shadows, muted palette, 35mm film grain

Line: animals. Category: photoreal.

Lab: new; the animals formula proven (LA1-LA3).

### E13 Drive-thru

1:1 at 1024x1024 · sharp · 7 candidates · still · for: feed, model rows

> candid photograph of a real woman dressed and posed exactly like the Mona Lisa, faint smile, dark veil over long dark hair, leaning out of a fast-food drive-thru window at night handing over a paper bag, cobalt-blue neon menu glow, 50mm, shallow depth of field, deep black shadows, muted palette, 35mm film grain

Line: icons. Category: social.

Reimagines: Leonardo da Vinci, Mona Lisa, 1503-1506 ([source](https://commons.wikimedia.org/wiki/File:Mona_Lisa,_by_Leonardo_da_Vinci,_from_C2RMF_retouched.jpg), Public domain). Approved pick from round reimagined-1, not rendered again.

Lab: L01b: Sharp lands it; SDXL draws the painting.

Revised: 7 candidates: round 1's seeds missed the composition or the prop (gate 2 prep).

### E14 Croissant slopes

1:1 at 1024x1024 · sharp · 3 candidates · still · for: feed, model rows

> a miniature ski resort on top of a flaky croissant, tiny chairlift and snow-dusted pine trees, powdered sugar snow, one mint green chairlift cabin, tilt-shift macro photography, soft window light, centered, deep black shadows, muted palette, 35mm film grain

Line: miniatures. Category: product.

Lab: LM1: only Sharp keeps the croissant.

### E15 Teacup harbour

1:1 at 1024x1024 · sharp · 3 candidates · still · for: feed, model rows

> a tiny fishing harbour inside a white porcelain teacup at night, miniature boats with lit windows on dark tea, a lighthouse on the rim, cobalt-blue moonlight, tilt-shift macro photography, centered, deep black shadows, muted palette, 35mm film grain

Line: miniatures. Category: photoreal.

Lab: LM2: only Sharp puts the harbour in the tea.

### E16 Coupon

1:1 at 1024x1024 · sharp · 3 candidates · still · for: feed, model rows

> a discount store aisle under fluorescent light, where Mansa Musa, the medieval king of Mali, in a gold crown and gold robes, compares two price tags with a coupon in hand, one mint green price tag, candid photograph, 35mm, deep black shadows, muted palette, 35mm film grain

Line: icons. Category: social.

Reimagines: Abraham Cresques (attributed), Catalan Atlas, sheet 6, 1375 ([source](https://commons.wikimedia.org/wiki/File:Catalan_Atlas_BNF_Sheet_6_Mansa_Musa.jpg), Public domain). Approved pick from round reimagined-1, not rendered again.

Lab: L11b: only Sharp keeps him in the store.

### E17 Sushi skyline

1:1 at 1024x1024 · sharp · 3 candidates · still · for: feed, model rows

> a city skyline made of sushi rolls and nigiri towers at blue hour, a soy sauce river with a tiny bridge, cobalt-blue sky, cinematic food photography, centered, 50mm, deep black shadows, muted palette, 35mm film grain

Line: food. Category: product.

Lab: LF1: only Sharp builds the skyline.

### E18 Pancake range

1:1 at 1024x1024 · sharp · 3 candidates · still · for: feed, model rows

> a mountain range made of a tall stack of fluffy pancakes at sunrise, maple syrup waterfalls pouring down the cliffs, butter snowcaps, a tiny hot-air balloon drifting past, cinematic food photography, centered, deep black shadows, muted palette, 35mm film grain

Line: food. Category: product.

Lab: new; Sharp builds food landscapes (LF1).

### E19 Headliner

9:16 at 768x1344 · fast · 4 candidates · still · for: feed

> Ludwig van Beethoven with wild swept grey hair, stern frown, dark coat and white cravat, DJing in a nightclub booth, hands on the mixer, cobalt-blue stage light through haze, crowd silhouettes, vertical shot, 35mm, deep black shadows, muted palette, 35mm film grain

Line: icons. Category: social.

Reimagines: Joseph Karl Stieler, Portrait of Ludwig van Beethoven, 1820 ([source](https://commons.wikimedia.org/wiki/File:Beethoven.jpg), Public domain). Approved pick from round reimagined-1, not rendered again.

Lab: L12 as tested, vertical.

### E20 High rise

9:16 at 768x1344 · fast · 4 candidates · still · for: feed

> a giraffe window cleaner on a hanging platform outside a glass skyscraper at dusk, squeegee in mouth, city lights far below, cobalt-blue glass, vertical shot, 35mm, deep black shadows, muted palette, 35mm film grain

Line: animals. Category: social.

Lab: new; the animals formula proven (LA1-LA3).

### E21 Dessert pass

16:9 at 1344x768 · fast · 4 candidates · still · for: feed

> a hedgehog in a white toque plating tiny desserts with tweezers in a dark restaurant kitchen, warm rim light, a cobalt enamel plate, shallow depth of field, 50mm, deep black shadows, muted palette, 35mm film grain

Line: animals. Category: photoreal.

Lab: new; the animals formula proven (LA1-LA3).

### E22 Cloud sofa

16:9 at 1344x768 · fast · 4 candidates · still · for: feed

> a three-seat sofa made entirely of soft white cumulus cloud, puffy cushions of cloud, hovering a foot above the floor of a dark minimal living room, one mint green throw, warm floor lamp, 35mm, deep black shadows, muted palette, 35mm film grain

Line: products. Category: product.

Lab: new; the cloud material proven (LP2).

Revised: the cloud is the sofa's material, said twice: round 1 drew a cloud beside an ordinary sofa (gate 2 prep).

## F. Motion loops

### F1 Wave in a cup

1:1 at 1024x1024 · sharp · 2 candidates · seed loop, radius 0.35 · for: motion, FLUX model reel

> a tiny Great Wave off Kanagawa with Hokusai's claw-like white foam rising and curling out of a white espresso cup, spray in the air, black marble cafe counter, morning window light, cobalt-blue water, macro product photography, shallow depth of field, deep black shadows, muted palette, 35mm film grain

Line: icons.

Reimagines: Katsushika Hokusai, The Great Wave off Kanagawa, c. 1830-1832 ([source](https://commons.wikimedia.org/wiki/File:Tsunami_by_hokusai_19th_century.jpg), Public domain). Approved pick from round reimagined-1, not rendered again.

Lab: E17's prompt; water and spray loop well.

### F2 Glacier perfume, melting

1:1 at 1024x1024 · fast · 2 candidates · seed loop, radius 0.12 · for: motion

> a perfume bottle carved from clear glacier ice on wet black slate, meltwater beading down its sides, thin cobalt-blue rim light, luxury product photography, centered, deep black shadows, muted palette, 35mm film grain

Line: products.

Lab: LP1; water breathes well in a seed loop.

### F3 Cake flavours

1:1 at 1024x1024 · fast · 2 candidates · concept morph · for: motion

Keyframes, in order:

- a tall layered strawberry cake floating among whipped cream clouds, cinematic food photography, centered, deep black shadows, muted palette, 35mm film grain
- a tall layered matcha cake floating among whipped cream clouds, cinematic food photography, centered, deep black shadows, muted palette, 35mm film grain
- a tall layered dark chocolate cake floating among whipped cream clouds, cinematic food photography, centered, deep black shadows, muted palette, 35mm film grain
- a tall layered blueberry cake floating among whipped cream clouds, cinematic food photography, centered, deep black shadows, muted palette, 35mm film grain

Line: food.

Lab: LF2: SDXL draws the floating layer cake among cream clouds; morph untested.

### F4 Jelly colourways

1:1 at 1024x1024 · fast · 2 candidates · concept morph · for: motion

Keyframes, in order:

- a mid-century lounge chair made of wobbling translucent cobalt-blue jelly in an empty dark gallery, a single spotlight, furniture product photography, centered, deep black shadows, muted palette, 35mm film grain
- a mid-century lounge chair made of wobbling translucent mint green jelly in an empty dark gallery, a single spotlight, furniture product photography, centered, deep black shadows, muted palette, 35mm film grain
- a mid-century lounge chair made of wobbling translucent amber jelly in an empty dark gallery, a single spotlight, furniture product photography, centered, deep black shadows, muted palette, 35mm film grain
- a mid-century lounge chair made of wobbling translucent clear jelly in an empty dark gallery, a single spotlight, furniture product photography, centered, deep black shadows, muted palette, 35mm film grain

Line: products.

Lab: LP3: SDXL draws the jelly chair; morph untested.

### F5 Village seasons

16:9 at 1344x768 · fast · 2 candidates · concept morph · for: motion

Keyframes, in order:

- a tilt-shift miniature mountain village, tiny chalets and pines, in spring blossom, toy-like scale, cinematic wide shot, deep black shadows, muted palette, 35mm film grain
- a tilt-shift miniature mountain village, tiny chalets and pines, in summer green, toy-like scale, cinematic wide shot, deep black shadows, muted palette, 35mm film grain
- a tilt-shift miniature mountain village, tiny chalets and pines, in golden autumn, toy-like scale, cinematic wide shot, deep black shadows, muted palette, 35mm film grain
- a tilt-shift miniature mountain village, tiny chalets and pines, under fresh snow at night with glowing windows, toy-like scale, cinematic wide shot, deep black shadows, muted palette, 35mm film grain

Line: miniatures.

Lab: SDXL draws tilt-shift villages (E3, E7 formula); morph untested.
