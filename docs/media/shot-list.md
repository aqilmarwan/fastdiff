# Shot list

Generated from `web/scripts/media/shots.json` by `pnpm media:shot-list`; do not edit by hand.
The plan these shots serve is docs/frontend-rebuild-prompt.md, section 18 (Reimagined). Approved
at gate 1 (2026-10-27); the renders come back as contact sheets for the second gate. The icon
lab behind it is docs/media/reimagined/lab.md.

Every SDXL shot uses the negative prompt: "text, letters, watermark, logo, signature, blurry, low quality, deformed, extra fingers, distorted face, oversaturated". FLUX (Sharp) takes none.

| Group | Shots | Generations to render | At customer prices |
|---|---|---|---|
| A. Stage: hero Resolve shots | 8 | 40 | $0.06 |
| B. Same-quality pairs (Fast against Max, same seed) | 3 | 24 | $0.04 |
| C. Modes: one prompt, every mode | 2 | 18 | $0.03 |
| D. Typography (Sharp, FLUX) | 4 | 36 | $0.07 |
| E. Feed and model rows | 22 | 95 | $0.15 |
| F. Motion loops | 5 | 1,176 | $1.74 |
| **Total** | **44** | **1,389** | **$2.08** |

Customer prices are what the renders would cost a customer; the GPU cost is the container
time in docs/media/production-log.md, against the pass's $50 cap.

## A. Stage: hero Resolve shots

### A1-wide Napoleon's commute

21:9 at 1536x640 · fast · 4 candidates · resolve + upscale 2x + depth · for: home stage

> Napoleon Bonaparte in his black bicorne hat and dark military coat, riding an electric kick scooter down an empty Paris street at blue hour, cobalt-blue headlight, wet cobblestones, Napoleon on the right third, dark empty street on the left, anamorphic wide shot, deep black shadows, muted palette, 35mm film grain

Reimagines: Jacques-Louis David, The Emperor Napoleon in His Study at the Tuileries, 1812 ([source](https://commons.wikimedia.org/wiki/File:Jacques-Louis_David_-_The_Emperor_Napoleon_in_His_Study_at_the_Tuileries_-_Google_Art_Project.jpg), Public domain).

Lab: L07: recognisable in every mode; new framing.

### A1-vert Napoleon's commute

9:16 at 768x1344 · fast · 4 candidates · resolve + depth · for: home stage (phones)

> Napoleon Bonaparte in his black bicorne hat and dark military coat, riding an electric kick scooter down an empty Paris street at blue hour, cobalt-blue headlight, wet cobblestones, Napoleon in the lower third, dark sky above, vertical cinematic shot, deep black shadows, muted palette, 35mm film grain

Reimagines: Jacques-Louis David, The Emperor Napoleon in His Study at the Tuileries, 1812 ([source](https://commons.wikimedia.org/wiki/File:Jacques-Louis_David_-_The_Emperor_Napoleon_in_His_Study_at_the_Tuileries_-_Google_Art_Project.jpg), Public domain).

Lab: L07: recognisable in every mode; new framing.

### A2-wide Lincoln's night bus

21:9 at 1536x640 · fast · 8 candidates · resolve + upscale 2x + depth · for: home stage

> Abraham Lincoln with his chin beard, black top hat and frock coat, waiting alone at a rain-soaked bus stop at night, holding a takeaway coffee, the shelter's cobalt-blue light, Lincoln on the right third, dark empty road on the left, anamorphic wide shot, deep black shadows, muted palette, 35mm film grain

Reimagines: Alexander Gardner, portrait of Abraham Lincoln, 8 November 1863 ([source](https://commons.wikimedia.org/wiki/File:Abraham_Lincoln_O-77_matte_collodion_print.jpg), Public domain).

Lab: L08: recognisable in every SDXL mode; new scene.

Revised: 8 candidates: round 1's seeds missed the composition or the prop (gate 2 prep).

### A2-vert Lincoln's night bus

9:16 at 768x1344 · fast · 8 candidates · resolve + depth · for: home stage (phones)

> Abraham Lincoln with his chin beard, black top hat and frock coat, waiting alone at a rain-soaked bus stop at night, holding a takeaway coffee, the shelter's cobalt-blue light, Lincoln in the lower third, dark rain above, vertical cinematic shot, deep black shadows, muted palette, 35mm film grain

Reimagines: Alexander Gardner, portrait of Abraham Lincoln, 8 November 1863 ([source](https://commons.wikimedia.org/wiki/File:Abraham_Lincoln_O-77_matte_collodion_print.jpg), Public domain).

Lab: L08: recognisable in every SDXL mode; new scene.

Revised: 8 candidates: round 1's seeds missed the composition or the prop (gate 2 prep).

### A3-wide Beethoven's set

21:9 at 1536x640 · fast · 4 candidates · resolve + upscale 2x + depth · for: home stage

> Ludwig van Beethoven with wild swept grey hair, stern frown, dark coat and white cravat, DJing in a nightclub booth, hands on the mixer, cobalt-blue stage light through haze, Beethoven on the right third, dark hazy club on the left, anamorphic wide shot, deep black shadows, muted palette, 35mm film grain

Reimagines: Joseph Karl Stieler, Portrait of Ludwig van Beethoven, 1820 ([source](https://commons.wikimedia.org/wiki/File:Beethoven.jpg), Public domain).

Lab: L12: recognisable in every mode; new framing.

### A3-vert Beethoven's set

9:16 at 768x1344 · fast · 4 candidates · resolve + depth · for: home stage (phones)

> Ludwig van Beethoven with wild swept grey hair, stern frown, dark coat and white cravat, DJing in a nightclub booth, hands on the mixer, cobalt-blue stage light through haze, Beethoven in the lower third, haze and darkness above, vertical cinematic shot, deep black shadows, muted palette, 35mm film grain

Reimagines: Joseph Karl Stieler, Portrait of Ludwig van Beethoven, 1820 ([source](https://commons.wikimedia.org/wiki/File:Beethoven.jpg), Public domain).

Lab: L12: recognisable in every mode; new framing.

### A4-wide Cleopatra's road trip

21:9 at 1536x640 · fast · 4 candidates · resolve + upscale 2x + depth · for: home stage

> Cleopatra, queen of ancient Egypt, gold headdress, at the wheel of a mint green vintage convertible, close side view, parked on a white salt flat at deep dusk under a dark indigo sky, car on the right third, empty dark horizon on the left, anamorphic wide shot, deep black shadows, muted palette, 35mm film grain

Reimagines: Portrait head of Cleopatra VII, Altes Museum Berlin, 40-30 BC ([source](https://commons.wikimedia.org/wiki/File:Kleopatra-VII.-Altes-Museum-Berlin1.jpg), Public domain).

Lab: L09: recognisable by costume in every mode; new scene.

Revised: Cleopatra at the wheel and seen close, dusk named plainly; round 1 drew the car alone in daylight (gate 2 prep).

### A4-vert Cleopatra's road trip

9:16 at 768x1344 · fast · 4 candidates · resolve + depth · for: home stage (phones)

> Cleopatra, queen of ancient Egypt, gold headdress, black kohl eyeliner, driving a mint green vintage convertible across a white salt flat at deep dusk, water mirroring a dark indigo sky, car in the lower third, dark indigo sky above, vertical cinematic shot, deep black shadows, muted palette, 35mm film grain

Reimagines: Portrait head of Cleopatra VII, Altes Museum Berlin, 40-30 BC ([source](https://commons.wikimedia.org/wiki/File:Kleopatra-VII.-Altes-Museum-Berlin1.jpg), Public domain).

Lab: L09: recognisable by costume in every mode; new scene.

## B. Same-quality pairs (Fast against Max, same seed)

### B1 Lincoln's headshot

16:9 at 1344x768 · fast+max · 4 candidates · pair · for: compare slider

> Abraham Lincoln with his chin beard, black frock coat and bow tie, smiling for a corporate headshot in a glass-walled startup office, soft window key light, cobalt-blue lanyard, 85mm portrait, shallow depth of field, deep black shadows, muted palette, 35mm film grain

Reimagines: Alexander Gardner, portrait of Abraham Lincoln, 8 November 1863 ([source](https://commons.wikimedia.org/wiki/File:Abraham_Lincoln_O-77_matte_collodion_print.jpg), Public domain).

Lab: L08 at 1:1: recognisable in every SDXL mode.

### B2 Beethoven's crate dig

16:9 at 1344x768 · fast+max · 4 candidates · pair · for: compare slider

> Ludwig van Beethoven with wild swept grey hair and white cravat, flipping through vinyl records in a dim record shop, one cobalt-blue record sleeve in his hands, warm practical light, 50mm, shallow depth of field, deep black shadows, muted palette, 35mm film grain

Reimagines: Joseph Karl Stieler, Portrait of Ludwig van Beethoven, 1820 ([source](https://commons.wikimedia.org/wiki/File:Beethoven.jpg), Public domain).

Lab: new gag; Beethoven proven (L12).

### B3 The Scream at the till

16:9 at 1344x768 · fast+max · 4 candidates · pair · for: compare slider

> the screaming figure from Edvard Munch's The Scream, hands pressed to cheeks, mouth open, staring at a very long paper receipt at a supermarket self-checkout, harsh fluorescent light, one cobalt-blue checkout screen, 35mm, deep black shadows, muted palette, 35mm film grain

Reimagines: Edvard Munch, The Scream, 1893 ([source](https://commons.wikimedia.org/wiki/File:Edvard_Munch,_1893,_The_Scream,_oil,_tempera_and_pastel_on_cardboard,_91_x_73_cm,_National_Gallery_of_Norway.jpg), Public domain).

Lab: L04: SDXL draws a painted figure, recognisable in every mode.

## C. Modes: one prompt, every mode

### C1 The Thinker's laundry

1:1 at 1024x1024 · draft+fast+max+sharp · 4 candidates · every mode · for: modes

> Rodin's bronze statue The Thinker, chin resting on his hand, seated on a bench in an empty laundromat at night, watching one washing machine spin, cold fluorescent light, one mint green machine door, centered, 35mm, deep black shadows, muted palette, 35mm film grain

Reimagines: Auguste Rodin, The Thinker, 1904 cast ([source](https://commons.wikimedia.org/wiki/File:The_Thinker,_Rodin.jpg), Public domain).

Lab: L06: recognisable in all four modes.

### C2 Cleopatra's routine

1:1 at 1024x1024 · draft+fast+max+sharp · 4 candidates · every mode · for: modes

> Cleopatra, queen of ancient Egypt, gold headdress, heavy black kohl eyeliner, braided black hair, in a white linen robe applying face cream at a dark marble bathroom mirror, skincare advertisement, one mint green jar on the counter, soft window light, 85mm portrait, deep black shadows, muted palette, 35mm film grain

Reimagines: Portrait head of Cleopatra VII, Altes Museum Berlin, 40-30 BC ([source](https://commons.wikimedia.org/wiki/File:Kleopatra-VII.-Altes-Museum-Berlin1.jpg), Public domain).

Lab: L09b: recognisable in Fast and Sharp; reject any candidate with the robe off the shoulder.

## D. Typography (Sharp, FLUX)

### D1 Ludwig Live

1:1 at 1024x1024 · sharp · 9 candidates · typography · for: typography reveal, feed

> A concert poster on a matte black background. Ludwig van Beethoven, wild swept grey hair, stern frown, dark coat and white cravat, stands behind DJ decks under a single cobalt blue spotlight. Large bold condensed sans-serif capitals across the top read "LUDWIG LIVE". Small white capitals at the bottom read "ONE NIGHT ONLY". Clean grid layout, generous margins, high contrast, subtle print texture, professional graphic design.

Reimagines: Joseph Karl Stieler, Portrait of Ludwig van Beethoven, 1820 ([source](https://commons.wikimedia.org/wiki/File:Beethoven.jpg), Public domain). Category: social.

Lab: new; Beethoven proven in Sharp (L12).

Revised: 9 candidates: round 1's letters were misspelled in every one (gate 2 prep).

### D2 Mona's

1:1 at 1024x1024 · sharp · 9 candidates · typography · for: feed

> A small fast-food drive-thru at night, photographed straight on with a 35mm lens. A real woman dressed and posed exactly like the Mona Lisa, faint smile, dark veil over long dark hair, leans out of the window holding a paper bag. A glowing sign above her reads "MONA'S" in cobalt blue neon script. Wet asphalt reflects the light. Cinematic grade with deep, true blacks and a single cobalt accent; fine 35mm film grain.

Reimagines: Leonardo da Vinci, Mona Lisa, 1503-1506 ([source](https://commons.wikimedia.org/wiki/File:Mona_Lisa,_by_Leonardo_da_Vinci,_from_C2RMF_retouched.jpg), Public domain). Category: product.

Lab: new; Mona Lisa proven in Sharp (L01, L01b).

Revised: 9 candidates: round 1's letters were misspelled in every one (gate 2 prep).

### D3 Big Wave

1:1 at 1024x1024 · sharp · 9 candidates · typography · for: feed

> Studio product photograph of a matte white aluminium can standing on wet black stone, wrapped in a print of Hokusai's Great Wave off Kanagawa, claw-like white foam on deep blue water. The label reads "BIG WAVE" in bold black sans-serif capitals. Cold droplets bead on the metal and a sharp cobalt rim light outlines the can against a pure black background. Advertising photography, crisp, shallow depth of field.

Reimagines: Katsushika Hokusai, The Great Wave off Kanagawa, c. 1830-1832 ([source](https://commons.wikimedia.org/wiki/File:Tsunami_by_hokusai_19th_century.jpg), Public domain). Category: product.

Lab: new; the Great Wave prints faithfully in every mode (L05).

Revised: 9 candidates: round 1's letters were misspelled in every one (gate 2 prep).

### D4 Thumbnail

1:1 at 1024x1024 · sharp · 9 candidates · typography · for: feed, social

> A video thumbnail composition. On the right, the screaming figure from Edvard Munch's The Scream, hands pressed to cheeks, mouth open, holds up a very long paper receipt. On the left, huge bold white sans-serif capitals read "MY BILL??". Dark charcoal background with a soft cobalt glow, strong rim light on the figure, high contrast, crisp, colours limited to blue, white and black.

Reimagines: Edvard Munch, The Scream, 1893 ([source](https://commons.wikimedia.org/wiki/File:Edvard_Munch,_1893,_The_Scream,_oil,_tempera_and_pastel_on_cardboard,_91_x_73_cm,_National_Gallery_of_Norway.jpg), Public domain). Category: social.

Lab: new; The Scream proven in Sharp (L04).

Revised: 9 candidates: round 1's letters were misspelled in every one (gate 2 prep).

## E. Feed and model rows

### E1 Flat-pack

1:1 at 1024x1024 · draft · 4 candidates · still · for: feed, model rows

> candid photograph of a modern living room floor covered in flat-pack furniture boards and screws, where Napoleon Bonaparte in his black bicorne hat and military coat sits puzzling over the instruction manual, one cobalt-blue allen key, warm lamp light, centered, 35mm, deep black shadows, muted palette, 35mm film grain

Reimagines: Jacques-Louis David, The Emperor Napoleon in His Study at the Tuileries, 1812 ([source](https://commons.wikimedia.org/wiki/File:Jacques-Louis_David_-_The_Emperor_Napoleon_in_His_Study_at_the_Tuileries_-_Google_Art_Project.jpg), Public domain). Category: photoreal.

Lab: new gag; Napoleon proven (L07).

Revised: the scene and the manual lead, as a photograph; round 1 drew period oil paintings with no flat-pack (gate 2 prep).

### E2 House blend

1:1 at 1024x1024 · draft · 4 candidates · still · for: feed, model rows

> Ludwig van Beethoven with wild swept grey hair and white cravat, holding up a matte cobalt-blue bag of coffee beans in a dark coffee roastery, coffee brand advertisement, warm window light, centered, 50mm, shallow depth of field, deep black shadows, muted palette, 35mm film grain

Reimagines: Joseph Karl Stieler, Portrait of Ludwig van Beethoven, 1820 ([source](https://commons.wikimedia.org/wiki/File:Beethoven.jpg), Public domain). Category: product.

Lab: new gag; Beethoven proven (L12).

### E3 Snack break

1:1 at 1024x1024 · draft · 4 candidates · still · for: feed, model rows

> Rodin's bronze statue The Thinker, chin resting on his hand, seated in front of a glowing vending machine in a dark office corridor, deciding on a snack, cold cobalt-blue machine light, centered, 35mm, deep black shadows, muted palette, 35mm film grain

Reimagines: Auguste Rodin, The Thinker, 1904 cast ([source](https://commons.wikimedia.org/wiki/File:The_Thinker,_Rodin.jpg), Public domain). Category: product.

Lab: new gag; The Thinker proven (L06).

### E4 Beard trim

1:1 at 1024x1024 · draft · 4 candidates · still · for: feed, model rows

> Abraham Lincoln with his chin beard and black frock coat, in a modern barber's chair getting his beard trimmed, barber's hands with clippers, one mint green barber cape, warm practical light, centered, 50mm, deep black shadows, muted palette, 35mm film grain

Reimagines: Alexander Gardner, portrait of Abraham Lincoln, 8 November 1863 ([source](https://commons.wikimedia.org/wiki/File:Abraham_Lincoln_O-77_matte_collodion_print.jpg), Public domain). Category: social.

Lab: new gag; Lincoln proven (L08).

### E5 Escalator

1:1 at 1024x1024 · fast · 4 candidates · still · for: feed, model rows

> candid photograph of a modern shopping mall at night, Napoleon Bonaparte in his black bicorne hat and dark military coat riding an escalator, one hand tucked into his coat, shoppers around him, cobalt-blue store lights, centered, 35mm, deep black shadows, muted palette, 35mm film grain

Reimagines: Jacques-Louis David, The Emperor Napoleon in His Study at the Tuileries, 1812 ([source](https://commons.wikimedia.org/wiki/File:Jacques-Louis_David_-_The_Emperor_Napoleon_in_His_Study_at_the_Tuileries_-_Google_Art_Project.jpg), Public domain). Category: photoreal.

Lab: new gag; Napoleon proven (L07).

Revised: a new gag, the photo booth dropped: twice SDXL drew formal portraits with no booth, and Napoleon reads as himself only as a full figure in a place (gate 2 prep).

### E6 Headshot

1:1 at 1024x1024 · fast · 4 candidates · still · for: feed, model rows

> Abraham Lincoln with his chin beard, black frock coat and bow tie, smiling for a corporate headshot in a glass-walled startup office, soft window key light, cobalt-blue lanyard, centered, 85mm portrait, shallow depth of field, deep black shadows, muted palette, 35mm film grain

Reimagines: Alexander Gardner, portrait of Abraham Lincoln, 8 November 1863 ([source](https://commons.wikimedia.org/wiki/File:Abraham_Lincoln_O-77_matte_collodion_print.jpg), Public domain). Category: photoreal.

Lab: L08 as tested.

### E7 Espresso orchestra

1:1 at 1024x1024 · fast · 4 candidates · still · for: feed, model rows

> Ludwig van Beethoven with wild swept grey hair and white cravat, conducting a row of steaming espresso machines with a baton in a dark cafe, baristas watching, cobalt-blue espresso cups, warm tungsten light, centered, 35mm, deep black shadows, muted palette, 35mm film grain

Reimagines: Joseph Karl Stieler, Portrait of Ludwig van Beethoven, 1820 ([source](https://commons.wikimedia.org/wiki/File:Beethoven.jpg), Public domain). Category: social.

Lab: new gag; Beethoven proven (L12).

### E8 Skincare

1:1 at 1024x1024 · fast · 4 candidates · still · for: feed, model rows

> Cleopatra, queen of ancient Egypt, gold headdress, heavy black kohl eyeliner, braided black hair, in a white linen robe applying face cream at a dark marble bathroom mirror, skincare advertisement, one mint green jar on the counter, soft window light, 85mm portrait, deep black shadows, muted palette, 35mm film grain

Reimagines: Portrait head of Cleopatra VII, Altes Museum Berlin, 40-30 BC ([source](https://commons.wikimedia.org/wiki/File:Kleopatra-VII.-Altes-Museum-Berlin1.jpg), Public domain). Category: product.

Lab: L09b as tested; distinct seed from C2.

### E9 Front row

1:1 at 1024x1024 · max · 4 candidates · still · for: feed, model rows

> the front car of a rollercoaster at the top of the drop at night, cobalt-blue track lights, where the screaming figure from Edvard Munch's The Scream sits strapped in, hands pressed to cheeks, mouth open, candid photograph, centered, 35mm, deep black shadows, muted palette, 35mm film grain

Reimagines: Edvard Munch, The Scream, 1893 ([source](https://commons.wikimedia.org/wiki/File:Edvard_Munch,_1893,_The_Scream,_oil,_tempera_and_pastel_on_cardboard,_91_x_73_cm,_National_Gallery_of_Norway.jpg), Public domain). Category: social.

Lab: new gag; The Scream proven (L04).

Revised: the rollercoaster leads; round 1 redrew the painting with no ride (gate 2 prep).

### E10 Leg day

1:1 at 1024x1024 · max · 4 candidates · still · for: feed, model rows

> Rodin's bronze statue The Thinker, chin resting on his hand, seated on a gym bench between sets, dumbbells at his feet, dark gym, one mint green dumbbell rack, hard overhead light, centered, 35mm, deep black shadows, muted palette, 35mm film grain

Reimagines: Auguste Rodin, The Thinker, 1904 cast ([source](https://commons.wikimedia.org/wiki/File:The_Thinker,_Rodin.jpg), Public domain). Category: photoreal.

Lab: new gag; The Thinker proven (L06).

### E11 Lookbook

1:1 at 1024x1024 · max · 4 candidates · still · for: feed, model rows

> streetwear lookbook photograph against a concrete wall: Napoleon Bonaparte in his black bicorne hat wearing a modern glossy cobalt-blue puffer jacket, hard side light, centered, 50mm, deep black shadows, muted palette, 35mm film grain

Reimagines: Jacques-Louis David, The Emperor Napoleon in His Study at the Tuileries, 1812 ([source](https://commons.wikimedia.org/wiki/File:Jacques-Louis_David_-_The_Emperor_Napoleon_in_His_Study_at_the_Tuileries_-_Google_Art_Project.jpg), Public domain). Category: product.

Lab: new gag; Napoleon proven (L07).

Revised: the lookbook and the puffer jacket lead; round 1 drew period uniforms (gate 2 prep).

### E12 Unboxing

1:1 at 1024x1024 · max · 4 candidates · still · for: feed, model rows

> Abraham Lincoln with his chin beard and black frock coat, unboxing a new smartphone at a dark kitchen table, lifting the lid of a white box, one cobalt-blue phone, warm pendant light, centered, 50mm, shallow depth of field, deep black shadows, muted palette, 35mm film grain

Reimagines: Alexander Gardner, portrait of Abraham Lincoln, 8 November 1863 ([source](https://commons.wikimedia.org/wiki/File:Abraham_Lincoln_O-77_matte_collodion_print.jpg), Public domain). Category: product.

Lab: new gag; Lincoln proven (L08).

### E13 Drive-thru

1:1 at 1024x1024 · sharp · 7 candidates · still · for: feed, model rows

> candid photograph of a real woman dressed and posed exactly like the Mona Lisa, faint smile, dark veil over long dark hair, leaning out of a fast-food drive-thru window at night handing over a paper bag, cobalt-blue neon menu glow, 50mm, shallow depth of field, deep black shadows, muted palette, 35mm film grain

Reimagines: Leonardo da Vinci, Mona Lisa, 1503-1506 ([source](https://commons.wikimedia.org/wiki/File:Mona_Lisa,_by_Leonardo_da_Vinci,_from_C2RMF_retouched.jpg), Public domain). Category: social.

Lab: L01b: Sharp lands it; SDXL draws the painting.

Revised: 7 candidates: round 1's seeds missed the composition or the prop (gate 2 prep).

### E14 Earbud

1:1 at 1024x1024 · sharp · 8 candidates · still · for: feed, model rows

> Vermeer's Girl with a Pearl Earring come to life, glancing over her shoulder, blue and yellow turban, a glossy white wireless earbud in her ear where the pearl should be, tech product photograph, dark studio, soft window light from the left, 85mm portrait, deep black shadows, muted palette, 35mm film grain

Reimagines: Johannes Vermeer, Girl with a Pearl Earring, c. 1665 ([source](https://commons.wikimedia.org/wiki/File:1665_Girl_with_a_Pearl_Earring.jpg), Public domain). Category: product.

Lab: L02b: only Sharp swaps the pearl for the earbud.

Revised: 8 candidates: round 1's seeds missed the composition or the prop (gate 2 prep).

### E15 Headset

1:1 at 1024x1024 · sharp · 3 candidates · still · for: feed, model rows

> photograph of a real woman as Queen Nefertiti, tall flat-topped blue crown with a gold band, natural skin, a sleek white VR headset over her eyes, tech product photograph, dark studio, hard rim light, 85mm portrait, deep black shadows, muted palette, 35mm film grain

Reimagines: Thutmose, Bust of Nefertiti, c. 1345 BC ([source](https://commons.wikimedia.org/wiki/File:Nefertiti_Bust_Neues_Museum_Berlin.jpg), CC0). Category: product.

Lab: L10b: only Sharp adds the headset; reject crowns with a cross-like ornament.

### E16 Coupon

1:1 at 1024x1024 · sharp · 3 candidates · still · for: feed, model rows

> a discount store aisle under fluorescent light, where Mansa Musa, the medieval king of Mali, in a gold crown and gold robes, compares two price tags with a coupon in hand, one mint green price tag, candid photograph, 35mm, deep black shadows, muted palette, 35mm film grain

Reimagines: Abraham Cresques (attributed), Catalan Atlas, sheet 6, 1375 ([source](https://commons.wikimedia.org/wiki/File:Catalan_Atlas_BNF_Sheet_6_Mansa_Musa.jpg), Public domain). Category: social.

Lab: L11b: only Sharp keeps him in the store.

### E17 Espresso wave

1:1 at 1024x1024 · sharp · 7 candidates · still · for: feed, model rows

> a tiny Great Wave off Kanagawa with Hokusai's claw-like white foam rising and curling out of a white espresso cup, spray in the air, black marble cafe counter, morning window light, cobalt-blue water, macro product photography, shallow depth of field, deep black shadows, muted palette, 35mm film grain

Reimagines: Katsushika Hokusai, The Great Wave off Kanagawa, c. 1830-1832 ([source](https://commons.wikimedia.org/wiki/File:Tsunami_by_hokusai_19th_century.jpg), Public domain). Category: product.

Lab: L05b: only Sharp raises the wave out of the cup.

Revised: 7 candidates: round 1's seeds missed the composition or the prop (gate 2 prep).

### E18 Listing photo

1:1 at 1024x1024 · sharp · 3 candidates · still · for: feed, model rows

> the American Gothic farmer couple come to life, bald farmer in round glasses gripping a pitchfork, his wife with a centre-parted bun beside him, posing stiffly for a real estate listing photo outside a black glass modernist house at dusk, mint green front door, 35mm, deep black shadows, muted palette, 35mm film grain

Reimagines: Grant Wood, American Gothic, 1930 ([source](https://commons.wikimedia.org/wiki/File:Grant_Wood_-_American_Gothic_-_Google_Art_Project.jpg), Public domain). Category: product.

Lab: L03b: Sharp carries the pitchfork and glasses.

### E19 Headliner

9:16 at 768x1344 · fast · 4 candidates · still · for: feed

> Ludwig van Beethoven with wild swept grey hair, stern frown, dark coat and white cravat, DJing in a nightclub booth, hands on the mixer, cobalt-blue stage light through haze, crowd silhouettes, vertical shot, 35mm, deep black shadows, muted palette, 35mm film grain

Reimagines: Joseph Karl Stieler, Portrait of Ludwig van Beethoven, 1820 ([source](https://commons.wikimedia.org/wiki/File:Beethoven.jpg), Public domain). Category: social.

Lab: L12 as tested, vertical.

### E20 Morning run

9:16 at 768x1344 · fast · 4 candidates · still · for: feed

> running shoe advertisement: Abraham Lincoln with his chin beard, black frock coat and top hat, running mid-stride through a misty park at dawn in bright mint green running shoes, low sun behind him, vertical shot, 50mm, deep black shadows, muted palette, 35mm film grain

Reimagines: Alexander Gardner, portrait of Abraham Lincoln, 8 November 1863 ([source](https://commons.wikimedia.org/wiki/File:Abraham_Lincoln_O-77_matte_collodion_print.jpg), Public domain). Category: product.

Lab: new gag; Lincoln proven (L08).

Revised: the ad and the running lead; round 1 had him walking in plain shoes (gate 2 prep).

### E21 Monday call

16:9 at 1344x768 · fast · 4 candidates · still · for: feed

> the screaming figure from Edvard Munch's The Scream, hands pressed to cheeks, mouth open, on a laptop video call in a dark home office, grid of tiny faces on the screen, cobalt-blue screen glow, rain on the window, 35mm, deep black shadows, muted palette, 35mm film grain

Reimagines: Edvard Munch, The Scream, 1893 ([source](https://commons.wikimedia.org/wiki/File:Edvard_Munch,_1893,_The_Scream,_oil,_tempera_and_pastel_on_cardboard,_91_x_73_cm,_National_Gallery_of_Norway.jpg), Public domain). Category: social.

Lab: new gag; The Scream proven (L04).

### E22 Rush hour

16:9 at 1344x768 · fast · 4 candidates · still · for: feed

> Rodin's bronze statue The Thinker, chin resting on his hand, seated in a crowded commuter train at night between tired passengers looking at phones, cold fluorescent light, one cobalt-blue seat, 35mm, deep black shadows, muted palette, 35mm film grain

Reimagines: Auguste Rodin, The Thinker, 1904 cast ([source](https://commons.wikimedia.org/wiki/File:The_Thinker,_Rodin.jpg), Public domain). Category: photoreal.

Lab: new gag; The Thinker proven (L06).

## F. Motion loops

### F1 Wave in a cup

1:1 at 1024x1024 · sharp · 2 candidates · seed loop, radius 0.35 · for: motion, FLUX model reel

> a tiny Great Wave off Kanagawa with Hokusai's claw-like white foam rising and curling out of a white espresso cup, spray in the air, black marble cafe counter, morning window light, cobalt-blue water, macro product photography, shallow depth of field, deep black shadows, muted palette, 35mm film grain

Reimagines: Katsushika Hokusai, The Great Wave off Kanagawa, c. 1830-1832 ([source](https://commons.wikimedia.org/wiki/File:Tsunami_by_hokusai_19th_century.jpg), Public domain).

Lab: E17's prompt; water and spray loop well.

### F2 Great Wave at dusk

16:9 at 1344x768 · fast · 2 candidates · seed loop, radius 0.12 · for: motion

> Hokusai's Great Wave off Kanagawa as a real ocean wave at dusk, towering cobalt-blue water, claw-like white foam, tiny snow-capped Mount Fuji in the distance, cinematic wide shot, deep black shadows, muted palette, 35mm film grain

Reimagines: Katsushika Hokusai, The Great Wave off Kanagawa, c. 1830-1832 ([source](https://commons.wikimedia.org/wiki/File:Tsunami_by_hokusai_19th_century.jpg), Public domain).

Lab: untested: render 2 candidates first.

### F3 The Thinker's materials

1:1 at 1024x1024 · fast · 2 candidates · concept morph · for: motion

Keyframes, in order:

- Rodin's statue The Thinker cast in dark bronze, chin resting on his hand, on a black plinth, soft studio light, product photography, deep black shadows, muted palette, 35mm film grain
- Rodin's statue The Thinker cast in white marble, chin resting on his hand, on a black plinth, soft studio light, product photography, deep black shadows, muted palette, 35mm film grain
- Rodin's statue The Thinker cast in clear glass, chin resting on his hand, on a black plinth, soft studio light, product photography, deep black shadows, muted palette, 35mm film grain
- Rodin's statue The Thinker cast in matte cobalt ceramic, chin resting on his hand, on a black plinth, soft studio light, product photography, deep black shadows, muted palette, 35mm film grain

Reimagines: Auguste Rodin, The Thinker, 1904 cast ([source](https://commons.wikimedia.org/wiki/File:The_Thinker,_Rodin.jpg), Public domain).

Lab: The Thinker proven (L06); morph untested.

### F4 Nefertiti's materials

1:1 at 1024x1024 · fast · 2 candidates · concept morph · for: motion

Keyframes, in order:

- the bust of Queen Nefertiti in painted limestone, tall flat-topped crown, long elegant neck, on a black plinth, soft studio light, product photography, deep black shadows, muted palette, 35mm film grain
- the bust of Queen Nefertiti in polished gold, tall flat-topped crown, long elegant neck, on a black plinth, soft studio light, product photography, deep black shadows, muted palette, 35mm film grain
- the bust of Queen Nefertiti in white marble, tall flat-topped crown, long elegant neck, on a black plinth, soft studio light, product photography, deep black shadows, muted palette, 35mm film grain
- the bust of Queen Nefertiti in cobalt glass, tall flat-topped crown, long elegant neck, on a black plinth, soft studio light, product photography, deep black shadows, muted palette, 35mm film grain

Reimagines: Thutmose, Bust of Nefertiti, c. 1345 BC ([source](https://commons.wikimedia.org/wiki/File:Nefertiti_Bust_Neues_Museum_Berlin.jpg), CC0).

Lab: SDXL draws the bust well (L10); morph untested.

### F5 Napoleon's day

16:9 at 1344x768 · fast · 2 candidates · concept morph · for: motion

Keyframes, in order:

- Napoleon Bonaparte in his black bicorne hat riding an electric kick scooter across a Paris bridge at noon under a clear sky, cinematic wide shot, deep black shadows, muted palette, 35mm film grain
- Napoleon Bonaparte in his black bicorne hat riding an electric kick scooter across a Paris bridge at golden dusk, cinematic wide shot, deep black shadows, muted palette, 35mm film grain
- Napoleon Bonaparte in his black bicorne hat riding an electric kick scooter across a Paris bridge at night with cobalt-blue street lamps, cinematic wide shot, deep black shadows, muted palette, 35mm film grain

Reimagines: Jacques-Louis David, The Emperor Napoleon in His Study at the Tuileries, 1812 ([source](https://commons.wikimedia.org/wiki/File:Jacques-Louis_David_-_The_Emperor_Napoleon_in_His_Study_at_the_Tuileries_-_Google_Art_Project.jpg), Public domain).

Lab: Napoleon proven (L07); morph untested.
