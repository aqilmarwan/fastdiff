# Shot list

Generated from `web/scripts/media/shots.json` by `pnpm media:shot-list`; do not edit by hand.
The plan these shots serve is docs/frontend-rebuild-prompt.md, section 18. Approved at gate 1
(2026-10-17, docs/media/gate-1.md); the renders come back as contact sheets for the second gate.

Every SDXL shot uses the negative prompt: "text, letters, watermark, logo, signature, blurry, low quality, deformed, extra fingers, distorted face, oversaturated". FLUX (Sharp) takes none.

| Group | Shots | Generations to render | At customer prices |
|---|---|---|---|
| A. Stage: hero Resolve shots | 10 | 40 | $0.06 |
| B. Same-quality pairs (Fast against Max, same seed) | 3 | 24 | $0.04 |
| C. Modes: one prompt, every mode | 2 | 18 | $0.03 |
| D. Typography (Sharp, FLUX) | 4 | 12 | $0.02 |
| E. Living feed additions | 12 | 46 | $0.07 |
| F. Motion loops | 9 | 2,040 | $2.95 |
| **Total** | **40** | **2,180** | **$3.17** |

Customer prices are what the renders would cost a customer; the GPU cost is the container
time in docs/media/production-log.md, against the pass's $50 cap.

## A. Stage: hero Resolve shots

### A1-wide Lighthouse

21:9 at 1536x640 · fast · 4 candidates · resolve + upscale 2x + depth · for: home stage

> a lone lighthouse shining one long bright cobalt-blue light beam across the sky, on a black basalt sea stack at blue hour, drifting sea mist, silky long exposure water, lighthouse on the right third, vast empty dark sky on the left, anamorphic wide shot, deep black shadows, muted palette, 35mm film grain

Revised: the beam leads the prompt as what the lighthouse does; round 1 drew no beam in any of 8 candidates, even named plainly (gate 2 prep).

### A1-vert Lighthouse

9:16 at 768x1344 · fast · 4 candidates · resolve + depth · for: home stage (phones)

> a lone lighthouse shining one long bright cobalt-blue light beam across the sky, on a black basalt sea stack at blue hour, drifting sea mist, silky long exposure water, lighthouse in the lower third, vast empty dark sky above, vertical cinematic shot, deep black shadows, muted palette, 35mm film grain

Revised: the beam leads the prompt as what the lighthouse does; round 1 drew no beam in any of 8 candidates, even named plainly (gate 2 prep).

### A2-wide Perfume

21:9 at 1536x640 · fast · 4 candidates · resolve + upscale 2x + depth · for: home stage

> a matte black glass perfume bottle against a pitch-black background, on wet black slate, a thin bright cobalt-blue rim light tracing its edges, fine mist and water droplets, bottle on the right third, empty black space on the left, luxury product photography, anamorphic wide shot, deep black shadows, crisp reflections

Revised: the black background named early; round 1 put the bottle in a light grey studio, lifting the blacks (gate 2 prep).

### A2-vert Perfume

9:16 at 768x1344 · fast · 4 candidates · resolve + depth · for: home stage (phones)

> a matte black glass perfume bottle on wet black slate, a thin bright cobalt-blue rim light tracing its edges, fine mist and water droplets, bottle in the lower third, empty black space above, luxury product photography, vertical cinematic shot, deep black shadows, crisp reflections

Revised: accent named early and plainly (gate 1).

### A3-wide Alley

21:9 at 1536x640 · fast · 4 candidates · resolve + upscale 2x + depth · for: home stage

> a fictional young woman in a bright cobalt-blue raincoat walking through a rain-soaked Tokyo alley at night, neon reflections on wet asphalt, woman on the right third, empty dark street on the left, anamorphic wide shot, 50mm, shallow depth of field, deep black shadows, 35mm film grain

Revised: accent named early and plainly (gate 1).

### A3-vert Alley

9:16 at 768x1344 · fast · 4 candidates · resolve + depth · for: home stage (phones)

> a fictional young woman in a bright cobalt-blue raincoat walking through a rain-soaked Tokyo alley at night, neon reflections on wet asphalt, woman in the lower third, dark rainy alley above, vertical cinematic shot, 50mm, shallow depth of field, deep black shadows, 35mm film grain

Revised: accent named early and plainly (gate 1).

### A4-wide Salt flat

21:9 at 1536x640 · fast · 4 candidates · resolve + upscale 2x + depth · for: home stage

> one small mint green vintage convertible parked on the right third of a white salt flat at deep dusk, thin water mirroring a dark indigo sky, vast empty horizon on the left, anamorphic wide shot, minimal, cinematic, deep black shadows, 35mm film grain

Revised: one small car placed on the right third first, deeper dusk; round 1 centred it, drew two cars once, and ran bright (gate 2 prep).

### A4-vert Salt flat

9:16 at 768x1344 · fast · 4 candidates · resolve + depth · for: home stage (phones)

> a mint green vintage convertible parked on a white salt flat at dusk, thin water mirroring a deep indigo sky, car in the lower third, deep indigo sky above, vertical cinematic shot, minimal, cinematic, deep black shadows, 35mm film grain

### A5-wide Ramen

21:9 at 1536x640 · fast · 4 candidates · resolve + upscale 2x + depth · for: home stage

> the left half of the frame in deep shadow, a steaming bowl of black sesame ramen on the right third of a dark walnut counter, a single shaft of cool blue window light, steam curling upward, anamorphic wide shot, cinematic food photography, deep black shadows, 35mm film grain

Revised: the dark safe zone leads the prompt; round 1 centred the bowl and lit the room (gate 2 prep).

### A5-vert Ramen

9:16 at 768x1344 · fast · 4 candidates · resolve + depth · for: home stage (phones)

> a steaming bowl of black sesame ramen on a dark walnut counter, a single shaft of cool blue window light, steam curling upward, bowl in the lower third, rising steam and darkness above, vertical cinematic shot, cinematic food photography, deep black shadows, 35mm film grain

## B. Same-quality pairs (Fast against Max, same seed)

### B1 Fisherman

16:9 at 1344x768 · fast+max · 4 candidates · compare pair (median rule) · for: scroll story: same quality

> close-up portrait of a fictional elderly fisherman in a bright cobalt-blue knit scarf and a grey wool cap, weathered skin, soft overcast window light, 85mm, shallow depth of field, documentary photography, deep black shadows, 35mm film grain

Revised: accent named early and plainly (gate 1).

### B2 Watch movement

16:9 at 1344x768 · fast+max · 4 candidates · compare pair (median rule) · for: scroll story: same quality

> macro photograph of an open mechanical watch movement, brass gears and ruby jewel bearings, a single cool blue light from the left, pure black background, crisp fine detail, luxury product photography

### B3 Greenhouse

16:9 at 1344x768 · fast+max · 4 candidates · compare pair (median rule) · for: scroll story: same quality

> a single bright cobalt-blue watering can on a wooden bench in a sunlit greenhouse full of ferns and monstera leaves, humid haze and shafts of light, interior photography, deep black shadows, 35mm film grain

Revised: accent named early and plainly (gate 1).

## C. Modes: one prompt, every mode

### C1 Matcha

1:1 at 1024x1024 · draft+fast+max+sharp · 4 candidates · mode comparison · for: home modes, model pages

> a glass of iced matcha latte with one mint green straw on a pale stone counter, soft morning light, condensation on the glass, minimal food photography, deep black shadows

Revised: accent named early and plainly (gate 1).

### C2 Chef

1:1 at 1024x1024 · draft+fast+max+sharp · 4 candidates · mode comparison · for: home modes, model pages

> a fictional chef plating a dessert on a bright cobalt-blue enamel plate in a dark restaurant kitchen, warm rim light, tweezers placing a mint leaf, shallow depth of field, cinematic food photography

Revised: accent named early and plainly (gate 1).

## D. Typography (Sharp, FLUX)

### D1 Poster

1:1 at 1024x1024 · sharp · 3 candidates · still; text must be letter-perfect · for: FLUX model page, feed

> A minimalist concert poster on a matte black background. Large bold condensed sans-serif capitals in the upper third read "LATE SHOW" in electric cobalt blue. Below, a single glowing mint green neon ring floats over a dark stage with faint haze. Small white capitals at the bottom read "FRIDAY 11PM". Clean grid layout, generous margins, high contrast, subtle print texture, professional graphic design.

### D2 Storefront

1:1 at 1024x1024 · sharp · 3 candidates · still; text must be letter-perfect · for: FLUX model page, feed

> A narrow coffee shop storefront at night in the rain, photographed straight on with a 35mm lens. A hand-painted sign above the door reads "SMALL BATCH" in cream serif letters. Warm light spills from the window onto wet cobblestones, and a single cobalt blue bicycle leans against the brick wall. Cinematic grade with deep, true blacks; fine 35mm film grain.

### D3 Can

1:1 at 1024x1024 · sharp · 3 candidates · still; text must be letter-perfect · for: FLUX model page, feed

> Studio product photograph of a matte black aluminium can standing on wet black stone. The label reads "STILL WILD" in clean white sans-serif capitals above a thin mint green stripe. Cold droplets bead on the metal and a sharp cobalt rim light outlines the can against a pure black background. Advertising photography, crisp, high detail, shallow depth of field.

### D4 Thumbnail

1:1 at 1024x1024 · sharp · 3 candidates · still; text must be letter-perfect · for: FLUX model page, feed

> A video thumbnail composition. On the right, a fictional young creator with an astonished expression holds up a small glowing cobalt cube in one hand. On the left, huge bold white sans-serif capitals read "IT WORKED". Dark charcoal background with a soft cobalt glow, strong rim light on the person, high contrast, crisp, colours limited to blue, white and black.

## E. Living feed additions

### E1

9:16 at 768x1344 · fast · 4 candidates · still + depth · for: living feed

> a fictional skateboarder mid ollie against a cobalt blue painted wall, harsh noon sun, long hard shadow, low angle, motion frozen, streetwear lookbook photography, minimal, deep shadows

### E2

9:16 at 768x1344 · fast · 4 candidates · still + depth · for: living feed

> a tall glass of sparkling yuzu soda with a single mint green garnish on a black bar top, rising bubbles, backlit, dark moody drink photography, deep black shadows

Revised: accent named early and plainly (gate 1).

### E3

9:16 at 768x1344 · fast · 4 candidates · still + depth · for: living feed

> a fictional ballet dancer in a white leotard leaping across an empty concrete studio, a single shaft of cool blue light, dust in the air, motion, editorial photography, deep black shadows, 35mm film grain

### E4

1:1 at 1024x1024 · sharp · 3 candidates · still · for: living feed

> Square street photograph of a fictional woman in a long cream coat standing perfectly still in the middle of a crowded Shibuya crosswalk at dusk, while the crowd blurs around her in motion. Neon signs glow cobalt and white above the street. Shot on 35mm with a slow shutter, shallow depth of field, natural skin texture. Cinematic grade with deep, true blacks; fine 35mm film grain.

### E5

9:16 at 768x1344 · fast · 4 candidates · still + depth · for: living feed

> a single cobalt blue ceramic vase with dried pampas grass on a black plinth, hard side light, a long shadow across a textured plaster wall, minimal interior product photography

### E6

9:16 at 768x1344 · fast · 4 candidates · still + depth · for: living feed

> a red fox sitting in fresh snow at night under a single streetlamp, falling snowflakes caught in cool blue light, telephoto, wildlife photography, deep black shadows

### E7

16:9 at 1344x768 · fast · 4 candidates · still + depth · for: living feed

> aerial view of a lone road winding through black volcanic hills in Iceland, a single mint green camper van on the road, low cloud, moody drone photography, deep black shadows

### E8

16:9 at 1344x768 · fast · 4 candidates · still + depth · for: living feed

> a minimalist home office at night, a large monitor glowing with soft cobalt-blue light, rain on the window, plants, a warm desk lamp, cinematic interior photography, deep shadows, 35mm film grain

Revised: accent named early and plainly (gate 1).

### E9

16:9 at 1344x768 · fast · 4 candidates · still + depth · for: living feed

> a fictional barista pouring latte art from a bright cobalt-blue enamel milk jug in a dark cafe, close on the hands and the cup, warm tungsten light, shallow depth of field, cinematic photography

Revised: accent named early and plainly (gate 1).

### E10

1:1 at 1024x1024 · sharp · 3 candidates · still · for: living feed

> Cinematic square shot of a vintage roadside diner at night on an empty desert highway. A single small mint green neon sign above the door reads "OPEN", the only lettering in the frame. A cobalt blue pickup truck is parked outside. A starry sky above, a long-exposure light trail along the road. Cinematic grade with deep, true blacks; fine 35mm film grain.

Revised: the sign "reads" its one word, as the letter-perfect D shots do, and is the only lettering; "spells" drew OIPEN and invented DINER signs in six seeds (round 2).

### E11

16:9 at 1344x768 · fast · 4 candidates · still + depth · for: living feed

> a humpback whale breaching at blue hour, spray frozen in the air, dark ocean, a single distant boat, telephoto wildlife photography, deep black shadows

### E12

16:9 at 1344x768 · fast · 4 candidates · still + depth · for: living feed

> overhead shot of a sushi platter and a bright cobalt-blue ceramic soy dish on a black slate board, chopsticks, minimal composition, high contrast food photography, deep black shadows

Revised: accent named early and plainly (gate 1).

## F. Motion loops

### F1 seed loop

1:1 at 1024x1024 · fast · 2 candidates · seed loop, 96 frames, 24 fps · for: feed (Motion), model reels

> macro photograph of cobalt blue ink clouds blooming in clear water, soft white light, pure black background, fine detail, abstract

### F2 seed loop

16:9 at 1344x768 · fast · 2 candidates · seed loop, 96 frames, 24 fps · for: feed (Motion), model reels

> tall wild grass glowing in soft mint green light at dusk under a deep indigo sky, fireflies, shallow depth of field, cinematic, 35mm film grain

Revised: accent named early and plainly (gate 1).

### F3 seed loop

1:1 at 1024x1024 · fast · 2 candidates · seed loop, 96 frames, 24 fps · for: feed (Motion), model reels

> a liquid chrome sculpture with bright cobalt-blue reflections on a black pedestal, flowing organic shape, studio product render, pure black background

Revised: accent named early and plainly (gate 1).

### F4 seed loop

16:9 at 1344x768 · fast · 2 candidates · seed loop, 96 frames, 24 fps · for: feed (Motion), model reels

> low sea fog drifting between black basalt cliffs at dawn, pale cobalt-blue light, cinematic wide shot, deep black shadows, 35mm film grain

Revised: accent named early and plainly (gate 1).

### F9 seed loop

1:1 at 1024x1024 · sharp · 2 candidates · seed loop, 96 frames, 24 fps · for: feed (Motion), model reels

> A slow-drifting cloud of fine cobalt and white powder suspended in pure black space, lit hard from the left so every particle catches the light. Macro photography, crisp detail, deep true blacks.

### F5 Materials

1:1 at 1024x1024 · fast · 2 candidates · concept morph, 4 keys · for: feed (Motion), model reels, social

Keyframes, in order:

- a ceramic coffee mug on a black table, soft studio light, product photography, deep black shadows
- a clear glass coffee mug on a black table, soft studio light, product photography, deep black shadows
- a polished chrome coffee mug on a black table, soft studio light, product photography, deep black shadows
- a matte cobalt-blue coffee mug on a black table, soft studio light, product photography, deep black shadows

Revised: accent named early and plainly (gate 1).

### F6 Seasons

16:9 at 1344x768 · fast · 2 candidates · concept morph, 4 keys · for: feed (Motion), model reels, social

Keyframes, in order:

- a lone tree on a gentle hill under a wide sky, spring cherry blossom, cinematic wide shot, 35mm film grain
- a lone tree on a gentle hill under a wide sky, lush summer leaves, cinematic wide shot, 35mm film grain
- a lone tree on a gentle hill under a wide sky, golden autumn leaves, cinematic wide shot, 35mm film grain
- a lone tree on a gentle hill under a wide sky, bare branches in fresh snow, cinematic wide shot, 35mm film grain

### F7 Skyline

16:9 at 1344x768 · fast · 2 candidates · concept morph, 3 keys · for: feed (Motion), model reels, social

Keyframes, in order:

- a city skyline across a calm river at noon under a clear sky, cinematic wide shot, deep shadows
- a city skyline across a calm river at golden dusk, cinematic wide shot, deep shadows
- a city skyline across a calm river at night with glowing windows and cobalt-blue reflections, cinematic wide shot, deep shadows

Revised: accent named early and plainly (gate 1).

### F8 Colourways

1:1 at 1024x1024 · fast · 2 candidates · concept morph, 4 keys · for: feed (Motion), model reels, social

Keyframes, in order:

- a running shoe floating above a plain studio floor, white colourway, soft shadow, clean product photography
- a running shoe floating above a plain studio floor, cobalt blue colourway, soft shadow, clean product photography
- a running shoe floating above a plain studio floor, mint green colourway, soft shadow, clean product photography
- a running shoe floating above a plain studio floor, black colourway, soft shadow, clean product photography
