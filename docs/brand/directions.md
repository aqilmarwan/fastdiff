# Identity directions

The P0 identity gate from `docs/frontend-rebuild-prompt.md` (section 5.2). Three directions inside the "playful creator energy" brief, each rendered in real code with real tokens at `/_brand`. Pick one to build the design system on, or name what to take from each.

## How to see them

- Locally: `cd web && pnpm dev`, then open <http://localhost:3000/_brand>.
- On a Vercel preview: set `BRAND_LAB=1` on the preview environment. Production never serves the lab without it, so the live site cannot show illustrative prices or placeholder art.

Each showcase renders the same four screens: the hero with its prompt box, the identity system (logo, palette, type), the receipt, the studio and pricing. The image tiles are placeholder art and our prices are illustrative. **Competitor prices are real**: they come from the verified dataset in `web/lib/pricing/market.ts`, through the same function a real receipt will use.

## What all three share

These are fixed by the brief and the same in every direction:

- Dark-first canvas, the same for marketing and product. No light/dark split.
- One brand primary for calls to action, two expressive accents, and **one colour reserved for money**. Prices, savings and balances wear it and nothing else does, so people learn to read it at a glance.
- Tabular numerals everywhere a number can line up.
- Every text pairing clears WCAG AA. `web/tests/brand-lab.test.ts` measures 16 pairings per direction from the same token data the showcase renders.
- All fonts are SIL Open Font Licence, free to ship.

## The three

### A. Sticker shop

A corner shop for images. Bold, rounded and a little collaged. Prices are stuck on like supermarket stickers (slightly askew, as if slapped on by hand), and the receipt prints out of the till as torn paper, itemised per image.

- **Type:** Bricolage Grotesque (display) + Inter (interface)
- **Money:** sunflower yellow, the price sticker
- **Mark:** a price tag
- **Motion:** a bouncy overshoot, like a sticker landing
- **Feels like:** warm, friendly, approachable, a little cheeky about price
- **Risk:** the friendliest of the three, but "shop" can drift towards "bargain bin" if the imagery is not strong

### B. Arcade

Making images is a game you keep winning. Neon on black, a chunky pixel display face, counters that tick up, and every batch lands like a combo. The receipt is a score card, with the saving as your high score.

- **Type:** Pixelify Sans (display only) + Geist (interface)
- **Money:** coin gold. Credits are coins.
- **Mark:** an 8x8 pixel coin, drawn on the grid it is shown on
- **Motion:** stepped frames, no easing
- **Feels like:** energetic, young, sticky. Closest to Higgsfield's energy, with more craft.
- **Risk:** the pixel face caps how premium it can feel, and it is the hardest to stretch to the enterprise path

### C. Pop editorial

A loud art magazine where the images are the cover story. Huge expanded type, saturated colour blocks, and full-bleed imagery doing the talking. The receipt is a magazine data card: one enormous number, the fine print beneath.

- **Type:** Archivo at expanded width (display) + Inter Tight (interface)
- **Money:** fresh mint, used like a highlighter on figures
- **Mark:** a colour block with the initial knocked out, like a masthead
- **Motion:** a confident editorial ease
- **Feels like:** bold, design-literate, premium-playful. Stretches furthest to developers and enterprise without a second register.
- **Risk:** the most dependent on great imagery. With weak outputs it reads as type-heavy.

## Decision

**[ASK]** Which direction, and anything to borrow from the others? For example, C's type and layout with A's price stickers. Once picked, P0 continues with the real token set in `web/app/globals.css`, the rebuilt `components/ui/` primitives, and a contrast check over the production tokens.

The logo in every direction is set in the placeholder name. It changes with `web/lib/brand.ts` once a name is chosen (see `naming.md`).
