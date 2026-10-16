# Gate 1: the shot list, for approval

Phase M stops here (docs/frontend-rebuild-prompt.md, M2). Nothing on the shot
list is rendered until you approve it. Infrastructure (M0, M1) is done or
waiting on the items below. Five decisions are yours. They are numbered in the
last section, and each one has a recommendation.

## 1. The shot list

`docs/media/shot-list.md`: 40 shots and 2,180 generations, $3.17 at customer
prices. The loops are most of that: 2,040 frames, every one a real generation.
For each shot you can approve it, strike it, or edit its prompt. The list is
generated from `web/scripts/media/shots.json`, so I make edits there and
regenerate it.

## 2. The prompt lab (proof of the grade)

`docs/media/gate-1/prompt-lab.jpg`: four shots on the live engines (A1 wide,
A1 tall, D1, E7), real seeds.

- **A1 wide (Lighthouse, 21:9):** the grade works. It is cinematic, dark and
  muted, with a calm empty left side where the headline sits. Two misses:
  - SDXL dropped the cobalt beam in most candidates.
  - Seed 1153931215 drew two lighthouses.
- **A1 tall (9:16):** good as written.
- **D1 (Sharp, typography):** seed 1693204883 is letter-perfect, and seed
  334196997 is garbled. FLUX's lettering varies by seed, so the 3 candidates
  per typography shot stay, and the selects gate rejects any misspelling.
- **E7:** good as written.

The lesson for the whole list: SDXL needs its accent colour named early and
plainly, or it drops it. If you approve, I'll make this edit before rendering
and apply the same rule to every shot with an accent:

- A1 now: "...its beam a single cobalt ray through drifting sea mist..."
- A1 after: "...a single bright cobalt-blue light beam cutting through drifting sea mist..."

## 3. Sharp (FLUX.1-schnell on sale)

Measured warm on an L40S, square 1024 (decision 21 as amended: square only for
now):

| | Sharp (FLUX.1-schnell, bf16, 4 steps) | Fast (SDXL INT8, 30 steps) | Max (SDXL fp16, 30 steps) |
|---|---|---|---|
| Time per image | 1.78 s | 1.9 s | 2.5 s |
| GPU cost per image at full use ($1.95/h) | $0.00096 | $0.0010 | $0.0014 |
| VRAM | 35.4 GB | 10.6 GB | 12.4 GB |
| Price | **$0.0019, draft** | $0.0014 | $0.0019 |

The market reference is about $0.003 per FLUX.1-schnell image. At $0.0019,
Sharp costs the same as Max, keeps Centshot's position as the cheaper option,
and leaves margin for the catch below.

The catch is that Sharp needs its own GPU. At 35 GB it cannot share a 48 GB
card with the SDXL engines. Both apps run `min_containers=1`, and one warm
L40S costs about $47 a day whether or not anyone generates. I haven't measured
FLUX's cold start yet. Before Sharp goes on sale, it needs either a warm GPU or
a measured, honest cold-start wait shown in the studio.

## 4. Upscale 2x: not ready, and what I propose

The design in 18.4.5 (SDXL tiled img2img on the serving engines) does not pass.

- `gate-1/upscale-prompted.jpg`: Lanczos, then strengths 0.25, 0.3 and 0.35
  with the shot's prompt. Every strength is softer than Lanczos, and 0.3 and
  up paints a ghost lighthouse into a tile.
- `gate-1/upscale-neutral.jpg`: Lanczos, then 0.1 and 0.3 with a neutral
  prompt and guidance 3. These are still softer than Lanczos.
- `gate-1/vae-roundtrip.jpg`: the encoder and decoder alone, 37 to 40 dB and
  identical by eye. **The VAE is not the cause.** The denoise pass is. At low
  noise, SDXL smooths a 2x-zoomed tile instead of adding detail, and at higher
  noise it redraws the tile.

**Proposal:** a learned 2x super-resolution model first, Real-ESRGAN x2plus
(BSD-3-Clause, commercial use allowed), served as a TensorRT engine next to
SDXL. The SDXL tile pass stays only if a gate shows it adds real detail on top:

- sharpness above the super-resolution output alone;
- CLIP within the adherence limit;
- no new objects.

The price follows from the measured cost of whatever passes. For reference,
the current tile pass is 9 tiles, 4.7 to 8.0 s, $0.0025 to $0.0043 of GPU per
2048x2048 image.

Until it passes:

- Upscale is not sold.
- The stage shots (A, which the list marks "upscale 2x") render at their
  native 1536x640, and the upscaled versions replace them later.

## 5. Media hosting: Cloudflare R2 at media.centshot.ai

Decision 26. These steps need your accounts:

1. **Put centshot.ai on Cloudflare.** Add the site on the Free plan, and check
   that the imported DNS records include everything that exists today: the
   site's Vercel records and any email records (MX, SPF, DKIM). Then switch the
   nameservers at GoDaddy to the two Cloudflare gives you. An R2 custom domain
   needs the zone on Cloudflare.
2. **Turn on R2 and create the bucket** `centshot-media` (location: automatic).
   R2 needs a payment method on file. Egress is free.
3. **Connect the domain:** bucket, then Settings, then Custom Domains, then
   `media.centshot.ai`. Cloudflare adds the DNS record.
4. **Set CORS on the bucket:** GET and HEAD from `https://centshot.ai`,
   `https://www.centshot.ai` and `http://localhost:3000`.
5. **Create an API token:** R2, then Manage API tokens, then Object Read &
   Write, scoped to `centshot-media` only. Put these in `web/.env.local`, not
   in chat:
   ```
   R2_ACCOUNT_ID=...
   R2_ACCESS_KEY_ID=...
   R2_SECRET_ACCESS_KEY=...
   R2_BUCKET=centshot-media
   ```
6. **In Vercel,** set `NEXT_PUBLIC_MEDIA_ORIGIN=https://media.centshot.ai` for
   Production and Preview.

Once the token exists, I'll write the upload script and move `public/showcase`
out of git (task M0.4). Until then the existing showcase stays in the repo.

## 6. Spend so far

At most $11.82 of the $50 cap, from wall-clock estimates that run high. Modal
had billed $4.69 by its last published hour. See
`docs/media/production-log.md`. Nothing is running. Rendering the approved
list is budgeted in 18.11.

## Decisions for you

1. **Shot list:** approve as is, or with strikes and edits. I recommend
   approving with the accent-wording edit from section 2 applied.
2. **Sharp's price:** I recommend $0.0019.
3. **Sharp's GPU:** warm all the time (about $47 a day), or scale to zero with
   a measured cold start shown in the studio. I recommend measuring the cold
   start first, then deciding.
4. **Upscale:** approve the super-resolution-first plan in section 4, or keep
   Upscale out of this pass.
5. **R2:** the steps in section 5, when you can.
