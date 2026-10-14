# INT8 SDXL loses the prompt

Found 2026-10-14 while rendering the marketing showcase.

The INT8 engine (`int8-base`, which serves Draft and Fast, the two cheapest
tiers) follows prompts much more weakly than fp16 (`fp16-base`, Max). With the
same prompt, seed, steps (30) and guidance (6.5), the composition and palette
match, but the subject often goes missing:

![INT8 (top) vs fp16 (bottom), same seed](ab-int8-vs-fp16.jpg)

| Prompt (abridged) | INT8 | fp16 |
| --- | --- | --- |
| amber serum bottle with a dropper on wet black slate | whisky glasses on a light table | dropper bottle on slate |
| wireless earbuds case open, pale blue background | a white jar on beige | earbuds case on blue |
| hiking boots on a mossy rock by a stream | a dog on a rock | boots on a rock |
| red fox curled up asleep in snow | a wolf-like animal in snow | fox asleep in snow |
| steaming bowl of ramen with soft egg | steak in sauce with an egg | ramen |
| colourful sushi platter on black slate | a fruit platter | sushi on slate |

Across the full 145-prompt showcase run, nearly every Max image matched its
prompt. Roughly half of the Draft and Fast images missed. Several of the
misses (ramen, red fox, golden retriever, lavender, spider web) are prompts
in the calibration set itself, so the cause is not calibration coverage.

## Cause: the quantization recipe (confirmed)

`pipelines/build_engines.py` quantized with ModelOpt's plain
`INT8_DEFAULT_CFG`: per-tensor max calibration and no smoothing. NVIDIA's own
SDXL INT8 recipe (`examples/diffusers/quantization/quantize.py`) uses
SmoothQuant.

CLIP text embeddings carry a few very large outlier channels. When one
per-tensor INT8 scale must cover those outliers, the rest of the text signal
reaching the cross-attention lands in a handful of quantization levels. The
image keeps the prompt's broad mood but loses its specific nouns. SmoothQuant
moves the outliers out of the activations and into the weights before
quantizing.

The recipe probe (`modal run serverless/modal_diag.py::compare_recipes`)
confirmed this without an engine build. It runs each recipe as ModelOpt fake
quantization in PyTorch, with the same scales an engine would bake in. It then
renders the 16 held-out prompts in `pipelines/adherence.py` at a fixed seed and
scores each image against its prompt with CLIP ViT-L/14:

| Recipe | Mean CLIP | Notes |
| --- | --- | --- |
| fp16 (reference) | 29.18 | |
| `max` (what shipped) | 18.89 | 15 of 16 prompts dropped by 6-21 points each |
| `max-xattn16` (text-reading `attn2.to_k`/`to_v` kept fp16) | 28.77 | works, trails SmoothQuant |
| `smoothquant` (alpha 0.8) | 29.21 | matches fp16, whole UNet stays INT8 |
| `smoothquant-xattn16` | 29.13 | matches fp16 |

![fp16 and the four recipes, same seed, one column per prompt](int8-recipes.jpg)

The `max` row reproduces the shipped failure, which is what makes the other rows
trustworthy. The fp16, `smoothquant` and `smoothquant-xattn16` rows are close to
indistinguishable.

A secondary flaw is fixed too. Calibration took the first 64 of 300 captured
batches, which covered only 6 of the 30 calibration prompts. It now spreads the
64 batches across all 30.

## Fix

1. `smoothquant` is the default INT8 recipe (`build_engines.INT8_RECIPES`).
2. `build_variant` now gates every quantized bundle before it reaches serving.
   It renders the held-out prompts through the serving plane's own code, once
   with the new bundle and once with `fp16-base`. The bundle is promoted only
   if all of these hold:
   - its mean CLIP score stays within 1 point of fp16;
   - at most one prompt drops by more than 5 points;
   - it is faster than fp16.

   The verdict, the scores and a contact sheet are written to
   `/engines/_reports/` on the Volume either way.
3. Re-render the showcase (`pnpm showcase:render` from `web/`) once the new
   engine serves. The earlier run is parked in
   `web/.showcase-candidates/run-2026-10-14/`.

Until then, the site ships only the hero batch, which is accurate for the
engine that was live when it was rendered.
