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

## Likely cause (not yet verified)

`pipelines/build_engines.py` quantizes with ModelOpt's plain
`INT8_DEFAULT_CFG`, which uses per-tensor max calibration and no smoothing.
NVIDIA's SDXL INT8 recipe (`examples/diffusers/quantization/quantize.py`)
uses SmoothQuant together with a percentile or min-mean calibrator.

CLIP text embeddings carry a few very large outlier channels (around the BOS
token). Under per-tensor max scaling of the cross-attention `to_k`/`to_v`
inputs, those outliers set the INT8 range, and the rest of the text signal
falls into a handful of quantization levels. That matches the symptom: the
image keeps the prompt's broad mood but loses its specific nouns.

A secondary flaw: calibration takes the first 64 batch files in sorted order,
and each prompt produces 10 batches, so only about 6 of the 30 calibration
prompts are actually used.

## Fix plan

1. Rebuild the INT8 UNet on NVIDIA's recipe: SmoothQuant, a min-mean or
   percentile calibrator, and calibration batches sampled across every prompt.
   If adherence is still short, keep the cross-attention `to_k` and `to_v` in
   fp16.
2. Add an adherence gate to the build: a CLIP score against the fp16 engine
   on a held-out prompt set. Fail the publish if INT8 falls more than a small
   margin below fp16. Speed-only benchmarks would never have caught this.
3. Re-render the showcase (`pnpm showcase:render` from `web/`); the earlier
   run is parked in `web/.showcase-candidates/run-2026-10-14/`.

Until then, the site ships only the hero batch, which is accurate for the
current engine.
