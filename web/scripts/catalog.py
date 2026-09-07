"""Regenerate lib/catalog.ts, the static fallback for the engine catalog.

    curl -s $INFERENCE_URL/variants | python3 scripts/catalog.py

The landing page prefers the live service and falls back to this snapshot when
it is unreachable, which includes every moment the GPU is scaled down. Re-run
this whenever the served catalog changes.
"""

import json
import pathlib
import sys

variants = json.load(sys.stdin)
rows = ",\n".join("  " + json.dumps(v, ensure_ascii=False) for v in variants)

pathlib.Path("lib/catalog.ts").write_text(f'''/**
 * A static snapshot of the engine catalog.
 *
 * The landing page is the first thing anyone sees, and it rendered nothing at
 * all where the models should be whenever the inference service was
 * unreachable -- which includes every moment the GPU is scaled down or stopped.
 * A marketing page going blank because a GPU is asleep is the wrong tradeoff.
 * The catalog only changes when the service redeploys, so it is perfectly good
 * static content.
 *
 * The live service is still preferred; this is only the fallback. Regenerate
 * with scripts/catalog.py. These are the service's own published figures, not
 * measurements taken here.
 */

import type {{ InferenceVariant }} from "@/lib/api/inference";

export const FALLBACK_VARIANTS: InferenceVariant[] = [
{rows},
];
''')
print(f"wrote lib/catalog.ts with {len(variants)} variants")
