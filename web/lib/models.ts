/**
 * Which engines can actually serve a request right now.
 *
 * `/variants` is the inference service's *config* matrix, not a report of what
 * is on disk. `registry.variants()` returns the whole precision x style grid,
 * and `inference/pipelines.py` only discovers a missing bundle when it tries to
 * load one -- at which point the generation fails with "engine bundle not
 * found: /engines/<id>". Verified against the deployed L40S: `fp16-base` and
 * `int8-base` serve; `fp8-base`, `fp16-lora` and `fp8-lora` all fail that way.
 *
 * This list exists so the models page does not invite you into that failure.
 * It is duplicated state and should not stay: the honest fix is an `available`
 * flag on `/variants`, computed from `(ENGINE_DIR / serving.engine).exists()`,
 * which the service can already do cheaply. `servable()` prefers that flag the
 * moment the API starts sending it, so this constant retires itself rather than
 * quietly disagreeing with the backend.
 */

const SYNCED_ENGINES = new Set(["fp16-base", "int8-base"]);

export function servable(variant: { id: string; available?: boolean }): boolean {
  // The backend knows better than we do, whenever it chooses to tell us.
  if (typeof variant.available === "boolean") return variant.available;
  return SYNCED_ENGINES.has(variant.id);
}

/**
 * Engines that have a sample render committed under `web/public/models/`.
 *
 * Listed explicitly rather than probed with `fs.existsSync`. On Vercel the
 * `public/` tree is served by the CDN and is not reliably on the serverless
 * function's filesystem, so an existence check would quietly answer "no
 * preview" in production while working perfectly in dev -- the worst kind of
 * difference. `scripts/previews.py` prints exactly what to add here.
 *
 * Every preview is the same prompt at the same seed, which is the point: the
 * engines differ only in the precision their weights are quantised to, so
 * rendering them side by side shows what that costs.
 */
const WITH_PREVIEW = new Set<string>([]);

export function previewFor(id: string): string | null {
  return WITH_PREVIEW.has(id) ? `/models/${id}.jpg` : null;
}

/** Rough time for one generation at the engine's own default step count. */
export function typicalSeconds(variant: { defaultSteps: number; stepsPerSec: number }): number {
  return variant.defaultSteps / variant.stepsPerSec;
}
