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
