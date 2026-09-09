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

const SYNCED_ENGINES = new Set([
  "fp16-base",
  "int8-base",
  "bf16-schnell",
  "bf16-flux2-dev",
  "fp8-flux2-dev",
]);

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

/**
 * Whether a variant's registry block holds real measurements.
 *
 * A catalog entry can exist before its engine has been built and benchmarked --
 * inference/flux.yaml ships exactly that, with a comment calling the numbers
 * placeholders and saying not to quote them. Rendered literally they read
 * "0.0 steps/s, 0.0 GB", and the derived duration is defaultSteps / 0, which
 * prints "~Infinitys" on a public page. Zero throughput is the tell: no engine
 * that runs at all does zero steps per second.
 */
export function isBenchmarked(metrics?: { stepsPerSec: number }): boolean {
  return Boolean(metrics && metrics.stepsPerSec > 0);
}

/**
 * What the gallery renders.
 *
 * `metrics` is optional, and that is the whole point of this type existing.
 * InferenceVariant always carries throughput, VRAM and quality because those
 * come from `registry` in inference/variants.yaml, which the build flow fills in
 * from an actual benchmark. A model we have announced but not built has no such
 * numbers, and inventing plausible ones would put a fabricated benchmark on a
 * public page. So the type makes their absence representable, and the card
 * renders a plain "not benchmarked yet" instead of tags.
 */
export type GalleryModel = {
  id: string;
  label: string;
  precision: string;
  blurb: string;
  licence: string;
  status: "served" | "announced";
  metrics?: {
    stepsPerSec: number;
    vramGB: number;
    quality: number;
    defaultSteps: number;
  };
};

/** Adapt a served variant from the inference service into a gallery model. */
export function toGallery(variant: {
  id: string;
  label: string;
  precision: string;
  blurb: string;
  licence: string;
  stepsPerSec: number;
  vramGB: number;
  quality: number;
  defaultSteps: number;
}): GalleryModel {
  return {
    id: variant.id,
    label: variant.label,
    precision: variant.precision,
    blurb: variant.blurb,
    licence: variant.licence,
    status: "served",
    metrics: {
      stepsPerSec: variant.stepsPerSec,
      vramGB: variant.vramGB,
      quality: variant.quality,
      defaultSteps: variant.defaultSteps,
    },
  };
}

/**
 * Models announced on the site but not yet built as engines.
 *
 * Declared here rather than in inference/variants.yaml on purpose: that file
 * describes what the service can serve, and every entry in it is expected to
 * have an engine bundle behind it. Something with no bundle would break the
 * catalog's meaning and make /variants a wish list.
 *
 * FLUX is not a fourth precision of SDXL, it is a different architecture -- a
 * 12B rectified-flow transformer, and bf16-native, which inference/trt_runtime.py
 * already flags as the next dtype that matters. It needs its own engine build,
 * not a re-quantisation of what is here.
 */
export const ANNOUNCED: GalleryModel[] = [];
