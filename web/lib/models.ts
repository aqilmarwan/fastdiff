import { isSellable } from "@/lib/licensing";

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
  /** The engine id. Used for links, plates and the API -- never displayed. */
  id: string;
  /** What the card shows, e.g. "flux2-dev". See galleryModels(). */
  displayId: string;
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
    displayId: variant.id,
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
 * Declared here rather than in a catalog under inference/ on purpose: those
 * files describe what the service can serve, and every entry in one is expected
 * to have an engine bundle behind it. Something with no bundle would break the
 * catalog's meaning and make /variants a wish list.
 *
 * An entry here carries no `metrics`, which is the point -- the card renders
 * "not benchmarked yet" rather than filling the slots with plausible figures
 * nobody measured. It graduates by getting a catalog entry and disappearing
 * from this array, not by having numbers typed into it.
 */
export const ANNOUNCED: GalleryModel[] = [
  {
    // No precision prefix: the id decides the plate's ink in scripts/dither.py
    // (`INK.get(id.split("-")[0])`), and an unbuilt model should not claim a
    // precision colour. It falls through to the neutral ink, which is what the
    // card does with its chip and rule too.
    id: "qwen-image",
    displayId: "qwen-image",
    label: "Qwen-Image",
    // Inert for announced cards -- ModelCard reads precisionOf(id), not this --
    // but FP8 is the build docs/qwen-image-architecture.md commits to testing.
    precision: "FP8",
    blurb:
      "20.4B rectified-flow transformer with true classifier-free guidance and text legible enough to read back. The first model here whose quality metric can actually fail.",
    // Apache-2.0 is the 1.0 checkpoint specifically. Qwen-Image-2.1 dropped it
    // for a research licence barring commercial use, so the versions are not
    // interchangeable and this claim does not survive a bump on its own.
    licence: "Apache-2.0",
    status: "announced",
  },
];


/**
 * The lineup, as a catalogue of products rather than a list of engines.
 *
 * Two rules, both about the difference between what we build and what we sell.
 *
 * Base-precision engines are archived. FP16 for SDXL and BF16 for FLUX are the
 * references every quantised engine is measured *against* -- they exist so the
 * numbers on the other cards mean something. Advertising them alongside is like
 * shelving the control group: they are slower and heavier by construction, and
 * a visitor comparing cards has no way to know that is the point.
 *
 * Names drop the precision prefix, so an engine called fp8-flux2-dev is sold as
 * flux2-dev -- unless its family ships more than one quantisation, in which case
 * the precision comes back as a suffix because it is the only thing separating
 * two otherwise identical products. SDXL currently ships int8 and fp8 of its
 * base, so those read sdxl-base-int8 and sdxl-base-fp8; FLUX ships one each, so
 * they are simply schnell and flux2-dev.
 *
 * The engine id is untouched underneath: links, plates and the API all still use
 * it, because it is what the GPU actually answers to.
 */
const REFERENCE_PRECISIONS = new Set(["FP16", "BF16"]);

/**
 * "SDXL 1.0" -> "sdxl". A release version is not part of a product name.
 *
 * Only a whitespace-delimited numeric token is dropped, which is what a version
 * looks like. Digits bound into the name survive, so "FLUX.2" stays flux2
 * rather than becoming flux -- the 2 is the model, not the release.
 */
function familySlug(baseLabel: string): string {
  return baseLabel
    .toLowerCase()
    .replace(/\s+\d+(\.\d+)*\b/g, "")
    .replace(/[[\]]/g, "")
    .replace(/[^a-z0-9]+/g, "-")
    .replace(/^-|-$/g, "");
}

/**
 * Strip the leading precision from an engine id: fp8-flux2-dev -> flux2-dev.
 * A bare "base" or "lora" is not a product name, so those take the family's.
 */
function productName(variant: { id: string; base: string; style: string }): string {
  const stem = variant.id.replace(/^(bf16|fp16|int8|fp8)-/, "");
  const family = familySlug(variant.base);
  if (stem === "base" || stem === "lora") return `${family}-${stem}`;
  return stem;
}

export function galleryModels(variants: InferenceVariantLike[]): GalleryModel[] {
  // Not for sale is not in the shop, whatever the caller passed in: the landing
  // page merges in a static snapshot that still lists non-commercial engines.
  const advertised = variants.filter(
    (v) => isSellable(v) && !REFERENCE_PRECISIONS.has(v.precision),
  );

  // A family shipping more than one quantisation needs the precision back, or
  // two different products would carry the same name.
  const perFamily = new Map<string, number>();
  for (const v of advertised) {
    const family = familySlug(v.base);
    perFamily.set(family, (perFamily.get(family) ?? 0) + 1);
  }

  return advertised.map((v) => {
    const name = productName(v);
    const ambiguous = (perFamily.get(familySlug(v.base)) ?? 0) > 1;
    return {
      ...toGallery(v),
      displayId: ambiguous ? `${name}-${v.precision.toLowerCase()}` : name,
    };
  });
}

type InferenceVariantLike = Parameters<typeof toGallery>[0] & {
  base: string;
  style: string;
  precision: string;
};
