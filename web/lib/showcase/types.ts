/**
 * A showcase image: a real output of a model we sell, shown on the marketing
 * site with its receipt. Rendered by scripts/showcase/render.ts, which writes
 * lib/showcase/manifest.json; never typed in by hand.
 */
export type ShowcaseImage = {
  id: string;
  /** "hero", "product", "photoreal" or "social". */
  category: string;
  prompt: string;
  negativePrompt: string;
  mode: "draft" | "fast" | "max";
  variantId: string;
  steps: number;
  guidance: number;
  /** Fixed, so the same /v1 request makes the same image. */
  seed: number;
  /** What a customer pays for this mode, at the price list in force when rendered. */
  priceMicros: number;
  /** Server-measured time on the GPU. */
  seconds: number;
};
