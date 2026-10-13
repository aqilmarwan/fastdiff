/**
 * Which model licences allow us to sell generations.
 *
 * Selling an image a model made is a commercial use of that model, so a variant
 * is only on sale when its licence says commercial use is allowed. FLUX.2-dev is
 * the case this exists for: it ships under the FLUX Non-Commercial licence, and
 * it stays off sale until there is a commercial licence from Black Forest Labs.
 *
 * Fails closed. The licence arrives as free text from the inference service, so
 * a licence nobody has reviewed here is treated as not for sale. A new model
 * reaches the gallery by getting an entry below, never by default.
 */

export type Licence = {
  /** How the licence is named on the site. */
  name: string;
  /** Whether selling generations from a model under it is allowed. */
  commercial: boolean;
  url: string;
};

/**
 * Keyed by `normalise(name)`. The service is not consistent about spacing and
 * punctuation ("OpenRAIL++-M" and "Open RAIL++-M" both occur), and a missed match
 * here silently takes a sellable model off sale, so matching ignores both.
 */
const LICENCES: Record<string, Licence> = {
  apache20: {
    name: "Apache-2.0",
    commercial: true,
    url: "https://www.apache.org/licenses/LICENSE-2.0",
  },
  creativemlopenrailm: {
    name: "CreativeML OpenRAIL++-M",
    commercial: true,
    url: "https://huggingface.co/stabilityai/stable-diffusion-xl-base-1.0/blob/main/LICENSE.md",
  },
  // The LoRA variants. inference/variants.yaml calls this "OpenRAIL++-M + LoRA
  // (CC-BY)", but the LoRA pipelines/fetch_lora.sh actually fetches
  // (issaccyj/lora-sdxl-cyberpunk) is tagged openrail++ on Hugging Face, checked
  // 2026-10-13 -- so it is OpenRAIL++ on both halves, and that is what the site
  // names. The key matches the string the service sends today.
  openrailmloraccby: {
    name: "CreativeML OpenRAIL++-M (base and LoRA)",
    commercial: true,
    url: "https://huggingface.co/stabilityai/stable-diffusion-xl-base-1.0/blob/main/LICENSE.md",
  },
  fluxnoncommercial: {
    name: "FLUX Non-Commercial",
    commercial: false,
    url: "https://huggingface.co/black-forest-labs/FLUX.2-dev/blob/main/LICENSE.md",
  },
};

function normalise(name: string): string {
  return name.toLowerCase().replace(/[^a-z0-9]/g, "");
}

/** The reviewed licence behind a free-text name, or null if nobody reviewed it. */
export function licenceOf(name: string | null | undefined): Licence | null {
  if (!name) return null;
  return LICENCES[normalise(name)] ?? null;
}

/** Whether generations from this variant may be sold. Unknown licence: no. */
export function isSellable(variant: { licence?: string | null }): boolean {
  return licenceOf(variant.licence)?.commercial === true;
}
