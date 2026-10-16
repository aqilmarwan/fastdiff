/**
 * The shapes the studio offers (docs/frontend-rebuild-prompt.md, decision 21).
 *
 * Which of them a mode can make is the engine's to say: the backend reports
 * each variant's served sizes (GET /variants), from its engine bundle, so the
 * studio offers exactly what the GPU makes -- no flag to keep in step with a
 * deploy. Every shape has about a megapixel, so it costs what a square does.
 */

export const ASPECTS = [
  { id: "1:1", label: "Square", width: 1024, height: 1024 },
  { id: "16:9", label: "Wide", width: 1344, height: 768 },
  { id: "21:9", label: "Cinema", width: 1536, height: 640 },
  { id: "9:16", label: "Tall", width: 768, height: 1344 },
] as const;

export type AspectId = (typeof ASPECTS)[number]["id"];
export const ASPECT_IDS = ASPECTS.map((aspect) => aspect.id) as [AspectId, ...AspectId[]];

export function aspectById(id: AspectId) {
  return ASPECTS.find((aspect) => aspect.id === id)!;
}

/** The aspects a variant serves, given the sizes the backend reported for it. */
export function servedAspects(sizes: number[][] | undefined): AspectId[] {
  const served = new Set((sizes ?? [[1024, 1024]]).map(([w, h]) => `${w}x${h}`));
  return ASPECTS.filter((aspect) => served.has(`${aspect.width}x${aspect.height}`)).map((aspect) => aspect.id);
}
