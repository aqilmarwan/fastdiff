/**
 * Precision, derived from a variant id.
 *
 * The console carries `variantId` ("fp16-base"), not a precision field -- only
 * the catalog from the inference service has that. Returns null rather than
 * guessing: the id is a free string from a service we do not control, so a new
 * engine naming scheme must degrade to "no badge", never to a wrong colour.
 */

export type Precision = "bf16" | "fp16" | "int8" | "fp8";

export function precisionOf(variantId: string): Precision | null {
  const match = /^(bf16|fp16|int8|fp8)\b/i.exec(variantId);
  return match ? (match[1].toLowerCase() as Precision) : null;
}
