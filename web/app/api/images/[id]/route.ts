/**
 * GET /api/images/:id -- a generation's image, as an image.
 *
 * Images live in private storage or, from before it, in the database as base64
 * data URLs (lib/storage/images.ts); inlining them into a page made a library
 * of 24 images about 30 MB of HTML. This serves the bytes instead, so pages
 * stay small and tiles load lazily.
 *
 *   ?w=256|384|512|768  a WebP thumbnail at that width, for grids
 *   ?download=1         the original PNG as an attachment
 *
 * Owner-scoped like everything else: a signed-in user's images, or an
 * existing visitor's. Another owner's id is a 404, as everywhere. The bytes of
 * a finished image never change, so browsers may keep them for a year --
 * privately, since they are one person's.
 */

import sharp from "sharp";

import { resolveActor } from "@/lib/api/handler";
import { BRAND } from "@/lib/brand";
import { getGeneration } from "@/lib/repo/generations";
import { imageBytes } from "@/lib/storage/images";

const WIDTHS = new Set([256, 384, 512, 768]);

const notFound = () => new Response("Not found", { status: 404 });

export async function GET(request: Request, { params }: { params: Promise<{ id: string }> }): Promise<Response> {
  const { actor } = await resolveActor(request, { keys: false, anonymous: "read" });
  if (!actor) return notFound();

  const job = await getGeneration(actor, (await params).id);
  const png = job?.status === "succeeded" ? await imageBytes(job) : null;
  if (!job || !png) return notFound();

  const original = Buffer.from(png);
  const url = new URL(request.url);
  const width = Number(url.searchParams.get("w"));
  const headers: Record<string, string> = { "Cache-Control": "private, max-age=31536000, immutable" };

  if (WIDTHS.has(width)) {
    const thumbnail = await sharp(original).resize({ width, withoutEnlargement: true }).webp({ quality: 82 }).toBuffer();
    return new Response(new Uint8Array(thumbnail), { headers: { ...headers, "Content-Type": "image/webp" } });
  }

  if (url.searchParams.get("download") === "1") {
    headers["Content-Disposition"] = `attachment; filename="${BRAND.name.toLowerCase()}-${job.id.slice(0, 8)}.png"`;
  }
  return new Response(new Uint8Array(original), { headers: { ...headers, "Content-Type": "image/png" } });
}
