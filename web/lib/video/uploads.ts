/**
 * Start images people upload to animate (docs/video-launch-prompt.md, 10.2).
 *
 * Two steps, because Vercel will not take a large body: `beginUpload` hands
 * the browser a presigned PUT for one key, and `completeUpload` takes it from
 * there. Nothing uploaded can be animated until it has been completed:
 *
 *   1. it must be a JPEG, PNG or WebP of sensible size;
 *   2. it is re-encoded as PNG -- EXIF rotation applied, every other byte of
 *      metadata (GPS included) dropped, the long side capped at 2048;
 *   3. an image identical to one blocked before is refused on sight (sha256);
 *   4. the image check runs, and is logged (lib/moderation);
 *   5. blocked images are deleted at once; only the hash is kept.
 */

import { createHash } from "node:crypto";

import { and, eq } from "drizzle-orm";
import sharp from "sharp";

import { ApiError, contentBlocked, invalidRequest, notFound } from "@/lib/api/errors";
import { db } from "@/lib/db";
import { moderationEvents, uploads, type Upload } from "@/lib/db/schema";
import { checkUploadImage } from "@/lib/moderation";
import type { Actor } from "@/lib/repo/actor";
import { storage, uploadKey, type SignedUrl } from "@/lib/storage";

export const UPLOAD_TYPES = { "image/jpeg": "jpg", "image/png": "png", "image/webp": "webp" } as const;
export type UploadType = keyof typeof UPLOAD_TYPES;
export const MAX_UPLOAD_BYTES = 15 * 1024 * 1024;
const MIN_SIDE = 256;
const MAX_SIDE = 8192;
const STORED_SIDE = 2048;

export async function beginUpload(actor: Actor, contentType: UploadType): Promise<{ upload: Upload; put: SignedUrl }> {
  const id = crypto.randomUUID();
  const key = uploadKey(actor.userId, id, UPLOAD_TYPES[contentType]);
  const [upload] = await db
    .insert(uploads)
    .values({ id, ownerId: actor.userId, key, contentType, bytes: 0, width: 0, height: 0, sha256: "", status: "pending" })
    .returning();
  // Fifteen minutes to send it.
  return { upload, put: await storage().presignPut(key, contentType, 15 * 60) };
}

async function refuse(upload: Upload, reason: string, event?: { classifier: string; version: string; scores: Record<string, number> }, sha256 = ""): Promise<never> {
  await storage().delete(upload.key);
  await db.update(uploads).set({ status: "blocked", sha256 }).where(eq(uploads.id, upload.id));
  if (event) {
    await db.insert(moderationEvents).values({ ownerId: upload.ownerId, subject: "upload", verdict: "block", reason, uploadId: upload.id, ...event });
  }
  throw contentBlocked(reason);
}

export async function completeUpload(actor: Actor, id: string): Promise<{ upload: Upload; review: boolean }> {
  const [upload] = await db.select().from(uploads).where(and(eq(uploads.id, id), eq(uploads.ownerId, actor.userId))).limit(1);
  if (!upload) throw notFound("upload");
  if (upload.status !== "pending") throw new ApiError("conflict", `This upload is already ${upload.status}.`);

  const original = await storage().get(upload.key);
  if (!original) throw invalidRequest("Nothing has been uploaded yet: PUT the image to the upload URL first.");
  if (original.byteLength > MAX_UPLOAD_BYTES) {
    await storage().delete(upload.key);
    throw invalidRequest(`Images can be up to ${MAX_UPLOAD_BYTES / 1024 / 1024} MB.`);
  }

  let png: Buffer;
  let width: number;
  let height: number;
  try {
    const meta = await sharp(original).metadata();
    if (!meta.format || !["jpeg", "png", "webp"].includes(meta.format)) throw new Error("format");
    const longest = Math.max(meta.width ?? 0, meta.height ?? 0);
    const shortest = Math.min(meta.width ?? 0, meta.height ?? 0);
    if (shortest < MIN_SIDE || longest > MAX_SIDE) throw new Error("size");
    const { data, info } = await sharp(original)
      .rotate()
      .resize(STORED_SIDE, STORED_SIDE, { fit: "inside", withoutEnlargement: true })
      .png()
      .toBuffer({ resolveWithObject: true });
    png = data;
    ({ width, height } = info);
  } catch {
    await storage().delete(upload.key);
    await db.delete(uploads).where(eq(uploads.id, upload.id));
    throw invalidRequest(`Upload a JPEG, PNG or WebP image between ${MIN_SIDE} and ${MAX_SIDE} pixels on each side.`);
  }

  const sha256 = createHash("sha256").update(png).digest("hex");
  const [seen] = await db.select({ id: uploads.id }).from(uploads).where(and(eq(uploads.sha256, sha256), eq(uploads.status, "blocked"))).limit(1);
  if (seen) await refuse(upload, "This image has been refused before.", { classifier: "sha256", version: "exact-match", scores: {} }, sha256);

  const check = await checkUploadImage(actor.userId, upload.id, new Uint8Array(png));
  if (check.verdict === "block") await refuse(upload, check.reason ?? "This image is not allowed.", undefined, sha256);

  // Kept as the normalised PNG, under its own key; the original goes.
  const key = uploadKey(actor.userId, upload.id, "png");
  await storage().put(key, new Uint8Array(png), "image/png");
  if (key !== upload.key) await storage().delete(upload.key);
  const [done] = await db
    .update(uploads)
    .set({ key, contentType: "image/png", bytes: png.byteLength, width, height, sha256, status: "approved" })
    .where(eq(uploads.id, upload.id))
    .returning();
  return { upload: done, review: check.verdict === "review" };
}

export function serializeUpload(upload: Upload, put?: SignedUrl) {
  return {
    id: upload.id,
    status: upload.status,
    width: upload.width || null,
    height: upload.height || null,
    createdAt: upload.createdAt.toISOString(),
    ...(put ? { uploadUrl: put.url, uploadExpiresAt: put.expiresAt.toISOString(), contentType: upload.contentType } : {}),
  };
}
