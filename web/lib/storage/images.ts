/**
 * Where a finished image's bytes live (docs/video-launch-prompt.md, decision 11).
 *
 * Images used to live only in Postgres, as base64 data URLs in
 * `generations.image_url`. They are moving to private storage, behind a flag
 * so the move is reversible until the backfill (scripts/storage/
 * backfill-images.mts) has been verified:
 *
 *   IMAGE_STORAGE=database (the default) keeps writing data URLs;
 *   IMAGE_STORAGE=r2 writes the PNG to private storage and keeps its key.
 *
 * Either way every reader goes through `imageBytes`, which finds the image
 * wherever this row's was kept, and the public API still answers `imageUrl`
 * with a data URL: where an image is stored is not part of the contract.
 */

import type { Generation } from "@/lib/db/schema";

import { imageKey, storage } from "./index";

const DATA_URL = /^data:image\/png;base64,(.+)$/;

/** Whether new images go to private storage. */
export function imagesInStorage(): boolean {
  return process.env.IMAGE_STORAGE === "r2";
}

/** The PNG bytes of a data URL, or null if it is not one. */
export function pngFromDataUrl(dataUrl: string | null): Uint8Array | null {
  const match = DATA_URL.exec(dataUrl ?? "");
  return match ? new Uint8Array(Buffer.from(match[1], "base64")) : null;
}

export function dataUrlFromPng(png: Uint8Array): string {
  return `data:image/png;base64,${Buffer.from(png).toString("base64")}`;
}

/**
 * Keep a finished image: in private storage when the flag says so, returning
 * the columns to write. Throws if the bytes are not a PNG data URL, rather than
 * storing something no reader can serve.
 */
export async function keepImage(job: Pick<Generation, "id" | "ownerId">, dataUrl: string): Promise<{ imageUrl: string | null; mediaKey: string | null }> {
  if (!imagesInStorage()) return { imageUrl: dataUrl, mediaKey: null };
  const png = pngFromDataUrl(dataUrl);
  if (!png) throw new Error("The image came back in a form that cannot be stored.");
  const key = imageKey(job.ownerId, job.id);
  await storage().put(key, png, "image/png");
  return { imageUrl: null, mediaKey: key };
}

/** A finished image's PNG bytes, wherever its row kept them; null if it has none. */
export async function imageBytes(job: Pick<Generation, "kind" | "imageUrl" | "mediaKey">): Promise<Uint8Array | null> {
  if (job.kind !== "image") return null;
  if (job.mediaKey) return storage().get(job.mediaKey);
  return pngFromDataUrl(job.imageUrl);
}

/** The image as the public API has always given it: a base64 data URL. */
export async function imageDataUrl(job: Pick<Generation, "kind" | "imageUrl" | "mediaKey">): Promise<string | null> {
  if (job.imageUrl) return job.imageUrl;
  const png = await imageBytes(job);
  return png ? dataUrlFromPng(png) : null;
}

/** A row with `imageUrl` filled in from storage, for serializing to the API's contract. */
export async function withImageUrl<T extends Pick<Generation, "kind" | "imageUrl" | "mediaKey" | "status">>(row: T): Promise<T> {
  if (row.status !== "succeeded" || row.imageUrl || !row.mediaKey) return row;
  return { ...row, imageUrl: await imageDataUrl(row) };
}
