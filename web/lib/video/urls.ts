/**
 * A finished clip's media, as signed URLs for one response. Nothing in private
 * storage has a permanent address (lib/storage).
 */

import { BRAND } from "@/lib/brand";
import type { Generation } from "@/lib/db/schema";
import { storage, type SignedUrl } from "@/lib/storage";

export async function videoMedia(row: Generation): Promise<{ video: SignedUrl | null; poster: SignedUrl | null }> {
  if (row.status !== "succeeded" || !row.mediaKey || !row.posterKey) return { video: null, poster: null };
  const [video, poster] = await Promise.all([
    storage().presignGet(row.mediaKey, { contentType: "video/mp4" }),
    storage().presignGet(row.posterKey, { contentType: "image/webp" }),
  ]);
  return { video, poster };
}

/** A download link: the same clip, saved under a name that says what it is. */
export async function videoDownload(row: Generation): Promise<SignedUrl | null> {
  if (row.status !== "succeeded" || !row.mediaKey) return null;
  return storage().presignGet(row.mediaKey, {
    contentType: "video/mp4",
    filename: `${BRAND.name.toLowerCase()}-${row.mode ?? "clip"}-${row.id.slice(0, 8)}.mp4`,
  });
}
