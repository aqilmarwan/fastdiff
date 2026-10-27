/**
 * The media bucket (docs/frontend-rebuild-prompt.md, 17.9): Cloudflare R2
 * bucket `centshot-media`, served at https://media.centshot.ai. Shared by
 * media:r2-setup, media:upload and media:remove.
 *
 * One credential: CLOUDFLARE_API_TOKEN (web/.env.local, or the environment),
 * a token with Workers R2 Storage Edit on the account and, on centshot.ai,
 * Zone Read, DNS Edit and Transform Rules Edit. The S3 keys the uploads sign
 * with are derived from it, as R2 defines them: the token's id and the SHA-256
 * of its value (developers.cloudflare.com/r2/api/tokens).
 */

import { createHash } from "node:crypto";
import { existsSync, readFileSync } from "node:fs";
import { join } from "node:path";

import { AwsClient } from "aws4fetch";

import type { MediaItem, Original, Rendition } from "../../lib/media/types";
import { WEB } from "./encode.mjs";

const local = join(WEB, ".env.local");
if (existsSync(local)) process.loadEnvFile(local);

export const BUCKET = process.env.R2_BUCKET ?? "centshot-media";
export const ZONE = "centshot.ai";
export const DOMAIN = `media.${ZONE}`;
export const ORIGIN = `https://${DOMAIN}`;

/** Every file is content-addressed (/m/<id>/<sha8>/...): a URL's bytes never change. */
export const CACHE_CONTROL = "public, max-age=31536000, immutable";

const TYPES: Record<string, string> = {
  avif: "image/avif",
  webp: "image/webp",
  png: "image/png",
  jpg: "image/jpeg",
  mp4: "video/mp4",
  webm: "video/webm",
};

export function contentType(path: string): string {
  const type = TYPES[path.split(".").pop() ?? ""];
  if (!type) throw new Error(`${path}: no content type for this extension`);
  return type;
}

function token(): string {
  const value = process.env.CLOUDFLARE_API_TOKEN;
  if (!value) throw new Error("CLOUDFLARE_API_TOKEN is not set (web/.env.local or the environment)");
  return value;
}

/** A Cloudflare API call; throws with Cloudflare's own errors when it fails. */
export async function cloudflare<T>(path: string, init: RequestInit = {}): Promise<T> {
  const response = await fetch(`https://api.cloudflare.com/client/v4${path}`, {
    ...init,
    headers: { Authorization: `Bearer ${token()}`, "Content-Type": "application/json", ...init.headers },
  });
  const body = (await response.json()) as { success: boolean; result: T; errors: { code: number; message: string }[] };
  if (!body.success) {
    throw new Error(`${init.method ?? "GET"} ${path}: ${body.errors.map((e) => `${e.code} ${e.message}`).join("; ")}`);
  }
  return body.result;
}

/** The account the token can see; CLOUDFLARE_ACCOUNT_ID picks one if it sees several. */
export async function accountId(): Promise<string> {
  if (process.env.CLOUDFLARE_ACCOUNT_ID) return process.env.CLOUDFLARE_ACCOUNT_ID;
  const accounts = await cloudflare<{ id: string; name: string }[]>("/accounts");
  if (accounts.length !== 1) {
    throw new Error(`the token sees ${accounts.length} accounts (${accounts.map((a) => a.name).join(", ")}); set CLOUDFLARE_ACCOUNT_ID`);
  }
  return accounts[0].id;
}

/** S3 access to the bucket, signed with the keys R2 derives from the API token. */
export async function bucket(): Promise<{ client: AwsClient; url: (key: string) => string }> {
  const account = await accountId();
  const { id } = await cloudflare<{ id: string }>("/user/tokens/verify").catch(() =>
    cloudflare<{ id: string }>(`/accounts/${account}/tokens/verify`),
  );
  const client = new AwsClient({
    accessKeyId: id,
    secretAccessKey: createHash("sha256").update(token()).digest("hex"),
    service: "s3",
    region: "auto",
  });
  const endpoint = `https://${account}.r2.cloudflarestorage.com/${BUCKET}`;
  return { client, url: (key) => `${endpoint}/${key.split("/").map(encodeURIComponent).join("/")}` };
}

/** Every file the manifest lists, once each: what the bucket must hold. */
export function manifestFiles(): Rendition[] {
  const files = new Map<string, Rendition>();
  const manifest = JSON.parse(readFileSync(join(WEB, "lib", "media", "manifest.json"), "utf8")) as MediaItem[];
  for (const item of manifest) {
    const all = [...item.posters, ...(item.videos ?? []), ...(item.filmstrip ?? []), ...(item.depthMap ? [item.depthMap] : [])];
    for (const file of all) files.set(file.path, file);
  }
  // The icons' originals (lib/media/originals.json) are served beside the items: listed, so
  // uploaded with them and never taken for strays by media:remove.
  const originals = JSON.parse(readFileSync(join(WEB, "lib", "media", "originals.json"), "utf8")) as Original[];
  for (const original of originals) for (const file of original.posters) files.set(file.path, file);
  return [...files.values()];
}

/** The object key for a site path: "/m/a1/3f2c…/poster-640.avif" -> "m/a1/3f2c…/poster-640.avif". */
export const keyOf = (path: string): string => path.replace(/^\//, "");

/** Runs `work` over `items`, `limit` at a time. */
export async function pool<T>(items: T[], limit: number, work: (item: T) => Promise<void>): Promise<void> {
  let next = 0;
  await Promise.all(
    Array.from({ length: Math.min(limit, items.length) }, async () => {
      while (next < items.length) await work(items[next++]);
    }),
  );
}
