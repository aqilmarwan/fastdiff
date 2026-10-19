/**
 * Private storage for what users make and upload (docs/video-launch-prompt.md,
 * 9.2): the `centshot-user` R2 bucket, never served from the public media
 * domain.
 *
 * Nothing in it is ever public. Reads are short-lived signed URLs minted per
 * request for the owner; writes from outside the app (the GPU writing a clip,
 * a browser uploading an image) are presigned PUTs scoped to one key. A clip
 * therefore never passes through a Vercel function, whose body and duration
 * limits it would exceed.
 *
 * Two implementations behind one interface: R2 over its S3 API in production
 * and development, and an in-memory store for tests whose signed URLs are real
 * HMAC-signed URLs a test can PUT to and GET from (tests/storage.ts).
 */

import { AwsClient } from "aws4fetch";

export type SignedUrl = { url: string; expiresAt: Date };

export type GetOptions = { expiresSeconds?: number; filename?: string; contentType?: string };

export interface ObjectStore {
  /** A URL that accepts one PUT of `contentType` to `key`, until it expires. */
  presignPut(key: string, contentType: string, expiresSeconds?: number): Promise<SignedUrl>;
  /**
   * A URL that serves `key` until it expires. `contentType` pins what it is
   * served as, whatever was stored; `filename` makes it download under that name.
   */
  presignGet(key: string, options?: GetOptions): Promise<SignedUrl>;
  put(key: string, body: Uint8Array, contentType: string): Promise<void>;
  /** The object's bytes, or null if there is none. */
  get(key: string): Promise<Uint8Array | null>;
  /** Size and type, or null if there is none. */
  head(key: string): Promise<{ bytes: number; contentType: string } | null>;
  delete(key: string): Promise<void>;
  /** Delete every object under `prefix` (an account closing). Returns how many. */
  deletePrefix(prefix: string): Promise<number>;
}

/** Signed URLs live this long unless asked otherwise: long enough to start a download, short enough to be useless shared. */
export const DEFAULT_EXPIRY_SECONDS = 15 * 60;

/* ------------------------------------------------------------- keys -- */

/** Everything one user owns lives under one prefix, so closing an account is one delete. */
export const userPrefix = (ownerId: string) => `u/${ownerId}/`;
export const clipKey = (ownerId: string, jobId: string) => `${userPrefix(ownerId)}${jobId}/clip.mp4`;
export const posterKey = (ownerId: string, jobId: string) => `${userPrefix(ownerId)}${jobId}/poster.webp`;
export const imageKey = (ownerId: string, jobId: string) => `${userPrefix(ownerId)}${jobId}/image.png`;
export const uploadKey = (ownerId: string, uploadId: string, extension: string) =>
  `${userPrefix(ownerId)}uploads/${uploadId}.${extension}`;

/* --------------------------------------------------------------- R2 -- */

export class R2Store implements ObjectStore {
  private client: AwsClient;
  private endpoint: string;

  constructor({ accountId, accessKeyId, secretAccessKey, bucket }: { accountId: string; accessKeyId: string; secretAccessKey: string; bucket: string }) {
    this.client = new AwsClient({ accessKeyId, secretAccessKey, service: "s3", region: "auto" });
    this.endpoint = `https://${accountId}.r2.cloudflarestorage.com/${bucket}`;
  }

  private url(key: string): URL {
    return new URL(`${this.endpoint}/${key.split("/").map(encodeURIComponent).join("/")}`);
  }

  private async signed(method: "GET" | "PUT", url: URL, expiresSeconds: number, headers?: Record<string, string>): Promise<SignedUrl> {
    url.searchParams.set("X-Amz-Expires", String(expiresSeconds));
    // allHeaders: aws4fetch signs only `host` in a query signature by default, so
    // R2 would accept a PUT of any content type to a URL minted for one
    // (measured against the bucket, 2026-10-19). Signing the headers makes R2
    // refuse anything but what the URL was minted for.
    const request = await this.client.sign(url.toString(), { method, headers, aws: { signQuery: true, allHeaders: true } });
    return { url: request.url, expiresAt: new Date(Date.now() + expiresSeconds * 1000) };
  }

  presignPut(key: string, contentType: string, expiresSeconds = DEFAULT_EXPIRY_SECONDS) {
    return this.signed("PUT", this.url(key), expiresSeconds, { "Content-Type": contentType });
  }

  presignGet(key: string, { expiresSeconds = DEFAULT_EXPIRY_SECONDS, filename, contentType }: GetOptions = {}) {
    const url = this.url(key);
    if (contentType) url.searchParams.set("response-content-type", contentType);
    if (filename) url.searchParams.set("response-content-disposition", `attachment; filename="${filename.replace(/"/g, "")}"`);
    return this.signed("GET", url, expiresSeconds);
  }

  /**
   * Sign a request, then send it with the bytes themselves. aws4fetch's own
   * fetch hands over a signed Request whose body is a stream; inside Next (whose
   * fetch re-wraps a Request) that stream goes out chunked, with no length, and
   * R2 refuses a chunked PUT with 411 (measured, 2026-10-19).
   */
  private async send(url: string, init: { method?: string; body?: Uint8Array; headers?: Record<string, string> } = {}): Promise<Response> {
    const signed = await this.client.sign(url, { method: init.method ?? "GET", headers: init.headers, body: init.body as BodyInit | undefined });
    return fetch(signed.url, { method: signed.method, headers: signed.headers, body: init.body as BodyInit | undefined });
  }

  async put(key: string, body: Uint8Array, contentType: string) {
    const response = await this.send(this.url(key).toString(), { method: "PUT", body, headers: { "Content-Type": contentType } });
    if (!response.ok) throw new Error(`storage PUT ${key}: ${response.status}`);
  }

  async get(key: string) {
    const response = await this.send(this.url(key).toString());
    if (response.status === 404) return null;
    if (!response.ok) throw new Error(`storage GET ${key}: ${response.status}`);
    return new Uint8Array(await response.arrayBuffer());
  }

  async head(key: string) {
    const response = await this.send(this.url(key).toString(), { method: "HEAD" });
    if (response.status === 404) return null;
    if (!response.ok) throw new Error(`storage HEAD ${key}: ${response.status}`);
    return { bytes: Number(response.headers.get("content-length") ?? 0), contentType: response.headers.get("content-type") ?? "" };
  }

  async delete(key: string) {
    const response = await this.send(this.url(key).toString(), { method: "DELETE" });
    if (!response.ok && response.status !== 404) throw new Error(`storage DELETE ${key}: ${response.status}`);
  }

  async deletePrefix(prefix: string) {
    let removed = 0;
    let token: string | undefined;
    do {
      const query = new URLSearchParams({ "list-type": "2", prefix, ...(token ? { "continuation-token": token } : {}) });
      const response = await this.send(`${this.endpoint}/?${query}`);
      if (!response.ok) throw new Error(`storage LIST ${prefix}: ${response.status}`);
      const xml = await response.text();
      const keys = [...xml.matchAll(/<Key>([^<]+)<\/Key>/g)].map((m) => decodeXml(m[1]));
      for (const key of keys) await this.delete(key);
      removed += keys.length;
      token = /<IsTruncated>true<\/IsTruncated>/.test(xml) ? decodeXml(/<NextContinuationToken>([^<]+)</.exec(xml)![1]) : undefined;
    } while (token);
    return removed;
  }
}

function decodeXml(text: string): string {
  return text.replace(/&lt;/g, "<").replace(/&gt;/g, ">").replace(/&quot;/g, '"').replace(/&apos;/g, "'").replace(/&amp;/g, "&");
}

/* ---------------------------------------------------------- choosing -- */

let override: ObjectStore | null = null;
let configured: ObjectStore | null = null;

/** Tests install the in-memory store; null puts the configured one back. */
export function setStorage(store: ObjectStore | null): void {
  override = store;
}

/**
 * The store this deployment uses: R2, named by R2_USER_BUCKET (an
 * infrastructure name, so configuration rather than code: it must not follow
 * a rebrand) with R2_ACCOUNT_ID, R2_ACCESS_KEY_ID and R2_SECRET_ACCESS_KEY.
 * Anything missing is a configuration error, said plainly, rather than a
 * silent fallback that would lose what users make.
 */
export function storage(): ObjectStore {
  if (override) return override;
  if (configured) return configured;
  const { R2_ACCOUNT_ID, R2_ACCESS_KEY_ID, R2_SECRET_ACCESS_KEY, R2_USER_BUCKET } = process.env;
  if (!R2_ACCOUNT_ID || !R2_ACCESS_KEY_ID || !R2_SECRET_ACCESS_KEY || !R2_USER_BUCKET) {
    throw new Error(
      "Private storage is not configured: set R2_ACCOUNT_ID, R2_ACCESS_KEY_ID, R2_SECRET_ACCESS_KEY and R2_USER_BUCKET (web/.env.example).",
    );
  }
  configured = new R2Store({
    accountId: R2_ACCOUNT_ID,
    accessKeyId: R2_ACCESS_KEY_ID,
    secretAccessKey: R2_SECRET_ACCESS_KEY,
    bucket: R2_USER_BUCKET,
  });
  return configured;
}
